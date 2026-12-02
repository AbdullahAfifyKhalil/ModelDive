"""Run a language model one token at a time, look inside each step, and intervene.

Three kinds of control are offered, all applied with ordinary PyTorch hooks so
they work on any decoder that can be loaded as a ``transformers`` model
(Hugging Face folders, GGUF files and MLX models alike):

* switching off single attention heads, or a whole layer's attention or
  feed-forward block (ablation), by replacing their output either with its
  average over reference text or with zeros;
* steering: adding a direction to the residual stream at one layer, where the
  direction is the difference between how the model represents two prompts;
* choosing the next token yourself, or the temperature it is sampled at.

Every step can be compared with the same step run without the controls.
"""

from __future__ import annotations

from contextlib import contextmanager
from importlib.util import find_spec
from typing import Any

from ..core import Availability, ModelAnalyzer, ModelDiveError, ModelSource, Progress
from ..core import ollama as ollama_library
from . import _diffusion, _mlx_engine, _onnx, _runtime, engines
from .generate import is_generator
from .live_common import ATTENTION_WORDS as _ATTENTION_WORDS
from .live_common import FEED_FORWARD_WORDS as _FEED_FORWARD_WORDS
from .live_common import FLOW_TOKENS as _FLOW_TOKENS
from .live_common import OUTPUT_PROJECTION_NAMES as _OUTPUT_PROJECTION_NAMES
from .live_common import REFERENCE_TEXT as _REFERENCE_TEXT
from .live_common import flow as _flow
from .live_common import with_start

_MAX_TOKENS = 1024
_MAX_GENERATE = 200
_TOP_K = 10


def engines_for(source: ModelSource) -> dict[str, Any]:
    """The engines that can run this model here, what each can show, and which to use by default.

    Two kinds exist. PyTorch and MLX load the model as modules, so its inside can
    be read and changed. llama.cpp, Ollama and ONNX Runtime run it as a black box:
    predictions and continuing text only.
    """
    if is_generator(source):
        # Not a model that predicts tokens: it is run by the Generate view, which says what it can do here.
        return {"engines": [], "default": None, "generator": _diffusion.describe(source)}
    fmt = source.format
    is_gguf, is_onnx, is_mlx = "gguf" in fmt, "onnx" in fmt, fmt == "mlx"
    torch_ready = find_spec("torch") is not None and find_spec("transformers") is not None
    listed: list[dict[str, Any]] = []

    def add(
        engine: str, title: str, inside: bool, ok: bool, reason: str | None, detail: str, **extra: Any
    ) -> None:
        listed.append({"id": engine, "title": title, "inside": inside, "available": ok,
                       "reason": None if ok else reason, "detail": detail, **extra})  # fmt: skip

    if is_mlx:
        add("mlx", "MLX (native)", True, _mlx_engine.installed(), "Needs mlx-lm on Apple silicon: pip install mlx-lm",
            "Runs the quantised weights as stored on the Apple GPU. Full inside view and controls.")  # fmt: skip
    if not is_onnx:
        needs = [m for m in (("gguf", "accelerate") if is_gguf else ()) if find_spec(m) is None]
        ready = torch_ready and not needs
        reason = (
            "Needs PyTorch and transformers: pip install 'modeldive[runtime]'"
            if not torch_ready
            else f"Needs {' and '.join(needs)}: pip install 'modeldive[runtime]'"
        )
        detail = "Full inside view and controls."
        if is_gguf or is_mlx:
            detail = "Converts the weights to full precision first, which needs more memory. " + detail
        add(
            "torch", "PyTorch", True, ready, reason, detail, devices=_runtime.devices() if torch_ready else []
        )
    if fmt == "safetensors" and source.path.is_dir() and _mlx_engine.knows(source.config.get("model_type")):
        add("mlx", "MLX", True, True, None,
            "Runs the original weights with Apple's MLX on the Apple GPU, without PyTorch. Inside view and "
            "controls; expert routing is shown by PyTorch only.")  # fmt: skip
    if is_gguf:
        add("llama.cpp", "llama.cpp", False, engines.llama_cpp_installed(),
            "Needs llama-cpp-python: pip install llama-cpp-python",
            "Runs the quantised file as stored, on the GPU if llama.cpp was built for one. "
            "Predictions and continuing text only.")  # fmt: skip
        name = ollama_library.name_for(source.path) if source.path.is_file() else None
        if name:
            add("ollama", "Ollama", False, engines.ollama_running(), "Ollama is not running. Start it with: ollama serve",
                f"Runs {name} through your local Ollama. Predictions and continuing text only.")  # fmt: skip
    if is_onnx:
        add("onnx", "ONNX Runtime", False, find_spec("onnxruntime") is not None,
            "Needs ONNX Runtime: pip install 'modeldive[runtime]'",
            "Predictions and continuing text only: an ONNX file has no named layers to look into.")  # fmt: skip
    # Prefer an engine that can show the inside; among those, the one that runs the file as stored.
    usable = [e for e in listed if e["available"]]
    default = next((e["id"] for e in usable if e["inside"]), usable[0]["id"] if usable else None)
    return {"engines": listed, "default": default}


def _named_child(module: Any, words: tuple[str, ...], avoid: tuple[str, ...] = ()) -> Any:
    for name, child in module.named_children():
        low = name.lower()
        if any(w in low for w in words) and not any(a in low for a in avoid):
            return child
    return None


def _find_blocks(model: Any) -> list[Any]:
    """The model's stack of layers, found by its shape, not by a list of known names.

    It is the longest list of modules that contain an attention module. Some
    models (LFM2) mix attention layers with convolution layers in one stack, so
    not every member has to have one. An encoder-decoder has two such lists;
    the decoder is the one that predicts tokens, so it wins.
    """
    import torch

    best: tuple[tuple[int, ...], list[Any]] | None = None
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.ModuleList) or len(module) == 0:
            continue
        members = list(module)
        attending = sum(_named_child(m, _ATTENTION_WORDS) is not None for m in members)
        if len({type(m) for m in members}) > 2 or attending == 0:
            continue
        score = (1 if "decoder" in name.lower() else 0, attending, len(members))
        if best is None or score > best[0]:
            best = (score, members)
    if best is None:
        raise ModelDiveError(
            f"ModelDive could not find a stack of attention layers in {type(model).__name__}, so it cannot be run live."
        )
    return best[1]


def _output_projection(attention: Any) -> Any:
    """The layer that mixes the heads together; its input is the heads side by side."""
    import torch

    if attention is None:
        return None
    for name in _OUTPUT_PROJECTION_NAMES:
        child = getattr(attention, name, None)
        if child is not None and hasattr(child, "weight"):
            return child
    # BERT-style blocks keep it one level down, in "output.dense".
    nested = getattr(getattr(attention, "output", None), "dense", None)
    if nested is not None:
        return nested
    linear = [
        c for c in attention.children() if isinstance(c, torch.nn.Linear) or type(c).__name__ == "Conv1D"
    ]
    return linear[-1] if len(linear) >= 2 else None


_NOT_FINITE = (
    "The model produced invalid numbers (NaN or infinity) for this text, so it has no prediction to show. "
    "This is a numeric failure inside the model on this device. Try the CPU, or a native engine "
    "(MLX, llama.cpp or Ollama) if one is offered for this model."
)


class _NotFinite(Exception):
    """The model's output contained NaN or infinity."""


def _finite(logits: Any) -> Any:
    """Pass the scores through only if every one is a real number."""
    import torch

    if not bool(torch.isfinite(logits).all()):
        raise _NotFinite
    return logits


def _find_router(block: Any, experts: int) -> Any:
    """The module that scores the experts for each token: a small layer with one output per expert."""
    import torch

    fallback = None
    for name, module in block.named_modules():
        low = name.lower()
        leaf = low.split(".")[-1]
        if not name or "experts" in low.split(".")[:-1] or leaf == "gate_proj":
            continue
        if not ("gate" in leaf or "router" in low):
            continue
        if isinstance(module, torch.nn.Linear) and module.out_features == experts:
            return module
        weight = getattr(module, "weight", None)
        if weight is not None and getattr(weight, "ndim", 0) == 2 and weight.shape[0] == experts:
            fallback = fallback or module
    return fallback


def _reroute(output: Any, experts: int, disabled: list[int]) -> tuple[Any, Any]:
    """Take a router's output, optionally forbid some experts, and return it with the routing probabilities.

    Routers return either the expert scores alone, or a tuple of the scores, the
    experts chosen and their weights, in an order that differs between
    architectures. The pieces are recognised by shape and type, and the choice is
    recomputed the way every such router computes it: the top-scoring experts,
    weighted by a softmax over their scores.
    """
    import torch

    def forbid(scores):
        if not disabled:
            return scores
        masked = scores.clone()
        masked[..., disabled] = float("-inf")
        return masked

    if torch.is_tensor(output):
        if output.shape[-1] != experts:
            return output, None
        masked = forbid(output)
        return masked, masked.float().softmax(dim=-1)
    if not isinstance(output, tuple):
        return output, None
    floats = [i for i, t in enumerate(output) if torch.is_tensor(t) and t.is_floating_point()]
    scores_at = next((i for i in floats if output[i].shape[-1] == experts), None)
    index_at = next(
        (i for i, t in enumerate(output) if torch.is_tensor(t) and not t.is_floating_point()), None
    )
    if scores_at is None:
        return output, None
    masked = forbid(output[scores_at])
    probabilities = masked.float().softmax(dim=-1)
    if not disabled or index_at is None:
        return output, probabilities
    chosen = output[index_at].shape[-1]
    top = masked.float().topk(chosen, dim=-1)
    weights_at = next((i for i in floats if i != scores_at and output[i].shape[-1] == chosen), None)
    rebuilt = list(output)
    rebuilt[scores_at], rebuilt[index_at] = masked, top.indices
    if weights_at is not None:
        rebuilt[weights_at] = top.values.softmax(dim=-1).type_as(output[weights_at])
    return tuple(rebuilt), probabilities


class Layout:
    """The handles needed to intervene on a model: its blocks and the parts inside them."""

    def __init__(self, model: Any):
        self.blocks = _find_blocks(model)
        self.attention = [_named_child(b, _ATTENTION_WORDS, avoid=("cross", "encoder")) for b in self.blocks]
        self.feed_forward = [_named_child(b, _FEED_FORWARD_WORDS) for b in self.blocks]
        self.projection = [_output_projection(a) for a in self.attention]
        config = model.config
        # Multimodal models keep the language model's settings one level down.
        text = getattr(config, "text_config", None)
        self.heads = int(
            getattr(config, "num_attention_heads", None)
            or getattr(config, "n_head", None)
            or getattr(text, "num_attention_heads", None)
            or 0
        )
        # Mixture-of-experts models: how many experts a layer has, how many each token uses, and each layer's router.
        self.experts = int(
            getattr(config, "num_local_experts", None) or getattr(config, "num_experts", None) or 0
        )
        self.experts_per_token = int(getattr(config, "num_experts_per_tok", None) or 0)
        self.routers = [_find_router(b, self.experts) if self.experts > 1 else None for b in self.blocks]

    def describe(self) -> dict[str, Any]:
        return {
            "experts": self.experts if any(r is not None for r in self.routers) else 0,
            "experts_per_token": self.experts_per_token,
            "layers": len(self.blocks),
            "heads": self.heads,
            "can_switch_heads": self.heads > 0 and any(p is not None for p in self.projection),
            "can_switch_attention": any(a is not None for a in self.attention),
            "can_switch_feed_forward": all(f is not None for f in self.feed_forward),
        }


def _main(output: Any) -> Any:
    return output[0] if isinstance(output, tuple) else output


def _replace_output(output: Any, change) -> Any:
    """Apply ``change`` to a module's main output, whether it returned a tensor or a tuple starting with one."""
    if isinstance(output, tuple):
        return (change(output[0]), *output[1:])
    return change(output)


class Reference:
    """What each part of a model normally does, measured once on plain text.

    ``attention``, ``feed_forward`` and ``projection_input`` hold each part's
    average output per layer, used to switch a part off gently.
    ``residual_norm`` is the typical size of the activations after each layer,
    which gives steering strength a unit that means the same in every model.
    """

    def __init__(self, loaded: _runtime.Loaded, layout: Layout):
        import torch

        count = len(layout.blocks)
        sums: dict[str, list[Any]] = {
            k: [None] * count for k in ("attention", "feed_forward", "projection_input")
        }
        seen = 0
        norms = torch.zeros(count)
        hooks = []

        def collect(kind: str, layer: int, value: Any) -> None:
            total = value.detach().float().sum(dim=(0, 1)).cpu()
            sums[kind][layer] = total if sums[kind][layer] is None else sums[kind][layer] + total

        for layer in range(count):
            if layout.attention[layer] is not None:
                hooks.append(layout.attention[layer].register_forward_hook(
                    lambda m, a, o, layer=layer: collect("attention", layer, _main(o))
                ))  # fmt: skip
            if layout.feed_forward[layer] is not None:
                hooks.append(layout.feed_forward[layer].register_forward_hook(
                    lambda m, a, o, layer=layer: collect("feed_forward", layer, _main(o))
                ))  # fmt: skip
            if layout.projection[layer] is not None:
                hooks.append(layout.projection[layer].register_forward_pre_hook(
                    lambda m, a, layer=layer: collect("projection_input", layer, a[0])
                ))  # fmt: skip
        try:
            for text in _REFERENCE_TEXT:
                ids = torch.tensor([with_start(loaded.tokenizer(text)["input_ids"], loaded.tokenizer)]).to(
                    loaded.device
                )
                with torch.no_grad():
                    out = loaded.model(input_ids=ids, output_hidden_states=True)
                seen += ids.shape[1]
                for layer in range(count):
                    # The first position is skipped: in many models it carries an enormous, unrepresentative norm.
                    state = out.hidden_states[layer + 1][0, 1:].float()
                    norms[layer] += float(state.norm(dim=-1).mean()) / len(_REFERENCE_TEXT)
        finally:
            for hook in hooks:
                hook.remove()
        self.means = {
            kind: [None if s is None else s / max(seen, 1) for s in values] for kind, values in sums.items()
        }
        self.residual_norm = norms.tolist()


@contextmanager
def controls(layout: Layout, spec: dict[str, Any], direction: Any = None, reference: Reference | None = None):
    """Install the requested interventions for the duration of a forward pass."""
    import torch

    hooks = []
    count = len(layout.blocks)
    gentle = spec.get("mode", "mean") != "zero" and reference is not None

    def valid(layer: Any) -> bool:
        return isinstance(layer, int) and 0 <= layer < count

    def silenced(kind: str, layer: int):
        """What to put in place of a switched-off part: its usual output, or nothing."""
        mean = reference.means[kind][layer] if gentle else None

        def change(value):
            if mean is None:
                return torch.zeros_like(value)
            return mean.to(device=value.device, dtype=value.dtype).expand_as(value).clone()

        return change

    try:
        for kind, key, parts in (
            ("attention", "attention_off", layout.attention),
            ("feed_forward", "feed_forward_off", layout.feed_forward),
        ):
            for layer in spec.get(key) or []:
                if valid(layer) and parts[layer] is not None:
                    change = silenced(kind, layer)
                    hooks.append(parts[layer].register_forward_hook(
                        lambda module, args, output, change=change: _replace_output(output, change)
                    ))  # fmt: skip

        by_layer: dict[int, list[int]] = {}
        for pair in spec.get("heads_off") or []:
            if (
                isinstance(pair, (list, tuple))
                and len(pair) == 2
                and valid(pair[0])
                and 0 <= pair[1] < layout.heads
            ):
                by_layer.setdefault(pair[0], []).append(pair[1])
        for layer, heads in by_layer.items():
            if layout.projection[layer] is None:
                continue
            usual = reference.means["projection_input"][layer] if gentle else None

            def silence(module, args, heads=heads, usual=usual):
                mixed = args[0].clone()
                width = mixed.shape[-1] // layout.heads
                for head in heads:
                    part = slice(head * width, (head + 1) * width)
                    mixed[..., part] = (
                        0 if usual is None else usual[part].to(device=mixed.device, dtype=mixed.dtype)
                    )
                return (mixed, *args[1:])

            hooks.append(layout.projection[layer].register_forward_pre_hook(silence))

        # Experts: forbid the router from choosing some, so it sends tokens to the others instead.
        forbidden: dict[int, list[int]] = {}
        for pair in spec.get("experts_off") or []:
            if (
                isinstance(pair, (list, tuple))
                and len(pair) == 2
                and valid(pair[0])
                and 0 <= pair[1] < layout.experts
            ):
                forbidden.setdefault(pair[0], []).append(pair[1])
        for layer, experts in forbidden.items():
            if layout.routers[layer] is not None and len(experts) < layout.experts:
                hooks.append(layout.routers[layer].register_forward_hook(
                    lambda module, args, output, experts=experts: _reroute(output, layout.experts, experts)[0]
                ))  # fmt: skip

        steer = spec.get("steer") or {}
        if direction is not None and valid(steer.get("layer")):
            hooks.append(layout.blocks[steer["layer"]].register_forward_hook(
                lambda module, args, output: _replace_output(
                    output, lambda hidden: hidden + direction.to(device=hidden.device, dtype=hidden.dtype)
                )
            ))  # fmt: skip
        yield
    finally:
        for hook in hooks:
            hook.remove()


def _steering(spec: dict[str, Any]) -> bool:
    steer = spec.get("steer") or {}
    return bool(steer.get("more") and steer.get("less") and float(steer.get("strength") or 0) != 0)


def has_controls(spec: dict[str, Any]) -> bool:
    parts = ("heads_off", "attention_off", "feed_forward_off", "experts_off")
    return any(spec.get(part) for part in parts) or _steering(spec)


@contextmanager
def routing_recorded(layout: Layout, store: list[list[Any]] | None):
    """Record, for every layer with a router, how it scored the experts for each token it saw."""
    hooks = []
    try:
        for layer, router in enumerate(layout.routers):
            if router is None or store is None:
                continue

            def record(module, args, output, layer=layer):
                probabilities = _reroute(output, layout.experts, [])[1]
                if probabilities is not None:
                    store[layer].append(probabilities.reshape(-1, layout.experts).float().cpu())

            hooks.append(router.register_forward_hook(record))
        yield
    finally:
        for hook in hooks:
            hook.remove()


class LiveModel(ModelAnalyzer):
    id = "live"
    knowledge = "feature.live"
    title = "Live"
    description = "Runs a language model token by token, shows what happens inside, and lets you intervene."
    arity = 1

    def __init__(self) -> None:
        # Measured once per loaded model; keyed by the model object so a newly loaded model is measured afresh.
        self._reference: tuple[int, Layout, Reference] | None = None

    def available(self) -> Availability:
        return _runtime.available()

    def _measure(self, loaded: _runtime.Loaded, progress: Progress) -> tuple[Layout, Reference]:
        if self._reference is None or self._reference[0] != id(loaded.model):
            progress.update(0.08, "Measuring the model's normal behaviour")
            layout = Layout(loaded.model)
            self._reference = (id(loaded.model), layout, Reference(loaded, layout))
        return self._reference[1], self._reference[2]

    def _direction(
        self, loaded: _runtime.Loaded, layout: Layout, reference: Reference, steer: dict[str, Any]
    ) -> Any:
        """The steering vector: the direction between two prompts, scaled to the model's activation size."""
        import torch

        layer = steer.get("layer")
        if not (isinstance(layer, int) and 0 <= layer < len(layout.blocks)):
            raise ModelDiveError("Choose a layer to steer at.")
        states = []
        for text in (steer["more"], steer["less"]):
            encoded = loaded.tokenizer(str(text), truncation=True, max_length=_MAX_TOKENS)["input_ids"]
            ids = torch.tensor([with_start(encoded, loaded.tokenizer)])
            with torch.no_grad():
                out = loaded.model(input_ids=ids.to(loaded.device), output_hidden_states=True)
            # hidden_states[0] is the embeddings, so the output of block ``layer`` is at layer + 1.
            states.append(out.hidden_states[layer + 1][0, -1].float())
        difference = states[0] - states[1]
        length = float(difference.norm())
        if length == 0:
            raise ModelDiveError(
                "The two steering texts are represented identically at that layer; choose texts that differ."
            )
        # Strength 1 means a push as large as a typical activation at this layer, whatever the model.
        return difference / length * float(steer["strength"]) * reference.residual_norm[layer]

    def analyze(
        self, models: list[ModelSource], params: dict[str, Any], progress: Progress
    ) -> dict[str, Any]:
        source = models[0]
        text = str(params.get("text") or "")
        spec = params.get("controls") or {}
        temperature = max(0.0, float(params.get("temperature") or 0))
        generate = max(0, min(int(params.get("generate") or 0), _MAX_GENERATE))
        choice = engines_for(source)
        if choice.get("generator"):
            raise ModelDiveError("This is an image or video generator: it is run from the Generate view.")
        engine = str(params.get("engine") or choice["default"] or "")
        entry = next((e for e in choice["engines"] if e["id"] == engine), None)
        if entry is None:
            raise ModelDiveError(
                "No engine here can run this model."
                if not engine
                else f"The {engine} engine does not apply to this model."
            )
        if not entry["available"]:
            raise ModelDiveError(entry["reason"])
        if engine == "mlx":
            return self._mlx(source, text, spec, temperature, generate, progress)
        if engine != "torch":
            return self._black_box(engine, source, text, temperature, generate, progress)
        progress.update(0.03, "Loading the model")
        device = params.get("device") or None
        loaded = _runtime.load(source, device)
        try:
            return self._torch(loaded, text, spec, temperature, generate, progress)
        except _NotFinite:
            if not loaded.compact:
                raise ModelDiveError(_NOT_FINITE) from None
        # The model's numbers overflowed at 16 bits; full precision has the range to hold them.
        progress.update(0.05, "Reloading at full precision")
        loaded = _runtime.load(source, device, full=True)
        try:
            result = self._torch(loaded, text, spec, temperature, generate, progress)
        except _NotFinite:
            raise ModelDiveError(_NOT_FINITE) from None
        result["note"] += (
            " It was reloaded at full precision because 16-bit precision produced invalid numbers."
        )
        return result

    def _torch(
        self,
        loaded: _runtime.Loaded,
        text: str,
        spec: dict[str, Any],
        temperature: float,
        generate: int,
        progress: Progress,
    ) -> dict[str, Any]:
        """One step on the PyTorch engine: continue the text if asked, then look inside."""
        import torch

        tokenizer, model, device = loaded.tokenizer, loaded.model, loaded.device
        if model.get_output_embeddings() is None:
            raise ModelDiveError(
                f"{type(model).__name__} does not predict tokens, so there is nothing to run live."
            )
        layout, reference = self._measure(loaded, progress)
        active = has_controls(spec)
        direction = (
            self._direction(loaded, layout, reference, spec.get("steer") or {}) if _steering(spec) else None
        )
        limit = min(int(getattr(model.config, "max_position_embeddings", None) or _MAX_TOKENS), _MAX_TOKENS)

        encoded = with_start(tokenizer(text, truncation=True, max_length=limit - 1)["input_ids"], tokenizer)
        if not encoded:
            if tokenizer.eos_token_id is None:
                raise ModelDiveError("Enter some text to start from.")
            encoded = [tokenizer.eos_token_id]
        ids = torch.tensor([encoded]).to(device)

        def under(controlled: bool):
            return controls(layout, spec if controlled else {}, direction if controlled else None, reference)

        # Continue the text. The model's cache carries everything already read, so each new token costs
        # one small step, not a re-read of the whole text.
        added: list[int] = []
        if generate:
            with torch.no_grad(), under(active):
                past, feed = None, ids
                for step in range(generate):
                    if ids.shape[1] >= limit:
                        break
                    progress.update(0.1 + 0.6 * step / generate, f"Writing token {step + 1} of {generate}")
                    out = model(input_ids=feed, past_key_values=past, use_cache=True)
                    past = getattr(out, "past_key_values", None)
                    logits = _finite(out.logits[0, -1].float())
                    if temperature > 0:
                        choice = int(torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1))
                    else:
                        choice = int(logits.argmax())
                    added.append(choice)
                    new = torch.tensor([[choice]], device=device)
                    ids = torch.cat([ids, new], dim=1)
                    # Without a cache (a few architectures have none) the whole text is read again.
                    feed = new if past is not None else ids

        def inspect(controlled: bool, details: bool):
            """Run the text and return the model's output for its last token."""
            # Recorders go on after the controls, so they see the routing as the controls have left it.
            with torch.no_grad(), under(controlled), routing_recorded(layout, routing if details else None):
                past = None
                if details and whole:
                    # A short text is read in one go, so every token's attention and state can be shown.
                    # The model reports its last state only after the final normalisation, so the last
                    # layer's own output is noted on the way.
                    note = layout.blocks[-1].register_forward_hook(
                        lambda module, args, output: leaving.append(_main(output).detach())
                    )
                    try:
                        return model(input_ids=ids, use_cache=False, output_attentions=True, output_hidden_states=True)  # fmt: skip
                    finally:
                        note.remove()
                if ids.shape[1] > 1:
                    past = getattr(model(input_ids=ids[:, :-1], use_cache=True), "past_key_values", None)
                feed = ids[:, -1:] if past is not None else ids
                return model(input_ids=feed, past_key_values=past, use_cache=past is not None,
                             output_attentions=details, output_hidden_states=details)  # fmt: skip

        progress.update(0.75, "Looking inside")
        whole = ids.shape[1] <= _FLOW_TOKENS
        leaving: list[Any] = []
        routing: list[list[Any]] = [[] for _ in layout.blocks]
        out = inspect(active, details=True)
        probabilities = _finite(out.logits[0, -1].float()).softmax(dim=-1).cpu()
        top = probabilities.topk(min(_TOP_K, probabilities.numel()))

        def candidates(distribution, indices) -> list[dict[str, Any]]:
            return [
                {"id": int(i), "token": tokenizer.decode([int(i)]), "prob": float(distribution[int(i)])}
                for i in indices
            ]

        result: dict[str, Any] = {
            "text": tokenizer.decode(ids[0], skip_special_tokens=True),
            "tokens": [tokenizer.decode([int(i)]) for i in ids[0]],
            "added": tokenizer.decode(added) if added else "",
            "engine": "torch",
            "structure": layout.describe(),
            "controlled": active,
            "at_limit": ids.shape[1] >= limit,
            "limit": limit,
            "note": loaded.note,
            "candidates": candidates(probabilities, top.indices),
        }

        # What each layer would predict for the next token if the model stopped there.
        head = model.get_output_embeddings()
        norm = next(
            (n for n in (_runtime.resolve(model, p) for p in _runtime.FINAL_NORMS) if n is not None), None
        )
        lens = []
        with torch.no_grad():
            for index, state in enumerate(out.hidden_states):
                last = state[0, -1:]
                if norm is not None and index < len(out.hidden_states) - 1:
                    last = norm(last)
                layer_probabilities = head(last)[0].float().softmax(dim=-1).cpu()
                best = int(layer_probabilities.argmax())
                lens.append({
                    "label": "embeddings" if index == 0 else f"layer {index}",
                    "token": tokenizer.decode([best]),
                    "prob": float(layer_probabilities[best]),
                    # How much this layer already believes in the token the model finally picks.
                    "final_prob": float(layer_probabilities[int(top.indices[0])]),
                })  # fmt: skip
        result["lens"] = lens

        # Where the last token is looking: for every head, its attention over the earlier tokens.
        attentions = [a for a in (out.attentions or ()) if a is not None]
        if attentions:
            rows = torch.stack([a[0, :, -1, :].float().cpu() for a in attentions]).round(decimals=3).tolist()
            # Layers without attention (convolution layers in LFM2) report none: keep one entry per layer.
            attending = [i for i, a in enumerate(layout.attention) if a is not None]
            if len(rows) != len(layout.blocks) and len(rows) == len(attending):
                by_layer = dict(zip(attending, rows))
                rows = [by_layer.get(i, []) for i in range(len(layout.blocks))]
            result["attention"] = rows

        # The whole text at once: which tokens every token reads from, and how much each layer changes it.
        count = ids.shape[1]
        if whole and leaving and len(out.hidden_states or ()) == len(layout.blocks) + 1:
            attending = [i for i, a in enumerate(layout.attention) if a is not None]
            if len(attentions) == len(layout.blocks):
                attending = list(range(len(layout.blocks)))
            by_layer = (
                {
                    layer: a[0].float().mean(dim=0).cpu().numpy()
                    for layer, a in zip(attending, attentions)
                    if a.shape[-2:] == (count, count)
                }
                if len(attentions) == len(attending)
                else {}
            )
            result["flow"] = _flow(
                [by_layer.get(i) for i in range(len(layout.blocks))],
                [h[0].float().cpu().numpy() for h in (*out.hidden_states[:-1], leaving[0])],
            )

        # Mixture-of-experts: for each layer, how strongly the router favoured each expert, token by token.
        if any(routing):
            result["routing"] = [
                torch.cat(calls).round(decimals=3).tolist() if calls else None for calls in routing
            ]

        if active:
            progress.update(0.9, "Comparing with the unmodified model")
            original = inspect(False, details=False).logits[0, -1].float().softmax(dim=-1).cpu()
            shown = list(
                dict.fromkeys([*top.indices.tolist(), *original.topk(top.indices.numel()).indices.tolist()])
            )
            result["candidates"] = candidates(probabilities, shown)
            result["original"] = {str(int(i)): float(original[int(i)]) for i in shown}
            result["original_top"] = tokenizer.decode([int(original.argmax())])
            # Total variation distance: the share of probability the controls moved, from 0 to 1.
            result["shift"] = float((probabilities - original).abs().sum() / 2)
        return result

    def _mlx(
        self,
        source: ModelSource,
        text: str,
        spec: dict[str, Any],
        temperature: float,
        generate: int,
        progress: Progress,
    ) -> dict[str, Any]:
        """The same step as the PyTorch path, run natively in MLX on the weights as stored."""
        import numpy as np

        progress.update(0.03, "Loading the model in MLX")
        model = _mlx_engine.load(source)
        tokenizer = model.tokenizer
        progress.update(0.08, "Measuring the model's normal behaviour")
        model.measure()
        active = has_controls(spec)
        direction = model.direction(spec.get("steer") or {}) if _steering(spec) else None
        swaps = model.control_swaps(spec, direction) if active else []
        limit = _MAX_TOKENS

        ids = with_start(list(tokenizer.encode(text))[: limit - 1], tokenizer)
        if not ids:
            if tokenizer.eos_token_id is None:
                raise ModelDiveError("Enter some text to start from.")
            ids = [tokenizer.eos_token_id]
        before = len(ids)
        started = tokenizer.bos_token_id is not None and ids[0] == tokenizer.bos_token_id
        if generate:

            def tick(step: int) -> None:
                progress.update(0.1 + 0.6 * step / generate, f"Writing token {step + 1} of {generate}")

            ids = model.write(ids, generate, temperature, limit, swaps, tick)

        progress.update(0.75, "Looking inside")
        seen = model.look(ids, swaps, details=True)
        probabilities = seen["probabilities"]
        top = probabilities.argsort()[::-1][:_TOP_K]

        def candidates(distribution, indices) -> list[dict[str, Any]]:
            return [
                {"id": int(i), "token": tokenizer.decode([int(i)]), "prob": float(distribution[int(i)])}
                for i in indices
            ]

        lens = []
        for index, layer_probabilities in enumerate(seen["lens"]):
            # The last layer's reading is the model's actual answer.
            if index == len(seen["lens"]) - 1:
                layer_probabilities = probabilities
            best = int(layer_probabilities.argmax())
            lens.append({
                "label": f"layer {index + 1}",
                "token": tokenizer.decode([best]),
                "prob": float(layer_probabilities[best]),
                "final_prob": float(layer_probabilities[int(top[0])]),
            })  # fmt: skip
        result: dict[str, Any] = {
            # The start-of-text token is shown among the tokens but is not part of the text to edit.
            "text": tokenizer.decode(ids[1:] if started else ids),
            "tokens": [tokenizer.decode([i]) for i in ids],
            "added": tokenizer.decode(ids[before:]) if len(ids) > before else "",
            "engine": "mlx",
            "structure": model.describe(),
            "controlled": active,
            "at_limit": len(ids) >= limit,
            "limit": limit,
            "note": "Running natively in MLX on the Apple GPU, with the weights "
            + ("quantised as stored." if source.format == "mlx" else "as stored."),
            "candidates": candidates(probabilities, top),
            "lens": lens,
        }
        if "attention" in seen:
            result["attention"] = seen["attention"]
        if "flow" in seen:
            result["flow"] = seen["flow"]
        if active:
            progress.update(0.9, "Comparing with the unmodified model")
            original = model.look(ids, [], details=False)["probabilities"]
            shown = list(dict.fromkeys([*top.tolist(), *original.argsort()[::-1][:_TOP_K].tolist()]))
            result["candidates"] = candidates(probabilities, shown)
            result["original"] = {str(int(i)): float(original[int(i)]) for i in shown}
            result["original_top"] = tokenizer.decode([int(original.argmax())])
            result["shift"] = float(np.abs(probabilities - original).sum() / 2)
        return result

    def _black_box(
        self,
        engine: str,
        source: ModelSource,
        text: str,
        temperature: float,
        generate: int,
        progress: Progress,
    ) -> dict[str, Any]:
        """Engines that run the model without exposing its layers: predictions and continuation only."""
        if engine == "llama.cpp":
            result = engines.run_llama_cpp(source, text, generate, temperature, _MAX_TOKENS, progress)
        elif engine == "ollama":
            result = engines.run_ollama(source, text, generate, temperature, progress)
        else:
            result = self._onnx(source, text, temperature, generate, progress)
        return {**result, "engine": engine, "structure": None, "controlled": False, "lens": []}

    def _onnx(
        self, source: ModelSource, text: str, temperature: float, generate: int, progress: Progress
    ) -> dict[str, Any]:
        progress.update(0.05, "Loading the model with ONNX Runtime")
        engine = _onnx.load(source)
        tokenizer = engine.tokenizer
        ids = with_start(tokenizer(text, truncation=True, max_length=_MAX_TOKENS - 1)["input_ids"], tokenizer)
        if not ids:
            if tokenizer.eos_token_id is None:
                raise ModelDiveError("Enter some text to start from.")
            ids = [tokenizer.eos_token_id]
        before = len(ids)
        progress.update(0.4, "Running")
        ids, probabilities = engine.continue_from(list(ids), generate, temperature, _MAX_TOKENS)
        order = probabilities.argsort()[::-1][:_TOP_K]
        where = "the CPU" if engine.provider == "CPU" else f"the GPU ({engine.provider})"
        return {
            "text": tokenizer.decode(ids, skip_special_tokens=True),
            "tokens": [tokenizer.decode([i]) for i in ids],
            "added": tokenizer.decode(ids[before:]) if len(ids) > before else "",
            "at_limit": len(ids) >= _MAX_TOKENS,
            "limit": _MAX_TOKENS,
            "note": f"Running with ONNX Runtime on {where}. An ONNX file is a compiled graph with no named layers, "
            "so the inside view and the controls are not available for it; predictions and continuing text are.",
            "candidates": [
                {"id": int(i), "token": tokenizer.decode([int(i)]), "prob": float(probabilities[i])}
                for i in order
            ],
        }
