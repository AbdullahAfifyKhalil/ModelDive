"""Running an MLX model natively, with the same inside view and controls as the PyTorch engine.

The model is loaded by ``mlx-lm`` and runs on Apple silicon exactly as stored,
quantised weights included, so a large model needs far less memory than when it
is converted to PyTorch.

MLX has no hooks, so interventions are made by temporarily swapping a module
for a thin wrapper around it: an MLX module is a dictionary of its children,
and a child can be replaced and put back. Attention patterns are read by
briefly replacing the attention function of the model's own source module with
one that also records what the last token attends to.
"""

from __future__ import annotations

import sys
import threading
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np

from ..core import ModelDiveError, ModelSource
from .live_common import (
    ATTENTION_WORDS,
    FEED_FORWARD_WORDS,
    FLOW_TOKENS,
    OUTPUT_PROJECTION_NAMES,
    REFERENCE_TEXT,
    flow,
    with_start,
)

_FINAL_NORMS = ("norm", "ln_f", "final_layernorm", "final_layer_norm", "norm_f")
_lock = threading.Lock()
_loaded: tuple[Path, MlxModel] | None = None


def installed() -> bool:
    return find_spec("mlx") is not None and find_spec("mlx_lm") is not None


def knows(model_type: Any) -> bool:
    """Whether mlx-lm has an implementation of this architecture, so it can run the original weights."""
    if not installed() or not isinstance(model_type, str) or not model_type.replace("_", "").isalnum():
        return False
    try:
        return find_spec(f"mlx_lm.models.{model_type}") is not None
    except (ImportError, ValueError):
        return False


class _Wrapped:
    """Stands in for a module: calls it, optionally changing what goes in or what comes out."""

    def __init__(self, inner: Any, before=None, after=None):
        self._inner, self._before, self._after = inner, before, after

    def __call__(self, *args, **kwargs):
        if self._before is not None:
            args = self._before(args)
        out = self._inner(*args, **kwargs)
        return self._after(out) if self._after is not None else out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __getitem__(self, key: str) -> Any:
        return self._inner[key]


def _main(out: Any) -> Any:
    """A module's main output: some return a tuple that starts with it."""
    return out[0] if isinstance(out, tuple) else out


def _changed(out: Any, change) -> Any:
    """Apply ``change`` to a module's main output, keeping anything else it returned."""
    return (change(out[0]), *out[1:]) if isinstance(out, tuple) else change(out)


def _child_name(module: Any, words: tuple[str, ...], avoid: tuple[str, ...] = ()) -> str | None:
    for name in module.keys():
        low = name.lower()
        if any(w in low for w in words) and not any(a in low for a in avoid) and callable(module[name]):
            return name
    return None


class MlxModel:
    def __init__(self, folder: Path):
        from mlx_lm import load

        try:
            self.model, self.tokenizer = load(str(folder))
        except Exception as exc:
            raise ModelDiveError(f"mlx-lm could not load {folder.name}: {exc}") from exc
        layers = getattr(self.model, "layers", None)
        if not layers:
            raise ModelDiveError(
                f"{type(self.model).__name__} does not expose its layers, so it cannot be run live in MLX."
            )
        # The list that the forward pass iterates over; replacing its items is how layers are wrapped.
        # Multimodal models nest the language model a level or two down (model.language_model.model).
        self.inner = self._owner_of("embed_tokens") or getattr(self.model, "model", self.model)
        self.head_owner = self._owner_of("lm_head")
        own = getattr(self.inner, "layers", None)
        self.layers = own if own is not None and len(own) == len(layers) else layers
        # Found layer by layer: some models (LFM2) have layers with no attention of their own.
        self.attention_names = [_child_name(m, ATTENTION_WORDS, avoid=("cross", "norm")) for m in self.layers]
        self.feed_forward_names = [_child_name(m, FEED_FORWARD_WORDS, avoid=("norm",)) for m in self.layers]
        attending = next((i for i, n in enumerate(self.attention_names) if n), None)
        attention = self.layers[attending][self.attention_names[attending]] if attending is not None else None
        self.projection_name = next(
            (n for n in OUTPUT_PROJECTION_NAMES if attention is not None and n in attention), None
        )
        self.heads = int(getattr(attention, "n_heads", 0) or getattr(attention, "num_heads", 0) or 0)
        self.norm = next((self.inner[n] for n in _FINAL_NORMS if n in self.inner), None)
        # The source module of this architecture, whose attention function is swapped to read attention.
        self.attention_source = sys.modules.get(type(attention).__module__) if attention is not None else None
        self.reference: dict[str, Any] | None = None

    # -- structure ------------------------------------------------------------------------

    def describe(self) -> dict[str, Any]:
        return {
            # Expert routing is read by the PyTorch engine only.
            "experts": 0,
            "experts_per_token": 0,
            "layers": len(self.layers),
            "heads": self.heads,
            "can_switch_heads": self.heads > 0 and self.projection_name is not None,
            "can_switch_attention": any(self.attention_names),
            "can_switch_feed_forward": any(self.feed_forward_names),
        }

    def head(self, hidden: Any) -> Any:
        """Final normalisation and output layer: hidden state to token scores."""
        if self.norm is not None:
            hidden = self.norm(hidden)
        if self.head_owner is None or getattr(
            getattr(self.model, "args", None), "tie_word_embeddings", False
        ):
            return self.inner.embed_tokens.as_linear(hidden)
        return self.head_owner.lm_head(hidden)

    def _owner_of(self, name: str) -> Any:
        """The module, at most three levels down, that holds the child called ``name``."""
        level = [self.model]
        for _ in range(4):
            for module in level:
                if name in module:
                    return module
            level = [
                module[key]
                for module in level
                for key in module.keys()
                if key in ("model", "language_model") and hasattr(module[key], "keys")
            ]
        return None

    # -- swapping modules --------------------------------------------------------------------

    @contextmanager
    def swapped(self, swaps: list[tuple[Any, Any, Any]]):
        """Apply (container, key, replacement) swaps for the duration of the block, then undo them."""
        originals = []
        try:
            for container, key, replacement in swaps:
                originals.append((container, key, container[key]))
                container[key] = replacement
            yield
        finally:
            for container, key, original in reversed(originals):
                container[key] = original

    @contextmanager
    def attention_recorded(self, rows: list[Any], whole: list[Any] | None = None):
        """Record, for every layer, how much the last token attends to each token.

        With ``whole``, every token's attention is recorded too, averaged over heads.
        """
        import mlx.core as mx

        module = self.attention_source
        original = getattr(module, "scaled_dot_product_attention", None)
        if original is None:
            yield
            return

        def recording(queries, keys, values, *args, **kwargs):
            scale = kwargs.get("scale", queries.shape[-1] ** -0.5)
            last = queries[:, :, -1:, :]
            if keys.shape[1] != last.shape[1]:  # grouped-query attention: key heads are shared
                keys_for_all = mx.repeat(keys, last.shape[1] // keys.shape[1], axis=1)
            else:
                keys_for_all = keys
            scores = (last.astype(mx.float32) * scale) @ keys_for_all.astype(mx.float32).transpose(0, 1, 3, 2)
            rows.append(mx.softmax(scores, axis=-1)[0, :, 0, :])
            count = queries.shape[2]
            if whole is not None and keys.shape[2] == count:
                everything = (queries.astype(mx.float32) * scale) @ keys_for_all.astype(mx.float32).transpose(
                    0, 1, 3, 2
                )
                # A token may read only from itself and the tokens before it.
                later = mx.triu(mx.full((count, count), float("-inf")), k=1)
                whole.append(mx.softmax(everything + later, axis=-1)[0].mean(axis=0))
            return original(queries, keys, values, *args, **kwargs)

        module.scaled_dot_product_attention = recording
        try:
            yield
        finally:
            module.scaled_dot_product_attention = original

    # -- measuring normal behaviour ----------------------------------------------------------

    def measure(self) -> dict[str, Any]:
        """Average output of every part and typical activation size, over plain reference text."""
        import mlx.core as mx

        if self.reference is not None:
            return self.reference
        count = len(self.layers)
        sums: dict[str, list[Any]] = {
            k: [None] * count for k in ("attention", "feed_forward", "projection_input")
        }
        norms = [0.0] * count
        seen = 0

        def add(kind: str, layer: int, value: Any) -> None:
            total = _main(value).astype(mx.float32).sum(axis=(0, 1))
            sums[kind][layer] = total if sums[kind][layer] is None else sums[kind][layer] + total

        def note_norm(layer: int, out: Any) -> Any:
            # The first position is skipped: it often carries an enormous, unrepresentative norm.
            norms[layer] += float(mx.linalg.norm(_main(out)[0, 1:].astype(mx.float32), axis=-1).mean()) / len(
                REFERENCE_TEXT
            )
            return out

        swaps = []
        for index, layer in enumerate(self.layers):
            attention_name, feed_forward_name = self.attention_names[index], self.feed_forward_names[index]
            if attention_name:
                attention = layer[attention_name]
                if self.projection_name and self.projection_name in attention:
                    swaps.append((attention, self.projection_name, _Wrapped(
                        attention[self.projection_name], before=lambda a, i=index: (add("projection_input", i, a[0]), a)[1]
                    )))  # fmt: skip
                swaps.append((layer, attention_name, _Wrapped(
                    attention, after=lambda o, i=index: (add("attention", i, o), o)[1]
                )))  # fmt: skip
            if feed_forward_name:
                swaps.append((layer, feed_forward_name, _Wrapped(
                    layer[feed_forward_name], after=lambda o, i=index: (add("feed_forward", i, o), o)[1]
                )))  # fmt: skip
        # Layers are wrapped last, so the wrapper sees the swapped parts inside the original layer.
        with self.swapped(swaps), self.swapped([
            (self.layers, i, _Wrapped(layer, after=lambda o, i=i: note_norm(i, o))) for i, layer in enumerate(self.layers)
        ]):  # fmt: skip
            for text in REFERENCE_TEXT:
                ids = with_start(list(self.tokenizer.encode(text)), self.tokenizer)
                seen += len(ids)
                mx.eval(self.model(mx.array([ids])))
        means = {k: [None if s is None else s / max(seen, 1) for s in v] for k, v in sums.items()}
        self.reference = {"means": means, "residual_norm": norms}
        return self.reference

    # -- controls ------------------------------------------------------------------------------

    def control_swaps(self, spec: dict[str, Any], direction: Any) -> list[tuple[Any, Any, Any]]:
        import mlx.core as mx

        reference = self.measure()
        gentle = spec.get("mode", "mean") != "zero"
        count = len(self.layers)
        swaps: list[tuple[Any, Any, Any]] = []

        def valid(layer: Any) -> bool:
            return isinstance(layer, int) and 0 <= layer < count

        def silenced(kind: str, layer: int):
            mean = reference["means"][kind][layer] if gentle else None
            return lambda result: _changed(
                result,
                lambda out: (
                    mx.zeros_like(out) if mean is None else mx.broadcast_to(mean.astype(out.dtype), out.shape)
                ),
            )

        for kind, key, names in (
            ("attention", "attention_off", self.attention_names),
            ("feed_forward", "feed_forward_off", self.feed_forward_names),
        ):
            for layer in spec.get(key) or []:
                name = names[layer] if valid(layer) else None
                if name:
                    swaps.append(
                        (
                            self.layers[layer],
                            name,
                            _Wrapped(self.layers[layer][name], after=silenced(kind, layer)),
                        )
                    )

        by_layer: dict[int, list[int]] = {}
        for pair in spec.get("heads_off") or []:
            if (
                isinstance(pair, (list, tuple))
                and len(pair) == 2
                and valid(pair[0])
                and 0 <= pair[1] < self.heads
            ):
                by_layer.setdefault(pair[0], []).append(pair[1])
        for layer, heads in by_layer.items():
            if not (self.attention_names[layer] and self.projection_name) or layer in (
                spec.get("attention_off") or []
            ):
                continue
            attention = self.layers[layer][self.attention_names[layer]]
            if self.projection_name not in attention:
                continue
            usual = reference["means"]["projection_input"][layer] if gentle else None

            def silence(args, heads=heads, usual=usual):
                mixed = args[0]
                width = mixed.shape[-1] // self.heads
                keep = np.ones(mixed.shape[-1], dtype=np.float32)
                for head in heads:
                    keep[head * width : (head + 1) * width] = 0
                kept = mx.array(keep).astype(mixed.dtype)
                replaced = mixed * kept
                if usual is not None:
                    replaced = replaced + usual.astype(mixed.dtype) * (1 - kept)
                return (replaced, *args[1:])

            swaps.append(
                (attention, self.projection_name, _Wrapped(attention[self.projection_name], before=silence))
            )

        layer = (spec.get("steer") or {}).get("layer")
        if direction is not None and valid(layer):
            swaps.append(
                (
                    self.layers,
                    layer,
                    _Wrapped(
                        self.layers[layer],
                        after=lambda out: _changed(out, lambda h: h + direction.astype(h.dtype)),
                    ),
                )
            )
        return swaps

    def direction(self, steer: dict[str, Any]) -> Any:
        """The steering vector: the direction between two prompts, scaled to the model's activation size."""
        import mlx.core as mx

        layer = steer.get("layer")
        if not (isinstance(layer, int) and 0 <= layer < len(self.layers)):
            raise ModelDiveError("Choose a layer to steer at.")
        states = []
        for text in (steer["more"], steer["less"]):
            kept: list[Any] = []
            with self.swapped(
                [
                    (
                        self.layers,
                        layer,
                        _Wrapped(
                            self.layers[layer],
                            after=lambda o, kept=kept: (kept.append(_main(o)[0, -1]), o)[1],
                        ),
                    )
                ]
            ):
                mx.eval(
                    self.model(mx.array([with_start(list(self.tokenizer.encode(str(text))), self.tokenizer)]))
                )
            states.append(kept[0].astype(mx.float32))
        difference = states[0] - states[1]
        length = float(mx.linalg.norm(difference))
        if length == 0:
            raise ModelDiveError(
                "The two steering texts are represented identically at that layer; choose texts that differ."
            )
        return difference / length * float(steer["strength"]) * self.measure()["residual_norm"][layer]

    # -- running ---------------------------------------------------------------------------------

    def look(self, ids: list[int], swaps: list[tuple[Any, Any, Any]], details: bool) -> dict[str, Any]:
        """Run the text and return the next-token probabilities, plus the inside view when asked."""
        import mlx.core as mx

        hidden: list[Any] = []
        entering: list[Any] = []
        rows: list[Any] = []
        whole: list[Any] | None = [] if details and len(ids) <= FLOW_TOKENS else None
        with self.swapped(swaps):
            # Built only now, so each recorder wraps the layer as the controls have left it.
            recorders = [
                (
                    self.layers,
                    i,
                    _Wrapped(
                        self.layers[i],
                        before=lambda a: (entering.append(a[0]), a)[1],
                        after=lambda o: (hidden.append(_main(o)), o)[1],
                    ),
                )
                for i in range(len(self.layers) if details else 0)
            ]
            with self.swapped(recorders), self.attention_recorded(rows if details else [], whole):
                logits = self.model(mx.array([ids]))[0, -1]
        result: dict[str, Any] = {"probabilities": np.array(mx.softmax(logits.astype(mx.float32)))}
        if details:
            result["lens"] = [
                np.array(mx.softmax(self.head(h[:, -1:])[0, -1].astype(mx.float32))) for h in hidden
            ]
            attending = [i for i, n in enumerate(self.attention_names) if n]
            if whole is not None and hidden and len(whole) in (len(self.layers), len(attending)):
                if len(whole) == len(self.layers):
                    attending = list(range(len(self.layers)))
                by_layer = {layer: np.array(matrix) for layer, matrix in zip(attending, whole)}
                states = [entering[0], *hidden]
                result["flow"] = flow(
                    [by_layer.get(i) for i in range(len(self.layers))],
                    [np.array(s[0].astype(mx.float32)) for s in states],
                )
            if rows:
                seen = np.round(np.stack([np.array(r) for r in rows]), 3).tolist()
                # Layers without attention record nothing: keep one entry per layer all the same.
                attending = [i for i, n in enumerate(self.attention_names) if n]
                if len(seen) != len(self.layers) and len(seen) == len(attending):
                    by_layer = dict(zip(attending, seen))
                    seen = [by_layer.get(i, []) for i in range(len(self.layers))]
                result["attention"] = seen
        return result

    def write(
        self,
        ids: list[int],
        count: int,
        temperature: float,
        limit: int,
        swaps: list[tuple[Any, Any, Any]],
        tick,
    ) -> list[int]:
        """Continue the text, reusing the model's cache so each token is one small step."""
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        rng = np.random.default_rng()
        with self.swapped(swaps):
            cache = make_prompt_cache(self.model)
            feed = ids
            for step in range(count):
                if len(ids) >= limit:
                    break
                tick(step)
                logits = np.array(
                    self.model(mx.array([feed]), cache=cache)[0, -1].astype(mx.float32), dtype=np.float64
                )
                if temperature > 0:
                    scaled = (logits - logits.max()) / temperature
                    choice = int(rng.choice(scaled.size, p=np.exp(scaled) / np.exp(scaled).sum()))
                else:
                    choice = int(logits.argmax())
                ids = [*ids, choice]
                feed = [choice]
        return ids


def load(source: ModelSource) -> MlxModel:
    global _loaded
    folder = source.path if source.path.is_dir() else source.path.parent
    with _lock:
        if not (_loaded and _loaded[0] == folder):
            _loaded = (folder, MlxModel(folder))
        return _loaded[1]
