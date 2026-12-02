"""Loading a model to actually run it, shared by the Probe and Live tabs.

Whatever format the weights are stored in, the result is an ordinary PyTorch
``transformers`` model, so everything built on hooks works the same way:

* a Hugging Face folder is loaded directly;
* a GGUF file is loaded through transformers' own GGUF support, which
  dequantises it;
* an MLX model is rebuilt from its config and filled with the weights
  ModelDive's reader has already decoded.

ONNX is the exception: it is a compiled graph, not a set of named modules, and
is run by ``_onnx`` instead.
"""

from __future__ import annotations

import os
import tempfile
import threading
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any

# Lets the few operations Apple's GPU backend lacks fall back to the CPU instead of failing.
# It has to be set before PyTorch is imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from ..core import Availability, ModelDiveError, ModelSource  # noqa: E402
from ..core.numeric import decode  # noqa: E402
from ..core.tokens import diagnose as diagnose_vocabulary  # noqa: E402

_VOCABULARY_HELP = (
    "Download that file again from the model's page, or use the vocabulary of another copy of the same "
    "model (a GGUF, or a folder with a working tokenizer) with the option shown above."
)

# Where different architectures keep the normalisation applied before the output layer.
FINAL_NORMS = (
    "transformer.ln_f",
    "model.norm",
    "model.final_layernorm",
    "gpt_neox.final_layer_norm",
    "model.decoder.final_layer_norm",
    "backbone.norm_f",
)
# Above this many parameters a model is run in 16-bit precision on a GPU, to halve its memory.
_HALF_PRECISION_ABOVE = 1_500_000_000
_lock = threading.Lock()
# One model at a time: they are large, and both tabs work on the model that is open.
_loaded: tuple[tuple[Path, str, bool], Loaded] | None = None


@dataclass
class Loaded:
    tokenizer: Any
    model: Any
    device: str
    # A sentence for the user: how the model was loaded and where it runs.
    note: str
    # Whether the weights were loaded at 16 bits; if so a full-precision reload is still possible.
    compact: bool = False


def forget() -> None:
    """Drop the loaded model, so the next run loads afresh (after its vocabulary source has changed)."""
    global _loaded
    with _lock:
        _loaded = None


def available() -> Availability:
    if find_spec("torch") is None or find_spec("transformers") is None:
        return Availability.needs("runtime", "Running a model needs PyTorch and transformers.")
    return Availability.yes()


def resolve(obj: Any, dotted: str) -> Any:
    for part in dotted.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def devices() -> list[str]:
    """Every device PyTorch can use on this machine, fastest first. The CPU is always last."""
    import torch

    found = []
    if torch.cuda.is_available():  # NVIDIA, and AMD through ROCm builds of PyTorch
        found.append("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        found.append("mps")
    if getattr(torch, "xpu", None) is not None and torch.xpu.is_available():  # Intel GPUs
        found.append("xpu")
    return [*found, "cpu"]


def pick_device(wanted: str | None = None) -> str:
    """The device to run on: the one asked for, else ``MODELDIVE_DEVICE``, else the fastest present."""
    present = devices()
    choice = wanted or os.environ.get("MODELDIVE_DEVICE")
    if choice:
        if choice.split(":")[0] not in present:
            raise ModelDiveError(
                f"This machine has no {device_name(choice)} for PyTorch. Available: {', '.join(present)}."
            )
        return choice
    return present[0]


def device_name(device: str) -> str:
    kind = str(device).split(":")[0]
    return {"mps": "the Apple GPU", "cuda": "the NVIDIA GPU", "xpu": "the Intel GPU", "cpu": "the CPU"}.get(
        kind, device
    )


def _folder(source: ModelSource) -> Path:
    return source.path if source.path.is_dir() else source.path.parent


def _gguf_file(source: ModelSource) -> Path:
    if source.path.is_file():
        return source.path
    files = [source.path / f for f in source.metadata.get("files", []) if str(f).lower().endswith(".gguf")]
    if not files:
        raise ModelDiveError("No GGUF file found in this folder.")
    return files[0]


def _tokenizer(source: ModelSource, folder: Path) -> Any:
    """The tokenizer to run a model with, checked so that a broken one is reported and not used.

    A folder whose tokenizer.json is missing does not make transformers fail:
    it quietly builds a tokenizer that knows only a handful of special tokens,
    which turns any text into one unknown token and every prediction into an
    empty string.
    """
    from transformers import AutoTokenizer

    borrowed = source.vocabulary_source
    try:
        if borrowed is not None and borrowed.is_file() and borrowed.suffix.lower() != ".json":
            link = _named_as_gguf(borrowed)
            return AutoTokenizer.from_pretrained(link.parent, gguf_file=link.name, local_files_only=True)
        if borrowed is not None:
            return AutoTokenizer.from_pretrained(
                borrowed if borrowed.is_dir() else borrowed.parent, local_files_only=True
            )
        problem = diagnose_vocabulary(folder)
        if problem:
            raise ModelDiveError(f"{problem} {_VOCABULARY_HELP}")
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    except ModelDiveError:
        raise
    except Exception as exc:
        raise ModelDiveError(f"Could not load a tokenizer for {folder.name}: {exc}") from exc
    expected = max((t.shape[0] for t in source.tensors if len(t.shape) == 2), default=0)
    stated = source.config.get("vocab_size") or (source.config.get("text_config") or {}).get("vocab_size")
    size = stated if isinstance(stated, int) else expected
    if size and len(tokenizer) < size // 2:
        raise ModelDiveError(
            f"The tokenizer in {folder.name} is incomplete: it knows {len(tokenizer):,} tokens but the model has "
            f"{size:,}. {_VOCABULARY_HELP}"
        )
    return tokenizer


def _named_as_gguf(file: Path) -> Path:
    """A path ending in .gguf for a GGUF file stored without the extension (as Ollama stores them).

    transformers decides how to read a file from its name, so such a file is
    reached through a link with the extension, kept in the temporary folder.
    """
    if file.suffix.lower() == ".gguf":
        return file
    folder = Path(tempfile.gettempdir()) / "modeldive-gguf"
    link = folder / f"{file.name}.gguf"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if not (link.is_symlink() and link.resolve() == file.resolve()):
            link.unlink(missing_ok=True)
            link.symlink_to(file)
    except OSError as exc:
        raise ModelDiveError(
            f"{file.name} has no .gguf extension and a link to it could not be made ({exc}). "
            "Copy or rename it to end in .gguf to run it in PyTorch, or use the llama.cpp or Ollama engine."
        ) from exc
    return link


def _from_pretrained(loader: Any, folder: Path, **options: Any) -> Any:
    # "eager" attention is the implementation that can return its weights.
    return loader.from_pretrained(folder, local_files_only=True, attn_implementation="eager", **options)


def _compact_dtype(device: str) -> Any:
    """The 16-bit type to run large models in on this device, or ``None`` to stay at full precision.

    Only bfloat16 is used. It has the same range as float32, whereas float16
    tops out near 65,000: activations inside a language model routinely exceed
    that, overflow to infinity, and turn every prediction into NaN.
    """
    import torch

    try:
        probe = torch.full((2,), 60000.0, device=device, dtype=torch.bfloat16)
        return torch.bfloat16 if bool(torch.isfinite(probe.sum())) else None
    except (RuntimeError, TypeError):
        return None


def _load_folder(source: ModelSource, device: str, full: bool = False) -> tuple[Any, Any, str]:
    from transformers import AutoModel, AutoModelForCausalLM

    folder = _folder(source)
    if not (folder / "config.json").is_file():
        raise ModelDiveError(
            "Running a model needs its config.json and tokenizer beside the weights "
            "(the Hugging Face folder layout), or a GGUF, MLX or ONNX model."
        )
    tokenizer = _tokenizer(source, folder)
    compact = None
    if not full and device != "cpu" and sum(t.numel for t in source.tensors) > _HALF_PRECISION_ABOVE:
        compact = _compact_dtype(device)
    options = {"dtype": compact} if compact is not None else {}
    model, last_error = None, None
    for loader in (AutoModelForCausalLM, AutoModel):
        try:
            model = _from_pretrained(loader, folder, **options)
            break
        except Exception as exc:
            last_error = exc
    if model is None:
        raise ModelDiveError(f"transformers could not load {folder.name}: {last_error}")
    return tokenizer, model.to(device), "16-bit precision" if compact is not None else "full precision"


def _load_gguf(source: ModelSource, device: str) -> tuple[Any, Any, str]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    for package in ("gguf", "accelerate"):
        if find_spec(package) is None:
            raise ModelDiveError(
                f"Running a GGUF file needs the {package} package: pip install 'modeldive[runtime]'"
            )
    file = _named_as_gguf(_gguf_file(source))
    try:
        tokenizer = AutoTokenizer.from_pretrained(file.parent, gguf_file=file.name, local_files_only=True)
        model = _from_pretrained(AutoModelForCausalLM, file.parent, gguf_file=file.name).to(device)
    except Exception as exc:
        raise ModelDiveError(
            f"transformers could not load {file.name}: {exc}. It supports GGUF files of the common "
            "architectures (Llama, Mistral, Qwen, Phi, Gemma and similar)."
        ) from exc
    return tokenizer, model, "dequantised from GGUF"


def _load_mlx(source: ModelSource, device: str) -> tuple[Any, Any, str]:
    import numpy as np
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    folder = _folder(source)
    tokenizer = _tokenizer(source, folder)
    try:
        config = AutoConfig.from_pretrained(folder, local_files_only=True)
        model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    except Exception as exc:
        raise ModelDiveError(f"Could not build this MLX model with transformers: {exc}") from exc

    stored = {t.name: t for t in source.tensors}
    wanted = model.state_dict()
    state = {}
    for name, target in wanted.items():
        info = stored.get(name)
        if info is None or not info.readable:
            continue
        values = np.asarray(decode(source.read(name), info.dtype), dtype=np.float32)
        if values.shape != tuple(target.shape):
            raise ModelDiveError(
                f"{name} is {values.shape} in the MLX file but the architecture expects {tuple(target.shape)}; "
                "this MLX model does not match its PyTorch layout and cannot be run here."
            )
        state[name] = torch.from_numpy(np.ascontiguousarray(values).copy())
    missing = [n for n in wanted if n not in state]
    # A tied output layer is the one thing an MLX export normally leaves out; anything else is a real gap.
    unexplained = [n for n in missing if not n.endswith(("lm_head.weight", "position_ids"))]
    if unexplained or not state:
        raise ModelDiveError(
            f"{len(unexplained) or len(missing)} tensors this architecture needs are not in the MLX file "
            f"(for example {(unexplained or missing)[0]}), so it cannot be run here."
        )
    model.load_state_dict(state, strict=False)
    if any(n.endswith("lm_head.weight") for n in missing):
        # An export only leaves the output layer out when it is the embedding matrix reused, so
        # share it explicitly: left alone it would keep its random initial values.
        head, embedding = model.get_output_embeddings(), model.get_input_embeddings()
        if head is None or embedding is None or head.weight.shape != embedding.weight.shape:
            raise ModelDiveError("The MLX file has no output layer and it cannot be tied to the embeddings.")
        head.weight = embedding.weight
    return tokenizer, model.to(device), "rebuilt in PyTorch from the MLX weights (dequantised)"


def load(source: ModelSource, device: str | None = None, full: bool = False) -> Loaded:
    """The tokenizer and model behind an opened source, on the chosen device, kept for the next call.

    ``full`` insists on full precision, for a model whose numbers went wrong at 16 bits.
    """
    global _loaded
    with _lock:
        device = pick_device(device)
        if _loaded and _loaded[0][:2] == (source.path, device) and (_loaded[0][2] or not full):
            return _loaded[1]
        _loaded = None  # let the previous model go before the next one is read in
        if "gguf" in source.format:
            tokenizer, model, how = _load_gguf(source, device)
        elif source.format == "mlx":
            tokenizer, model, how = _load_mlx(source, device)
        elif "onnx" in source.format:
            raise ModelDiveError("ONNX models are run by ONNX Runtime, not PyTorch.")
        else:
            tokenizer, model, how = _load_folder(source, device, full)
        model.eval()
        placed = str(getattr(model, "device", device))
        compact = how == "16-bit precision"
        loaded = Loaded(
            tokenizer, model, placed, f"Running in PyTorch on {device_name(placed)}, {how}.", compact
        )
        _loaded = ((source.path, device, not compact), loaded)
        return loaded
