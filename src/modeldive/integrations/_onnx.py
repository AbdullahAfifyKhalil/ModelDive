"""Running an ONNX language model with ONNX Runtime.

An ONNX file is a compiled graph: its layers are anonymous operations, not
named modules, so the inside view and the controls of the Live tab (which hook
into modules) do not apply. What can be done is what the graph itself offers:
predict the next token and continue text.
"""

from __future__ import annotations

import threading
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np

from ..core import ModelDiveError, ModelSource

_PAST = "past_key_values."
_TYPES = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
}
_lock = threading.Lock()
_loaded: tuple[Path, OnnxLanguageModel] | None = None


def _onnx_file(source: ModelSource) -> Path:
    if source.path.is_file():
        return source.path
    files = [source.path / f for f in source.metadata.get("files", []) if str(f).lower().endswith(".onnx")]
    if not files:
        raise ModelDiveError("No ONNX file found in this folder.")
    return files[0]


def _tokenizer(file: Path) -> Any:
    from transformers import AutoTokenizer

    # Exports usually keep the model in an "onnx" sub-folder and the tokenizer one level up.
    for folder in (file.parent, file.parent.parent):
        if (folder / "tokenizer.json").is_file() or (folder / "tokenizer_config.json").is_file():
            try:
                return AutoTokenizer.from_pretrained(folder, local_files_only=True)
            except Exception as exc:
                raise ModelDiveError(f"Could not load the tokenizer in {folder.name}: {exc}") from exc
    raise ModelDiveError(
        f"There is no tokenizer beside {file.name} or in the folder above it. An ONNX model needs its "
        "tokenizer.json to turn text into tokens."
    )


class OnnxLanguageModel:
    def __init__(self, file: Path):
        import onnxruntime

        try:
            # NVIDIA (CUDA) and Windows GPUs (DirectML) when this build of ONNX Runtime has them.
            present = onnxruntime.get_available_providers()
            wanted = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if p in present]
            self.session = onnxruntime.InferenceSession(
                str(file), providers=[*wanted, "CPUExecutionProvider"]
            )
            self.provider = self.session.get_providers()[0].replace("ExecutionProvider", "")
        except Exception as exc:
            raise ModelDiveError(f"ONNX Runtime could not load {file.name}: {exc}") from exc
        self.tokenizer = _tokenizer(file)
        self.inputs = {i.name: i for i in self.session.get_inputs()}
        self.outputs = [o.name for o in self.session.get_outputs()]
        if "input_ids" not in self.inputs or not self.outputs or "logits" not in self.outputs[0]:
            raise ModelDiveError(
                f"{file.name} does not look like a text-generation model (no input_ids to logits)."
            )
        # Graphs exported with a cache return "present.N.key" for each "past_key_values.N.key" they take.
        self.cached = any(n.startswith(_PAST) for n in self.inputs) and len(self.outputs) > 1

    def _empty_past(self) -> dict[str, np.ndarray]:
        past = {}
        for name, spec in self.inputs.items():
            if name.startswith(_PAST):
                # Named dimensions are the batch (1) and the cached length (0 to begin with).
                shape = [d if isinstance(d, int) else (1 if "batch" in str(d) else 0) for d in spec.shape]
                past[name] = np.zeros(shape, dtype=_TYPES.get(spec.type, np.float32))
        return past

    def _run(
        self, new_ids: list[int], seen: int, past: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        total = seen + len(new_ids)
        feeds: dict[str, np.ndarray] = {"input_ids": np.array([new_ids], dtype=np.int64)}
        if "attention_mask" in self.inputs:
            feeds["attention_mask"] = np.ones((1, total), dtype=np.int64)
        if "position_ids" in self.inputs:
            feeds["position_ids"] = np.arange(seen, total, dtype=np.int64)[None]
        feeds.update(past)
        unknown = [n for n in self.inputs if n not in feeds]
        if unknown:
            raise ModelDiveError(
                f"This ONNX model needs an input ModelDive does not know how to supply: {unknown[0]}."
            )
        results = self.session.run(None, feeds)
        present = {}
        if self.cached:
            for name, value in zip(self.outputs[1:], results[1:]):
                present[_PAST + name.split(".", 1)[1]] = value
        return results[0][0, -1].astype(np.float64), present

    def continue_from(
        self, ids: list[int], count: int, temperature: float, limit: int
    ) -> tuple[list[int], np.ndarray]:
        """Extend ``ids`` by up to ``count`` tokens; returns the ids and the next-token probabilities."""
        rng = np.random.default_rng()
        past = self._empty_past() if self.cached else {}
        logits, past = self._run(ids, 0, past)
        for _ in range(count):
            if len(ids) >= limit:
                break
            if temperature > 0:
                scaled = (logits - logits.max()) / temperature
                choice = int(rng.choice(scaled.size, p=np.exp(scaled) / np.exp(scaled).sum()))
            else:
                choice = int(logits.argmax())
            ids = [*ids, choice]
            if self.cached:
                logits, past = self._run([choice], len(ids) - 1, past)
            else:
                logits, _ = self._run(ids, 0, {})
        probabilities = np.exp(logits - logits.max())
        return ids, probabilities / probabilities.sum()


def load(source: ModelSource) -> OnnxLanguageModel:
    global _loaded
    if find_spec("onnxruntime") is None:
        raise ModelDiveError("Running an ONNX model needs ONNX Runtime: pip install 'modeldive[runtime]'")
    with _lock:
        file = _onnx_file(source)
        if not (_loaded and _loaded[0] == file):
            _loaded = (file, OnnxLanguageModel(file))
        return _loaded[1]
