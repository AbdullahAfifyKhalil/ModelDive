"""A model folder: sharded weights, or a pipeline with one sub-folder per component.

Covers Hugging Face ``transformers`` checkpoints (``model-00001-of-00004``) and
``diffusers`` pipelines (``unet/``, ``vae/``, ``text_encoder/`` ...).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..core import ModelDiveError, ModelSource, Reader, TensorInfo
from . import mlx
from ._common import read_json

_MAX_DEPTH = 2
# When a folder holds the same weights in several formats, read only the best one.
_FORMAT_PREFERENCE = ("safetensors", "gguf", "onnx", "pytorch", "npz")
_SKIP_STEMS = {"training_args", "optimizer", "scheduler", "rng_state", "scaler"}


class DirectorySource(ModelSource):
    def __init__(self, path: Path, parts: list[tuple[str, ModelSource]]):
        self._parts = parts
        self._owner: dict[str, tuple[ModelSource, str]] = {}
        tensors = []
        for prefix, source in parts:
            for info in source.tensors:
                name = f"{prefix}{info.name}"
                if name in self._owner:
                    continue
                self._owner[name] = (source, info.name)
                tensors.append(
                    TensorInfo(name, info.shape, info.dtype, info.nbytes, info.readable, info.note)
                )
        super().__init__(path, tensors)
        self.format = "+".join(sorted({source.format for _, source in parts}))
        self._config = read_json(path / "config.json")
        index = read_json(path / "model_index.json")
        if index:
            self._config = {**self._config, "model_index": index}
        components = {
            prefix.rstrip("/"): read_json(path / prefix / "config.json")
            for prefix in dict.fromkeys(p for p, _ in parts)
            if prefix
        }
        components = {name: cfg for name, cfg in components.items() if cfg}
        if components:
            self._config = {**self._config, "components": components}

    @property
    def metadata(self) -> dict[str, Any]:
        merged: dict[str, Any] = {"files": [str(s.path.relative_to(self.path)) for _, s in self._parts]}
        # Keep what every file agrees on (for shards, typically just the framework).
        first, *rest = (source.metadata for _, source in self._parts)
        merged.update({k: v for k, v in first.items() if all(r.get(k, ...) == v for r in rest)})
        return merged

    @property
    def config(self) -> dict[str, Any]:
        return self._config

    def extras(self) -> dict[str, Any]:
        return self._parts[0][1].extras() if len(self._parts) == 1 else {}

    def graph(self) -> dict[str, Any] | None:
        return self._parts[0][1].graph() if len(self._parts) == 1 else None

    def _find_tokens(self) -> list[str] | None:
        # Tokenizer files in the folder, else a vocabulary embedded in the file itself (GGUF).
        return super()._find_tokens() or next((t for _, s in self._parts if (t := s.tokens())), None)

    def read(self, name: str) -> np.ndarray:
        self.info(name)
        source, inner = self._owner[name]
        return source.read(inner)

    def close(self) -> None:
        for _, source in self._parts:
            source.close()


class DirectoryReader(Reader):
    format = "directory"
    knowledge = "format.directory"
    title = "Model folder (transformers / diffusers / MLX layout)"

    def __init__(self, reader_for: Callable[[Path], Reader | None]):
        self._reader_for = reader_for

    def matches(self, path: Path) -> bool:
        return path.is_dir()

    def _weight_files(self, folder: Path, depth: int = 0) -> dict[Path, list[tuple[Path, Reader]]]:
        """Weight files grouped by the folder that contains them."""
        found: dict[Path, list[tuple[Path, Reader]]] = {}
        try:
            children = sorted(folder.iterdir())
        except OSError:
            return found
        for child in children:
            if child.name.startswith("."):
                continue
            if child.is_dir():
                if depth < _MAX_DEPTH:
                    found.update(self._weight_files(child, depth + 1))
            elif child.stem not in _SKIP_STEMS:
                reader = self._reader_for(child)
                if reader is not None and reader.available().ok:
                    found.setdefault(folder, []).append((child, reader))
        return found

    def open(self, path: Path) -> ModelSource:
        parts: list[tuple[str, ModelSource]] = []
        for folder, files in self._weight_files(path).items():
            formats = {reader.format for _, reader in files}
            best = next((f for f in _FORMAT_PREFERENCE if f in formats), None)
            prefix = "" if folder == path else folder.relative_to(path).as_posix() + "/"
            for file, reader in files:
                if best is None or reader.format == best:
                    parts.append((prefix, reader.open(file)))
        if not parts:
            raise ModelDiveError(f"No model weight files found in {path}")
        # Wrapped as a whole so an MLX weight and its scales can sit in different shards.
        return mlx.wrap(DirectorySource(path, parts))
