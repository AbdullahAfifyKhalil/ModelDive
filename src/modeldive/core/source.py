"""The interfaces a model format has to implement."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .types import Availability, ModelDiveError, TensorInfo


class ModelSource(ABC):
    """An opened model: a catalogue of tensors whose values are read on demand."""

    format: str = "unknown"

    def __init__(self, path: Path, tensors: Sequence[TensorInfo]):
        self.path = path
        self._tensors = list(tensors)
        self._index = {t.name: t for t in self._tensors}

    @property
    def tensors(self) -> Sequence[TensorInfo]:
        return self._tensors

    def info(self, name: str) -> TensorInfo:
        try:
            return self._index[name]
        except KeyError:
            raise ModelDiveError(f"No tensor named {name!r} in {self.path.name}") from None

    @property
    def metadata(self) -> dict[str, Any]:
        """Metadata stored by the file format itself."""
        return {}

    @property
    def config(self) -> dict[str, Any]:
        """The model configuration (e.g. a Hugging Face ``config.json``), if known."""
        return {}

    def extras(self) -> dict[str, Any]:
        """Format-specific summary, such as an ONNX operator census."""
        return {}

    def graph(self) -> dict[str, Any] | None:
        """The computation graph, for formats that store one; ``None`` for bare weights.

        ``{"inputs": [{"name", "shape"}], "outputs": [{"name", "shape"}],
        "nodes": [{"name", "op", "inputs": [tensor names], "outputs": [tensor names],
        "attrs": {key: value}}], "shapes": {tensor name: shape}}``
        """
        return None

    # A vocabulary borrowed from another file, when the model's own is missing or damaged.
    vocabulary_source: Path | None = None

    def tokens(self) -> list[str] | None:
        """The vocabulary, indexed by token id, if one is known. Used to name the rows of an embedding table."""
        if not hasattr(self, "_token_cache"):
            self._token_cache = self._find_tokens()
        return self._token_cache

    def _find_tokens(self) -> list[str] | None:
        """Where this format keeps its vocabulary. The default looks for tokenizer files beside the weights."""
        from .tokens import load_tokens

        return load_tokens(self.folder)

    def use_vocabulary(self, tokens: list[str], origin: Path) -> None:
        """Use a vocabulary taken from somewhere else, such as another copy of the same model."""
        self._token_cache = tokens
        self.vocabulary_source = origin

    @property
    def folder(self) -> Path:
        return self.path if self.path.is_dir() else self.path.parent

    @abstractmethod
    def read(self, name: str) -> np.ndarray:
        """Return the tensor in its storage dtype, memory-mapped where possible.

        bfloat16 has no NumPy dtype and comes back as uint16 bit patterns; pass
        the result through :func:`modeldive.core.numeric.decode`.
        """

    def close(self) -> None:
        """Release file handles."""


class Reader(ABC):
    """Recognises one model format and opens it as a :class:`ModelSource`."""

    format: str
    title: str
    extensions: tuple[str, ...] = ()
    # Id of the knowledge entry that explains this format to the user.
    knowledge: str | None = None

    def available(self) -> Availability:
        return Availability.yes()

    def matches(self, path: Path) -> bool:
        return path.is_file() and path.suffix.lower() in self.extensions

    @abstractmethod
    def open(self, path: Path) -> ModelSource: ...
