"""Built-in model format readers."""

from __future__ import annotations

from ..core.registry import Registry
from .directory import DirectoryReader
from .gguf import GGUFReader
from .npz import NpzReader
from .onnx import ONNXReader
from .safetensors import SafetensorsReader
from .torch import TorchReader


def register(registry: Registry) -> None:
    for reader in (SafetensorsReader(), GGUFReader(), ONNXReader(), TorchReader(), NpzReader()):
        registry.add_reader(reader)
    # Added last, and resolved through the registry, so that folders can contain
    # any format a plugin registers later.
    registry.add_reader(DirectoryReader(registry.reader_for))
