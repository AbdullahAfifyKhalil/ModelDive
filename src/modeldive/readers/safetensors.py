"""Safetensors: an 8-byte header length, a JSON header, then raw tensor bytes.

Parsed directly so that opening a multi-gigabyte file costs one small read and
values are memory-mapped only when asked for.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from ..core import ModelDiveError, ModelSource, Reader, TensorInfo
from . import mlx
from ._common import map_array, sibling_config

# safetensors dtype -> (display name, NumPy storage dtype)
_DTYPES = {
    "F64": ("float64", "<f8"),
    "F32": ("float32", "<f4"),
    "F16": ("float16", "<f2"),
    "BF16": ("bfloat16", "<u2"),
    "I64": ("int64", "<i8"),
    "I32": ("int32", "<i4"),
    "I16": ("int16", "<i2"),
    "I8": ("int8", "i1"),
    "U64": ("uint64", "<u8"),
    "U32": ("uint32", "<u4"),
    "U16": ("uint16", "<u2"),
    "U8": ("uint8", "u1"),
    "BOOL": ("bool", "?"),
}
_MAX_HEADER = 100 << 20


class SafetensorsSource(ModelSource):
    format = "safetensors"

    def __init__(self, path: Path):
        with open(path, "rb") as f:
            prefix = f.read(8)
            if len(prefix) < 8:
                raise ModelDiveError(f"{path.name} is too small to be a safetensors file")
            (header_len,) = struct.unpack("<Q", prefix)
            if header_len > _MAX_HEADER or header_len > path.stat().st_size:
                raise ModelDiveError(f"{path.name} has an invalid safetensors header")
            try:
                header = json.loads(f.read(header_len))
            except ValueError as exc:
                raise ModelDiveError(f"{path.name} has a corrupt safetensors header") from exc

        self._data_start = 8 + header_len
        self._metadata = header.pop("__metadata__", None) or {}
        self._storage: dict[str, tuple[str, int]] = {}
        tensors = []
        entries = sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0])
        for name, entry in entries:
            begin, end = entry["data_offsets"]
            display, storage = _DTYPES.get(entry["dtype"], (entry["dtype"].lower(), None))
            if storage is not None:
                self._storage[name] = (storage, begin)
            tensors.append(
                TensorInfo(
                    name=name,
                    shape=tuple(entry["shape"]),
                    dtype=display,
                    nbytes=end - begin,
                    readable=storage is not None,
                    note=None if storage else f"Unsupported dtype {entry['dtype']}",
                )
            )
        super().__init__(path, tensors)
        self._config = sibling_config(path)

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    @property
    def config(self) -> dict[str, Any]:
        return self._config

    def read(self, name: str) -> np.ndarray:
        info = self.info(name)
        if name not in self._storage:
            raise ModelDiveError(info.note or f"Cannot read {name}")
        storage, begin = self._storage[name]
        return map_array(self.path, storage, self._data_start + begin, info.shape)


class SafetensorsReader(Reader):
    format = "safetensors"
    knowledge = "format.safetensors"
    title = "Safetensors"
    extensions = (".safetensors",)

    def open(self, path: Path) -> ModelSource:
        return mlx.wrap(SafetensorsSource(path))
