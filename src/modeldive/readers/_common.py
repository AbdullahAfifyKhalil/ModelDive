"""Bits shared by the format readers."""

from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from ..core import ModelDiveError

MAX_CONFIG_BYTES = 8 << 20


def map_array(path: Path, dtype: str | np.dtype, offset: int, shape: tuple[int, ...]) -> np.ndarray:
    """Memory-map ``shape`` elements of ``dtype`` starting at ``offset``."""
    dtype = np.dtype(dtype)
    count = int(np.prod(shape, dtype=np.int64)) if shape else 1
    if count == 0:
        return np.empty(shape, dtype=dtype)
    flat = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(count,))
    return flat.reshape(shape)


def zip_entry_offset(path: Path, entry: zipfile.ZipInfo) -> int:
    """Where an uncompressed zip entry's bytes start in the archive, for memory-mapping."""
    with open(path, "rb") as f:
        f.seek(entry.header_offset)
        header = f.read(30)
    if header[:4] != b"PK\x03\x04":
        raise ModelDiveError(f"Corrupt zip entry {entry.filename} in {path.name}")
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    return entry.header_offset + 30 + name_len + extra_len


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object, returning {} for anything missing, huge or malformed."""
    try:
        if not path.is_file() or path.stat().st_size > MAX_CONFIG_BYTES:
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def sibling_config(path: Path) -> dict[str, Any]:
    """The ``config.json`` that sits next to a weights file, if there is one."""
    return read_json(path.parent / "config.json")
