"""GGUF (llama.cpp): key/value metadata, tensor table, aligned tensor data.

The container is parsed directly. Plain float/int tensors are memory-mapped;
quantised ones (Q4_K, Q8_0, ...) are decoded through the optional ``gguf``
package, and are listed but not readable without it.
"""

from __future__ import annotations

import mmap
import struct
from pathlib import Path
from typing import Any

import numpy as np

from ..core import ModelDiveError, ModelSource, Reader, TensorInfo
from ._common import map_array

_MAGIC = b"GGUF"
_SCALARS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}  # fmt: skip
_STRING, _ARRAY = 8, 9

# ggml type id -> name
_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
    17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
    23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0",
}  # fmt: skip
# Types stored as plain arrays: name -> (display name, NumPy storage dtype)
_PLAIN = {
    "F32": ("float32", "<f4"),
    "F16": ("float16", "<f2"),
    "F64": ("float64", "<f8"),
    "BF16": ("bfloat16", "<u2"),
    "I8": ("int8", "i1"),
    "I16": ("int16", "<i2"),
    "I32": ("int32", "<i4"),
    "I64": ("int64", "<i8"),
}
# Quantised types: name -> (weights per block, bytes per block)
_BLOCKS = {
    "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24), "Q8_0": (32, 34),
    "Q8_1": (32, 40), "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144),
    "Q5_K": (256, 176), "Q6_K": (256, 210), "Q8_K": (256, 292), "IQ2_XXS": (256, 66),
    "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98), "IQ1_S": (256, 50), "IQ4_NL": (32, 18),
    "IQ3_S": (256, 110), "IQ2_S": (256, 82), "IQ4_XS": (256, 136), "IQ1_M": (256, 56),
    "TQ1_0": (256, 54), "TQ2_0": (256, 66),
}  # fmt: skip
_ARRAY_PREVIEW = 16
_TOKENS_KEY = "tokenizer.ggml.tokens"
_MAX_DEQUANT_ELEMENTS = 600_000_000


def _dequantizer():
    try:
        import gguf
        from gguf import quants
    except ImportError:
        return None
    # The package is the reference for the format, so let it teach us any
    # quantisation scheme added since the tables above were written.
    for kind, sizes in gguf.GGML_QUANT_SIZES.items():
        _TYPES.setdefault(int(kind), kind.name)
        if kind.name not in _PLAIN:
            _BLOCKS.setdefault(kind.name, sizes)
    return gguf, quants


class _Cursor:
    def __init__(self, buf: mmap.mmap):
        self.buf = buf
        self.pos = 0

    def unpack(self, fmt: str):
        (value,) = struct.unpack_from(fmt, self.buf, self.pos)
        self.pos += struct.calcsize(fmt)
        return value

    def string(self) -> str:
        length = self.unpack("<Q")
        raw = self.buf[self.pos : self.pos + length]
        self.pos += length
        return raw.decode("utf-8", "replace")

    def value(self, kind: int, whole: bool = False) -> Any:
        if kind in _SCALARS:
            return self.unpack(_SCALARS[kind])
        if kind == _STRING:
            return self.string()
        if kind == _ARRAY:
            item_kind = self.unpack("<I")
            count = self.unpack("<Q")
            if item_kind in _SCALARS:
                fmt = _SCALARS[item_kind]
                values = np.frombuffer(self.buf, dtype=fmt, count=count, offset=self.pos)
                self.pos += count * struct.calcsize(fmt)
                head = values[:_ARRAY_PREVIEW].tolist()
            else:
                items = [self.value(item_kind) for _ in range(count)]
                head = items[:_ARRAY_PREVIEW]
            if whole and item_kind not in _SCALARS:
                return items
            # Vocabularies run to hundreds of thousands of entries; keep a preview.
            return head if count <= _ARRAY_PREVIEW else {"array_length": count, "first": head}
        raise ModelDiveError(f"Unknown GGUF metadata type {kind}")


class GGUFSource(ModelSource):
    format = "gguf"

    def __init__(self, path: Path):
        size = path.stat().st_size
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
            if buf[:4] != _MAGIC:
                raise ModelDiveError(f"{path.name} is not a GGUF file")
            cur = _Cursor(buf)
            cur.pos = 4
            version = cur.unpack("<I")
            if version not in (2, 3):
                raise ModelDiveError(f"Unsupported GGUF version {version} in {path.name}")
            tensor_count = cur.unpack("<Q")
            kv_count = cur.unpack("<Q")
            metadata: dict[str, Any] = {"gguf.version": version}
            self._vocabulary: list[str] | None = None
            for _ in range(kv_count):
                key = cur.string()
                kind = cur.unpack("<I")
                if key == _TOKENS_KEY and kind == _ARRAY:
                    # The one long array worth keeping whole: it names the rows of the embedding table.
                    self._vocabulary = cur.value(kind, whole=True)
                    tokens = self._vocabulary
                    preview = tokens[:_ARRAY_PREVIEW]
                    metadata[key] = (
                        preview
                        if len(tokens) <= _ARRAY_PREVIEW
                        else {"array_length": len(tokens), "first": preview}
                    )
                else:
                    metadata[key] = cur.value(kind)
            raw = []
            for _ in range(tensor_count):
                name = cur.string()
                dims = [cur.unpack("<Q") for _ in range(cur.unpack("<I"))]
                raw.append((name, tuple(reversed(dims)), cur.unpack("<I"), cur.unpack("<Q")))
            header_end = cur.pos

        alignment = int(metadata.get("general.alignment", 32)) or 32
        self._data_start = -(-header_end // alignment) * alignment
        self._metadata = metadata
        self._entries: dict[str, tuple[int, int]] = {}

        can_dequantize = _dequantizer() is not None
        # For a quantisation scheme newer than the table above, fall back to
        # the gap to the next tensor (which over-counts by the alignment padding).
        offsets = sorted({offset for *_, offset in raw}) + [size - self._data_start]
        next_offset = dict(zip(offsets, offsets[1:]))
        tensors = []
        for name, shape, type_id, offset in raw:
            type_name = _TYPES.get(type_id, f"type{type_id}")
            numel = int(np.prod(shape, dtype=np.int64)) if shape else 1
            if type_name in _PLAIN:
                display, storage = _PLAIN[type_name]
                nbytes = numel * np.dtype(storage).itemsize
                readable, note = True, None
            else:
                display = type_name
                if type_name in _BLOCKS:
                    per_block, block_bytes = _BLOCKS[type_name]
                    nbytes = -(-numel // per_block) * block_bytes
                else:
                    nbytes = next_offset[offset] - offset
                readable = can_dequantize and type_name in _BLOCKS
                note = f"Quantised ({nbytes * 8 / max(numel, 1):.2f} bits per weight). " + (
                    "Values shown are dequantised."
                    if readable
                    else "Install 'modeldive[gguf]' to dequantise and analyse it."
                )
            self._entries[name] = (type_id, offset)
            tensors.append(TensorInfo(name, shape, display, nbytes, readable, note))
        super().__init__(path, tensors)

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    def _find_tokens(self) -> list[str] | None:
        return self._vocabulary

    def read(self, name: str) -> np.ndarray:
        info = self.info(name)
        type_id, offset = self._entries[name]
        type_name = _TYPES.get(type_id, "")
        start = self._data_start + offset
        if type_name in _PLAIN:
            return map_array(self.path, _PLAIN[type_name][1], start, info.shape)
        tools = _dequantizer()
        if tools is None or not info.readable:
            raise ModelDiveError(info.note or f"Cannot read {name}")
        if info.numel > _MAX_DEQUANT_ELEMENTS:
            raise ModelDiveError(f"{name} is too large to dequantise in memory")
        gguf, quants = tools
        raw = map_array(self.path, "u1", start, (info.nbytes,))
        try:
            values = quants.dequantize(raw, gguf.GGMLQuantizationType(type_id))
        except Exception as exc:  # the gguf package raises several unrelated types
            raise ModelDiveError(f"Could not dequantise {name} ({type_name}): {exc}") from exc
        return np.asarray(values).reshape(-1)[: info.numel].reshape(info.shape)


class GGUFReader(Reader):
    format = "gguf"
    knowledge = "format.gguf"
    title = "GGUF (llama.cpp)"
    extensions = (".gguf",)

    def matches(self, path: Path) -> bool:
        if super().matches(path):
            return True
        # Ollama stores models under a content hash with no extension; recognise them by their first bytes.
        if not (path.is_file() and path.suffix == ""):
            return False
        try:
            with open(path, "rb") as f:
                return f.read(4) == _MAGIC
        except OSError:
            return False

    def open(self, path: Path) -> ModelSource:
        return GGUFSource(path)
