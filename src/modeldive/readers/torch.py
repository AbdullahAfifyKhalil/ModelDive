"""PyTorch checkpoints (.pt / .pth / .bin / .ckpt) without PyTorch.

A checkpoint is a zip holding a pickle plus one raw file per tensor storage.
Unpickling normally executes arbitrary code, so the pickle is walked with an
unpickler that resolves *no* globals: tensors become lightweight references,
everything else becomes an inert placeholder. Nothing from the file is ever
imported or called, and tensor bytes are memory-mapped straight out of the zip.
"""

from __future__ import annotations

import pickle
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..core import ModelDiveError, ModelSource, Reader, TensorInfo
from ._common import map_array, sibling_config, zip_entry_offset

# torch storage class -> (display name, NumPy storage dtype)
_STORAGES = {
    "FloatStorage": ("float32", "<f4"),
    "DoubleStorage": ("float64", "<f8"),
    "HalfStorage": ("float16", "<f2"),
    "BFloat16Storage": ("bfloat16", "<u2"),
    "LongStorage": ("int64", "<i8"),
    "IntStorage": ("int32", "<i4"),
    "ShortStorage": ("int16", "<i2"),
    "CharStorage": ("int8", "i1"),
    "ByteStorage": ("uint8", "u1"),
    "BoolStorage": ("bool", "?"),
}
_WRAPPER_KEYS = {"state_dict", "model", "model_state_dict", "module", "net", "params", "weights"}
_MAX_DEPTH = 12


@dataclass(frozen=True)
class _StorageType:
    name: str


@dataclass(frozen=True)
class _TensorRef:
    storage_type: str
    key: str
    offset: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]


class _Opaque(dict):
    """Stands in for any object the checkpoint references. Absorbs everything."""

    def __init__(self, *args, **kwargs):
        super().__init__()

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.update(state)

    def append(self, item):
        pass

    def extend(self, items):
        pass

    def add(self, item):
        pass

    __hash__ = object.__hash__


def _rebuild_tensor(storage, storage_offset, size, stride, *_, **__):
    if not isinstance(storage, tuple):
        return _Opaque()
    storage_type, key = storage
    return _TensorRef(storage_type, key, int(storage_offset), tuple(size), tuple(stride))


def _passthrough(data, *_, **__):
    return data


_FUNCTIONS = {
    ("torch._utils", "_rebuild_tensor_v2"): _rebuild_tensor,
    ("torch._utils", "_rebuild_tensor"): _rebuild_tensor,
    ("torch._utils", "_rebuild_parameter"): _passthrough,
    ("torch._utils", "_rebuild_parameter_with_state"): _passthrough,
    ("collections", "OrderedDict"): OrderedDict,
    ("torch", "Size"): tuple,
}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) in _FUNCTIONS:
            return _FUNCTIONS[(module, name)]
        if module.split(".")[0] == "torch" and name.endswith("Storage"):
            return _StorageType(name)
        return _Opaque

    def persistent_load(self, pid):
        # ('storage', storage_type, key, location, numel)
        if isinstance(pid, tuple) and len(pid) >= 3 and pid[0] == "storage":
            kind = pid[1].name if isinstance(pid[1], _StorageType) else "UnknownStorage"
            return (kind, str(pid[2]))
        return _Opaque()


def _flatten(obj: Any, prefix: str, out: dict[str, _TensorRef], depth: int = 0) -> None:
    if isinstance(obj, _TensorRef):
        out[prefix or "tensor"] = obj
    elif depth >= _MAX_DEPTH:
        return
    elif isinstance(obj, dict):
        for key, value in obj.items():
            _flatten(value, f"{prefix}.{key}" if prefix else str(key), out, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            _flatten(value, f"{prefix}.{i}" if prefix else str(i), out, depth + 1)


class TorchSource(ModelSource):
    format = "pytorch"

    def __init__(self, path: Path):
        if not zipfile.is_zipfile(path):
            raise ModelDiveError(
                f"{path.name} is not a zip-format PyTorch checkpoint. Files written by "
                "PyTorch older than 1.6 need re-saving with a current version."
            )
        with zipfile.ZipFile(path) as zf:
            entries = {e.filename: e for e in zf.infolist()}
            pickles = [n for n in entries if n == "data.pkl" or n.endswith("/data.pkl")]
            if not pickles:
                raise ModelDiveError(f"{path.name} does not look like a PyTorch checkpoint")
            self._prefix = pickles[0][: -len("data.pkl")]
            with zf.open(pickles[0]) as f:
                try:
                    root = _SafeUnpickler(f).load()
                except Exception as exc:
                    raise ModelDiveError(f"Could not parse {path.name}: {exc}") from exc
        self._entries = entries

        refs: dict[str, _TensorRef] = {}
        _flatten(root, "", refs)
        tops = {name.split(".", 1)[0] for name in refs}
        if len(tops) == 1 and next(iter(tops)) in _WRAPPER_KEYS:
            cut = len(next(iter(tops))) + 1
            refs = {name[cut:] or name: ref for name, ref in refs.items()}
        self._refs = refs

        self._metadata = {}
        if isinstance(root, dict):
            self._metadata = {str(k): v for k, v in root.items() if isinstance(v, (str, int, float, bool))}

        tensors = []
        for name, ref in refs.items():
            display, storage = _STORAGES.get(ref.storage_type, (ref.storage_type, None))
            numel = int(np.prod(ref.shape, dtype=np.int64)) if ref.shape else 1
            tensors.append(
                TensorInfo(
                    name=name,
                    shape=ref.shape,
                    dtype=display,
                    nbytes=numel * (np.dtype(storage).itemsize if storage else 0),
                    readable=storage is not None,
                    note=None if storage else f"Unsupported storage type {ref.storage_type}",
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
        ref = self._refs[name]
        if ref.storage_type not in _STORAGES:
            raise ModelDiveError(info.note or f"Cannot read {name}")
        dtype = np.dtype(_STORAGES[ref.storage_type][1])
        entry = self._entries.get(f"{self._prefix}data/{ref.key}")
        if entry is None:
            raise ModelDiveError(f"Storage {ref.key} for {name} is missing from {self.path.name}")
        if info.numel == 0:
            return np.empty(info.shape, dtype=dtype)

        # Elements of the storage this tensor's view actually touches.
        extent = 1 + sum((n - 1) * s for n, s in zip(ref.shape, ref.stride))
        if entry.compress_type == zipfile.ZIP_STORED:
            start = zip_entry_offset(self.path, entry) + ref.offset * dtype.itemsize
            base = map_array(self.path, dtype, start, (extent,))
        else:
            with zipfile.ZipFile(self.path) as zf:
                raw = np.frombuffer(zf.read(entry), dtype=dtype)
            base = raw[ref.offset : ref.offset + extent]
        if base.shape[0] < extent:
            raise ModelDiveError(f"Storage for {name} is truncated in {self.path.name}")

        contiguous = tuple(np.cumprod((1,) + ref.shape[:0:-1])[::-1].tolist())
        if not ref.shape or ref.stride == contiguous:
            return base.reshape(info.shape)
        strides = tuple(s * dtype.itemsize for s in ref.stride)
        return np.lib.stride_tricks.as_strided(base, info.shape, strides, writeable=False)


class TorchReader(Reader):
    format = "pytorch"
    knowledge = "format.pytorch"
    title = "PyTorch checkpoint"
    extensions = (".pt", ".pth", ".ckpt", ".bin")

    def matches(self, path: Path) -> bool:
        if not super().matches(path):
            return False
        # ".bin" is used for many unrelated things; only claim real checkpoints.
        return path.suffix.lower() != ".bin" or zipfile.is_zipfile(path)

    def open(self, path: Path) -> ModelSource:
        return TorchSource(path)
