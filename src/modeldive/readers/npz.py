"""NumPy ``.npz`` archives: a zip with one ``.npy`` file per array.

Used by older MLX exports (``weights.npz``) and by plain NumPy code. Only the
small header of each array is read on opening; uncompressed arrays are then
memory-mapped straight out of the archive.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
from numpy.lib import format as npy

from ..core import ModelDiveError, ModelSource, Reader, TensorInfo
from . import mlx
from ._common import map_array, sibling_config, zip_entry_offset

_HEADER_READERS = {(1, 0): npy.read_array_header_1_0, (2, 0): npy.read_array_header_2_0}


class NpzSource(ModelSource):
    format = "npz"

    def __init__(self, path: Path):
        if not zipfile.is_zipfile(path):
            raise ModelDiveError(f"{path.name} is not a valid .npz archive")
        # name -> (zip entry, dtype, bytes of .npy header before the data, Fortran order)
        self._arrays: dict[str, tuple[zipfile.ZipInfo, np.dtype, int, bool]] = {}
        tensors = []
        with zipfile.ZipFile(path) as zf:
            for entry in zf.infolist():
                if not entry.filename.endswith(".npy"):
                    continue
                name = entry.filename[: -len(".npy")]
                with zf.open(entry) as f:
                    version = npy.read_magic(f)
                    if version not in _HEADER_READERS:
                        raise ModelDiveError(f"{name} in {path.name} uses an unsupported .npy version")
                    shape, fortran, dtype = _HEADER_READERS[version](f)
                    header_bytes = f.tell()
                readable = not dtype.hasobject
                self._arrays[name] = (entry, dtype, header_bytes, fortran)
                tensors.append(
                    TensorInfo(
                        name=name,
                        shape=tuple(shape),
                        dtype=dtype.name if readable else "object",
                        nbytes=int(np.prod(shape, dtype=np.int64)) * dtype.itemsize if readable else 0,
                        readable=readable,
                        note=None if readable else "Holds Python objects, which are not loaded.",
                    )
                )
        super().__init__(path, tensors)
        self._config = sibling_config(path)

    @property
    def config(self):
        return self._config

    def read(self, name: str) -> np.ndarray:
        info = self.info(name)
        if not info.readable:
            raise ModelDiveError(info.note or f"Cannot read {name}")
        entry, dtype, header_bytes, fortran = self._arrays[name]
        if entry.compress_type == zipfile.ZIP_STORED and not fortran:
            start = zip_entry_offset(self.path, entry) + header_bytes
            return map_array(self.path, dtype, start, info.shape)
        # Compressed (np.savez_compressed) or column-major: let NumPy decode it.
        with np.load(self.path, allow_pickle=False) as archive:
            return archive[name]


class NpzReader(Reader):
    format = "npz"
    knowledge = "format.npz"
    title = "NumPy archive"
    extensions = (".npz",)

    def open(self, path: Path) -> ModelSource:
        return mlx.wrap(NpzSource(path))
