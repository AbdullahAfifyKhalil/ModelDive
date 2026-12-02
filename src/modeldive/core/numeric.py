"""Helpers for turning stored tensors into numbers without loading them whole."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

CHUNK = 1 << 22  # elements per chunk: 32 MB once widened to float64


def decode(arr: np.ndarray, dtype: str) -> np.ndarray:
    """Undo storage encodings NumPy cannot express (currently just bfloat16)."""
    if dtype == "bfloat16" and arr.dtype == np.uint16:
        return (arr.astype(np.uint32) << 16).view(np.float32)
    return arr


def iter_chunks(arr: np.ndarray, dtype: str, chunk: int = CHUNK) -> Iterator[np.ndarray]:
    """Yield the flattened tensor as float64 pieces of at most ``chunk`` elements."""
    flat = arr.reshape(-1)
    for start in range(0, flat.shape[0], chunk):
        yield decode(flat[start : start + chunk], dtype).astype(np.float64, copy=False)


def as_matrix(arr: np.ndarray) -> np.ndarray:
    """View a tensor as (first_dim, everything_else); 1-D becomes a single row."""
    if arr.ndim == 0:
        return arr.reshape(1, 1)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr.reshape(arr.shape[0], -1)


def clean(value):
    """Make a result JSON-safe: NumPy scalars to Python, non-finite floats to None."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value
