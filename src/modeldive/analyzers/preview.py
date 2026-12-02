"""A small 2-D picture of a tensor, for drawing as a heatmap."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core import TensorAnalyzer, TensorInfo
from ..core.numeric import as_matrix, decode

_SIDE = 128


def _block_starts(length: int, side: int) -> np.ndarray:
    return np.arange(0, length, -(-length // side))


def mean_abs_blocks(matrix: np.ndarray, dtype: str, side: int) -> np.ndarray:
    """Reduce a matrix to at most ``side`` x ``side`` blocks holding the mean |value| of each.

    Signed weights average out to nothing, which is why blocks show magnitude.
    Rows are read one block at a time, so memory stays bounded.
    """
    rows, cols = matrix.shape
    row_starts, col_starts = _block_starts(rows, side), _block_starts(cols, side)
    col_sizes = np.diff(np.append(col_starts, cols))
    values = np.empty((row_starts.size, col_starts.size), dtype=np.float64)
    for i, start in enumerate(row_starts):
        stop = row_starts[i + 1] if i + 1 < row_starts.size else rows
        block = np.abs(decode(matrix[start:stop], dtype).astype(np.float32))
        column_means = block.mean(axis=0, dtype=np.float64)
        values[i] = np.add.reduceat(column_means, col_starts) / col_sizes
    return values


class PreviewAnalyzer(TensorAnalyzer):
    id = "preview"
    knowledge = "chart.heatmap"
    title = "Heatmap"
    description = "The tensor as a matrix; large ones are reduced to mean magnitude per block."

    def analyze(self, arr: np.ndarray, info: TensorInfo) -> dict[str, Any]:
        matrix = as_matrix(arr)
        rows, cols = matrix.shape
        if rows <= _SIDE and cols <= _SIDE:
            values = decode(matrix, info.dtype).astype(np.float64)
            mode = "values"
        else:
            values = mean_abs_blocks(matrix, info.dtype, _SIDE)
            mode = "mean_abs"
        finite = values[np.isfinite(values)]
        return {
            "mode": mode,
            "rows": int(values.shape[0]),
            "cols": int(values.shape[1]),
            "source_rows": rows,
            "source_cols": cols,
            "min": float(finite.min()) if finite.size else None,
            "max": float(finite.max()) if finite.size else None,
            "values": np.round(values, 6).ravel().tolist(),
        }
