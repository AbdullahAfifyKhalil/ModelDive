"""Singular-value analysis of a weight matrix.

Reports the spectrum, rank measures, and a power-law fit to the eigenvalue
tail. The fit follows the method WeightWatcher popularised (Martin & Mahoney,
"Implicit Self-Regularization in Deep Neural Networks"): fit alpha by maximum
likelihood and choose the tail start that minimises the Kolmogorov-Smirnov
distance. It is an independent implementation, so expect small differences
from the ``weightwatcher`` package.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..core import TensorAnalyzer, TensorInfo
from ..core.numeric import as_matrix, decode

_MAX_SIDE = 8192  # largest matrix decomposed (or Gram matrix formed)
_MAX_WORK = 4e12  # rough flop budget for forming a Gram matrix
_DIRECT_ELEMENTS = 24_000_000  # below this a plain SVD is cheap enough
_GRAM_BLOCK = 1 << 24  # elements multiplied per step when forming a Gram matrix
_MAX_POINTS = 400


def singular_values(matrix: np.ndarray, dtype: str) -> np.ndarray:
    """All singular values, descending. Wide or tall matrices go via the Gram matrix."""
    rows, cols = matrix.shape
    small = min(rows, cols)
    if matrix.size <= _DIRECT_ELEMENTS and max(rows, cols) < 2 * small:
        return np.linalg.svd(decode(matrix, dtype).astype(np.float64), compute_uv=False)

    gram = np.zeros((small, small), dtype=np.float64)
    if rows <= cols:  # W Wt, accumulated over column blocks
        step = max(_GRAM_BLOCK // rows, 1)
        for start in range(0, cols, step):
            block = decode(matrix[:, start : start + step], dtype).astype(np.float32)
            gram += block @ block.T
    else:  # Wt W, accumulated over row blocks
        step = max(_GRAM_BLOCK // cols, 1)
        for start in range(0, rows, step):
            block = decode(matrix[start : start + step], dtype).astype(np.float32)
            gram += block.T @ block
    eigenvalues = np.linalg.eigvalsh(gram)[::-1]
    return np.sqrt(np.clip(eigenvalues, 0.0, None))


def fit_power_law(eigenvalues: np.ndarray, candidates: int = 200) -> dict[str, float] | None:
    """Fit p(x) ~ x^-alpha to the upper tail of ``eigenvalues``."""
    x = np.sort(eigenvalues[eigenvalues > 0])
    if x.size < 20:
        return None
    best = None
    # Leave at least 10 points in the tail so the estimate means something.
    for start in np.unique(np.linspace(0, x.size - 10, candidates).astype(int)):
        tail = x[start:]
        log_sum = float(np.log(tail / tail[0]).sum())
        if log_sum <= 0:
            continue
        alpha = 1.0 + tail.size / log_sum
        fitted = 1.0 - (tail / tail[0]) ** (1.0 - alpha)
        empirical = np.arange(tail.size) / tail.size
        distance = float(np.abs(fitted - empirical).max())
        if best is None or distance < best["ks_distance"]:
            best = {"alpha": alpha, "xmin": float(tail[0]), "ks_distance": distance,
                    "tail_size": int(tail.size)}  # fmt: skip
    return best


def _downsample(values: np.ndarray) -> tuple[list[int], list[float]]:
    if values.size <= _MAX_POINTS:
        index = np.arange(values.size)
    else:
        index = np.unique(np.geomspace(1, values.size, _MAX_POINTS).astype(int) - 1)
    return (index + 1).tolist(), values[index].tolist()


class SpectralAnalyzer(TensorAnalyzer):
    id = "spectral"
    knowledge = "concept.spectrum"
    title = "Spectrum"
    description = (
        "Singular values, rank measures and a WeightWatcher-style power-law fit of the eigenvalue tail."
    )

    def applicable(self, info: TensorInfo) -> bool:
        return info.readable and len(info.shape) >= 2 and min(info.shape[0], info.numel) > 1

    def analyze(self, arr: np.ndarray, info: TensorInfo) -> dict[str, Any]:
        matrix = as_matrix(arr)
        rows, cols = matrix.shape
        small = min(rows, cols)
        if small < 2:
            return {"skipped": "Needs a matrix with at least two rows and columns."}
        if small > _MAX_SIDE or matrix.size * small > _MAX_WORK:
            return {"skipped": f"A {rows} x {cols} matrix is too large to decompose interactively."}

        sv = singular_values(matrix, info.dtype)
        if not np.isfinite(sv).all():
            return {"skipped": "The tensor contains NaN or Inf values."}
        top = float(sv[0])
        if top == 0:
            return {"skipped": "The tensor is all zeros."}

        energy = sv**2
        total = float(energy.sum())
        p = sv / sv.sum()
        entropy = float(-(p[p > 0] * np.log(p[p > 0])).sum())
        tolerance = top * max(rows, cols) * np.finfo(np.float32).eps
        numerical_rank = int((sv > tolerance).sum())
        smallest = float(sv[numerical_rank - 1])
        index, values = _downsample(sv)
        log_eigen = np.log10(energy[energy > 0])
        counts, edges = np.histogram(log_eigen, bins=min(60, max(10, log_eigen.size // 8)))
        return {
            "rows": rows,
            "cols": cols,
            "spectral_norm": top,
            "frobenius_norm": math.sqrt(total),
            "stable_rank": total / top**2,
            "effective_rank": math.exp(entropy),
            "numerical_rank": numerical_rank,
            "full_rank": small,
            "condition_number": top / smallest,
            "rank_for_90pct_energy": int(np.searchsorted(np.cumsum(energy), 0.9 * total) + 1),
            "singular_values": {"index": index, "value": values},
            "esd": {
                "log10_min": float(edges[0]),
                "log10_max": float(edges[-1]),
                "counts": counts.tolist(),
            },  # fmt: skip
            "power_law": fit_power_law(energy),
        }
