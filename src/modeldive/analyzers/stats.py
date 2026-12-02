"""Distribution statistics for one tensor, computed in bounded memory."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..core import TensorAnalyzer, TensorInfo
from ..core.numeric import iter_chunks

_FINE_BINS = 1920
_BINS = 96


def moments(arr: np.ndarray, dtype: str) -> dict[str, Any]:
    """One streaming pass: count, moments, extremes, and zero / NaN / Inf tallies."""
    n = zeros = nans = infs = 0
    s1 = s2 = s3 = s4 = abs_sum = 0.0
    lo, hi = math.inf, -math.inf
    for chunk in iter_chunks(arr, dtype):
        finite = np.isfinite(chunk)
        if not finite.all():
            nans += int(np.isnan(chunk).sum())
            infs += int(np.isinf(chunk).sum())
            chunk = chunk[finite]
        if chunk.size == 0:
            continue
        n += chunk.size
        zeros += int(chunk.size - np.count_nonzero(chunk))
        squared = chunk * chunk
        s1 += float(chunk.sum())
        s2 += float(squared.sum())
        s3 += float((squared * chunk).sum())
        s4 += float((squared * squared).sum())
        abs_sum += float(np.abs(chunk).sum())
        lo = min(lo, float(chunk.min()))
        hi = max(hi, float(chunk.max()))

    total = n + nans + infs
    result: dict[str, Any] = {"count": total, "nan": nans, "inf": infs, "zeros": zeros}
    if n == 0:
        return result
    mean = s1 / n
    var = max(s2 / n - mean * mean, 0.0)
    std = math.sqrt(var)
    result.update(
        mean=mean,
        std=std,
        min=lo,
        max=hi,
        abs_mean=abs_sum / n,
        l2_norm=math.sqrt(s2),
        zero_fraction=zeros / n,
    )
    if std > 0:
        m3 = s3 / n - 3 * mean * s2 / n + 2 * mean**3
        m4 = s4 / n - 4 * mean * s3 / n + 6 * mean**2 * s2 / n - 3 * mean**4
        result.update(skewness=m3 / std**3, excess_kurtosis=m4 / var**2 - 3)
    return result


def histogram(arr: np.ndarray, dtype: str, lo: float, hi: float) -> dict[str, Any]:
    """A second pass: a display histogram plus quantiles read off a finer one."""
    if hi <= lo:
        return {"min": lo, "max": hi, "counts": [int(arr.size)], "quantiles": {}}
    fine = np.zeros(_FINE_BINS, dtype=np.int64)
    for chunk in iter_chunks(arr, dtype):
        chunk = chunk[np.isfinite(chunk)]
        fine += np.histogram(chunk, bins=_FINE_BINS, range=(lo, hi))[0]
    cumulative = np.cumsum(fine)
    width = (hi - lo) / _FINE_BINS
    quantiles = {}
    for q in (0.001, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999):
        index = int(np.searchsorted(cumulative, q * cumulative[-1]))
        quantiles[f"p{q * 100:g}"] = lo + (min(index, _FINE_BINS - 1) + 0.5) * width
    counts = fine.reshape(_BINS, -1).sum(axis=1)
    return {"min": lo, "max": hi, "counts": counts.tolist(), "quantiles": quantiles}


class StatsAnalyzer(TensorAnalyzer):
    id = "stats"
    knowledge = "concept.distribution"
    title = "Distribution"
    description = "Moments, extremes, sparsity, NaN/Inf counts and a histogram of the values."

    def analyze(self, arr: np.ndarray, info: TensorInfo) -> dict[str, Any]:
        result = moments(arr, info.dtype)
        if "min" in result:
            result["histogram"] = histogram(arr, info.dtype, result["min"], result["max"])
        return result
