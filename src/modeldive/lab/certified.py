"""Outward-rounded arithmetic: upper bounds that hold despite floating-point error.

A certified value here is a floating-point number proven to be at least the
real quantity it bounds, for the weights exactly as stored. Two facts make
that possible without special libraries:

* every stored weight (float16, bfloat16, float32, float64) is exactly a
  double, so promoting it loses nothing;
* each floating-point operation is within half a unit in the last place of
  the true result, so moving the result one representable number outward
  bounds it.

For a sum of n non-negative terms added in any order, the computed sum s
satisfies ``true <= s / (1 - gamma)`` with ``gamma = n u / (1 - n u)`` and
``u = 2**-53`` (Higham, Accuracy and Stability of Numerical Algorithms, ch. 4).
Each term is itself a rounded square, which adds one more factor of ``1 + u``.
"""

from __future__ import annotations

import math
from typing import Any

UNIT_ROUNDOFF = 2.0**-53


def up(value: float) -> float:
    """The next representable number above ``value``."""
    return math.nextafter(value, math.inf)


def product(*factors: float) -> float:
    """An upper bound on a product of non-negative numbers."""
    result = 1.0
    for factor in factors:
        if factor < 0:
            raise ValueError("outward-rounded products are defined here for non-negative factors only")
        result = up(result * factor) if result * factor else 0.0
    return result


def total(*terms: float) -> float:
    """An upper bound on a sum of non-negative numbers."""
    result = 0.0
    for term in terms:
        result = up(result + term) if term else result
    return result


def frobenius_upper(sum_of_squares: float, count: int) -> dict[str, Any]:
    """A certified upper bound on ``||W||_F`` from a floating-point sum of ``count`` squared entries."""
    if sum_of_squares is None or not math.isfinite(sum_of_squares):
        return {
            "status": "invalid",
            "value": None,
            "certified": False,
            "explanation": "The sum of squares is not finite.",
        }
    n = max(int(count), 1) + 1  # the additions, and the rounding of each square
    if n * UNIT_ROUNDOFF >= 0.01:
        return {"status": "unsupported_bound", "value": None, "certified": False,
                "explanation": "Too many terms for the summation error bound used here to be meaningful."}  # fmt: skip
    gamma = up(n * UNIT_ROUNDOFF) / math.nextafter(1.0 - n * UNIT_ROUNDOFF, 0.0)
    inflated = up(sum_of_squares / math.nextafter(1.0 - up(gamma), 0.0))
    return {
        "status": "ok", "value": up(math.sqrt(inflated)), "certified": True,
        "relative_inflation": gamma, "terms": int(count),
        "statement": "||W||_2 <= ||W||_F <= value, for the weights exactly as stored",
        "method": "summation error bound gamma_n for non-negative terms, then outward rounding of each operation",
    }  # fmt: skip
