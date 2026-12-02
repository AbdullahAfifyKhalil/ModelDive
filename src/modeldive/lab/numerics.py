"""Numerical analysis of stored matrices within a declared working-set budget.

Three ideas run through this module.

* A matrix is reached through a :class:`WeightOperator`, which multiplies it by
  a block of vectors a slice at a time. Random vectors used to sketch a
  spectrum are numerical probes of the matrix; they are not inputs to a model.
* Work is planned before memory is allocated: an analysis that would not fit
  returns ``resource_limit`` instead of loading the matrix anyway.
* A partial spectrum is reported as partial. Quantities that need every
  singular value are never computed from the leading few.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import backends
from .io import TensorStore
from .safety import LabError

GIB = 1024**3


@dataclass
class Budget:
    """Research settings for one run. The defaults are settings, not claims about the machine."""

    memory_gib: float = 8.0
    scratch_gib: float = 20.0
    max_disk_passes: int = 4
    seed: int = 42
    compute_dtype: str = "float32"
    passes_used: int = field(default=0, compare=False)
    scratch_dir: str | None = field(default=None, compare=False)
    scratch_peak: int = field(default=0, compare=False)

    @property
    def memory_bytes(self) -> int:
        return int(self.memory_gib * GIB)

    @property
    def scratch_bytes(self) -> int:
        return int(self.scratch_gib * GIB)

    @property
    def chunk_bytes(self) -> int:
        # One chunk in the compute dtype plus its float64 accumulation copy must sit well inside the budget.
        return max(1 << 20, min(256 << 20, self.memory_bytes // 16))

    def spend_pass(self, what: str) -> None:
        if self.passes_used >= self.max_disk_passes:
            raise PassLimit(
                f"The cap of {self.max_disk_passes} passes over the data was reached before {what}."
            )
        self.passes_used += 1


class PassLimit(LabError):
    def __init__(self, message: str):
        super().__init__(message, "disk_pass_limit")


def plan(rows: int, cols: int, budget: Budget, rank: int = 64, oversampling: int = 16) -> dict[str, Any]:
    """How a rows x cols matrix can be analysed inside the budget, decided before anything is read."""
    dense = (
        rows * cols * 8 * 3 + min(rows, cols) ** 2 * 8
    )  # a float64 copy, the SVD workspace and its factors
    sketch = (rows + cols) * (rank + oversampling) * 8 * 4 + budget.chunk_bytes * 3
    # With the long factor on disk, memory holds only the short side's factors and the chunks.
    width = rank + oversampling
    in_memory = min(rows, cols) * width * 8 * 4 + budget.chunk_bytes * 3
    on_disk = max(rows, cols) * width * 8
    if dense <= budget.memory_bytes // 2:
        mode, need = "exact_dense", dense
    elif sketch <= budget.memory_bytes // 2:
        mode, need = "streaming_randomized", sketch
    elif in_memory <= budget.memory_bytes // 2 and on_disk <= budget.scratch_bytes:
        mode, need = "streaming_scratch", in_memory
    else:
        mode, need = "resource_limit", min(dense, sketch, in_memory)
    return {
        "mode": mode,
        "scratch_bytes": int(on_disk) if mode == "streaming_scratch" else 0,
        "working_set_bytes": int(need),
        "budget_bytes": budget.memory_bytes,
        "shape": [rows, cols],
    }


# -- streaming statistics ---------------------------------------------------------------------


def streaming_statistics(store: TensorStore, name: str, budget: Budget) -> dict[str, Any]:
    """One pass over a tensor: counts, range, mean, variance, zeros, norms. Accumulated in float64.

    If the tensor holds NaN or infinity, quantities that would describe the whole
    tensor are returned as ``None`` with status ``invalid``; statistics of the
    finite values alone are given separately and labelled as such.
    """
    record = store.record(name)
    rows, cols = store.matrix_shape(name)
    budget.spend_pass(f"statistics of {name}")
    count = nan = pos_inf = neg_inf = zeros = 0
    low, high = math.inf, -math.inf
    sums: list[float] = []
    squares: list[float] = []
    absolute_rows = np.zeros(rows)  # for the induced infinity norm
    square_rows = np.zeros(rows)
    keep_columns = cols * 16 <= budget.memory_bytes // 8
    absolute_cols = np.zeros(cols) if keep_columns else None
    square_cols = np.zeros(cols) if keep_columns else None
    for start, block in store.chunks(name, budget.chunk_bytes, budget.compute_dtype):
        values = block.astype(np.float64, copy=False)
        finite = np.isfinite(values)
        count += values.size
        if not finite.all():
            nan += int(np.isnan(values).sum())
            pos_inf += int(np.isposinf(values).sum())
            neg_inf += int(np.isneginf(values).sum())
            values = np.where(finite, values, 0.0)
        else:
            finite = None
        zeros += int(values.size - np.count_nonzero(values)) - (0 if finite is None else int((~finite).sum()))
        kept = values if finite is None else values[finite]
        if kept.size:
            low, high = min(low, float(kept.min())), max(high, float(kept.max()))
        squared = values * values
        sums.append(float(values.sum()))
        squares.append(float(squared.sum()))
        stop = start + values.shape[0]
        absolute_rows[start:stop] = np.abs(values).sum(axis=1)
        square_rows[start:stop] = squared.sum(axis=1)
        if keep_columns:
            absolute_cols += np.abs(values).sum(axis=0)
            square_cols += squared.sum(axis=0)
    finite_count = count - nan - pos_inf - neg_inf
    total, total_squares = math.fsum(sums), math.fsum(squares)
    clean = finite_count == count
    mean = total / finite_count if finite_count else None
    variance = max(total_squares / finite_count - mean * mean, 0.0) if finite_count else None
    if total_squares > np.finfo(np.float64).max / 4:
        raise LabError(f"The sum of squares of {name} overflows double precision.", "overflow")

    def summary(values: np.ndarray | None) -> dict[str, float] | None:
        if values is None:
            return None
        norms = np.sqrt(values)
        return {"min": float(norms.min()), "median": float(np.median(norms)), "max": float(norms.max())}

    whole = {
        "mean": mean,
        "variance": variance,
        "frobenius_norm": math.sqrt(total_squares),
        "frobenius_squared": total_squares,
        "induced_inf_norm": float(absolute_rows.max()) if rows else 0.0,
        "induced_1_norm": float(absolute_cols.max()) if keep_columns and cols else None,
        "row_norms": summary(square_rows),
        "column_norms": summary(square_cols),
    }
    return {
        "status": "ok" if clean else "invalid",
        "count": count,
        "finite": finite_count,
        "nan": nan,
        "positive_infinity": pos_inf,
        "negative_infinity": neg_inf,
        "exact_zero_fraction": zeros / count if count else None,
        "min": low if finite_count else None,
        "max": high if finite_count else None,
        **({k: v for k, v in whole.items()} if clean else {k: None for k in whole}),
        # Present only when the tensor has nonfinite values: what the finite ones alone look like.
        "finite_values_only": None if clean else whole,
        "stored_dtype": record.dtype,
        "decoder": record.decoder or None,
        "decoder_note": record.note or None,
        "compute_dtype": budget.compute_dtype,
        "accumulation_dtype": "float64",
        "nonfinite_policy": "whole-tensor quantities are withheld when any value is NaN or infinite",
    }


# -- linear operators -------------------------------------------------------------------------


class WeightOperator:
    """A matrix known only through products with blocks of vectors.

    It accepts numerical probe vectors. It has no notion of prompts, token
    batches or activations, and cannot be given any.
    """

    shape: tuple[int, int]
    provenance: str = ""
    passes_per_product = 0

    def matmat(self, block: np.ndarray) -> np.ndarray:  # A @ block
        raise NotImplementedError

    def rmatmat(self, block: np.ndarray) -> np.ndarray:  # A.T @ block
        raise NotImplementedError

    def matmat_into(self, block: np.ndarray, out: np.ndarray) -> None:
        """``A @ block`` written into ``out``, which may be an array on disk."""
        out[:] = self.matmat(block)

    def estimate_bytes(self, vectors: int) -> int:
        return (self.shape[0] + self.shape[1]) * vectors * 8 * 2

    @property
    def T(self) -> WeightOperator:
        return Transposed(self)

    def dense(self) -> np.ndarray:
        """The matrix itself, by applying the operator to an identity. For small operators only."""
        return self.matmat(np.eye(self.shape[1]))


class Dense(WeightOperator):
    def __init__(self, matrix: np.ndarray, provenance: str = "in-memory matrix"):
        self.matrix = np.asarray(matrix, dtype=np.float64)
        self.shape = self.matrix.shape
        self.provenance = provenance

    def matmat(self, block: np.ndarray) -> np.ndarray:
        return self.matrix @ block

    def rmatmat(self, block: np.ndarray) -> np.ndarray:
        return self.matrix.T @ block


class Stored(WeightOperator):
    """A stored tensor, or a block of its rows and columns, read a slice at a time in its own orientation."""

    passes_per_product = 1

    def __init__(
        self,
        store: TensorStore,
        name: str,
        budget: Budget,
        rows: tuple[int, int] | None = None,
        cols: tuple[int, int] | None = None,
    ):
        self.store, self.name, self.budget = store, name, budget
        full = store.matrix_shape(name)
        self.rows = rows or (0, full[0])
        self.cols = cols or (0, full[1])
        if not (
            0 <= self.rows[0] <= self.rows[1] <= full[0] and 0 <= self.cols[0] <= self.cols[1] <= full[1]
        ):
            raise LabError(f"A view of {name} reaches outside its shape {full}.", "bad_view")
        self.shape = (self.rows[1] - self.rows[0], self.cols[1] - self.cols[0])
        self.provenance = f"{name}[{self.rows[0]}:{self.rows[1]}, {self.cols[0]}:{self.cols[1]}]"
        self._step = max(1, budget.chunk_bytes // max(full[1] * 8, 1))
        stored = store.record(name).dtype
        # A weight packed to b bits has 2**b levels per group: that, not double precision, is its resolution.
        self.storage_eps = (
            2.0 ** -int(stored.rsplit("Q", 1)[1])
            if stored.startswith("MLX_Q")
            else STORAGE_EPS.get(stored, 2.0**-52)
        )

    def _blocks(self):
        for start in range(self.rows[0], self.rows[1], self._step):
            stop = min(start + self._step, self.rows[1])
            block = self.store.rows(self.name, start, stop, self.budget.compute_dtype)
            yield start - self.rows[0], block[:, self.cols[0] : self.cols[1]].astype(np.float64)

    def matmat(self, block: np.ndarray) -> np.ndarray:
        out = np.empty((self.shape[0], block.shape[1]))
        self.matmat_into(block, out)
        return out

    def matmat_into(self, block: np.ndarray, out: np.ndarray) -> None:
        for start, rows in self._blocks():
            out[start : start + rows.shape[0]] = backends.matmul(rows, block)

    def rmatmat(self, block: np.ndarray) -> np.ndarray:
        out = np.zeros((self.shape[1], block.shape[1]))
        self.rmatmat_into(block, out)
        return out

    def rmatmat_into(self, block: np.ndarray, out: np.ndarray) -> None:
        """``A.T @ block`` accumulated into ``out``. ``block`` may be an array on disk: it is read in row blocks."""
        out[:] = 0.0
        for start, rows in self._blocks():
            out += backends.matmul(rows.T, np.asarray(block[start : start + rows.shape[0]]))


class Transposed(WeightOperator):
    def __init__(self, inner: WeightOperator):
        self.inner = inner
        self.shape = (inner.shape[1], inner.shape[0])
        self.provenance = f"({inner.provenance})^T"
        self.passes_per_product = inner.passes_per_product

    def matmat(self, block: np.ndarray) -> np.ndarray:
        return self.inner.rmatmat(block)

    def rmatmat(self, block: np.ndarray) -> np.ndarray:
        return self.inner.matmat(block)

    def matmat_into(self, block: np.ndarray, out: np.ndarray) -> None:
        into = getattr(self.inner, "rmatmat_into", None)
        if into is None:
            out[:] = self.inner.rmatmat(block)
        else:
            into(block, out)


class Product(WeightOperator):
    """``left @ right`` kept as its factors: the product itself is never formed."""

    def __init__(self, left: WeightOperator, right: WeightOperator):
        if left.shape[1] != right.shape[0]:
            raise LabError(f"Cannot compose {left.shape} with {right.shape}.", "shape_mismatch")
        self.left, self.right = left, right
        self.shape = (left.shape[0], right.shape[1])
        self.provenance = f"({left.provenance}) @ ({right.provenance})"
        self.passes_per_product = left.passes_per_product + right.passes_per_product

    def matmat(self, block: np.ndarray) -> np.ndarray:
        return self.left.matmat(self.right.matmat(block))

    def rmatmat(self, block: np.ndarray) -> np.ndarray:
        return self.right.rmatmat(self.left.rmatmat(block))


class Difference(WeightOperator):
    """``minuend - subtrahend``, each promoted before the subtraction."""

    def __init__(self, minuend: WeightOperator, subtrahend: WeightOperator):
        if minuend.shape != subtrahend.shape:
            raise LabError(f"Cannot subtract {subtrahend.shape} from {minuend.shape}.", "shape_mismatch")
        self.minuend, self.subtrahend = minuend, subtrahend
        self.shape = minuend.shape
        self.provenance = f"({minuend.provenance}) - ({subtrahend.provenance})"
        self.passes_per_product = minuend.passes_per_product + subtrahend.passes_per_product

    def matmat(self, block: np.ndarray) -> np.ndarray:
        return self.minuend.matmat(block) - self.subtrahend.matmat(block)

    def rmatmat(self, block: np.ndarray) -> np.ndarray:
        return self.minuend.rmatmat(block) - self.subtrahend.rmatmat(block)


class Scaled(WeightOperator):
    def __init__(self, inner: WeightOperator, factor: float):
        self.inner, self.factor = inner, float(factor)
        self.shape = inner.shape
        self.provenance = f"{factor:g} * ({inner.provenance})"
        self.passes_per_product = inner.passes_per_product

    def matmat(self, block: np.ndarray) -> np.ndarray:
        return self.factor * self.inner.matmat(block)

    def rmatmat(self, block: np.ndarray) -> np.ndarray:
        return self.factor * self.inner.rmatmat(block)


# -- spectra ----------------------------------------------------------------------------------


def frobenius_squared(operator: WeightOperator, block: int = 256) -> float:
    """``||A||_F^2`` exactly, as the sum of squared columns, from products with unit vectors."""
    total, cols = 0.0, operator.shape[1]
    for start in range(0, cols, block):
        unit = np.zeros((cols, min(block, cols - start)))
        unit[np.arange(start, start + unit.shape[1]), np.arange(unit.shape[1])] = 1.0
        total += float((operator.matmat(unit) ** 2).sum())
    return total


def randomized_singular_values(
    operator: WeightOperator,
    rank: int,
    oversampling: int,
    power_iterations: int,
    seed: int,
    vectors: bool = False,
) -> dict[str, Any]:
    """Leading singular values by a randomized range finder (Halko, Martinsson and Tropp, 2011).

    Returns the values and the energy the sketch captured, ``||Q^T A||_F^2``.
    Because Q has orthonormal columns that energy can only be at most
    ``||A||_F^2``, so the shortfall is exactly the energy outside the sketch.
    """
    rows, cols = operator.shape
    size = min(rank + oversampling, rows, cols)
    probes = np.random.default_rng(seed).standard_normal((cols, size))
    basis, _ = np.linalg.qr(operator.matmat(probes))
    for _ in range(power_iterations):
        other, _ = np.linalg.qr(operator.rmatmat(basis))
        basis, _ = np.linalg.qr(operator.matmat(other))
    small = operator.rmatmat(basis).T  # Q^T A, size x cols
    if vectors:
        _, values, right = np.linalg.svd(small, full_matrices=False)
    else:
        values, right = np.linalg.svd(small, compute_uv=False), None
    return {
        "right_vectors": None if right is None else right[: min(rank, values.size)],
        "singular_values": values[: min(rank, values.size)],
        "captured_energy": float((small**2).sum()),
        "sketch_size": int(size),
        "products": 2 + 2 * power_iterations,
    }


# The relative spacing of each stored format: values below it times the largest are indistinguishable from zero.
STORAGE_EPS = {"F64": 2.0**-52, "F32": 2.0**-23, "F16": 2.0**-10, "BF16": 2.0**-7}


def spectral_metrics(
    values: np.ndarray, frobenius_sq: float, complete: bool, shape: tuple[int, int], eps: float = 2.0**-52
) -> dict[str, Any]:
    """Rank-like summaries of a spectrum.

    ``energy_effective_rank`` is ``exp`` of the entropy of the *squared* singular
    values normalised to sum to one. That is a chosen definition; other texts
    use the unsquared values. It needs the whole spectrum and is ``None`` otherwise.
    """
    values = np.asarray(values, dtype=np.float64)
    if frobenius_sq <= 0 or values.size == 0 or values[0] <= 0:
        return {
            "status": "undefined",
            "explanation": "The matrix is zero, so ratios of its singular values do not exist.",
        }
    energy = values**2
    result: dict[str, Any] = {
        "status": "ok" if complete else "partial",
        "sigma_max": float(values[0]),
        "stable_rank": frobenius_sq / float(energy[0]),
        "leading_singular_values": values[:64].tolist(),
        "singular_values_computed": int(values.size),
        "spectrum_complete": complete,
        "captured_energy_fraction": min(float(energy.sum()) / frobenius_sq, 1.0),
        "energy_fraction_k": {str(k): min(float(energy[:k].sum()) / frobenius_sq, 1.0) for k in (1, 4, 16, 64) if k <= values.size},
    }  # fmt: skip
    if complete:
        share = energy / energy.sum()
        share = share[share > 0]
        threshold = max(shape) * eps * float(values[0])
        result["energy_effective_rank"] = float(np.exp(-(share * np.log(share)).sum()))
        result["numerical_rank"] = {"value": int((values > threshold).sum()), "threshold": threshold,
                                    "note": "a count above a floating-point threshold, not an exact algebraic rank",
                                    "threshold_rule": "largest dimension x precision of the stored format x largest singular value"}  # fmt: skip
    else:
        result["energy_effective_rank"] = None
        result["energy_effective_rank_explanation"] = (
            "Needs every singular value. Only the leading ones were computed, and renormalising those "
            "would understate it, so it is not reported."
        )
    return result


def spectrum(operator: WeightOperator, budget: Budget, rank: int = 64, oversampling: int = 16, power_iterations: int = 1,
             frobenius_sq: float | None = None) -> dict[str, Any]:  # fmt: skip
    """The singular spectrum of an operator, exactly if it fits the budget and by sketching if not."""
    rows, cols = operator.shape
    decided = plan(rows, cols, budget, rank, oversampling)
    if decided["mode"] == "resource_limit":
        return {"status": "resource_limit", "plan": decided,
                "explanation": "Neither a dense decomposition nor a sketch of this size fits the memory budget."}  # fmt: skip
    if decided["mode"] == "exact_dense":
        budget.spend_pass(f"a dense read of {operator.provenance}")
        matrix = operator.dense() if cols <= rows else operator.T.dense().T
        values = np.linalg.svd(matrix, compute_uv=False)
        total = float((matrix**2).sum())
        eps = getattr(operator, "storage_eps", 2.0**-52)
        return {**spectral_metrics(values, total, True, (rows, cols), eps), "method": "dense SVD in float64", "plan": decided,
                "frobenius_squared": total}  # fmt: skip
    # Fewer power iterations are used if the cap on passes over the data requires it.
    per = max(operator.passes_per_product, 1)
    affordable = (budget.max_disk_passes - budget.passes_used) // per
    if affordable < 2:
        return {"status": "resource_limit", "plan": decided,
                "explanation": f"A sketch needs at least two passes over the data; {affordable} remain under the cap."}  # fmt: skip
    iterations = min(power_iterations, (affordable - 2) // 2)
    budget.passes_used += (2 + 2 * iterations) * per
    if decided["mode"] == "streaming_scratch":
        from .scratch import Scratch
        from .scratch import sketch as scratch_sketch

        # The long side goes on disk; the operator is turned so that side is its rows.
        tall = operator if rows >= cols else operator.T
        block_rows = max(1, budget.chunk_bytes // max((rank + oversampling) * 8, 1))
        with Scratch(budget.scratch_bytes, budget.scratch_dir) as space:
            sketch = scratch_sketch(tall, rank, oversampling, iterations, budget.seed, space, block_rows)
        budget.scratch_peak = max(budget.scratch_peak, sketch["scratch_peak_bytes"])
    else:
        sketch = randomized_singular_values(operator, rank, oversampling, iterations, budget.seed)
    total = frobenius_sq if frobenius_sq is not None else None
    metrics = spectral_metrics(
        sketch["singular_values"], total or sketch["captured_energy"], False, (rows, cols)
    )
    metrics.update({
        "status": "approximate" if iterations == power_iterations else "partial",
        "method": "randomized range finder with QR, then SVD of the projected matrix"
        + (" (long factor on scratch, orthonormalised by Cholesky QR twice)" if decided["mode"] == "streaming_scratch" else ""),
        "backend": backends.describe(),
        "scratch_peak_bytes": sketch.get("scratch_peak_bytes", 0),
        "plan": decided,
        "settings": {"rank": rank, "oversampling": oversampling, "power_iterations_requested": power_iterations,
                     "power_iterations_done": iterations, "seed": budget.seed, "sketch_size": sketch["sketch_size"]},
        # Energy the sketch did not capture: exact given the Frobenius norm, and a check on the approximation.
        "tail_energy_fraction": None if total is None else max(1.0 - sketch["captured_energy"] / total, 0.0),
        "frobenius_squared": total,
        "note": "Randomized singular values are estimates and never exceed the true ones in aggregate energy."
        + ("" if total is not None else " The Frobenius norm was not supplied, so fractions are of the sketch only."),
    })  # fmt: skip
    return metrics


def product_singular_values(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Nonzero singular values of ``left @ right`` when the inner dimension is small, without forming it.

    With thin QR factorisations ``left = Q_a R_a`` and ``right.T = Q_b R_b`` the
    product is ``Q_a (R_a R_b^T) Q_b^T``, so its singular values are those of the
    small matrix ``R_a R_b^T``.
    """
    _, r_a = np.linalg.qr(np.asarray(left, dtype=np.float64))
    _, r_b = np.linalg.qr(np.asarray(right, dtype=np.float64).T)
    return np.linalg.svd(r_a @ r_b.T, compute_uv=False)


def power_iteration(operator: WeightOperator, iterations: int, seed: int) -> float:
    """An estimate of the largest singular value. It approaches from below: it is not an upper bound."""
    vector = np.random.default_rng(seed).standard_normal((operator.shape[1], 1))
    vector /= np.linalg.norm(vector)
    estimate = 0.0
    for _ in range(iterations):
        image = operator.matmat(vector)
        estimate = float(np.linalg.norm(image))
        if estimate == 0:
            return 0.0
        vector = operator.rmatmat(image / estimate)
        vector /= np.linalg.norm(vector) or 1.0
    return estimate


def spectral_norm_upper_bound(statistics: dict[str, Any]) -> dict[str, Any]:
    """Upper bounds on ``||W||_2`` that hold in real arithmetic: ``||W||_F`` and ``sqrt(||W||_1 ||W||_inf)``."""
    frobenius, one, infinity = statistics.get("frobenius_norm"), statistics.get("induced_1_norm"), statistics.get("induced_inf_norm")  # fmt: skip
    if frobenius is None:
        return {"status": "invalid", "value": None, "explanation": "The tensor has nonfinite values."}
    candidates = {"frobenius": frobenius}
    if one is not None and infinity is not None:
        candidates["sqrt(1-norm * inf-norm)"] = math.sqrt(one * infinity)
    chosen = min(candidates, key=candidates.get)
    return {"status": "ok", "value": candidates[chosen], "which": chosen, "candidates": candidates,
            "rounding": "evaluated in double precision without outward rounding: a numerical evaluation of a valid bound, not a certificate"}  # fmt: skip
