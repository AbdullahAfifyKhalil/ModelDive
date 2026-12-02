"""Scratch-backed factors: sketching a matrix whose sketch is itself too large for memory.

When one side of a matrix is so long that even ``side x sketch`` doubles do not
fit the memory budget, that factor is kept in a file under the scratch budget
and worked on a block of rows at a time. Orthonormalising it out of core uses
Cholesky QR applied twice: the small Gram matrix ``Y^T Y`` is accumulated in
blocks, factorised, and its triangular factor divided out block by block.
Doing it twice restores the orthogonality a single pass loses.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .safety import LabError


class Scratch:
    """Temporary arrays on disk, counted against a budget and removed on close."""

    def __init__(self, budget_bytes: int, directory: str | Path | None = None):
        self.budget_bytes, self.used = int(budget_bytes), 0
        self.directory = Path(tempfile.mkdtemp(prefix="llm-diving-scratch-", dir=directory))
        self.peak = 0
        self._count = 0

    def array(self, shape: tuple[int, int]) -> np.memmap:
        need = int(shape[0]) * int(shape[1]) * 8
        if self.used + need > self.budget_bytes:
            raise LabError(
                f"A scratch array of {need:,} bytes would exceed the scratch budget ({self.budget_bytes:,} bytes, "
                f"{self.used:,} in use).",
                "resource_limit",
            )
        self._count += 1
        self.used += need
        self.peak = max(self.peak, self.used)
        return np.memmap(
            self.directory / f"factor-{self._count}.f64", dtype=np.float64, mode="w+", shape=shape
        )

    def close(self) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)

    def __enter__(self) -> Scratch:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _orthonormalise(factor: np.ndarray, block: int) -> None:
    """Make the columns of an on-disk factor orthonormal, in place, a block of rows at a time."""
    for _ in range(2):  # Cholesky QR twice
        gram = np.zeros((factor.shape[1], factor.shape[1]))
        for start in range(0, factor.shape[0], block):
            piece = np.asarray(factor[start : start + block])
            gram += piece.T @ piece
        try:
            upper = np.linalg.cholesky(gram).T
        except np.linalg.LinAlgError:
            # Numerically rank-deficient sketch: a small shift keeps the factorisation defined.
            shift = np.finfo(np.float64).eps * float(np.trace(gram)) * factor.shape[1]
            upper = np.linalg.cholesky(gram + shift * np.eye(gram.shape[0])).T
        inverse = np.linalg.inv(upper)
        for start in range(0, factor.shape[0], block):
            factor[start : start + block] = np.asarray(factor[start : start + block]) @ inverse


def sketch(operator: Any, rank: int, oversampling: int, power_iterations: int, seed: int, scratch: Scratch,
           block_rows: int) -> dict[str, Any]:  # fmt: skip
    """Leading singular values with the long factor on disk. ``operator`` must have at least as many rows as columns."""
    rows, cols = operator.shape
    size = min(rank + oversampling, rows, cols)
    probes = np.random.default_rng(seed).standard_normal((cols, size))
    basis = scratch.array((rows, size))
    operator.matmat_into(probes, basis)
    _orthonormalise(basis, block_rows)
    for _ in range(power_iterations):
        other, _ = np.linalg.qr(operator.rmatmat(basis))
        operator.matmat_into(other, basis)
        _orthonormalise(basis, block_rows)
    small = operator.rmatmat(basis).T
    values = np.linalg.svd(small, compute_uv=False)
    return {"singular_values": values[: min(rank, values.size)], "captured_energy": float((small**2).sum()),
            "sketch_size": int(size), "products": 2 + 2 * power_iterations, "scratch_peak_bytes": scratch.peak}  # fmt: skip
