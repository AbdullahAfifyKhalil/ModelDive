"""Mechanism templates: declared mathematical patterns a matrix can be compared with.

A template is a pattern with a basis and a domain, written down in advance. It
is not a learned classifier. A good fit means the matrix resembles the pattern
in those coordinates; it does not show that a model uses it as an algorithm.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .schemas import Hypothesis, Label

# Research settings. A fit below ``residual`` is reported as a candidate; nothing about these values is canonical.
DEFAULT_THRESHOLDS = {"residual": 0.05, "concentration": 0.9}


def relative_residual(
    matrix: np.ndarray, target: np.ndarray, basis: np.ndarray | None = None
) -> dict[str, Any]:
    """``||M P - A||_F / ||A||_F`` for a declared basis P and intended map A.

    A zero target is handled on its own: dividing by a tiny epsilon would hide it.
    """
    matrix, target = np.asarray(matrix, dtype=np.float64), np.asarray(target, dtype=np.float64)
    image = matrix if basis is None else matrix @ np.asarray(basis, dtype=np.float64)
    if image.shape != target.shape:
        return {
            "status": "invalid",
            "value": None,
            "explanation": f"shapes {image.shape} and {target.shape} differ",
        }
    size = float(np.linalg.norm(target))
    if size == 0.0:
        return {"status": "undefined", "value": None, "absolute_residual": float(np.linalg.norm(image)),
                "explanation": "The intended map is zero, so a relative residual does not exist; the absolute one is given."}  # fmt: skip
    return {"status": "ok", "value": float(np.linalg.norm(image - target)) / size}


def _best_scale(matrix: np.ndarray, pattern: np.ndarray) -> float:
    denominator = float((pattern * pattern).sum())
    return float((matrix * pattern).sum()) / denominator if denominator else 0.0


def fit(matrix: np.ndarray, thresholds: dict[str, float] | None = None) -> list[dict[str, Any]]:
    """Compare a small square or rectangular matrix, in its own coordinates, with each built-in template."""
    limits = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    m = np.asarray(matrix, dtype=np.float64)
    rows, cols = m.shape
    norm = float(np.linalg.norm(m))
    results: list[dict[str, Any]] = []
    if norm == 0.0:
        return [{"template": "any", "status": "undefined", "explanation": "The matrix is zero."}]

    def add(name: str, pattern: np.ndarray | None, domain: str, **more: Any) -> None:
        if pattern is None:
            results.append({"template": name, "status": "not_applicable", "domain": domain, **more})
            return
        residual = float(np.linalg.norm(m - pattern)) / norm
        results.append({"template": name, "status": "ok", "relative_residual": residual, "matches": residual <= limits["residual"],
                        "domain": domain, "basis": "the matrix's own stored coordinates", **more})  # fmt: skip

    square = rows == cols
    eye = np.eye(rows) if square else None
    add("identity", eye, "all vectors of the space")
    scale = _best_scale(m, eye) if square else 0.0
    add("scaled_identity", scale * eye if square else None, "all vectors of the space", scale=scale)
    # Permutation: the largest entry in every column, kept only if those choices use each row once.
    if square:
        picks = np.abs(m).argmax(axis=0)
        if len(set(picks.tolist())) == rows:
            pattern = np.zeros_like(m)
            pattern[picks, np.arange(cols)] = 1.0
            factor = _best_scale(m, pattern)
            add(
                "permutation",
                factor * pattern,
                "basis vectors of the stored coordinates",
                scale=factor,
                mapping=picks.tolist(),
            )
        else:
            add(
                "permutation",
                None,
                "basis vectors of the stored coordinates",
                explanation="two columns share their largest row",
            )
        symmetric = float(np.linalg.norm(m - m.T)) / norm
        idempotent = float(np.linalg.norm(m @ m - m)) / norm
        results.append({"template": "projection", "status": "ok", "relative_residual": max(symmetric, idempotent),
                        "matches": max(symmetric, idempotent) <= limits["residual"], "domain": "all vectors of the space",
                        "asymmetry": symmetric, "idempotence_residual": idempotent, "basis": "the matrix's own stored coordinates"})  # fmt: skip
    # Sparse association: one dominant entry per column carrying most of the column's energy.
    energy = m * m
    column_energy = energy.sum(axis=0)
    live = column_energy > 0
    share = float((energy.max(axis=0)[live] / column_energy[live]).mean()) if live.any() else 0.0
    results.append({"template": "sparse_association", "status": "ok", "column_peak_energy_share": share,
                    "matches": share >= limits["concentration"], "domain": "basis vectors of the stored coordinates",
                    "mapping": np.abs(m).argmax(axis=0).tolist() if cols <= 256 else None,
                    "basis": "the matrix's own stored coordinates"})  # fmt: skip
    # Block separation: the best split of the coordinates into two groups with nothing between them.
    if square and rows >= 2:
        coupling = np.abs(m) + np.abs(m.T)
        best = min((float(np.linalg.norm(m[:k, k:]) ** 2 + np.linalg.norm(m[k:, :k]) ** 2) ** 0.5 / norm, k) for k in range(1, rows))  # fmt: skip
        results.append({"template": "block_separated", "status": "ok", "relative_residual": best[0], "split_at": best[1],
                        "matches": best[0] <= limits["residual"], "domain": "the two coordinate groups, in stored order",
                        "basis": "the matrix's own stored coordinates",
                        "note": "only contiguous splits in stored order are tried" if coupling.size else ""})  # fmt: skip
    return results


def candidates(
    component: str, fits: list[dict[str, Any]], thresholds: dict[str, float] | None = None
) -> list[Hypothesis]:
    """Turn template fits into labelled hypotheses, each tied to its rule, numbers and caveats."""
    limits = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    matched = {f["template"]: f for f in fits if f.get("matches")}
    out: list[Hypothesis] = []
    operation = next(
        (t for t in ("identity", "scaled_identity", "permutation", "projection") if t in matched), None
    )
    if operation:
        f = matched[operation]
        out.append(Hypothesis(
            label=Label.reusable_operation_candidate, rule_id=f"template.{operation}",
            measurements={k: v for k, v in f.items() if k not in ("template", "matches", "status")},
            thresholds={"residual": limits["residual"]},
            assumptions=["the comparison is made in the stored coordinates", "no intervening normalization or gate is accounted for"],
            applicability=f["domain"],
            counterevidence=["a change of basis that preserves the function can destroy or create this resemblance"],
            statement=f"In its stored coordinates {component} is numerically close to a {operation.replace('_', ' ')}.",
        ))  # fmt: skip
    if "sparse_association" in matched and operation not in ("identity", "scaled_identity"):
        f = matched["sparse_association"]
        out.append(Hypothesis(
            label=Label.association_like_candidate, rule_id="template.sparse_association",
            measurements={"column_peak_energy_share": f["column_peak_energy_share"], "mapping": f.get("mapping")},
            thresholds={"concentration": limits["concentration"]},
            assumptions=["the comparison is made in the stored coordinates"], applicability=f["domain"],
            counterevidence=["concentration of energy does not show the mapping is used, or what it means"],
            statement=f"Each input coordinate of {component} is sent mostly to one output coordinate.",
        ))  # fmt: skip
    if len(out) > 1:
        out.append(Hypothesis(label=Label.shared_candidate, rule_id="template.overlap",
                              measurements={"rules": [h.rule_id for h in out]},
                              statement=f"More than one template describes {component}."))  # fmt: skip
    return out or [Hypothesis(label=Label.unresolved, rule_id="template.none",
                              measurements={"best_residual": min((f.get("relative_residual", 1.0) for f in fits), default=None)},
                              statement=f"No template describes {component} within the configured tolerance.")]  # fmt: skip
