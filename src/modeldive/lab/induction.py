"""An experimental template: do two heads satisfy the static prerequisites of an induction-like pair?

An induction circuit, as described for small attention-only transformers, needs
an earlier head A that attends to the previous position and a later head B
whose keys read what A wrote and whose output copies the token it attends to.
Three of those requirements leave a trace in the weights, and each is measured
here as a number:

P1  A prefers the previous position. With rotary positions the score between a
    query and a key holding the same isotropic vector, at key-minus-query
    offset o, is ``trace(R_o W_K W_Q^T) / sqrt(d)``. P1 holds when that is
    largest at offset -1 within the examined window.
P2  B's keys read A's output: the K-composition ratio exceeds a multiple of
    what unrelated random maps give.
P3  B's output copies: for a majority of sampled source tokens, the token's own
    coefficient is the largest in its column of ``U W_O W_V E``.

Meeting all three is necessary-looking static evidence and nothing more. It
does not show that the model performs induction: attention patterns depend on
inputs, P1 assumes isotropic vectors, and every normalization and layer in
between is left out. Nothing is run to check.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .adapters import Architecture, head_factors, rope_rotation
from .circuits import token_path
from .composition import _norm_through
from .io import TensorStore
from .numerics import Budget
from .schemas import Hypothesis, Label, Status

DEFAULTS = {"composition_multiple": 2.0, "copy_fraction": 0.5}
WINDOW = (-4, -3, -2, -1, 0, 1)


def previous_position_scores(factors: dict[str, np.ndarray], arch: Architecture) -> dict[int, float] | None:
    """``trace(R_o W_K W_Q^T) / sqrt(d)`` for each offset in the window, or ``None`` without a validated rotation."""
    if arch.rope_base is None or "unsupported" in arch.positional or arch.qk_blocker:
        return None
    inner = factors["k"] @ factors["q"].T  # head size x head size
    return {
        o: float(np.trace(rope_rotation(arch.head_dim, arch.rope_base, o) @ inner)) / arch.head_dim**0.5
        for o in WINDOW
    }


def prerequisites(store: TensorStore, arch: Architecture, budget: Budget, layers: range, heads: range,
                  source_ids: list[int], thresholds: dict[str, float] | None = None, max_pairs: int = 64) -> dict[str, Any]:  # fmt: skip
    limits = {**DEFAULTS, **(thresholds or {})}
    layers = [la for la in layers if la in arch.attention_layers]
    pairs = [
        ((la, ha), (lb, hb)) for la in layers for lb in layers if la < lb for ha in heads for hb in heads
    ]
    possible = len(pairs)
    if possible > max_pairs:
        keep = np.random.default_rng(budget.seed).choice(possible, size=max_pairs, replace=False)
        pairs = [pairs[i] for i in sorted(keep.tolist())]
    cache: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    copying: dict[tuple[int, int], float | None] = {}

    def factors(layer: int, head: int) -> dict[str, np.ndarray]:
        if (layer, head) not in cache:
            cache[(layer, head)] = {
                r: op.dense() for r, op in head_factors(store, arch, layer, head, budget).items()
            }
        return cache[(layer, head)]

    def copy_fraction(layer: int, head: int) -> float | None:
        if (layer, head) not in copying:
            scan = token_path(
                store,
                arch,
                layer,
                head,
                source_ids,
                1,
                Budget(budget.memory_gib, budget.scratch_gib, 1, budget.seed),
            )
            copying[(layer, head)] = (
                float(np.mean([s["diagonal_margin"] > 0 for s in scan.value["per_source"]]))
                if scan.status == Status.partial
                else None
            )
        return copying[(layer, head)]

    baseline = arch.d_model**-0.5
    eye = np.eye(arch.head_dim)
    results = []
    for (la, ha), (lb, hb) in pairs:
        a, b = factors(la, ha), factors(lb, hb)
        scores = previous_position_scores(a, arch)
        p1 = None if scores is None else bool(scores[-1] == max(scores.values()) and scores[-1] > 0)
        ov_a, qk_b = _norm_through(a["o"], eye, a["v"]), _norm_through(b["q"].T, eye, b["k"])
        ratio = (
            _norm_through(b["q"].T, b["k"] @ a["o"], a["v"]) / (qk_b * ov_a)
            if qk_b > 0 and ov_a > 0 and not arch.qk_blocker
            else None
        )
        p2 = None if ratio is None else bool(ratio >= limits["composition_multiple"] * baseline)
        share = copy_fraction(lb, hb)
        p3 = None if share is None else bool(share >= limits["copy_fraction"])
        met = {"P1_previous_position": p1, "P2_key_composition": p2, "P3_copying_output": p3}
        measurements = {"offset_scores": scores, "key_composition_ratio": ratio, "random_baseline": baseline,
                        "copy_fraction": share, "sources_sampled": len(source_ids)}  # fmt: skip
        component = f"layer.{la}.head.{ha} -> layer.{lb}.head.{hb}"
        if all(v is True for v in met.values()):
            hypothesis = Hypothesis(
                label=Label.reusable_operation_candidate, rule_id="template.induction_like_static_prerequisites",
                measurements=measurements, thresholds=limits,
                assumptions=["isotropic vectors for the positional score", "bias-free heads", "stored coordinates",
                             f"copying judged on {len(source_ids)} sampled source tokens"],
                applicability="the pair of heads, as weights; not any input",
                counterevidence=["attention patterns depend on inputs and were not computed", "normalization and every layer between are omitted",
                                 "the same three numbers can arise without the pair being used this way"],
                statement=f"{component} meets the three static prerequisites of an induction-like pair. This is not evidence that the model performs induction.",
            )  # fmt: skip
        else:
            failed = [k for k, v in met.items() if v is False] + [
                f"{k} (not determinable)" for k, v in met.items() if v is None
            ]
            hypothesis = Hypothesis(label=Label.unresolved, rule_id="template.induction_like_static_prerequisites",
                                    measurements=measurements, thresholds=limits,
                                    statement=f"{component} does not meet: {', '.join(failed)}.")  # fmt: skip
        results.append(
            {"component": component, "met": met, "measurements": measurements, "hypothesis": hypothesis}
        )
    return {"pairs": results, "coverage": {"pairs_possible": possible, "pairs_examined": len(pairs)}, "thresholds": limits,
            "window": list(WINDOW), "status": "ok" if len(pairs) == possible else "partial"}  # fmt: skip
