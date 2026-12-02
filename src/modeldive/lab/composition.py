"""Static composition: how compatible the output of one head is with the input of a later one.

    composition_ratio(A, B) = ||M_B M_A||_F / (||M_B||_F ||M_A||_F)

It is geometry: how much of what head A can write lies where head B reads. It
is not causal importance, not observed communication between heads, and not
evidence that removing either is safe. Everything between the two heads
(normalization, other layers, the attention pattern) is left out and listed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .adapters import Architecture, head_factors
from .io import TensorStore
from .numerics import Budget

KINDS = {
    "ov_to_ov": "what A writes, read by B's value path (V-composition): OV_B OV_A",
    "ov_to_key": "what A writes, read by B's keys (K-composition): QK_B OV_A",
    "ov_to_query": "what A writes, read by B's queries (Q-composition): QK_B^T OV_A",
}


def _require_ov(arch: Architecture) -> None:
    from .safety import LabError

    blocked = arch.ov_blocker or next((f for f in arch.unsupported if "biases are stored" in f), None)
    if blocked:
        raise LabError(
            f"Composition is built on OV = W_O W_V, which does not describe this architecture: {blocked}",
            "unsupported",
        )


def _norm_through(left: np.ndarray, middle: np.ndarray, right: np.ndarray) -> float:
    """``||left @ middle @ right||_F`` with small ``middle``, using the triangular factors of the outer two."""
    _, r_left = np.linalg.qr(left)
    _, r_right = np.linalg.qr(right.T)
    return float(np.linalg.norm(r_left @ middle @ r_right.T))


def ratios(store: TensorStore, arch: Architecture, budget: Budget, layers: range, heads: range, max_pairs: int = 256) -> dict[str, Any]:  # fmt: skip
    """Composition ratios between heads in earlier and later selected layers, within a cap on pairs."""
    _require_ov(arch)
    layers = [la for la in layers if la in arch.attention_layers]
    pairs = [
        ((la, ha), (lb, hb)) for la in layers for lb in layers if la < lb for ha in heads for hb in heads
    ]
    total = len(pairs)
    if total > max_pairs:
        # No cheap screen is trusted to rank pairs, so a seeded random sample is examined and the rest is unexamined.
        chosen = np.random.default_rng(budget.seed).choice(total, size=max_pairs, replace=False)
        pairs = [pairs[i] for i in sorted(chosen.tolist())]
    cache: dict[tuple[int, int], dict[str, np.ndarray]] = {}

    def factors(layer: int, head: int) -> dict[str, np.ndarray]:
        if (layer, head) not in cache:
            cache[(layer, head)] = {
                r: op.dense() for r, op in head_factors(store, arch, layer, head, budget).items()
            }
        return cache[(layer, head)]

    edges = []
    for (la, ha), (lb, hb) in pairs:
        a, b = factors(la, ha), factors(lb, hb)
        ov_a = _norm_through(a["o"], np.eye(arch.head_dim), a["v"])
        ov_b = _norm_through(b["o"], np.eye(arch.head_dim), b["v"])
        qk_b = _norm_through(b["q"].T, np.eye(arch.head_dim), b["k"])
        products = {
            "ov_to_ov": (_norm_through(b["o"], b["v"] @ a["o"], a["v"]), ov_b),
            "ov_to_key": (_norm_through(b["q"].T, b["k"] @ a["o"], a["v"]), qk_b),
            "ov_to_query": (_norm_through(b["k"].T, b["q"] @ a["o"], a["v"]), qk_b),
        }
        edge: dict[str, Any] = {"from": f"layer.{la}.head.{ha}", "to": f"layer.{lb}.head.{hb}"}
        for kind, (numerator, other) in products.items():
            # Undefined, not zero, when either map is zero.
            # Absent where the architecture blocks the form the kind is built on.
            blocked = arch.qk_blocker if kind != "ov_to_ov" else None
            edge[kind] = None if blocked else numerator / (other * ov_a) if other > 0 and ov_a > 0 else None
        edges.append(edge)
    return {
        "status": "ok" if len(pairs) == total else "partial", "edges": edges, "kinds": KINDS,
        "declined_kinds": {"ov_to_key": arch.qk_blocker, "ov_to_query": arch.qk_blocker} if arch.qk_blocker else {},
        "coverage": {"pairs_possible": total, "pairs_examined": len(pairs),
                     "selection": "all" if len(pairs) == total else f"seeded random sample (seed {budget.seed})"},
        "baseline_note": "Two unrelated random maps of these shapes already give a ratio near 1/sqrt(model width); "
        "compare with that, not with zero.",
        "random_baseline": arch.d_model**-0.5,
        "omitted_operations": list(arch.barriers) + ["every layer between the two heads", "paths through more than two heads"],
    }  # fmt: skip


def paths(store: TensorStore, arch: Architecture, budget: Budget, layers: range, heads: range, length: int = 3,
          max_paths: int = 256) -> dict[str, Any]:  # fmt: skip
    """Composition along chains of ``length`` heads in strictly later layers: ``OV_n ... OV_2 OV_1``.

    The ratio is the norm of the chained map over the product of the norms of
    its links. Each link is kept as its head-sized factors, so a chain of any
    length costs only head-sized products.
    """
    from itertools import combinations, product

    if length < 2:
        raise ValueError("a path has at least two heads")
    _require_ov(arch)
    layers = [la for la in layers if la in arch.attention_layers]
    chains = [
        tuple(zip(chosen, picks))
        for chosen in combinations(layers, length)
        for picks in product(heads, repeat=length)
    ]
    possible = len(chains)
    if possible > max_paths:
        keep = np.random.default_rng(budget.seed).choice(possible, size=max_paths, replace=False)
        chains = [chains[i] for i in sorted(keep.tolist())]
    cache: dict[tuple[int, int], dict[str, np.ndarray]] = {}

    def factors(layer: int, head: int) -> dict[str, np.ndarray]:
        if (layer, head) not in cache:
            cache[(layer, head)] = {
                r: op.dense() for r, op in head_factors(store, arch, layer, head, budget).items()
            }
        return cache[(layer, head)]

    eye = np.eye(arch.head_dim)
    found = []
    for chain in chains:
        links = [factors(layer, head) for layer, head in chain]
        middle = eye
        for earlier, later in zip(links, links[1:]):
            middle = (later["v"] @ earlier["o"]) @ middle
        whole = _norm_through(links[-1]["o"], middle, links[0]["v"])
        each = [_norm_through(f["o"], eye, f["v"]) for f in links]
        denominator = float(np.prod(each))
        found.append(
            {
                "path": [f"layer.{la}.head.{h}" for la, h in chain],
                "ratio": whole / denominator if denominator > 0 else None,
            }
        )
    return {
        "status": "ok" if len(chains) == possible else "partial", "length": length, "paths": found,
        "coverage": {"paths_possible": possible, "paths_examined": len(chains),
                     "selection": "all" if len(chains) == possible else f"seeded random sample (seed {budget.seed})"},
        "random_baseline": arch.d_model ** (-(length - 1) / 2),
        "baseline_note": "Unrelated random maps of these shapes give about d_model^(-(length-1)/2).",
        "omitted_operations": list(arch.barriers) + ["every layer between the heads", "all other paths between the same heads"],
    }  # fmt: skip
