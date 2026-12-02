"""A candidate map: every analysable component labelled from its measurements, with the evidence beside it.

This is the laboratory's attempt at the question it exists for. Each attention
head, and each feed-forward neuron, is measured in token coordinates and given
one or more research labels by explicit rules:

association_like_candidate
    The component sends particular tokens to particular other tokens: its map,
    seen between the embedding and the unembedding, is concentrated on a few
    destinations, and those destinations are not the source itself.

reusable_operation_candidate
    The component does the same thing to whatever token it is given. The one
    such operation that can be recognised from weights alone is copying: the
    source token's own coefficient is the largest in its column.

shared_candidate
    Both rules fire.

unresolved
    Neither does. This is the expected label for most components.

The labels are hypotheses about weights. A head's map is taken in isolation,
between embedding and unembedding, leaving out normalization, the attention
pattern and every other layer; a neuron's reading and writing directions are
described separately and its gate is not crossed. Whether a labelled component
actually stores a fact or performs an operation is a question about behaviour,
which this module does not ask. ``research/separation`` asks it.
"""

from __future__ import annotations

import csv
import io
from typing import Any

import numpy as np

from .adapters import Architecture
from .circuits import store_tokens, token_path
from .io import TensorStore
from .numerics import Budget
from .schemas import Hypothesis, Label, Status

# Research settings, all overridable from the experiment file.
DEFAULTS = {
    "copy_fraction": 0.5,  # share of sampled source tokens whose own coefficient is the largest
    # Peak ratio (largest coefficient over the column's root-mean-square) at or above which a map counts as
    # concentrated. A column with no structure gives about sqrt(2 ln vocab), 4.6 for a 50,000-token vocabulary.
    "peak_ratio": 12.0,
    "neuron_peak_ratio": 12.0,  # the same, for one neuron's reading and for its writing direction
}
_MLP = {"read": ("mlp.up_proj.weight", "mlp.gate_proj.weight"), "write": "mlp.down_proj.weight"}


def _label(component: str, copying: bool, concentrated: bool, measurements: dict[str, Any], limits: dict[str, float],
           kind: str) -> list[Hypothesis]:  # fmt: skip
    common = {
        "measurements": measurements, "thresholds": limits,
        "assumptions": ["token coordinates given by the stored embedding and unembedding", "the component is taken in isolation",
                        "thresholds are research settings"],
        "applicability": f"this {kind}, as weights; the sampled tokens only",
    }  # fmt: skip
    found = []
    if copying:
        found.append(Hypothesis(
            label=Label.reusable_operation_candidate, rule_id="map.copying_output",
            counterevidence=["copying in this isolated map does not show the model copies", "normalization and other layers are omitted"],
            statement=f"{component} returns the token it is given for most sampled tokens: a copy, whatever the token.", **common,
        ))  # fmt: skip
    if concentrated and not copying:
        found.append(Hypothesis(
            label=Label.association_like_candidate, rule_id="map.concentrated_non_copy_mapping",
            counterevidence=["a concentrated coefficient is a token piece mapped to a token piece, not a fact",
                             "concentration does not show the mapping is used"],
            statement=f"{component} sends sampled tokens to a few specific other tokens.", **common,
        ))  # fmt: skip
    if copying and concentrated:
        found.append(Hypothesis(label=Label.shared_candidate, rule_id="map.copy_and_concentrated", **common,
                                statement=f"{component} both copies and is concentrated: the two descriptions overlap here."))  # fmt: skip
    return found or [Hypothesis(label=Label.unresolved, rule_id="map.no_rule_met", measurements=measurements, thresholds=limits,
                                statement=f"{component} meets neither rule.")]  # fmt: skip


def heads(store: TensorStore, arch: Architecture, budget: Budget, layers: list[int], head_range: range, source_ids: list[int],
          thresholds: dict[str, float] | None = None) -> list[dict[str, Any]]:  # fmt: skip
    """One row per head: measurements in token coordinates, and the labels the rules give."""
    limits = {**DEFAULTS, **(thresholds or {})}
    rows = []
    for layer in layers:
        for head in head_range:
            scan = token_path(
                store,
                arch,
                layer,
                head,
                source_ids,
                1,
                Budget(budget.memory_gib, budget.scratch_gib, 1, budget.seed),
            )
            component = f"layer.{layer}.attention.head.{head}"
            if scan.status != Status.partial:
                rows.append({"component": component, "status": scan.status.value, "reason": scan.explanation, "labels": ["unresolved"],
                             "hypotheses": [Hypothesis(label=Label.unresolved, rule_id="map.not_analysable", statement=scan.explanation)]})  # fmt: skip
                continue
            per = scan.value["per_source"]
            spreads = [s["destination_spread"] for s in per if s["destination_spread"] is not None]
            peaks = [s["peak_ratio"] for s in per if s["peak_ratio"] is not None]
            measurements = {
                "copy_fraction": float(np.mean([s["diagonal_margin"] > 0 for s in per])),
                "median_destination_spread": float(np.median(spreads)) if spreads else None,
                "median_peak_ratio": float(np.median(peaks)) if peaks else None,
                "structureless_peak_ratio": float((2 * np.log(arch.vocab)) ** 0.5),
                "median_diagonal_margin": float(np.median([s["diagonal_margin"] for s in per])),
                "sources_sampled": len(per),
            }
            copying = measurements["copy_fraction"] >= limits["copy_fraction"]
            concentrated = (
                measurements["median_peak_ratio"] is not None
                and measurements["median_peak_ratio"] >= limits["peak_ratio"]
            )
            hypotheses = _label(component, copying, concentrated, measurements, limits, "head")
            rows.append(
                {
                    "component": component,
                    "status": "ok",
                    **measurements,
                    "labels": [h.label.value for h in hypotheses],
                    "hypotheses": hypotheses,
                }
            )
    return rows


def neurons(store: TensorStore, arch: Architecture, budget: Budget, layers: list[int],
            thresholds: dict[str, float] | None = None) -> dict[str, Any]:  # fmt: skip
    """Each feed-forward neuron's reading and writing directions, seen in token coordinates.

    A neuron reads with one row of the input projection and writes with one
    column of the output projection. Projected through the embedding and the
    unembedding those become two lists of tokens. A neuron that reads few
    tokens and writes few tokens resembles a stored token-to-token link; the
    gate between its reading and its writing is not crossed.
    """
    limits = {**DEFAULTS, **(thresholds or {})}
    prefix = arch.names["q"].split("self_attn")[0]
    if arch.adapter != "llama_dense_decoder" or arch.embedding is None or arch.unembedding is None:
        return {
            "status": "unsupported",
            "explanation": "Feed-forward neurons are mapped for the Llama-style adapter only.",
            "layers": [],
        }
    tokens = store_tokens(store)
    per_layer, table = [], []
    for layer in layers:
        base = prefix.format(layer=layer)
        names = {"up": base + _MLP["read"][0], "write": base + _MLP["write"]}
        if any(n not in store.records for n in names.values()):
            per_layer.append(
                {
                    "layer": layer,
                    "status": "unsupported",
                    "explanation": "the expected feed-forward tensors are not stored",
                }
            )
            continue
        width = store.matrix_shape(names["up"])[0]
        up = store.rows(names["up"], 0, width, "float64")  # neurons x model width
        down = store.rows(names["write"], 0, arch.d_model, "float64")  # model width x neurons
        sums = {k: np.zeros(width) for k in ("read_abs", "read_sq", "write_abs", "write_sq")}
        best = {k: np.full(width, -np.inf) for k in ("read", "write")}
        best_id = {k: np.zeros(width, dtype=np.int64) for k in ("read", "write")}
        # One pass over the vocabulary serves both directions when embedding and unembedding are the same tensor.
        passes = (
            [(arch.unembedding, ("read", "write"))]
            if arch.tied
            else [(arch.embedding, ("read",)), (arch.unembedding, ("write",))]
        )
        for tensor, sides in passes:
            for start, block in store.chunks(tensor, budget.chunk_bytes, "float64"):
                for side in sides:
                    scores = block @ (up.T if side == "read" else down)  # tokens x neurons
                    sums[f"{side}_abs"] += np.abs(scores).sum(axis=0)
                    sums[f"{side}_sq"] += (scores * scores).sum(axis=0)
                    top = np.abs(scores).argmax(axis=0)
                    values = np.abs(scores)[top, np.arange(width)]
                    better = values > best[side]
                    best[side][better], best_id[side][better] = values[better], top[better] + start
        # Peak over root-mean-square of each direction's token scores.
        peak = {side: np.where(sums[f"{side}_sq"] > 0, best[side] / np.sqrt(np.maximum(sums[f"{side}_sq"], 1e-300) / arch.vocab), np.nan)
                for side in ("read", "write")}  # fmt: skip
        linked = (peak["read"] >= limits["neuron_peak_ratio"]) & (
            peak["write"] >= limits["neuron_peak_ratio"]
        )
        piece = lambda i: tokens[i] if tokens and i < len(tokens) else str(i)  # noqa: E731
        for n in range(width):
            table.append([layer, n, f"{peak['read'][n]:.3f}", f"{peak['write'][n]:.3f}", int(best_id["read"][n]), piece(int(best_id["read"][n])),
                          int(best_id["write"][n]), piece(int(best_id["write"][n])),
                          "association_like_candidate" if linked[n] else "unresolved"])  # fmt: skip
        order = np.argsort(-np.minimum(peak["read"], peak["write"]))[:8]
        per_layer.append({
            "layer": layer, "status": "ok", "neurons": int(width), "association_like_candidates": int(linked.sum()),
            "share": float(linked.mean()), "median_read_peak_ratio": float(np.nanmedian(peak["read"])),
            "median_write_peak_ratio": float(np.nanmedian(peak["write"])),
            "structureless_peak_ratio": float((2 * np.log(arch.vocab)) ** 0.5),
            "most_concentrated": [{"neuron": int(n), "reads": piece(int(best_id["read"][n])), "writes": piece(int(best_id["write"][n])),
                                   "read_peak_ratio": float(peak["read"][n]), "write_peak_ratio": float(peak["write"][n])} for n in order],
        })  # fmt: skip
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "layer",
            "neuron",
            "read_peak_ratio",
            "write_peak_ratio",
            "top_read_id",
            "top_read_piece",
            "top_write_id",
            "top_write_piece",
            "label",
        ]
    )
    writer.writerows(table)
    return {
        "status": "ok", "layers": per_layer, "csv": buffer.getvalue(), "thresholds": limits,
        "rule": "map.neuron_token_to_token: both the reading and the writing direction have one token far above the rest",
        "omitted_operations": ["the neuron's gate, between its reading and its writing", "normalization before the block and before the unembedding",
                               "contextual residual states: a neuron reads the residual stream, not raw token embeddings"],
    }  # fmt: skip


def summarise(head_rows: list[dict[str, Any]], neuron_map: dict[str, Any]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for row in head_rows:
        for label in row["labels"]:
            counts[label] = counts.get(label, 0) + 1
    done = [layer for layer in neuron_map.get("layers", []) if layer.get("status") == "ok"]
    return {
        "heads": {"examined": len(head_rows), "by_label": counts},
        "neurons": {"examined": sum(layer["neurons"] for layer in done),
                    "association_like_candidates": sum(layer["association_like_candidates"] for layer in done)},
        "reading": "Counts of components meeting each rule in the sampled coordinates. They are not shares of the model's "
        "'knowledge' or 'intelligence', and labels can overlap.",
    }  # fmt: skip
