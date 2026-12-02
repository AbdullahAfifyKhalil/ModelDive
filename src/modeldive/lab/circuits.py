"""Connected-weight circuits: products of the weights that are wired together in an attention head.

For a bias-free head with compatible coordinates, in column-vector notation,

    QK = W_Q^T W_K      a bilinear form: how a query-side vector is matched against a key-side vector
    OV = W_O W_V        a linear map: what is written when a position is attended to

Both are products of stored matrices. Neither is an observed attention
pattern, and nothing here evaluates the model on anything.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .adapters import Architecture, head_factors, rope_rotation
from .io import TensorStore
from .numerics import Budget, product_singular_values, spectral_metrics
from .schemas import Evidence, EvidenceLevel, Status, unsupported


def _id(layer: int, head: int, part: str) -> str:
    return f"layer.{layer}.attention.head.{head}.{part}"


def _blocked(arch: Architecture, what: str) -> str | None:
    """Why a bias-free product expression does not describe this checkpoint, if it does not."""
    for feature in arch.unsupported:
        if "biases are stored" in feature or (what == "rope" and "rope_scaling" in feature):
            return feature
    # A normalization or gate inside the head: the product that would cross it is not the head's map.
    if what in ("qk", "rope"):
        return arch.qk_blocker
    return arch.ov_blocker if what == "ov" else None


def head_spectra(store: TensorStore, arch: Architecture, layer: int, head: int, budget: Budget,
                 offsets: tuple[int, ...] = ()) -> list[Evidence]:  # fmt: skip
    """Singular spectra of one head's QK and OV, computed from the head-sized factors.

    Both products have an inner dimension equal to the head size, so their
    nonzero singular values come from a small matrix via two thin QR
    factorisations; the model-width-squared product is never formed.
    """
    reasons = {part: _blocked(arch, part) for part in ("qk", "ov")}
    if all(reasons.values()):
        return [unsupported(_id(layer, head, part), "spectrum", reasons[part]) for part in ("qk", "ov")]
    f = {role: op.dense() for role, op in head_factors(store, arch, layer, head, budget).items()}
    budget.passes_used += 0  # four head-sized slices: far below one pass over a tensor
    common = {
        "evidence_level": EvidenceLevel.numerical_measurement,
        "assumptions": ["bias-free attention", "column-vector convention with stored [outputs, inputs] weights",
                        f"head layout verified by the {arch.adapter} adapter"],
        "coverage": {"layer": layer, "head": head, "spectrum": "all nonzero singular values"},
        "numerical_error": {"certified": False, "details": "thin QR then SVD in double precision"},
        "adapter_revision": arch.revision,
    }  # fmt: skip
    out = []
    scale = arch.head_dim**-0.5
    for part, left, right, note, omitted in (
        ("qk", f["q"].T, f["k"], "W_Q^T W_K", ["softmax over positions", "normalization of the residual stream", "positional rotation (see the rope entries)"]),
        ("ov", f["o"], f["v"], "W_O W_V", ["which positions are attended to", "normalization of the residual stream"]),
    ):  # fmt: skip
        if reasons[part]:
            out.append(unsupported(_id(layer, head, part), "spectrum", reasons[part]))
            continue
        values = product_singular_values(left, right)
        total = float((values**2).sum())
        metrics = spectral_metrics(values, total, True, (arch.d_model, arch.d_model))
        out.append(Evidence(
            component_id=_id(layer, head, part), metric_name="spectrum",
            status=Status.ok if metrics["status"] == "ok" else Status.undefined, value=metrics,
            units="singular values of a product of stored weights", method=f"thin-QR product spectrum of {note}",
            scope=f"one head; rank at most the head size {arch.head_dim}", omitted_operations=omitted, **common,
        ))  # fmt: skip
    if offsets:
        if arch.rope_base is None or _blocked(arch, "rope"):
            out.append(unsupported(_id(layer, head, "qk"), "rope_spectrum", _blocked(arch, "rope") or f"positional encoding is {arch.positional!r}, with no validated rotation"))  # fmt: skip
        else:
            by_offset = {}
            for offset in offsets:
                rotated = rope_rotation(arch.head_dim, arch.rope_base, offset) @ f["k"]
                values = product_singular_values(f["q"].T, rotated) * scale
                by_offset[str(offset)] = {
                    "sigma_max": float(values[0]),
                    "frobenius": float(np.sqrt((values**2).sum())),
                }
            out.append(Evidence(
                component_id=_id(layer, head, "qk"), metric_name="rope_spectrum", status=Status.ok, value=by_offset,
                units="singular values of W_Q^T R_p^T R_q W_K / sqrt(d_head)", method="thin-QR product spectrum with a rotation inserted",
                scope="declared key-minus-query position offsets only",
                omitted_operations=["softmax over positions", "normalization of the residual stream"],
                explanation="The rotation sits between the query and key factors, so it changes which directions match and "
                "how strongly: the spectrum generally depends on the offset. At offset 0 it is the plain QK form, scaled.",
                **{**common, "coverage": {"layer": layer, "head": head, "offsets": list(offsets)}},
            ))  # fmt: skip
    return out


def token_path(store: TensorStore, arch: Architecture, layer: int, head: int, source_ids: list[int], top_k: int,
               budget: Budget) -> Evidence:  # fmt: skip
    """Columns of ``T = U W_O W_V E`` for chosen source tokens, scanned over every destination token.

    ``T[i, j]`` is the coefficient of the isolated path from source token j,
    through this head's OV map, to output coordinate i. It is a product of four
    stored matrices. For anything but the attention-only reference model it
    leaves out normalization, the attention pattern, every other layer and the
    feed-forward blocks, so it is named a proxy and is not a prediction.
    """
    component = _id(layer, head, "ov")
    metric = (
        "token_path"
        if arch.adapter == "attention_only_reference"
        else "embedding_unembedding_projection_proxy"
    )
    reason = _blocked(arch, "ov")
    if reason or arch.embedding is None or arch.unembedding is None:
        return unsupported(component, metric, reason or "no embedding or unembedding matrix is identified")
    bad = [j for j in source_ids if not 0 <= j < arch.vocab]
    if bad or not source_ids:
        return Evidence(component_id=component, metric_name=metric, status=Status.invalid,
                        explanation=f"Source token ids must lie in [0, {arch.vocab}); got {bad[:5] or 'none'}.")  # fmt: skip
    f = head_factors(store, arch, layer, head, budget)
    # E restricted to the chosen sources: model width x sources.
    if arch.embedding_is_token_by_model:
        chosen = np.vstack([store.rows(arch.embedding, j, j + 1, "float64") for j in source_ids]).T
    else:
        chosen = np.hstack(
            [store.rows(arch.embedding, 0, arch.d_model, "float64")[:, [j]] for j in source_ids]
        )
    written = f["o"].matmat(f["v"].matmat(chosen))  # W_O W_V E[:, sources]: model width x sources
    budget.spend_pass("the scan of the unembedding")
    count, keep = len(source_ids), min(top_k, arch.vocab)
    diagonal = np.full(count, np.nan)
    best_other = np.full(count, -np.inf)
    absolute = np.zeros(count)
    squares = np.zeros(count)
    top_values = np.full((keep, count), -np.inf)
    top_ids = np.zeros((keep, count), dtype=np.int64)
    low_values = np.full((keep, count), np.inf)
    low_ids = np.zeros((keep, count), dtype=np.int64)
    columns = np.arange(count)
    for start, block in store.chunks(arch.unembedding, budget.chunk_bytes, "float64"):
        scores = block @ written  # destinations in this block x sources
        ids = np.arange(start, start + scores.shape[0])
        absolute += np.abs(scores).sum(axis=0)
        squares += (scores * scores).sum(axis=0)
        others = scores.copy()
        for column, source in enumerate(source_ids):
            if start <= source < start + scores.shape[0]:
                diagonal[column] = scores[source - start, column]
                others[source - start, column] = -np.inf
        best_other = np.maximum(best_other, others.max(axis=0))
        for values, kept_ids, sign in ((top_values, top_ids, -1), (low_values, low_ids, 1)):
            merged = np.vstack([values, scores])
            merged_ids = np.concatenate([kept_ids, np.broadcast_to(ids[:, None], scores.shape)])
            order = np.argsort(sign * merged, axis=0)[:keep]
            values[:] = merged[order, columns]
            kept_ids[:] = merged_ids[order, columns]
    tokens = store_tokens(store)

    def named(i: int) -> dict[str, Any]:
        return {"id": int(i), "piece": tokens[i] if tokens and i < len(tokens) else None}

    per_source = []
    for column, source in enumerate(source_ids):
        top_abs = np.sort(np.abs(np.concatenate([top_values[:, column], low_values[:, column]])))[::-1][:keep]
        per_source.append({
            "source": named(source),
            "diagonal": float(diagonal[column]),
            # Positive: this token's own coefficient is the largest in its column. A statement about one column only.
            "diagonal_margin": float(diagonal[column] - best_other[column]),
            "highest": [{**named(i), "coefficient": float(v)} for v, i in zip(top_values[:, column], top_ids[:, column])],
            "lowest": [{**named(i), "coefficient": float(v)} for v, i in zip(low_values[:, column], low_ids[:, column])],
            "top_k_share_of_absolute": float(top_abs.sum() / absolute[column]) if absolute[column] > 0 else None,
            # (sum |t|)^2 / sum t^2 over destinations, as a share of the vocabulary: near 0.64 for a column with
            # no structure, near 0 when a few destination tokens carry it.
            "destination_spread": float(absolute[column] ** 2 / squares[column] / arch.vocab) if squares[column] > 0 else None,
            # Largest coefficient over the root-mean-square of the column: about sqrt(2 ln vocab) for a column
            # with no structure, much larger when one destination stands far above the rest.
            "peak_ratio": float(max(abs(top_values[0, column]), abs(low_values[0, column])) / (squares[column] / arch.vocab) ** 0.5)
            if squares[column] > 0 else None,
        })  # fmt: skip
    return Evidence(
        component_id=component, metric_name=metric, status=Status.partial, value={"per_source": per_source},
        units="isolated coefficient units", evidence_level=EvidenceLevel.numerical_measurement,
        method="streamed_destination_scan", scope=f"{count} selected source token ids, full destination vocabulary",
        assumptions=["declared embedding and unembedding coordinates", "bias-free head"],
        coverage={"source_ids": source_ids, "destination_scan": "complete", "top_k": keep, "ordering": "exact within the scan",
                  "sources_covered": f"{count} of {arch.vocab}"},
        numerical_error={"certified": False, "details": "double-precision products of promoted weights"},
        omitted_operations=[] if arch.adapter == "attention_only_reference" else list(arch.barriers),
        explanation="Token pieces label rows and columns of the weights; they are fragments of text, not facts. "
        "The result covers the selected source tokens only and is not a map of the model.",
        adapter_revision=arch.revision,
    )  # fmt: skip


def store_tokens(store: TensorStore) -> list[str] | None:
    """Vocabulary entries, read as data, used only to label rows. No text is ever tokenised and run."""
    from modeldive.core.tokens import load_tokens, readable

    try:
        tokens = load_tokens(store.root)
    except (OSError, ValueError):
        return None
    return [readable(t) for t in tokens] if tokens else None
