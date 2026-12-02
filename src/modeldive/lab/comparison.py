"""Comparing two local checkpoints without running either.

A coordinatewise difference means something only if the two checkpoints share
a parameter basis: the same architecture, the same tensor layout, the same
vocabulary order, and no hidden permutation between them. Matching names do
not establish that. So alignment is checked and stated, and where it is not
verified the result is a raw difference that carries no interpretation.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .io import TensorStore
from .numerics import Budget
from .safety import LabError

_STRUCTURAL = ("model_type", "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
               "intermediate_size", "vocab_size", "d_model", "layers", "heads", "d_head", "vocab")  # fmt: skip


def _file_hash(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def alignment(base: TensorStore, variant: TensorStore, provenance: dict[str, Any] | None) -> dict[str, Any]:
    """Whether the two checkpoints can be compared coordinate by coordinate, and on what grounds."""
    provenance = provenance or {}
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool | None, detail: str) -> None:
        checks.append({"check": name, "result": "verified" if passed else "failed" if passed is False else "unverified", "detail": detail})  # fmt: skip

    floating = lambda s: {n: r for n, r in s.records.items() if r.floating and not r.quantization_suspected}  # noqa: E731
    a, b = floating(base), floating(variant)
    shared = sorted(set(a) & set(b))
    mismatched = [n for n in shared if a[n].shape != b[n].shape]
    check("tensor names", set(a) == set(b), f"{len(shared)} shared, {len(set(a) - set(b))} only in the base, {len(set(b) - set(a))} only in the variant")  # fmt: skip
    check("tensor shapes", not mismatched, f"{len(mismatched)} shared tensors differ in shape" + (f", e.g. {mismatched[0]}" if mismatched else ""))  # fmt: skip
    differing = [k for k in _STRUCTURAL if base.config.get(k) != variant.config.get(k)]
    check("configuration", (not differing) if base.config and variant.config else None,
          f"differs in {differing}" if differing else "structural settings agree" if base.config else "no configuration to compare")  # fmt: skip
    tokenizers = [_file_hash(s.root / "tokenizer.json") for s in (base, variant)]
    if all(tokenizers):
        check("vocabulary order", tokenizers[0] == tokenizers[1], "tokenizer files are identical" if tokenizers[0] == tokenizers[1] else "tokenizer files differ")  # fmt: skip
    else:
        check(
            "vocabulary order",
            None,
            "no tokenizer files to compare; taken from the provenance manifest if it asserts one",
        )
    common = provenance.get("common_base")
    check(
        "common origin",
        None,
        f"asserted by the user: {common}" if common else "nothing is known about how the two are related",
    )
    check("hidden-unit permutation", None,
          "none declared" if not provenance.get("known_permutations")
          else f"{len(provenance['known_permutations'])} declared by the user and applied to the variant; not verified from the weights")  # fmt: skip

    failed = [c for c in checks if c["result"] == "failed"]
    asserted = bool(common) and (all(tokenizers) and tokenizers[0] == tokenizers[1] or provenance.get("vocabulary_mapping") == "identical")  # fmt: skip
    if mismatched or not shared:
        status = "rejected"
    elif failed:
        status = "alignment_unverified"
    else:
        status = "aligned_by_assertion" if asserted else "alignment_unverified"
    if (
        status != "rejected"
        and status != "aligned_by_assertion"
        and not provenance.get("allow_raw_difference", True)
    ):
        status = "rejected"
    return {
        "status": status, "checks": checks, "shared_tensors": shared, "mismatched": mismatched,
        "claims": provenance.get("claims", []),
        "note": {
            "rejected": "The checkpoints cannot be compared coordinate by coordinate.",
            "alignment_unverified": "A raw coordinatewise difference is computed. It carries no interpretation: nothing "
            "establishes that coordinate i means the same thing in both checkpoints.",
            "aligned_by_assertion": "Alignment rests on the user's statement of a common origin and on matching structure. "
            "A hidden permutation of units between the two cannot be excluded from weights alone.",
        }[status],
    }  # fmt: skip


def permutations(provenance: dict[str, Any] | None, store: TensorStore) -> dict[str, dict[str, np.ndarray]]:
    """Declared reorderings of the variant's units, per tensor, validated against the shapes they act on.

    A declaration is ``{"order": [...], "rows_of": [names], "cols_of": [names]}``:
    unit ``i`` of the base is unit ``order[i]`` of the variant. Rows of the
    ``rows_of`` tensors and columns of the ``cols_of`` tensors are reordered so
    that the variant is expressed in the base's coordinates.
    """
    found: dict[str, dict[str, np.ndarray]] = {}
    for index, item in enumerate((provenance or {}).get("known_permutations") or []):
        try:
            order = np.asarray(item["order"], dtype=np.int64)
        except (KeyError, TypeError, ValueError):
            raise LabError(
                f"Permutation {index} in the provenance manifest has no usable 'order'.", "bad_provenance"
            ) from None
        if sorted(order.tolist()) != list(range(order.size)):
            raise LabError(
                f"Permutation {index} is not a reordering of 0..{order.size - 1}.", "bad_provenance"
            )
        for axis, key in (("rows", "rows_of"), ("cols", "cols_of")):
            for name in item.get(key) or []:
                if name not in store.records:
                    raise LabError(
                        f"Permutation {index} names {name}, which the variant does not store.",
                        "bad_provenance",
                    )
                size = store.matrix_shape(name)[0 if axis == "rows" else 1]
                if size != order.size:
                    raise LabError(
                        f"Permutation {index} has {order.size} entries but {name} has {size} {axis}.",
                        "bad_provenance",
                    )
                found.setdefault(name, {})[axis] = order
    return found


def tensor_delta(base: TensorStore, variant: TensorStore, name: str, budget: Budget,
                 reorder: dict[str, np.ndarray] | None = None) -> dict[str, Any]:  # fmt: skip
    """Norms of one tensor and of its change, streamed. Both sides are promoted before they are subtracted.

    ``reorder`` holds declared row and column orders that express the variant in the base's coordinates.
    """
    budget.spend_pass(f"the difference of {name}")
    reorder = reorder or {}
    rows, cols = base.matrix_shape(name)
    step = max(1, (budget.chunk_bytes // 2) // max(cols * 8, 1))
    delta_sq = base_sq = variant_sq = dot = 0.0
    largest = 0.0
    for start in range(0, rows, step):
        stop = min(start + step, rows)
        old = base.rows(name, start, stop, "float64")
        if "rows" in reorder:
            new = variant.take_rows(name, reorder["rows"][start:stop], "float64")
        else:
            new = variant.rows(name, start, stop, "float64")
        if "cols" in reorder:
            new = new[:, reorder["cols"]]
        if not (np.isfinite(old).all() and np.isfinite(new).all()):
            return {
                "name": name,
                "status": "invalid",
                "explanation": "One of the two tensors holds NaN or infinity.",
            }
        difference = new - old
        delta_sq += float((difference * difference).sum())
        base_sq += float((old * old).sum())
        variant_sq += float((new * new).sum())
        dot += float((old * new).sum())
        largest = max(largest, float(np.abs(difference).max()))
    result: dict[str, Any] = {"name": name, "status": "ok", "delta_frobenius_squared": delta_sq, "base_frobenius_squared": base_sq,
                              "delta_frobenius": math.sqrt(delta_sq), "max_abs_change": largest, "identical": delta_sq == 0.0,
                              "permutation_applied": sorted(reorder) or None}  # fmt: skip
    result["local_relative_change"] = math.sqrt(delta_sq / base_sq) if base_sq > 0 else None
    if base_sq == 0:
        result["local_relative_change_status"] = "undefined: the base tensor is zero"
    result["cosine_base_variant"] = (
        dot / math.sqrt(base_sq * variant_sq) if base_sq > 0 and variant_sq > 0 else None
    )
    return result


def delta_structure(
    base: TensorStore, variant: TensorStore, name: str, budget: Budget, rank: int = 16
) -> dict[str, Any]:
    """Rank and direction of one tensor's change: its leading singular values, and how its subspace sits in the base's.

    ``subspace_overlap_with_base`` is the share of the change's captured energy
    that lies in the base's leading r input directions: 1 if the change acts only
    on directions the base already uses most, about ``r / columns`` if unrelated.
    """
    from .numerics import Difference, Stored, randomized_singular_values

    rows, cols = base.matrix_shape(name)
    size = min(rank, rows, cols)
    if size < 1 or len(base.record(name).shape) < 2:
        return {"name": name, "status": "undefined", "explanation": "Not a matrix."}
    need = (rows + cols) * (size + 8) * 8 * 8
    if need > budget.memory_bytes // 2:
        return {
            "name": name,
            "status": "resource_limit",
            "explanation": "The sketch of this change does not fit the memory budget.",
        }
    change = Difference(Stored(variant, name, budget), Stored(base, name, budget))
    of_delta = randomized_singular_values(change, size, 8, 1, budget.seed, vectors=True)
    values = of_delta["singular_values"]
    if values.size == 0 or values[0] == 0:
        return {"name": name, "status": "undefined", "explanation": "The tensor did not change."}
    of_base = randomized_singular_values(Stored(base, name, budget), size, 8, 1, budget.seed, vectors=True)
    energy = values**2
    # How many leading directions hold 90% of the captured change: small means a low-rank update.
    cumulative = np.cumsum(energy) / energy.sum()
    # Each direction of the change, weighted by its energy, projected onto the base's leading directions.
    within = ((of_delta["right_vectors"] @ of_base["right_vectors"].T) ** 2).sum(axis=1)
    overlap = float((energy * within).sum() / energy.sum())
    return {
        "name": name, "status": "approximate", "leading_singular_values": values.tolist(),
        "stable_rank_of_captured_change": float(energy.sum() / energy[0]),
        "directions_for_90_percent_of_captured_change": int(np.searchsorted(cumulative, 0.9) + 1),
        "subspace_overlap_with_base": overlap, "unrelated_baseline": size / cols, "rank_examined": int(size),
        "method": "randomized sketches of the change and of the base, compared through their right singular vectors",
        "note": "Computed in stored coordinates, without any declared permutation. Only the leading directions were examined, "
        "so a full rank of the change is not claimed.",
    }  # fmt: skip


def compare(base: TensorStore, variant: TensorStore, budget: Budget, provenance: dict[str, Any] | None = None,
            names: list[str] | None = None, structure_of: int = 0, rank: int = 16) -> dict[str, Any]:  # fmt: skip
    """Difference two checkpoints. ``structure_of`` asks for rank and subspace analysis of that many largest changes."""
    aligned = alignment(base, variant, provenance)
    reorder = permutations(provenance, variant)
    if aligned["status"] == "rejected":
        raise LabError(aligned["note"] + " " + "; ".join(c["detail"] for c in aligned["checks"] if c["result"] == "failed"), "unaligned")  # fmt: skip
    chosen = [
        n
        for n in aligned["shared_tensors"]
        if n not in aligned["mismatched"] and (names is None or n in names)
    ]
    rows, skipped = [], []
    for name in chosen:
        try:
            rows.append(tensor_delta(base, variant, name, budget, reorder.get(name)))
        except LabError as exc:
            if exc.code != "disk_pass_limit":
                raise
            skipped.append(name)
    done = [r for r in rows if r["status"] == "ok"]
    total = math.fsum(r["delta_frobenius_squared"] for r in done)
    for r in done:
        # Each stored tensor is counted once, so the shares are of a partition and sum to one.
        r["update_energy_share"] = r["delta_frobenius_squared"] / total if total > 0 else None
    structure = []
    largest = sorted((r for r in done if not r["identical"]), key=lambda r: -r["delta_frobenius_squared"])[
        :structure_of
    ]
    for r in largest:
        if r["name"] in reorder:
            structure.append({"name": r["name"], "status": "unsupported",
                              "explanation": "A permutation is declared for this tensor; its change is not sketched in permuted form."})  # fmt: skip
        else:
            structure.append(delta_structure(base, variant, r["name"], budget, rank))
    return {
        "permutations_applied_to": sorted(reorder), "delta_structure": structure,
        "alignment": aligned, "tensors": rows, "total_delta_frobenius_squared": total,
        "status": "partial" if skipped else "ok", "not_reached": skipped,
        "energy_share_status": "ok" if total > 0 else "undefined: the two checkpoints are identical on the compared tensors",
        "interpretation_allowed": aligned["status"] == "aligned_by_assertion",
        "partition": "stored tensors, each counted once",
    }  # fmt: skip


def update_contrast(reasoning: dict[str, Any], knowledge: dict[str, Any]) -> dict[str, Any]:
    """``r_G - k_G``: where two training runs from one base spent their change, relative to each other.

    It is a contrast between two updates. It is not a measure of reasoning
    content: optimiser, amount of data, and what the base could already do all
    move it, and subtracting checkpoints does not separate meanings.
    """
    if not (reasoning["interpretation_allowed"] and knowledge["interpretation_allowed"]):
        return {"status": "unsupported", "value": None, "explanation": "Both comparisons must be aligned to the same base; at least one is unverified."}  # fmt: skip
    r = {t["name"]: t.get("update_energy_share") for t in reasoning["tensors"] if t["status"] == "ok"}
    k = {t["name"]: t.get("update_energy_share") for t in knowledge["tensors"] if t["status"] == "ok"}
    if any(v is None for v in list(r.values()) + list(k.values())):
        return {
            "status": "undefined",
            "value": None,
            "explanation": "One of the updates is zero, so its shares do not exist.",
        }
    shared = sorted(set(r) & set(k))
    return {"status": "ok", "name": "relative_training_update_contrast",
            "value": [{"name": n, "r": r[n], "k": k[n], "update_contrast": r[n] - k[n]} for n in shared],
            "confounders": ["different optimisers or learning rates", "different amounts of data", "capabilities already in the base",
                            "reparameterisation between the runs"]}  # fmt: skip


def load_provenance(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise LabError(f"The provenance manifest could not be read: {exc}", "bad_provenance") from None
    if not isinstance(value, dict):
        raise LabError("The provenance manifest must be a JSON object.", "bad_provenance")
    return value
