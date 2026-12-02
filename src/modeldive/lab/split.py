"""Proposing a split of a checkpoint's weights from two aligned training updates, and exporting it for testing.

Given a base and two variants trained from it on different data (A and B), each
unit of weight (a row of a matrix, or a whole vector) is assigned to whichever
update moved it more, relative to that update's total. From a target checkpoint
(usually one trained on both), four new checkpoints are written:

without_a   the target with its A-assigned units put back to their base values
without_b   the same for the B-assigned units
control_1   the target with a random set of units put back, as many per tensor as A has
control_2   the complementary random set

If the two kinds of learning live in separable weights, removing A's units
should undo what A taught and leave what B taught, and the reverse; the random
controls should damage both about equally. Whether that happens is a question
about behaviour, which this module does not answer: it only computes the
assignment and writes the files. Nothing here runs a model, and no source
checkpoint is modified.
"""

from __future__ import annotations

import json
import re
import shutil
import struct
from pathlib import Path
from typing import Any

import numpy as np

from .comparison import alignment
from .io import DTYPES, TensorStore
from .numerics import Budget
from .safety import LabError, output_directory
from .schemas import dumps


def unit_energy(
    base: TensorStore, variant: TensorStore, name: str, budget: Budget, granularity: str
) -> np.ndarray:
    """Squared size of the change to each unit of one tensor: per row, or one number for the whole tensor."""
    rows, cols = base.matrix_shape(name)
    whole = granularity == "tensor" or len(base.record(name).shape) < 2
    out = np.zeros(1 if whole else rows)
    step = max(1, (budget.chunk_bytes // 2) // max(cols * 8, 1))
    for start in range(0, rows, step):
        difference = variant.rows(name, start, start + step, "float64") - base.rows(
            name, start, start + step, "float64"
        )
        energy = (difference * difference).sum(axis=1)
        if whole:
            out[0] += float(energy.sum())
        else:
            out[start : start + energy.size] = energy
    return out


def assign(base: TensorStore, a: TensorStore, b: TensorStore, budget: Budget, granularity: str = "row",
           names: list[str] | None = None) -> dict[str, Any]:  # fmt: skip
    """Which units each update moved more, as a share of that update's total change."""
    if granularity not in ("row", "tensor"):
        raise LabError("granularity must be 'row' or 'tensor'.", "bad_config")
    for label, variant in (("A", a), ("B", b)):
        checked = alignment(
            base, variant, {"common_base": "declared by the caller", "vocabulary_mapping": "identical"}
        )
        if checked["status"] == "rejected":
            raise LabError(
                f"Variant {label} cannot be compared with the base coordinate by coordinate.", "unaligned"
            )
    shared = [n for n, r in base.records.items() if r.operations and n in a.records and n in b.records
              and a.records[n].shape == r.shape and b.records[n].shape == r.shape and (names is None or n in names)]  # fmt: skip
    energy = {
        n: (unit_energy(base, a, n, budget, granularity), unit_energy(base, b, n, budget, granularity))
        for n in shared
    }
    total_a = sum(float(e[0].sum()) for e in energy.values())
    total_b = sum(float(e[1].sum()) for e in energy.values())
    if total_a == 0 or total_b == 0:
        raise LabError(
            "One of the variants is identical to the base, so there is nothing to assign.", "undefined"
        )
    masks, table = {}, []
    for name, (ea, eb) in energy.items():
        share_a, share_b = ea / total_a, eb / total_b
        to_a = (
            share_a > share_b
        )  # ties, including units neither update touched, go to B's side and are counted
        masks[name] = to_a
        table.append({
            "name": name, "units": int(to_a.size), "assigned_to_a": int(to_a.sum()), "assigned_to_b": int((~to_a).sum()),
            "untouched_by_both": int(((ea == 0) & (eb == 0)).sum()),
            "share_of_a_update": float(share_a.sum()), "share_of_b_update": float(share_b.sum()),
            "update_contrast": float(share_a.sum() - share_b.sum()),
            # How cleanly this tensor's units divide: the share of each update that falls on its own side.
            "a_energy_on_a_side": float(share_a[to_a].sum() / share_a.sum()) if share_a.sum() > 0 else None,
            "b_energy_on_b_side": float(share_b[~to_a].sum() / share_b.sum()) if share_b.sum() > 0 else None,
        })  # fmt: skip
    on_own = {
        "a": sum(float((e[0] / total_a)[masks[n]].sum()) for n, e in energy.items()),
        "b": sum(float((e[1] / total_b)[~masks[n]].sum()) for n, e in energy.items()),
    }
    return {"masks": masks, "tensors": table, "granularity": granularity, "units": int(sum(m.size for m in masks.values())),
            "assigned_to_a": int(sum(m.sum() for m in masks.values())),
            # If the two updates were unrelated to each other, each would have about half its energy on its own side.
            "energy_on_own_side": on_own}  # fmt: skip


def revert(
    target: TensorStore, base: TensorStore, revert: dict[str, np.ndarray], folder: Path, budget: Budget
) -> Path:
    """A copy of ``target`` in which the flagged units hold ``base``'s values. Written to a new file, tensor by tensor."""
    folder.mkdir(parents=True, exist_ok=True)
    names = sorted(target.records)
    header, position = {}, 0
    for name in names:
        record = target.records[name]
        if record.decoder:
            raise LabError("Checkpoints with packed weights cannot be exported.", "unsupported")
        header[name] = {
            "dtype": record.dtype,
            "shape": list(record.shape),
            "data_offsets": [position, position + record.payload_bytes],
        }
        position += record.payload_bytes
    blob = json.dumps({"__metadata__": {"format": "pt"}, **header}, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    out = folder / "model.safetensors"
    with out.open("wb") as handle:
        handle.write(struct.pack("<Q", len(blob)) + blob)
        for name in names:
            record = target.records[name]
            source = target._map(record)
            mask = revert.get(name)
            if mask is None or not mask.any():
                # Unchanged: copied through in pieces of the first dimension.
                if len(record.shape) < 2:
                    handle.write(np.ascontiguousarray(source).tobytes())
                else:
                    for start in range(0, record.shape[0], 4096):
                        handle.write(np.ascontiguousarray(source[start : start + 4096]).tobytes())
                continue
            other = base.record(name)
            if other.dtype != record.dtype or other.shape != record.shape:
                raise LabError(
                    f"{name} differs in dtype or shape between the target and the base.", "unaligned"
                )
            original = base._map(other)
            if mask.size == 1:  # the whole tensor is one unit
                handle.write(np.ascontiguousarray(original if mask[0] else source).tobytes())
                continue
            step = max(1, budget.chunk_bytes // max(record.payload_bytes // max(record.shape[0], 1), 1))
            for start in range(0, record.shape[0], step):
                block = np.array(source[start : start + step])
                flagged = mask[start : start + step]
                block[flagged] = original[start : start + step][flagged]
                handle.write(block.tobytes())
    for extra in target.root.iterdir():
        if (
            extra.is_file()
            and extra.suffix in (".json", ".txt", ".model")
            and extra.name != "model.safetensors.index.json"
        ):
            shutil.copy(extra, folder / extra.name)
    return out


def export(base_path: Path, a_path: Path, b_path: Path, target_path: Path, out: Path, budget: Budget, granularity: str = "row",
           labels: tuple[str, str] = ("a", "b")) -> dict[str, Any]:  # fmt: skip
    """Compute the assignment and write the four test checkpoints into ``out``."""
    base, a, b, target = (TensorStore(p) for p in (base_path, a_path, b_path, target_path))
    folder = output_directory(out, [base.path, a.path, b.path, target.path])
    result = assign(base, a, b, budget, granularity)
    masks = result.pop("masks")
    rng = np.random.default_rng(budget.seed)
    random_masks = {}
    for name, mask in masks.items():
        chosen = np.zeros(mask.size, dtype=bool)
        chosen[rng.permutation(mask.size)[: int(mask.sum())]] = True
        random_masks[name] = chosen
    written = {
        f"without_{labels[0]}": revert(target, base, masks, folder / f"without_{labels[0]}", budget),
        f"without_{labels[1]}": revert(
            target, base, {n: ~m for n, m in masks.items()}, folder / f"without_{labels[1]}", budget
        ),
        "control_1": revert(target, base, random_masks, folder / "control_1", budget),
        "control_2": revert(
            target, base, {n: ~m for n, m in random_masks.items()}, folder / "control_2", budget
        ),
    }
    for mask_name, chosen in (("assignment", masks), ("control", random_masks)):
        np.savez_compressed(
            folder / f"{mask_name}_masks.npz", **{n.replace("/", "__"): m for n, m in chosen.items()}
        )
    manifest = {
        **result, "labels": {"a": labels[0], "b": labels[1]},
        "sources": {"base": str(base.path), "a": str(a.path), "b": str(b.path), "target": str(target.path)},
        "fingerprints": {k: s.metadata_fingerprint() for k, s in (("base", base), ("a", a), ("b", b), ("target", target))},
        "written": {k: str(v.parent) for k, v in written.items()},
        "rule": "a unit goes to A when A's share of its own update on that unit exceeds B's share of B's update",
        "controls": "the same number of units per tensor, chosen at random with the run's seed, and their complement",
        "execution_boundary": "No model was run. The assignment is computed from weights; the files are for a separate behavioural test.",
        "behavioral_validation": "not_performed_by_design",
        "what_this_is_not": "Not a verified division of the model. It is a proposal that the behavioural test may refute.",
    }  # fmt: skip
    (folder / "split.json").write_text(dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def unit_shares(
    base: TensorStore, a: TensorStore, b: TensorStore, budget: Budget, granularity: str = "row"
) -> dict[str, Any]:
    """For every unit, the share of each update's total change that fell on it."""
    shared = [n for n, r in base.records.items() if r.operations and n in a.records and n in b.records
              and a.records[n].shape == r.shape and b.records[n].shape == r.shape]  # fmt: skip
    energy = {
        n: (unit_energy(base, a, n, budget, granularity), unit_energy(base, b, n, budget, granularity))
        for n in shared
    }
    total_a = sum(float(e[0].sum()) for e in energy.values())
    total_b = sum(float(e[1].sum()) for e in energy.values())
    if total_a == 0 or total_b == 0:
        raise LabError("One of the variants is identical to the base.", "undefined")
    return {n: (ea / total_a, eb / total_b) for n, (ea, eb) in energy.items()}


def ranked_masks(
    shares: dict[str, tuple[np.ndarray, np.ndarray]], fraction: float, side: str, seed: int = 0
) -> dict[str, np.ndarray]:
    """The ``fraction`` of all units most specific to one update, or as many chosen at random.

    Specificity is the difference of the two shares on a unit. ``side`` is "a",
    "b" or "random". The same number of units is selected in each case, so the
    three can be compared dose for dose.
    """
    names = list(shares)
    sizes = [shares[n][0].size for n in names]
    count = int(round(fraction * sum(sizes)))
    if side == "random":
        scores = np.random.default_rng(seed).random(sum(sizes))
    else:
        difference = np.concatenate([shares[n][0] - shares[n][1] for n in names])
        scores = difference if side == "a" else -difference
    chosen = np.zeros(sum(sizes), dtype=bool)
    chosen[np.argsort(-scores, kind="stable")[:count]] = True
    out, at = {}, 0
    for name, size in zip(names, sizes):
        out[name] = chosen[at : at + size]
        at += size
    return out


def linear(
    layout: TensorStore,
    terms: list[tuple[TensorStore, float]],
    folder: Path,
    budget: Budget,
    project_out: tuple[TensorStore, TensorStore] | None = None,
    subtract_shuffled: tuple | None = None,
    only: str | None = None,
    project_subspace: tuple[TensorStore, TensorStore, int] | None = None,
    subtract_low_rank: tuple | None = None,
) -> Path:
    """A checkpoint that is a weighted sum of aligned checkpoints, written tensor by tensor in float64 arithmetic.

    With ``project_out = (base, direction)``, the result's displacement from
    ``base`` has its component along ``direction - base`` removed, tensor by tensor.
    With ``subtract_shuffled = (base, variant, seed)``, a shuffled copy of that
    update is subtracted: a control of the same size with no structure.
    With ``only``, a regular expression, the combination is applied to matching
    tensors and the rest are copied from ``layout``. With ``project_subspace =
    (base, variant, rank)``, each matrix's displacement loses the part lying in
    the leading ``rank`` row and column spaces of that variant's update.
    """
    folder.mkdir(parents=True, exist_ok=True)
    names = sorted(layout.records)
    header, position = {}, 0
    for name in names:
        record = layout.records[name]
        header[name] = {
            "dtype": record.dtype,
            "shape": list(record.shape),
            "data_offsets": [position, position + record.payload_bytes],
        }
        position += record.payload_bytes
    blob = json.dumps({"__metadata__": {"format": "pt"}, **header}, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    out = folder / "model.safetensors"
    with out.open("wb") as handle:
        handle.write(struct.pack("<Q", len(blob)) + blob)
        for name in names:
            record = layout.records[name]
            rows = layout.matrix_shape(name)[0]
            if not record.floating:
                handle.write(np.ascontiguousarray(layout._map(record)).tobytes())
                continue
            if only is not None and not re.search(only, name):
                # Outside the selected part of the model the layout checkpoint passes through unchanged.
                handle.write(np.ascontiguousarray(layout._map(record)).tobytes())
                continue
            value = sum(weight * store.rows(name, 0, rows, "float64") for store, weight in terms)
            if subtract_low_rank is not None and len(record.shape) == 2:
                # Subtract only the leading part of another update: its best approximation of the given rank.
                origin, toward, rank, dose = subtract_low_rank
                u, sv, vt = np.linalg.svd(
                    toward.rows(name, 0, rows, "float64") - origin.rows(name, 0, rows, "float64"),
                    full_matrices=False,
                )
                value = value - dose * (u[:, :rank] * sv[:rank]) @ vt[:rank]
            if project_subspace is not None and len(record.shape) == 2:
                # Remove, from this tensor's displacement, the part lying in the leading row and column
                # spaces of another update: U U^T D V V^T for that update's top singular vectors.
                origin, toward, rank = project_subspace
                start = origin.rows(name, 0, rows, "float64")
                u, _, vt = np.linalg.svd(toward.rows(name, 0, rows, "float64") - start, full_matrices=False)
                u, vt = u[:, :rank], vt[:rank]
                moved = value - start
                value = value - u @ (u.T @ moved @ vt.T) @ vt
            if subtract_shuffled is not None:
                # A control: the same update with its entries shuffled within the tensor. Same values and
                # the same size, tensor by tensor, with its structure destroyed.
                origin, toward, seed, *rest = subtract_shuffled
                dose = rest[0] if rest else 1.0
                update = (
                    toward.rows(name, 0, rows, "float64") - origin.rows(name, 0, rows, "float64")
                ).reshape(-1)
                order = np.random.default_rng([seed, len(name), int(update.size)]).permutation(update.size)
                value = value - dose * update[order].reshape(value.shape)
            if project_out is not None:
                origin, toward = (s.rows(name, 0, rows, "float64") for s in project_out)
                direction, moved = toward - origin, value - origin
                size = float((direction * direction).sum())
                if size > 0:
                    value = value - (float((moved * direction).sum()) / size) * direction
            handle.write(value.astype(DTYPES[record.dtype][0]).reshape(record.shape).tobytes())
    for extra in layout.root.iterdir():
        if (
            extra.is_file()
            and extra.suffix in (".json", ".txt", ".model")
            and extra.name != "model.safetensors.index.json"
        ):
            shutil.copy(extra, folder / extra.name)
    return out


def update_geometry(
    base: TensorStore, a: TensorStore, b: TensorStore, joint: TensorStore, budget: Budget
) -> dict[str, Any]:
    """How the two single-task updates relate to each other and to a jointly trained one, as directions in weight space."""
    dots = {k: 0.0 for k in ("aa", "bb", "jj", "ab", "ja", "jb")}
    for name, record in base.records.items():
        if not record.operations or any(name not in s.records for s in (a, b, joint)):
            continue
        rows = base.matrix_shape(name)[0]
        origin = base.rows(name, 0, rows, "float64")
        da, db, dj = (s.rows(name, 0, rows, "float64") - origin for s in (a, b, joint))
        for key, (x, y) in {
            "aa": (da, da),
            "bb": (db, db),
            "jj": (dj, dj),
            "ab": (da, db),
            "ja": (dj, da),
            "jb": (dj, db),
        }.items():
            dots[key] += float((x * y).sum())

    def cosine(xy: str, xx: str, yy: str) -> float | None:
        return dots[xy] / (dots[xx] * dots[yy]) ** 0.5 if dots[xx] > 0 and dots[yy] > 0 else None

    both = dots["aa"] + dots["bb"] + 2 * dots["ab"]
    return {
        "cosine_a_b": cosine("ab", "aa", "bb"), "cosine_joint_a": cosine("ja", "jj", "aa"), "cosine_joint_b": cosine("jb", "jj", "bb"),
        "cosine_joint_sum": (dots["ja"] + dots["jb"]) / (dots["jj"] * both) ** 0.5 if dots["jj"] > 0 and both > 0 else None,
        "norm_a": dots["aa"] ** 0.5, "norm_b": dots["bb"] ** 0.5, "norm_joint": dots["jj"] ** 0.5,
        "note": "Cosines between whole-model updates. Near 0 between A and B means the two updates are close to orthogonal directions.",
    }  # fmt: skip


def cosines(base: TensorStore, variants: dict[str, TensorStore], only: str | None = None) -> dict[str, Any]:
    """Cosines between every pair of updates from one base, and each update's size. Computed from weights alone."""
    names = list(variants)
    gram = np.zeros((len(names), len(names)))
    for tensor, record in base.records.items():
        if not record.operations or (only is not None and not re.search(only, tensor)):
            continue
        if any(tensor not in s.records or s.records[tensor].shape != record.shape for s in variants.values()):
            continue
        rows = base.matrix_shape(tensor)[0]
        origin = base.rows(tensor, 0, rows, "float64")
        updates = np.stack(
            [(variants[n].rows(tensor, 0, rows, "float64") - origin).reshape(-1) for n in names]
        )
        gram += updates @ updates.T
    size = np.sqrt(np.diag(gram))
    scale = np.where(size > 0, size, 1.0)
    return {"names": names, "cosine": (gram / np.outer(scale, scale)).tolist(), "norm": size.tolist()}
