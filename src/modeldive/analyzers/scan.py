"""Whole-model analyses: a health scan of every tensor, and a checkpoint diff."""

from __future__ import annotations

import base64
import math
import re
from typing import Any

import numpy as np

from ..core import ModelAnalyzer, ModelDiveError, ModelSource, Progress
from ..core.numeric import as_matrix, iter_chunks
from .preview import mean_abs_blocks
from .stats import moments

_FLOATS = {"float16", "float32", "float64", "bfloat16"}


def _is_float(dtype: str) -> bool:
    # GGUF quantisation schemes (Q4_K, IQ3_S, ...) are upper-case and decode to floats.
    return dtype in _FLOATS or dtype.isupper()


_KEEP = ("mean", "std", "min", "max", "abs_mean", "l2_norm", "zero_fraction", "excess_kurtosis", "nan", "inf")
_SEPARATORS = re.compile(r"([./]+)")
_THUMBNAIL_SIDE = 16


def layer_role(name: str) -> tuple[int | None, str]:
    """Split a tensor name into the layer it belongs to and its role within a layer.

    ``model.layers.7.self_attn.q_proj.weight`` -> ``(7, "model.layers.*.self_attn.q_proj.weight")``.
    Tensors with the same role form one row of the layer grid; a name with no
    numbered component (an embedding table, a final norm) has no layer.
    """
    parts = _SEPARATORS.split(name)
    for index, part in enumerate(parts):
        if part.isdigit():
            return int(part), "".join(parts[:index] + ["*"] + parts[index + 1 :])
    return None, name


def thumbnail(arr: np.ndarray, dtype: str) -> dict[str, Any] | None:
    """A tiny picture of a tensor: mean |w| per block, stretched to 0-255 over its own range.

    Stretching from the smallest block to the largest (rather than from zero)
    is what makes structure visible: in most trained matrices every block has
    a similar magnitude, and scaling from zero would paint them all one colour.
    """
    values = mean_abs_blocks(as_matrix(arr), dtype, _THUMBNAIL_SIDE)
    finite = values[np.isfinite(values)]
    if finite.size == 0 or not finite.max() > 0:
        return None
    low, high = float(finite.min()), float(finite.max())
    scaled = (values - low) / (high - low) if high > low else np.full(values.shape, 0.5)
    pixels = np.nan_to_num(scaled * 255.0, nan=0.0).clip(0, 255).astype(np.uint8)
    return {"rows": int(pixels.shape[0]), "cols": int(pixels.shape[1]),
            "pixels": base64.b64encode(pixels.tobytes()).decode("ascii")}  # fmt: skip


def _issues(row: dict[str, Any], is_float: bool) -> list[dict[str, str]]:
    found = []
    if row.get("nan"):
        found.append({"level": "error", "message": f"{row['nan']:,} NaN values"})
    if row.get("inf"):
        found.append({"level": "error", "message": f"{row['inf']:,} Inf values"})
    if "std" not in row or row["numel"] < 2:
        return found
    if row["zero_fraction"] == 1:
        found.append({"level": "warning", "message": "All zeros"})
    elif row["std"] == 0:
        found.append({"level": "warning", "message": f"Constant ({row['mean']:g} everywhere)"})
    elif is_float and row["zero_fraction"] > 0.5:
        found.append({"level": "info", "message": f"{row['zero_fraction']:.0%} zeros (sparse or pruned)"})
    if is_float and max(abs(row["min"]), abs(row["max"])) > 1e4:
        found.append({"level": "warning", "message": f"Very large values (up to {row['max']:.3g})"})
    return found


class HealthScan(ModelAnalyzer):
    id = "scan"
    knowledge = "feature.health"
    title = "Health scan"
    description = "Reads every tensor once and flags NaN/Inf, dead, constant and extreme weights."
    arity = 1

    def analyze(
        self, models: list[ModelSource], params: dict[str, Any], progress: Progress
    ) -> dict[str, Any]:
        model = models[0]
        # The Map tab asks for a small picture of every tensor as well as its statistics.
        thumbnails = bool(params.get("thumbnails"))
        total = sum(t.nbytes for t in model.tensors) or 1
        done = 0
        rows, issues, skipped = [], [], 0
        for info in model.tensors:
            progress.update(done / total, info.name)
            done += info.nbytes
            if not info.readable:
                skipped += 1
                continue
            try:
                values = model.read(info.name)
                result = moments(values, info.dtype)
                picture = thumbnail(values, info.dtype) if thumbnails and "std" in result else None
            except ModelDiveError:
                skipped += 1
                continue
            layer, role = layer_role(info.name)
            row = {"name": info.name, "shape": list(info.shape), "dtype": info.dtype, "numel": info.numel,
                   "nbytes": info.nbytes, "layer": layer, "role": role,
                   **{k: result[k] for k in _KEEP if k in result}}  # fmt: skip
            if picture:
                row["thumbnail"] = picture
            rows.append(row)
            for issue in _issues(row, _is_float(info.dtype)):
                issues.append({"name": info.name, **issue})
        order = {"error": 0, "warning": 1, "info": 2}
        issues.sort(key=lambda i: order[i["level"]])
        return {"tensors": rows, "issues": issues, "skipped": skipped}


class CheckpointDiff(ModelAnalyzer):
    id = "diff"
    knowledge = "feature.compare"
    title = "Compare checkpoints"
    description = "Matches tensors by name and measures how far each one moved."
    arity = 2

    def analyze(
        self, models: list[ModelSource], params: dict[str, Any], progress: Progress
    ) -> dict[str, Any]:
        a, b = models
        names_a = {t.name: t for t in a.tensors}
        names_b = {t.name: t for t in b.tensors}
        common = [n for n in names_a if n in names_b]
        total = sum(names_a[n].nbytes for n in common) or 1
        done = 0
        rows, mismatched, unreadable = [], [], 0
        for name in common:
            ia, ib = names_a[name], names_b[name]
            progress.update(done / total, name)
            done += ia.nbytes
            if ia.shape != ib.shape:
                mismatched.append({"name": name, "a": list(ia.shape), "b": list(ib.shape)})
                continue
            if not (ia.readable and ib.readable):
                unreadable += 1
                continue
            dot = norm_a = norm_b = diff = 0.0
            max_abs = 0.0
            chunks_b = iter_chunks(b.read(name), ib.dtype)
            for chunk_a, chunk_b in zip(iter_chunks(a.read(name), ia.dtype), chunks_b):
                delta = chunk_a - chunk_b
                dot += float(chunk_a @ chunk_b)
                norm_a += float(chunk_a @ chunk_a)
                norm_b += float(chunk_b @ chunk_b)
                diff += float(delta @ delta)
                if delta.size:
                    max_abs = max(max_abs, float(np.abs(delta).max()))
            denominator = math.sqrt(norm_a * norm_b)
            rows.append({
                "name": name,
                "shape": list(ia.shape),
                "numel": ia.numel,
                "relative_change": math.sqrt(diff / norm_a) if norm_a else (0.0 if diff == 0 else None),
                "cosine": dot / denominator if denominator else None,
                "max_abs_diff": max_abs,
                "identical": diff == 0,
            })  # fmt: skip
        rows.sort(key=lambda r: -(r["relative_change"] or 0))
        return {
            "a": a.path.name,
            "b": b.path.name,
            "tensors": rows,
            "identical": sum(r["identical"] for r in rows),
            "changed": sum(not r["identical"] for r in rows),
            "only_in_a": [n for n in names_a if n not in names_b],
            "only_in_b": [n for n in names_b if n not in names_a],
            "shape_mismatch": mismatched,
            "unreadable": unreadable,
        }
