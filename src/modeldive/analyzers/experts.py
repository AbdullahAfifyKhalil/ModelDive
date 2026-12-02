"""Mixture-of-experts models: find the experts, and measure how they differ.

In an MoE layer the single feed-forward block is replaced by several
("experts") and a small router that sends each token to a few of them. Files
store this in two ways, both handled here: one set of tensors per expert
(``...experts.3.w1.weight``), or all experts stacked along the first dimension
of one tensor (``...experts.down_proj`` with shape experts x out x in).
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from ..core import ModelAnalyzer, ModelSource, Progress
from ..core.numeric import decode
from .scan import layer_role

_EXPERT_COUNT_KEYS = ("num_local_experts", "num_experts", "n_routed_experts", "moe_num_experts")
_TOP_K_KEYS = ("num_experts_per_tok", "moe_topk", "num_experts_per_token", "top_k_experts")
_PER_EXPERT = re.compile(r"^(?P<module>.*?[./]experts?)[./](?P<expert>\d+)[./](?P<part>.+)$")
_STACKED_NAME = re.compile(r"expert|exps|moe", re.IGNORECASE)
_ROUTER_NAME = re.compile(r"(?:^|[./])(?:gate|router)(?:[./]layer)?[./]weight$|ffn_gate_inp", re.IGNORECASE)
_CHUNK = 1 << 21  # values per expert per step when comparing experts


def _configured(source: ModelSource, keys: tuple[str, ...], gguf_key: str) -> int | None:
    config, metadata = source.config, source.metadata
    for scope in (config, config.get("text_config") or {}):
        for key in keys:
            if isinstance(scope.get(key), int) and scope[key] > 0:
                return scope[key]
    prefix = metadata.get("general.architecture")
    value = metadata.get(f"{prefix}.{gguf_key}") if prefix else None
    return value if isinstance(value, int) and value > 0 else None


def find(source: ModelSource) -> dict[str, Any]:
    """Where the experts and routers are, read from tensor names and shapes alone."""
    count = _configured(source, _EXPERT_COUNT_KEYS, "expert_count")
    top_k = _configured(source, _TOP_K_KEYS, "expert_used_count")
    found = []
    for index, (separate, stacked) in sorted(_raw_layers(source).items()):
        # Tensors that play the same part in different experts are compared with each other.
        separate = {part: members for part, members in separate.items() if len(members) >= 2}
        experts = (
            max((len(m) for m in separate.values()), default=0) if separate else (count if stacked else 0)
        )
        if experts and experts >= 2:
            found.append({"layer": index, "experts": experts, "separate": separate, "stacked": stacked})

    if not found:
        return {"is_moe": False, "experts": count, "top_k": top_k, "layers": []}
    experts = count or max(f["experts"] for f in found)
    by_name = {t.name: t for t in source.tensors}

    # A router is a small matrix with one row per expert, sitting in the same layer as the experts.
    for entry in found:
        for info in source.tensors:
            if (
                len(info.shape) != 2
                or entry["experts"] not in info.shape
                or not _ROUTER_NAME.search(info.name)
            ):
                continue
            if layer_role(info.name)[0] == entry["layer"] and not _PER_EXPERT.match(info.name):
                entry["router"] = info.name
                break

    expert_params = 0
    described = []
    for entry in found:
        names = [n for members in entry["separate"].values() for n in members.values()] + entry["stacked"]
        params = sum(by_name[n].numel for n in names)
        expert_params += params
        # Where clicking an expert should lead: its first tensor, or the stacked tensor that holds it.
        first_part = next(iter(entry["separate"].values()), None)
        open_at = (
            [first_part.get(e) for e in range(entry["experts"])]
            if first_part
            else [entry["stacked"][0]] * entry["experts"]
        )
        described.append({
            "layer": entry["layer"],
            "experts": entry["experts"],
            "layout": "separate" if entry["separate"] else "stacked",
            "parts": sorted(entry["separate"]) or entry["stacked"],
            "params_per_expert": params // entry["experts"],
            "router": entry.get("router"),
            "tensors": open_at,
        })  # fmt: skip
    total = sum(t.numel for t in source.tensors) or 1
    active = total - expert_params * (1 - top_k / experts) if top_k else None
    return {
        "is_moe": True,
        "experts": experts,
        "top_k": top_k,
        "layers": described,
        "expert_params": expert_params,
        "share": expert_params / total,
        # Parameters that take part in processing any one token.
        "active_params": int(active) if active is not None else None,
        "total_params": total,
    }


def _cosine(gram: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norms = np.sqrt(np.clip(np.diag(gram), 0, None))
    scale = np.where(norms > 0, norms, 1.0)
    return gram / np.outer(scale, scale), norms


def _expert_gram(
    source: ModelSource, entry: dict[str, Any], separate: dict[str, dict[int, str]], stacked: list[str]
) -> np.ndarray:
    """Dot products between every pair of experts in a layer, over all of their weights."""
    count = entry["experts"]
    gram = np.zeros((count, count))
    for members in separate.values():
        if sorted(members) != list(range(count)):
            continue
        arrays = [(source.read(members[e]), source.info(members[e]).dtype) for e in range(count)]
        flat = [a.reshape(-1) for a, _ in arrays]
        if len({f.shape[0] for f in flat}) != 1:
            continue
        # Read all experts in step, a slice at a time, so nothing large is held in memory.
        for start in range(0, flat[0].shape[0], _CHUNK):
            block = np.stack(
                [decode(f[start : start + _CHUNK], d).astype(np.float32) for f, (_, d) in zip(flat, arrays)]
            )
            gram += (block @ block.T).astype(np.float64)
    for name in stacked:
        info = source.info(name)
        matrix = source.read(name).reshape(count, -1)
        for start in range(0, matrix.shape[1], _CHUNK):
            block = decode(matrix[:, start : start + _CHUNK], info.dtype).astype(np.float32)
            gram += (block @ block.T).astype(np.float64)
    return gram


class ExpertComparison(ModelAnalyzer):
    id = "experts"
    knowledge = "feature.experts"
    title = "Compare experts"
    description = "Measures how similar the experts in each layer are to one another, and how the router separates them."
    arity = 1

    def analyze(
        self, models: list[ModelSource], params: dict[str, Any], progress: Progress
    ) -> dict[str, Any]:
        source = models[0]
        structure = find(source)
        raw = _raw_layers(source)
        results = []
        for position, entry in enumerate(structure["layers"]):
            progress.update(position / max(len(structure["layers"]), 1), f"Layer {entry['layer']}")
            separate, stacked = raw[entry["layer"]]
            similarity, norms = _cosine(_expert_gram(source, entry, separate, stacked))
            count = entry["experts"]
            off_diagonal = similarity[~np.eye(count, dtype=bool)]
            layer: dict[str, Any] = {
                "layer": entry["layer"],
                "similarity": np.round(similarity, 4).tolist(),
                "norms": norms.tolist(),
                "mean_similarity": float(off_diagonal.mean()) if off_diagonal.size else None,
                # For each expert, how unlike the others it is: 1 minus its average similarity to them.
                "distinctness": (1 - (similarity.sum(axis=1) - 1) / max(count - 1, 1)).tolist(),
            }
            if entry["router"]:
                info = source.info(entry["router"])
                router = decode(source.read(entry["router"]), info.dtype).astype(np.float64)
                if router.shape[0] != count:
                    router = router.T
                router_similarity, router_norms = _cosine(router @ router.T)
                layer["router_similarity"] = np.round(router_similarity, 4).tolist()
                layer["router_norms"] = router_norms.tolist()
            results.append(layer)
        return {"layers": results}


def _raw_layers(source: ModelSource) -> dict[int, tuple[dict[str, dict[int, str]], list[str]]]:
    """Per layer: the per-expert tensors grouped by part, and the stacked tensors."""
    count = _configured(source, _EXPERT_COUNT_KEYS, "expert_count")
    layers: dict[int, tuple[dict[str, dict[int, str]], list[str]]] = {}
    for info in source.tensors:
        index, _ = layer_role(info.name)
        if index is None:
            continue
        separate, stacked = layers.setdefault(index, ({}, []))
        match = _PER_EXPERT.match(info.name)
        if match:
            separate.setdefault(match["part"], {})[int(match["expert"])] = info.name
        elif count and len(info.shape) >= 3 and info.shape[0] == count and _STACKED_NAME.search(info.name):
            stacked.append(info.name)
    return layers
