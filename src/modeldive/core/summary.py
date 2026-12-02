"""Whole-model facts that need no tensor values: totals, dtype mix, module tree."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from . import modality, ollama
from .source import ModelSource

_SEPARATORS = re.compile(r"[./]+")


def module_tree(source: ModelSource) -> dict[str, Any]:
    """Nest tensors by the dotted (or slashed) components of their names."""
    root: dict[str, Any] = {"name": "", "params": 0, "bytes": 0, "tensors": 0, "children": {}}
    for info in source.tensors:
        parts = [p for p in _SEPARATORS.split(info.name) if p] or [info.name]
        node = root
        for part in parts:
            node["params"] += info.numel
            node["bytes"] += info.nbytes
            node["tensors"] += 1
            child = node["children"].get(part)
            if child is None:
                child = {"name": part, "params": 0, "bytes": 0, "tensors": 0, "children": {}}
                node["children"][part] = child
            node = child
        node["params"] += info.numel
        node["bytes"] += info.nbytes
        node["tensors"] += 1
        node["tensor"] = info.name

    def finish(node: dict[str, Any]) -> dict[str, Any]:
        node["children"] = [finish(c) for c in node["children"].values()]
        return node

    return finish(root)


def summarize(source: ModelSource) -> dict[str, Any]:
    by_dtype: dict[str, dict[str, int]] = defaultdict(lambda: {"params": 0, "bytes": 0, "tensors": 0})
    for info in source.tensors:
        bucket = by_dtype[info.dtype]
        bucket["params"] += info.numel
        bucket["bytes"] += info.nbytes
        bucket["tensors"] += 1
    return {
        # An Ollama model is stored under a hash; show the name people know it by.
        "name": ollama.name_for(source.path) or source.path.name,
        "path": str(source.path),
        "format": source.format,
        "params": sum(t.numel for t in source.tensors),
        "bytes": sum(t.nbytes for t in source.tensors),
        "tensor_count": len(source.tensors),
        "dtypes": [
            {"dtype": dtype, **totals}
            for dtype, totals in sorted(by_dtype.items(), key=lambda kv: -kv[1]["bytes"])
        ],
        "kind": modality.detect(source),
        "metadata": source.metadata,
        "config": source.config,
        "extras": source.extras(),
    }
