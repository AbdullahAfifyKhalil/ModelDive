"""Finding the models in a local Ollama library.

Ollama keeps each model as an ordinary GGUF file, stored under a content hash
with no extension, plus a small manifest that gives it a name. Reading the
manifests lets ModelDive open an Ollama model by name and tell which Ollama
model a file is.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

_MODEL_LAYER = "application/vnd.ollama.image.model"
_DEFAULT_REGISTRY = "registry.ollama.ai"


def models_dir() -> Path:
    """Where Ollama stores models: ``OLLAMA_MODELS`` if set, otherwise its per-user default."""
    configured = os.environ.get("OLLAMA_MODELS")
    return Path(configured).expanduser() if configured else Path.home() / ".ollama" / "models"


def library() -> list[dict[str, Any]]:
    """Every model in the local Ollama library: its name, weights file and size."""
    root = models_dir()
    manifests = root / "manifests"
    found = []
    if not manifests.is_dir():
        return found
    for manifest in sorted(p for p in manifests.rglob("*") if p.is_file() and not p.name.startswith(".")):
        try:
            layers = json.loads(manifest.read_text(encoding="utf-8")).get("layers") or []
        except (OSError, ValueError, AttributeError):
            continue
        digest = next(
            (layer.get("digest") for layer in layers if layer.get("mediaType") == _MODEL_LAYER), None
        )
        if not digest:
            continue
        blob = root / "blobs" / str(digest).replace(":", "-")
        if not blob.is_file():
            continue
        # manifests/<registry>/<namespace>/<model>/<tag>
        parts = manifest.relative_to(manifests).parts
        if len(parts) < 3:
            continue
        registry, *middle, model, tag = parts
        prefix = [
            p
            for p in ([] if registry == _DEFAULT_REGISTRY else [registry])
            + [m for m in middle if m != "library"]
        ]
        found.append(
            {"name": "/".join([*prefix, f"{model}:{tag}"]), "path": str(blob), "size": blob.stat().st_size}
        )
    return found


def name_for(path: Path) -> str | None:
    """The Ollama name of a weights file, if it is one of the library's."""
    try:
        if path.parent.name != "blobs" or not path.name.startswith("sha256-"):
            return None
        target = str(path.resolve())
    except OSError:
        return None
    return next((m["name"] for m in library() if str(Path(m["path"]).resolve()) == target), None)
