"""Directory listings for the "open a model" dialog.

A browser cannot hand a local web app the real path of a picked file, so the
server lists the filesystem itself, showing only folders and model files.
"""

from __future__ import annotations

import os
import string
import sys
from pathlib import Path
from typing import Any

from ..core import ModelDiveError, ollama

_MODEL_MARKERS = ("config.json", "model_index.json")


def roots() -> list[dict[str, str]]:
    places = [("Home", Path.home()), ("Working folder", Path.cwd())]
    if sys.platform == "win32":
        drives = [Path(f"{letter}:\\") for letter in string.ascii_uppercase]
        places += [(str(d), d) for d in drives if d.exists()]
    else:
        places.append(("/", Path("/")))
        cache = Path.home() / ".cache" / "huggingface" / "hub"
        if cache.is_dir():
            places.append(("Hugging Face cache", cache))
        if sys.platform == "darwin" and Path("/Volumes").is_dir():
            places += [(v.name, v) for v in sorted(Path("/Volumes").iterdir()) if v.is_dir()]
    listed = [{"name": name, "path": str(path)} for name, path in places]
    if ollama.library():
        listed.append({"name": "Ollama models", "path": OLLAMA})
    return listed


OLLAMA = "ollama:"


def _ollama_listing() -> dict[str, Any]:
    models = ollama.library()
    return {
        "path": "Ollama models",
        "parent": None,
        "is_model": False,
        "entries": [
            {"name": m["name"], "path": m["path"], "kind": "file", "size": m["size"]} for m in models
        ],
        "roots": roots(),
    }


def listing(path: str | None, extensions: set[str]) -> dict[str, Any]:
    if path == OLLAMA:
        return _ollama_listing()
    folder = Path(path).expanduser() if path else Path.home()
    if not folder.is_dir():
        raise ModelDiveError(f"Not a folder: {folder}")
    folder = folder.resolve()
    entries = []
    try:
        with os.scandir(folder) as scan:
            for item in scan:
                if item.name.startswith("."):
                    continue
                try:
                    if item.is_dir():
                        is_model = any((Path(item.path) / m).is_file() for m in _MODEL_MARKERS)
                        entries.append({"name": item.name, "path": item.path,
                                        "kind": "model" if is_model else "folder", "size": None})  # fmt: skip
                    elif Path(item.name).suffix.lower() in extensions:
                        entries.append({"name": item.name, "path": item.path,
                                        "kind": "file", "size": item.stat().st_size})  # fmt: skip
                except OSError:
                    continue
    except PermissionError:
        raise ModelDiveError(f"Permission denied: {folder}") from None
    entries.sort(key=lambda e: (e["kind"] == "file", e["name"].lower()))
    return {
        "path": str(folder),
        "parent": str(folder.parent) if folder.parent != folder else None,
        "is_model": any((folder / m).is_file() for m in _MODEL_MARKERS),
        "entries": entries,
        "roots": roots(),
    }
