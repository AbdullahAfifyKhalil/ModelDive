"""The execution boundary, and guards on paths and resources."""

from __future__ import annotations

from pathlib import Path

# Libraries that can build or run a model. No module of the laboratory may import them.
FORBIDDEN_IMPORTS = frozenset(
    {"torch", "transformers", "diffusers", "mlx", "mlx_lm", "llama_cpp", "onnxruntime", "tensorflow", "jax", "accelerate"}
)  # fmt: skip
# Checkpoint formats that run code when loaded. Refused outright.
PICKLE_SUFFIXES = frozenset({".pt", ".pth", ".bin", ".pkl", ".pickle", ".ckpt"})


class LabError(Exception):
    """A problem to report to the user as it stands. ``code`` is stable for scripts."""

    def __init__(self, message: str, code: str = "error"):
        super().__init__(message)
        self.code = code


def checkpoint_file(path: Path) -> Path:
    if path.suffix.lower() in PICKLE_SUFFIXES:
        raise LabError(
            f"{path.name} is a pickle-based checkpoint. Loading one can run code, so it is refused; "
            "convert it to safetensors with a tool you trust first.",
            "pickle_refused",
        )
    if path.suffix.lower() != ".safetensors":
        raise LabError(f"{path.name} is not a .safetensors file.", "unsupported_format")
    return path


def inside(root: Path, candidate: Path) -> Path:
    """``candidate`` resolved, provided it stays within ``root``. Symlinks may not lead outside it."""
    resolved, base = candidate.resolve(), root.resolve()
    if resolved != base and base not in resolved.parents:
        raise LabError(f"{candidate} leads outside {root}.", "path_traversal")
    return resolved


def output_directory(path: Path, sources: list[Path]) -> Path:
    """An output directory that cannot overwrite a source checkpoint."""
    resolved = path.resolve()
    for source in sources:
        base = source.resolve()
        # Nothing is written into a checkpoint folder, nor directly beside a checkpoint file.
        within = base.is_dir() and (resolved == base or base in resolved.parents)
        if within or resolved in (base, base.parent):
            raise LabError(
                "The output directory must be outside the checkpoint's own folder.", "output_in_source"
            )
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved
