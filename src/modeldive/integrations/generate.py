"""The Generate analysis: run an image or video generator and show what happens inside it."""

from __future__ import annotations

from typing import Any

from ..core import Availability, ModelAnalyzer, ModelDiveError, ModelSource, Progress
from . import _diffusion

_MAX_STEPS = 100
_MAX_SIDE = 2048
_MAX_FRAMES = 257


def is_generator(source: ModelSource) -> bool:
    """A diffusion pipeline, or one part of one."""
    config = source.config
    return any(key in config for key in ("components", "model_index", "_class_name", "_diffusers_version"))


def _bounded(params: dict[str, Any], key: str, low: int, high: int) -> int | None:
    value = params.get(key)
    if value in (None, ""):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ModelDiveError(f"{key} must be a whole number.") from None
    if not low <= number <= high:
        raise ModelDiveError(f"{key} must be between {low} and {high}.")
    return number


class Generate(ModelAnalyzer):
    id = "generate"
    knowledge = "feature.generate"
    title = "Generate"
    description = (
        "Runs an image or video generator step by step and shows the picture forming and what its layers do."
    )
    arity = 1

    def available(self) -> Availability:
        if _diffusion.installed():
            return Availability.yes()
        return Availability.needs("generate", "Running image and video generators needs diffusers.")

    def analyze(
        self, models: list[ModelSource], params: dict[str, Any], progress: Progress
    ) -> dict[str, Any]:
        source = models[0]
        can = _diffusion.describe(source)
        if not can["available"]:
            raise ModelDiveError(can["reason"])
        prompt = str(params.get("prompt") or "").strip()
        if not prompt:
            raise ModelDiveError("Describe what to generate.")
        options = {
            "steps": _bounded(params, "steps", 1, _MAX_STEPS) or 12,
            "height": _bounded(params, "height", 16, _MAX_SIDE),
            "width": _bounded(params, "width", 16, _MAX_SIDE),
            "frames": _bounded(params, "frames", 1, _MAX_FRAMES),
            "seed": _bounded(params, "seed", 0, 2**31 - 1) or 0,
            "guidance": params.get("guidance"),
        }
        progress.update(0.02, "Loading the generator: its text encoder, the generator itself and the VAE")
        generator = _diffusion.load(source, params.get("device") or None)
        progress.update(0.1, "Reading the prompt")
        return generator.run(prompt, options, progress, progress.publish)
