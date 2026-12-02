"""Running image and video generators: what is recorded, and what is said when one cannot be run."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
from safetensors.numpy import save_file

from modeldive.core import ModelDiveError, Progress, default_registry
from modeldive.integrations import _diffusion
from modeldive.integrations.generate import Generate, is_generator
from modeldive.integrations.live import engines_for


def _part(folder, name, rng):
    (folder / name).mkdir(parents=True)
    save_file({"blocks.0.attn.to_q.weight": rng.normal(size=(8, 8)).astype(np.float32)}, str(folder / name / "model.safetensors"))  # fmt: skip
    (folder / name / "config.json").write_text(json.dumps({"_class_name": "WanTransformer3DModel"}))


def test_a_generator_that_cannot_be_run_says_why(tmp_path, rng):
    pytest.importorskip("diffusers")
    registry = default_registry()
    generate = registry.model_analyzers["generate"]
    assert isinstance(generate, Generate) and generate.available().ok

    # One part on its own, with no pipeline around it.
    _part(tmp_path / "alone", "transformer", rng)
    alone = registry.open(tmp_path / "alone" / "transformer")
    assert is_generator(alone) and "model_index.json" in _diffusion.describe(alone)["reason"]
    assert engines_for(alone)["engines"] == [] and engines_for(alone)["generator"]["available"] is False

    def pipeline(name, index):
        folder = tmp_path / name
        _part(folder, "transformer", rng)
        (folder / "model_index.json").write_text(json.dumps(index))
        return registry.open(folder)

    unknown = pipeline(
        "unknown", {"_class_name": "NoSuchPipeline", "transformer": ["diffusers", "WanTransformer3DModel"]}
    )
    assert "no pipeline called NoSuchPipeline" in _diffusion.describe(unknown)["reason"]
    # Code that ships inside the model folder is never run.
    custom = pipeline(
        "custom", {"_class_name": "WanPipeline", "transformer": ["my_code.model", "MyTransformer"]}
    )
    assert "does not run code that comes with a model" in _diffusion.describe(custom)["reason"]
    missing = pipeline("missing", {"_class_name": "WanPipeline", "transformer": ["diffusers", "WanTransformer3DModel"], "vae": ["diffusers", "AutoencoderKLWan"]})  # fmt: skip
    assert "vae folder is missing" in _diffusion.describe(missing)["reason"]
    with pytest.raises(ModelDiveError, match="vae folder is missing"):
        generate.analyze([missing], {"prompt": "a cat"}, Progress())


def test_settings_are_checked_before_anything_is_loaded(tmp_path, rng, monkeypatch):
    pytest.importorskip("diffusers")
    folder = tmp_path / "model"
    _part(folder, "transformer", rng)
    (folder / "model_index.json").write_text(json.dumps({"_class_name": "WanPipeline", "transformer": ["diffusers", "WanTransformer3DModel"]}))  # fmt: skip
    source = default_registry().open(folder)
    generate = Generate()
    with pytest.raises(ModelDiveError, match="Describe what to generate"):
        generate.analyze([source], {"prompt": "  "}, Progress())
    with pytest.raises(ModelDiveError, match="steps must be between"):
        generate.analyze([source], {"prompt": "a cat", "steps": 5000}, Progress())


def test_latents_become_pictures_whatever_their_layout():
    rng = np.random.default_rng(0)
    assert _diffusion._grid(64, 1.0) == (8, 8) and _diffusion._grid(32, 0.5) == (4, 8)
    assert _diffusion._grid(7, 1.0) is None

    class Latents:
        def __init__(self, value):
            self.value = value

        def __getitem__(self, key):
            return Latents(self.value[key])

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.value

    image = _diffusion._latent_picture(Latents(rng.normal(size=(1, 4, 8, 8))), 1.0, 1)
    video = _diffusion._latent_picture(Latents(rng.normal(size=(1, 4, 5, 8, 8))), 1.0, 5)
    packed = _diffusion._latent_picture(Latents(rng.normal(size=(1, 64, 16))), 1.0, 1)
    assert image.shape == (4, 8, 8) and video.shape == (4, 8, 8) and packed.shape == (16, 8, 8)
    pictures = _diffusion._previews([image, None, image * 0.5])
    assert pictures[1] is None and all(
        p.startswith("data:image/png;base64,") for p in (pictures[0], pictures[2])
    )
    assert pictures[0] != pictures[2]  # the same colouring applied to different latents


@pytest.mark.skipif(
    not os.environ.get("MODELDIVE_TEST_PIPELINE"),
    reason="set MODELDIVE_TEST_PIPELINE to a small diffusers pipeline",
)
def test_a_real_pipeline_is_run_and_recorded():
    source = default_registry().open(os.environ["MODELDIVE_TEST_PIPELINE"])
    shared = []
    control = Progress(on_partial=shared.append)
    result = Generate().analyze([source], {"prompt": "a red cat on a mat", "steps": 3, "device": "cpu", "height": 32, "width": 32, "frames": 5}, control)  # fmt: skip
    assert len(result["steps"]) == 3 == len(result["work"]) == len(shared)
    assert result["steps"][0]["moved"] is None and all(s["moved"] is not None for s in result["steps"][1:])
    assert result["blocks"] and all(len(row) == len(result["blocks"]) for row in result["work"])
    assert ("image" in result) != ("frames" in result)
    attention = result["attention"]
    assert (
        len(attention["overall"]) == len(attention["words"])
        and len(attention["overall"][0]) == attention["grid"]
    )
