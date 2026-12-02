"""The Logic tab: how data becomes the model, told with the model's own numbers."""

from __future__ import annotations

import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from modeldive.analyzers.logic import explain
from modeldive.core import default_registry
from modeldive.integrations.live import engines_for

TABS = {"overview", "architecture", "code", "logic", "lab", "weights", "map", "experts", "health", "compare", "graph", "probe", "live"}  # fmt: skip


def _well_formed(report, registry):
    for step in report["steps"]:
        assert step["title"] and step["text"]
        assert all(link["tab"] in TABS for link in step["links"])
        assert all(k in registry.knowledge for k in step["knowledge"]), step["knowledge"]
        assert (step["cell"] is None) == (step["cell_title"] is None)


def test_a_language_model_is_explained_with_its_own_numbers(tmp_path):
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(
        vocab_size=40, hidden_size=16, intermediate_size=32, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=True,
    )  # fmt: skip
    transformers.LlamaForCausalLM(config).save_pretrained(tmp_path)
    registry = default_registry()
    source = registry.open(tmp_path)
    report = explain(source)
    _well_formed(report, registry)
    assert report["shape"] == "language" and len(report["steps"]) == 7
    tokens, vectors, layers, prediction, *_, saved = report["steps"]
    assert {"label": "Vocabulary", "value": "40"} in tokens["facts"]
    # The embedding step names the real table and links straight to it.
    assert {"label": "The table", "value": "model.embed_tokens.weight"} in vectors["facts"]
    assert {"tab": "weights", "label": "Open the table and its embedding space", "tensor": "model.embed_tokens.weight"} in vectors["links"]  # fmt: skip
    assert {"label": "Layers", "value": "3"} in layers["facts"] and "stack of 3 layers" in layers["text"]
    assert "reuses the embedding table" in prediction["text"]
    assert saved["cell_title"].endswith("Save") and vectors["cell"] == "architecture"


def test_generators_and_bare_files_get_their_own_account(tmp_path, rng):
    registry = default_registry()
    part = tmp_path / "transformer"
    part.mkdir()
    save_file(
        {"blocks.0.attn.weight": rng.normal(size=(8, 8)).astype(np.float32)}, str(part / "model.safetensors")
    )
    (part / "config.json").write_text(
        json.dumps({"_class_name": "WanTransformer3DModel", "model_type": "t2v"})
    )
    source = registry.open(part)
    report = explain(source)
    _well_formed(report, registry)
    assert report["shape"] == "pipeline" and report["approach"] == "skeleton"
    assert any("removes" in s["title"] or "remove it" in s["title"] for s in report["steps"])
    # It is not offered a token-predicting engine; the Generate view says what can be done with it.
    offered = engines_for(source)
    assert offered["engines"] == [] and offered["generator"]["available"] is False
    assert (
        "model_index.json" in offered["generator"]["reason"] or "diffusers" in offered["generator"]["reason"]
    )

    bare = tmp_path / "bare.safetensors"
    save_file({"a.weight": rng.normal(size=(4, 4)).astype(np.float32)}, str(bare))
    other = explain(registry.open(bare))
    _well_formed(other, registry)
    assert other["shape"] == "other" and other["steps"][0]["title"] == "Data goes in as numbers"


def test_logic_api(tmp_path, rng):
    from fastapi.testclient import TestClient

    from modeldive.server.app import create_app

    bare = tmp_path / "bare.safetensors"
    save_file({"a.weight": rng.normal(size=(4, 4)).astype(np.float32)}, str(bare))
    app = create_app(default_registry(load_plugins=False), token="t", allowed_hosts=["testserver"])
    client = TestClient(app, headers={"Authorization": "Bearer t"})
    model_id = client.post("/api/models", json={"path": str(bare)}).json()["id"]
    assert client.get(f"/api/models/{model_id}/logic").json()["shape"] == "other"
