"""Models whose tokenizer files are missing or damaged, and borrowing a vocabulary from elsewhere."""

from __future__ import annotations

import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from modeldive.core import ModelDiveError, default_registry
from modeldive.core.tokens import diagnose
from modeldive.server.workspace import Workspace

WORDS = [f"word{i}" for i in range(30)]


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELDIVE_HOME", str(tmp_path / "home"))
    return Workspace(default_registry())


@pytest.fixture
def model(tmp_path, rng):
    """A model folder whose download left the tokenizer out."""
    folder = tmp_path / "model"
    folder.mkdir()
    save_file(
        {
            "model.embed_tokens.weight": rng.normal(size=(30, 8)).astype(np.float32),
            "model.layers.0.mlp.weight": rng.normal(size=(16, 8)).astype(np.float32),
        },
        folder / "model.safetensors",
    )
    (folder / "config.json").write_text(json.dumps({"model_type": "llama", "vocab_size": 30}))
    (folder / "tokenizer_config.json").write_text("{}")
    return folder


def _tokenizer_json(path, words):
    path.write_text(json.dumps({"model": {"type": "BPE", "vocab": {w: i for i, w in enumerate(words)}}}))
    return path


def test_missing_and_damaged_tokenizers_are_explained(model, workspace):
    assert "no tokenizer.json" in diagnose(model)
    whole = json.dumps({"model": {"vocab": {w: i for i, w in enumerate(WORDS)}}})
    (model / "tokenizer.json").write_text(whole[: len(whole) // 2])
    assert "damaged" in diagnose(model) and "interrupted" in diagnose(model)

    model_id = workspace.open(str(model))["id"]
    status = workspace.vocabulary(model_id)
    assert status["tokens"] == 0 and "damaged" in status["problem"]
    detail = workspace.row(model_id, "model.embed_tokens.weight", 3)
    assert detail["meaning"]["kind"] == "none" and detail["has_vocabulary"] is False

    _tokenizer_json(model / "tokenizer.json", WORDS)
    assert diagnose(model) is None


def test_vocabulary_borrowed_from_another_copy(model, workspace, tmp_path):
    model_id = workspace.open(str(model))["id"]
    workspace.row(model_id, "model.embed_tokens.weight", 3)  # cached without names, must not stay so

    wrong = _tokenizer_json(tmp_path / "other.json", WORDS[:12])
    with pytest.raises(ModelDiveError, match="not this model's vocabulary"):
        workspace.borrow_vocabulary(model_id, str(wrong))
    with pytest.raises(ModelDiveError, match="does not exist"):
        workspace.borrow_vocabulary(model_id, str(tmp_path / "nowhere"))

    right = _tokenizer_json(tmp_path / "tokenizer.json", WORDS)
    status = workspace.borrow_vocabulary(model_id, str(right))
    assert status == {"tokens": 30, "problem": None, "borrowed_from": str(right.resolve())}
    detail = workspace.row(model_id, "model.embed_tokens.weight", 3)
    assert detail["has_vocabulary"] and detail["meaning"] == {"kind": "token", "token": "word3", "id": 3}
    assert workspace.row(model_id, "model.layers.0.mlp.weight", 0)["meaning"]["kind"] == "direction"

    # The choice is remembered, so the model has its token names the next time it is opened.
    again = Workspace(default_registry())
    assert again.vocabulary(again.open(str(model))["id"])["tokens"] == 30


def test_vocabulary_borrowed_from_a_gguf(model, workspace, tmp_path, rng):
    gguf = pytest.importorskip("gguf")
    path = tmp_path / "copy.gguf"
    writer = gguf.GGUFWriter(str(path), "llama")
    writer.add_array("tokenizer.ggml.tokens", WORDS)
    writer.add_tensor("token_embd.weight", rng.normal(size=(30, 8)).astype(np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    model_id = workspace.open(str(model))["id"]
    assert workspace.borrow_vocabulary(model_id, str(path))["tokens"] == 30
    assert workspace.row(model_id, "model.embed_tokens.weight", 7)["meaning"]["token"] == "word7"


def test_vocabulary_api(model, workspace, tmp_path):
    from fastapi.testclient import TestClient

    from modeldive.server.app import create_app

    app = create_app(default_registry(load_plugins=False), token="t", allowed_hosts=["testserver"])
    client = TestClient(app, headers={"Authorization": "Bearer t"})
    model_id = client.post("/api/models", json={"path": str(model)}).json()["id"]
    assert "no tokenizer.json" in client.get(f"/api/models/{model_id}/vocabulary").json()["problem"]
    right = _tokenizer_json(tmp_path / "tokenizer.json", WORDS)
    assert client.post(f"/api/models/{model_id}/vocabulary", json={"path": str(right)}).json()["tokens"] == 30
    refused = client.post(f"/api/models/{model_id}/vocabulary", json={"path": str(tmp_path / "missing")})
    assert refused.status_code == 400
