"""The Code tab: code that rebuilds a model, and the check that it really does."""

from __future__ import annotations

import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from modeldive.analyzers.codegen import check, generate, skeleton
from modeldive.core import ModelDiveError, default_registry


def _cell(report, cell_id):
    return next(c["code"] for c in report["cells"] if c["id"] == cell_id)


@pytest.fixture
def bare_file(tmp_path, rng):
    """Weights with no configuration: only names and shapes to go on."""

    def tensor(*shape):
        return rng.normal(size=shape).astype(np.float32)

    tensors = {
        "embed.weight": tensor(50, 8),
        "head.weight": tensor(50, 8),
        "head.bias": tensor(50),
        "scale": tensor(1),
    }
    for layer in range(3):
        tensors[f"blocks.{layer}.attn.q.weight"] = tensor(8, 8)
        tensors[f"blocks.{layer}.norm.weight"] = tensor(8)
        tensors[f"blocks.{layer}.conv.weight"] = tensor(4, 8, 3)
        tensors[f"blocks.{layer}.conv.bias"] = tensor(4)
    tensors["odd-name.weight"] = tensor(2, 2)
    tensors["steps"] = np.arange(4, dtype=np.int64)
    path = tmp_path / "bare.safetensors"
    save_file(tensors, str(path))
    return path


def test_layers_are_declared_from_names_and_shapes(bare_file):
    source = default_registry().open(bare_file)
    report = generate(source)
    assert report["approach"] == "skeleton" and report["checkable"]
    code = _cell(report, "architecture")
    # Standard layers are recognised, repeated blocks are written once, and odd names still work.
    assert "nn.Embedding(50, 8)" in code and "nn.Linear(8, 50, bias=True)" in code
    assert "nn.Conv1d(8, 4, kernel_size=3, bias=True)" in code and "Scale(8)" in code
    assert "for _ in range(3))" in code and code.count("class Blocks(") == 1
    assert "self.add_module('odd-name'" in code and "register_buffer('steps'" in code
    for cell in report["cells"]:
        compile(cell["code"], cell["id"], "exec")
    assert "not stored in a weights file" in report["notes"][0]


def test_the_skeleton_creates_exactly_the_tensors_in_the_file(bare_file):
    pytest.importorskip("torch")
    result = check(default_registry().open(bare_file))
    assert result["verdict"] == "exact" and result["matched"] == result["in_file"] == 18
    assert result["parameters"] == result["file_parameters"]


def test_a_known_architecture_is_built_from_its_configuration_and_checked(tmp_path):
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(
        vocab_size=40, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=True,
    )  # fmt: skip
    transformers.LlamaForCausalLM(config).save_pretrained(tmp_path)
    source = default_registry().open(tmp_path)
    report = generate(source)
    assert (report["approach"], report["class"], report["task"]) == ("library", "LlamaForCausalLM", "causal")
    assert [c["id"] for c in report["cells"]] == ["setup", "architecture", "create", "tokenizer", "data", "train", "save", "compare"]  # fmt: skip
    assert "'hidden_size': 16" in _cell(report, "architecture") and "CONTEXT = 64" in _cell(report, "setup")
    for cell in report["cells"]:
        compile(cell["code"], cell["id"], "exec")
    # The tied output layer is one tensor under two names: it is not reported as missing or extra.
    result = check(source)
    assert result["verdict"] == "exact" and result["counts"] == {"missing": 0, "extra": 0, "different": 0}

    # A file that does not hold what the configuration describes is found out.
    tampered = json.loads((tmp_path / "config.json").read_text())
    tampered["hidden_size"] = 32
    (tmp_path / "config.json").write_text(json.dumps(tampered))
    wrong = check(default_registry().open(tmp_path))
    assert wrong["verdict"] == "different" and wrong["counts"]["different"] > 0


def test_the_whole_generated_script_trains_and_saves_a_model(tmp_path):
    """The cells are not just plausible: run in order on some text, they produce a model."""
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = ["<unk>", "<s>", "the", "cat", "sat", "on", "mat", "dog"]
    model_folder = tmp_path / "model"
    config = transformers.LlamaConfig(
        vocab_size=len(words), hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=2, max_position_embeddings=16,
    )  # fmt: skip
    transformers.LlamaForCausalLM(config).save_pretrained(model_folder)
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", bos_token="<s>").save_pretrained(model_folder)  # fmt: skip
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "text.txt").write_text("the cat sat on the mat the dog sat on the mat " * 40)

    report = generate(default_registry().open(model_folder))
    script = "\n\n".join(c["code"] for c in report["cells"])
    script = script.replace("BATCH_SIZE = 8", "BATCH_SIZE = 2").replace("ACCUMULATE = 4", "ACCUMULATE = 1")
    script = script.replace("WARMUP_STEPS = 1000", "WARMUP_STEPS = 2").replace(
        'device = "cuda"', 'device = "cpu" if True else "cuda"'
    )
    import subprocess
    import sys

    run = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, capture_output=True, text=True, timeout=300
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert "missing from this model: []" in run.stdout and "different shapes: []" in run.stdout
    rebuilt = default_registry().open(tmp_path / "model-rebuilt")
    original = default_registry().open(model_folder)
    assert {(t.name, t.shape) for t in rebuilt.tensors} == {(t.name, t.shape) for t in original.tensors}


def test_code_api(bare_file):
    from fastapi.testclient import TestClient

    from modeldive.server.app import create_app

    app = create_app(default_registry(load_plugins=False), token="t", allowed_hosts=["testserver"])
    client = TestClient(app, headers={"Authorization": "Bearer t"})
    model_id = client.post("/api/models", json={"path": str(bare_file)}).json()["id"]
    report = client.get(f"/api/models/{model_id}/code").json()
    assert report["approach"] == "skeleton" and report["filename"] == "bare"
    assert client.post(f"/api/models/{model_id}/code/check").json()["verdict"] == "exact"


def test_nothing_to_write_code_for(tmp_path):
    class Empty:
        tensors: list = []

    with pytest.raises(ModelDiveError):
        generate(Empty())  # type: ignore[arg-type]
    assert skeleton([]).count("class Model(") == 1
