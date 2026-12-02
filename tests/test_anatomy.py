import json

import numpy as np
import pytest

from modeldive.analyzers.anatomy import describe
from modeldive.core import default_registry

registry = default_registry(load_plugins=False)
knowledge = registry.knowledge


def model_folder(tmp_path, config, tensors, readme=None, tokenizer=None):
    from safetensors.numpy import save_file

    save_file(
        {name: np.zeros(shape, np.float32) for name, shape in tensors.items()},
        str(tmp_path / "model.safetensors"),
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    if readme:
        (tmp_path / "README.md").write_text(readme)
    if tokenizer:
        (tmp_path / "tokenizer.json").write_text(
            json.dumps({"added_tokens": [], "model": {"type": tokenizer, "vocab": {}}})
        )
    return describe(registry.open(tmp_path), knowledge)


def by_id(result):
    return {t["id"]: t for t in result["techniques"]}


LLAMA = {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": 16, "num_hidden_layers": 2,
         "num_attention_heads": 8, "num_key_value_heads": 2, "intermediate_size": 48, "vocab_size": 100,
         "max_position_embeddings": 512, "hidden_act": "silu", "rms_norm_eps": 1e-5, "rope_theta": 10000,
         "tie_word_embeddings": True, "_name_or_path": "acme/tiny-llama"}  # fmt: skip
LLAMA_TENSORS = {
    "model.embed_tokens.weight": (100, 16),
    **{f"model.layers.{i}.{n}": s for i in range(2) for n, s in {
        "self_attn.q_proj.weight": (16, 16), "self_attn.k_proj.weight": (4, 16), "self_attn.v_proj.weight": (4, 16),
        "self_attn.o_proj.weight": (16, 16), "mlp.gate_proj.weight": (48, 16), "mlp.up_proj.weight": (48, 16),
        "mlp.down_proj.weight": (16, 48), "input_layernorm.weight": (16,), "post_attention_layernorm.weight": (16,),
    }.items()},
    "model.norm.weight": (16,),
}  # fmt: skip


def test_llama_style_model_is_explained_from_its_own_files(tmp_path):
    card = "---\nlicense: apache-2.0\nbase_model: acme/base\ntags:\n- text\n---\nSee https://arxiv.org/abs/2305.13245 and arxiv.org/pdf/2599.00001v2."
    result = model_folder(tmp_path, LLAMA, LLAMA_TENSORS, readme=card, tokenizer="BPE")

    assert result["family"]["id"] == "architecture.llama" and result["key"] == "llama"
    assert {d["label"]: d["value"] for d in result["dimensions"]} == {
        "Layers": 2, "Width": 16, "Attention heads": 8, "Key/value heads": 2,
        "Feed-forward width": 48, "Vocabulary": 100, "Context length": 512,
    }  # fmt: skip
    assert result["stack"] == [
        "Token embedding: 100 tokens, each a vector of 16 numbers",
        "2 identical blocks, each: attention with 8 heads sharing 2 key/value heads, then a feed-forward block 48 wide",
        "Final normalisation",
        "Output layer scoring every token, reusing the embedding matrix",
    ]

    found = by_id(result)
    assert found["technique.gqa"]["evidence"] == "8 query heads share 2 key/value heads"
    assert found["technique.rope"] == {
        **found["technique.rope"],
        "evidence": "base frequency 10000",
        "basis": "config",
    }
    assert found["technique.rmsnorm"]["basis"] == "config"
    assert (
        found["technique.swiglu"]["basis"] == "weights"
        and "gate_proj" in found["technique.swiglu"]["evidence"]
    )
    assert found["technique.tied_embeddings"]["basis"] == "config"
    assert found["technique.subword_tokenizer"]["evidence"] == "BPE (tokenizer.json)"
    # Wiring that leaves no trace is included, and labelled as such.
    assert found["technique.pre_norm"]["basis"] == "typical"
    assert "technique.learned_positions" not in found and "technique.layernorm" not in found
    assert found["technique.gqa"]["links"][0]["url"] == "https://arxiv.org/abs/2305.13245"

    card = result["card"]
    assert {"label": "Licence", "value": "apache-2.0"} in card["facts"]
    assert {"label": "Built from", "value": "acme/base"} in card["facts"]
    # A paper the library knows gets its title; an unknown one keeps its identifier.
    assert card["papers"] == [
        {
            "label": "GQA: Training Generalized Multi-Query Transformer Models (2023)",
            "url": "https://arxiv.org/abs/2305.13245",
        },
        {"label": "arXiv:2599.00001", "url": "https://arxiv.org/abs/2599.00001"},
    ]
    assert card["links"] == [
        {"label": "acme/tiny-llama on Hugging Face", "url": "https://huggingface.co/acme/tiny-llama"}
    ]


def test_gpt2_style_model(tmp_path):
    config = {"model_type": "gpt2", "n_layer": 1, "n_embd": 8, "n_head": 2, "vocab_size": 50, "n_positions": 64,
              "activation_function": "gelu_new"}  # fmt: skip
    tensors = {"wte.weight": (50, 8), "wpe.weight": (64, 8), "h.0.ln_1.weight": (8,), "h.0.ln_1.bias": (8,),
               "h.0.attn.c_attn.weight": (8, 24), "h.0.mlp.c_fc.weight": (8, 32), "ln_f.weight": (8,), "ln_f.bias": (8,)}  # fmt: skip
    result = model_folder(tmp_path, config, tensors)
    found = by_id(result)
    assert result["family"]["id"] == "architecture.gpt2"
    assert found["technique.learned_positions"]["evidence"] == "tensor wpe.weight"
    assert found["technique.layernorm"]["basis"] == "weights" and "technique.rmsnorm" not in found
    assert found["technique.gelu"]["evidence"] == 'activation "gelu_new"'
    assert found["technique.tied_embeddings"]["basis"] == "weights"
    assert "technique.gqa" not in found and "technique.rope" not in found and "technique.swiglu" not in found


def test_gguf_metadata_is_enough(tmp_path, rng):
    gguf = pytest.importorskip("gguf")
    writer = gguf.GGUFWriter(str(tmp_path / "m.gguf"), "llama")
    writer.add_uint32("llama.block_count", 4)
    writer.add_uint32("llama.embedding_length", 64)
    writer.add_uint32("llama.attention.head_count", 8)
    writer.add_uint32("llama.attention.head_count_kv", 1)
    writer.add_float32("llama.rope.freq_base", 10000.0)
    writer.add_string("tokenizer.ggml.model", "gpt2")
    writer.add_string("general.license", "mit")
    weights = rng.normal(0, 0.05, (4, 64)).astype(np.float32)
    writer.add_tensor(
        "blk.0.attn_q.weight",
        gguf.quants.quantize(weights, gguf.GGMLQuantizationType.Q8_0),
        raw_dtype=gguf.GGMLQuantizationType.Q8_0,
    )
    writer.add_tensor("blk.0.attn_norm.weight", np.ones(64, np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    result = describe(registry.open(tmp_path / "m.gguf"), knowledge)
    found = by_id(result)
    assert result["family"]["id"] == "architecture.llama"
    assert {d["label"]: d["value"] for d in result["dimensions"]} == {
        "Layers": 4,
        "Width": 64,
        "Attention heads": 8,
        "Key/value heads": 1,
    }
    assert found["technique.mqa"]["evidence"] == "8 query heads share 1 key/value head"
    assert found["technique.gguf_quantization"]["evidence"] == "tensor types Q8_0"
    assert found["technique.rmsnorm"]["basis"] == "weights"
    assert found["technique.subword_tokenizer"]["evidence"].startswith("BPE")
    assert {"label": "Licence", "value": "mit"} in result["card"]["facts"]


def test_lora_convolution_and_batchnorm_are_recognised_from_names(tmp_path):
    adapter = (
        model_folder(
            tmp_path / "a",
            {},
            {"layers.0.q_proj.lora_A.weight": (4, 16), "layers.0.q_proj.lora_B.weight": (16, 4)},
        )
        if (tmp_path / "a").mkdir() is None
        else None
    )
    assert "technique.lora" in by_id(adapter) and adapter["family"] is None

    (tmp_path / "b").mkdir()
    cnn = model_folder(tmp_path / "b", {"model_type": "resnet"}, {
        "conv1.weight": (8, 3, 7, 7), "bn1.weight": (8,), "bn1.bias": (8,), "bn1.running_mean": (8,),
        "layer1.0.conv1.weight": (8, 8, 3, 3), "layer1.0.conv2.weight": (8, 8, 3, 3), "fc.weight": (10, 8),
    })  # fmt: skip
    found = by_id(cnn)
    assert cnn["family"]["id"] == "architecture.resnet" and cnn["stack"] == []
    assert "technique.batchnorm" in found and "technique.convolution" in found
    assert "technique.layernorm" not in found and found["technique.residual"]["basis"] == "typical"


def test_every_listed_technique_and_family_exists():
    from modeldive.knowledge.architectures import MODEL_TYPES, TYPICAL

    for entry in set(MODEL_TYPES.values()) | set(TYPICAL) | {t for ts in TYPICAL.values() for t in ts}:
        assert entry in knowledge, entry
    for entry in knowledge.values():
        if entry.kind == "technique":
            assert entry.group and entry.links, entry.id
        if entry.kind == "architecture":
            assert any("arxiv.org" in url or "openai.com" in url for _, url in entry.links), entry.id


def test_architecture_endpoint(tmp_path):
    from fastapi.testclient import TestClient

    from modeldive.server.app import create_app

    model_folder(tmp_path, LLAMA, LLAMA_TENSORS)
    with TestClient(create_app(registry, allowed_hosts=["testserver"])) as client:
        model_id = client.post("/api/models", json={"path": str(tmp_path)}).json()["id"]
        body = client.get(f"/api/models/{model_id}/architecture").json()
    assert body["family"]["title"] == "Llama" and len(body["techniques"]) >= 8
