import json

import numpy as np
import pytest

from modeldive.analyzers.experts import ExpertComparison, find
from modeldive.core import Progress, default_registry

registry = default_registry(load_plugins=False)


def save(tmp_path, tensors, config):
    from safetensors.numpy import save_file

    save_file(tensors, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(config))
    return registry.open(tmp_path)


def test_experts_stored_separately(tmp_path, rng):
    tensors = {"model.embed.weight": rng.normal(size=(10, 8)).astype(np.float32)}
    base = rng.normal(size=(16, 8)).astype(np.float32)
    for layer in range(2):
        tensors[f"model.layers.{layer}.block_sparse_moe.gate.weight"] = rng.normal(size=(4, 8)).astype(
            np.float32
        )
        tensors[f"model.layers.{layer}.self_attn.q_proj.weight"] = rng.normal(size=(8, 8)).astype(np.float32)
        for expert in range(4):
            # In layer 1, experts 0 and 1 are near copies of each other.
            w1 = (
                base + rng.normal(0, 0.01, base.shape).astype(np.float32)
                if layer == 1 and expert < 2
                else rng.normal(size=(16, 8))
            )
            tensors[f"model.layers.{layer}.block_sparse_moe.experts.{expert}.w1.weight"] = w1.astype(
                np.float32
            )
            tensors[f"model.layers.{layer}.block_sparse_moe.experts.{expert}.w2.weight"] = rng.normal(
                0, 0.01, (8, 16)
            ).astype(np.float32)
    source = save(
        tmp_path, tensors, {"model_type": "mixtral", "num_local_experts": 4, "num_experts_per_tok": 2}
    )

    report = find(source)
    assert (report["is_moe"], report["experts"], report["top_k"]) == (True, 4, 2)
    first = report["layers"][0]
    assert (first["layer"], first["experts"], first["layout"], first["parts"]) == (
        0,
        4,
        "separate",
        ["w1.weight", "w2.weight"],
    )
    assert (
        first["router"] == "model.layers.0.block_sparse_moe.gate.weight"
        and first["params_per_expert"] == 16 * 8 * 2
    )
    assert first["tensors"][2] == "model.layers.0.block_sparse_moe.experts.2.w1.weight"
    expert_params = 2 * 4 * 256
    assert report["expert_params"] == expert_params and report["share"] == pytest.approx(
        expert_params / report["total_params"]
    )
    # Half of each layer's experts run for any one token.
    assert report["active_params"] == report["total_params"] - expert_params // 2

    result = ExpertComparison().analyze([source], {}, Progress())
    untouched, copied = result["layers"]
    similarity = np.array(copied["similarity"])
    np.testing.assert_allclose(np.diag(similarity), 1, atol=1e-4)
    np.testing.assert_allclose(similarity, similarity.T, atol=1e-6)
    assert similarity[0, 1] > 0.99 and abs(similarity[0, 2]) < 0.3 and abs(similarity[2, 3]) < 0.3
    assert copied["mean_similarity"] > untouched["mean_similarity"]
    # The two near-copies are the least distinct experts of their layer.
    assert set(np.argsort(copied["distinctness"])[:2].tolist()) == {0, 1}
    assert np.array(copied["router_similarity"]).shape == (4, 4) and len(copied["router_norms"]) == 4
    # Checked against a direct calculation.
    flat = np.stack(
        [
            np.concatenate(
                [
                    tensors[f"model.layers.0.block_sparse_moe.experts.{e}.{p}.weight"].ravel()
                    for p in ("w1", "w2")
                ]
            )
            for e in range(4)
        ]
    )
    unit = flat / np.linalg.norm(flat, axis=1, keepdims=True)
    np.testing.assert_allclose(untouched["similarity"], unit @ unit.T, atol=1e-4)
    np.testing.assert_allclose(untouched["norms"], np.linalg.norm(flat, axis=1), rtol=1e-5)


def test_experts_stacked_in_one_tensor(tmp_path, rng):
    stacked = rng.normal(size=(3, 6, 8)).astype(np.float32)
    stacked[2] = stacked[0] * 2  # the same direction, twice as large
    router = rng.normal(size=(3, 8)).astype(np.float32)
    source = save(tmp_path, {
        "model.layers.0.mlp.experts.down_proj": stacked,
        "model.layers.0.mlp.gate.weight": router,
        "model.layers.0.mlp.gate_proj.weight": rng.normal(size=(3, 8)).astype(np.float32),  # not a router
        "model.layers.0.attn.weight": rng.normal(size=(3, 8, 8)).astype(np.float32),  # 3-D, but not experts
    }, {"num_experts": 3, "num_experts_per_tok": 1})  # fmt: skip

    report = find(source)
    layer = report["layers"][0]
    assert (layer["layout"], layer["experts"], layer["parts"]) == (
        "stacked",
        3,
        ["model.layers.0.mlp.experts.down_proj"],
    )
    assert layer["router"] == "model.layers.0.mlp.gate.weight" and layer["params_per_expert"] == 48
    assert layer["tensors"] == ["model.layers.0.mlp.experts.down_proj"] * 3

    compared = ExpertComparison().analyze([source], {}, Progress())["layers"][0]
    assert compared["similarity"][0][2] == pytest.approx(1.0, abs=1e-4)
    assert compared["norms"][2] == pytest.approx(2 * compared["norms"][0], rel=1e-5)
    unit = router / np.linalg.norm(router, axis=1, keepdims=True)
    np.testing.assert_allclose(compared["router_similarity"], unit @ unit.T, atol=1e-4)


def test_an_ordinary_model_has_no_experts(safetensors_file):
    report = find(registry.open(safetensors_file))
    assert report["is_moe"] is False and report["layers"] == []
    assert ExpertComparison().analyze([registry.open(safetensors_file)], {}, Progress()) == {"layers": []}


def test_live_routing_and_switching_an_expert_off(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = ["<unk>", "<s>", "the", "cat", "sat", "on", "mat", "dog", "good", "bad"]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="<unk>", bos_token="<s>"
    ).save_pretrained(tmp_path)
    torch.manual_seed(0)
    config = transformers.MixtralConfig(vocab_size=10, hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                                        num_attention_heads=4, num_key_value_heads=2, num_local_experts=5,
                                        num_experts_per_tok=2, max_position_embeddings=64)  # fmt: skip
    transformers.MixtralForCausalLM(config).save_pretrained(tmp_path)
    source = registry.open(tmp_path)
    assert find(source)["experts"] == 5

    live = registry.model_analyzers["live"]

    def run(**controls):
        return live.analyze(
            [source],
            {"text": "the cat sat on", "engine": "torch", "device": "cpu", "controls": controls},
            Progress(),
        )

    plain = run()
    assert (plain["structure"]["experts"], plain["structure"]["experts_per_token"]) == (5, 2)
    routing = np.array(plain["routing"])
    # layers x tokens x experts, each token's scores summing to one.
    assert routing.shape == (3, 5, 5)  # layers, tokens (with the start token), experts
    np.testing.assert_allclose(routing.sum(axis=-1), 1, atol=5e-3)

    favourite = int(routing[1, -1].argmax())
    changed = run(experts_off=[[1, favourite]])
    after = np.array(changed["routing"])
    # The forbidden expert gets nothing, for every token, and the rest is shared out again.
    assert after[1, :, favourite].max() == 0
    np.testing.assert_allclose(after[1].sum(axis=-1), 1, atol=5e-3)
    # Layers before the change route exactly as before; the prediction moves.
    np.testing.assert_allclose(after[0], routing[0], atol=1e-6)
    assert changed["controlled"] is True and changed["shift"] > 0
    # Forbidding every expert is refused rather than breaking the model.
    assert np.array(run(experts_off=[[1, e] for e in range(5)])["routing"])[1].sum() > 0
    np.testing.assert_allclose(np.array(run()["routing"]), routing, atol=1e-6)
