import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from modeldive.core import ModelDiveError, Progress, default_registry  # noqa: E402
from modeldive.integrations.live import Layout  # noqa: E402

registry = default_registry(load_plugins=False)
live = registry.model_analyzers["live"]
TEXT = "the cat sat on"
WORDS = ["<unk>", "<s>", "the", "cat", "sat", "on", "mat", "dog", "good", "bad"]


def save_tokenizer(folder):
    from tokenizers import Tokenizer, models, pre_tokenizers

    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="<unk>", bos_token="<s>"
    ).save_pretrained(folder)


@pytest.fixture(scope="module")
def tiny_llama(tmp_path_factory):
    """A two-layer, four-head Llama with random weights and a ten-word vocabulary."""
    folder = tmp_path_factory.mktemp("tiny-llama")
    save_tokenizer(folder)
    torch.manual_seed(0)
    config = transformers.LlamaConfig(vocab_size=10, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)  # fmt: skip
    transformers.LlamaForCausalLM(config).save_pretrained(folder)
    return folder


@pytest.fixture(scope="module")
def tiny_model(tiny_llama):
    return registry.open(tiny_llama)


@pytest.fixture(scope="module")
def tiny_gpt2(tmp_path_factory):
    """A different architecture: other module names, a learned position table, biased projections."""
    folder = tmp_path_factory.mktemp("tiny-gpt2")
    save_tokenizer(folder)
    torch.manual_seed(1)
    transformers.GPT2LMHeadModel(
        transformers.GPT2Config(vocab_size=10, n_embd=16, n_layer=3, n_head=2, n_positions=64)
    ).save_pretrained(folder)
    return registry.open(folder)


def run(source, **params):
    return live.analyze([source], {"text": TEXT, **params}, Progress())


def started(tokenizer, text=TEXT):
    """The text as ModelDive feeds it: with the start-of-text token in front."""
    return torch.tensor([[tokenizer.bos_token_id, *tokenizer(text)["input_ids"]]])


def probabilities(result):
    return {c["id"]: c["prob"] for c in result["candidates"]}


def test_a_plain_step_shows_the_prediction_and_the_inside(tiny_model):
    result = run(tiny_model)
    # The start-of-text token is added, because this tokenizer leaves it out.
    assert result["tokens"] == ["<s>", "the", "cat", "sat", "on"] and result["controlled"] is False
    assert result["text"] == TEXT
    assert result["structure"] == {"layers": 2, "heads": 4, "can_switch_heads": True, "can_switch_attention": True,
                                   "can_switch_feed_forward": True, "experts": 0, "experts_per_token": 0}  # fmt: skip
    assert "routing" not in result  # not a mixture-of-experts model
    assert (
        result["note"].startswith("Running in PyTorch on ")
        and result["limit"] == 128
        and result["engine"] == "torch"
    )
    probs = [c["prob"] for c in result["candidates"]]
    assert probs == sorted(probs, reverse=True) and sum(probs) == pytest.approx(1.0, abs=1e-4)
    # One reading per layer plus the embeddings; the last one is the model's actual answer.
    assert [step["label"] for step in result["lens"]] == ["embeddings", "layer 1", "layer 2"]
    assert result["lens"][-1]["token"] == result["candidates"][0]["token"]
    assert result["lens"][-1]["prob"] == pytest.approx(probs[0], abs=1e-4)
    # layers x heads x tokens, and each head's attention from the last token sums to one.
    attention = torch.tensor(result["attention"])
    assert attention.shape == (2, 4, 5)
    assert torch.allclose(attention.sum(dim=-1), torch.ones(2, 4), atol=5e-3)
    assert "original" not in result and "shift" not in result


def test_the_cached_step_matches_reading_the_whole_text(tiny_llama, tiny_model):
    """The inside view is computed from the model's cache; it must equal a plain full run."""
    model = transformers.AutoModelForCausalLM.from_pretrained(tiny_llama, attn_implementation="eager").eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(tiny_llama)
    with torch.no_grad():
        full = model(input_ids=started(tokenizer), output_attentions=True)
    expected = full.logits[0, -1].softmax(dim=-1)
    result = run(tiny_model)
    for candidate in result["candidates"]:
        assert candidate["prob"] == pytest.approx(float(expected[candidate["id"]]), abs=2e-4)
    assert torch.allclose(torch.tensor(result["attention"][1]), full.attentions[1][0, :, -1, :], atol=2e-3)


@pytest.mark.parametrize("mode", ["mean", "zero"])
@pytest.mark.parametrize("controls", [
    {"heads_off": [[0, 1]]},
    {"heads_off": [[0, 0], [0, 1], [1, 3]]},
    {"attention_off": [0]},
    {"feed_forward_off": [1]},
])  # fmt: skip
def test_switching_parts_off_changes_the_prediction_and_reports_the_original(tiny_model, controls, mode):
    plain = probabilities(run(tiny_model))
    changed = run(tiny_model, controls={**controls, "mode": mode})
    assert changed["controlled"] is True and 0 < changed["shift"] <= 1
    # The "original" column is exactly what the unmodified model predicts.
    for token, prob in changed["original"].items():
        assert prob == pytest.approx(plain[int(token)], abs=1e-5)
    assert any(abs(c["prob"] - plain[c["id"]]) > 1e-4 for c in changed["candidates"])
    # Nothing is left installed: the next plain run is identical to the first.
    assert probabilities(run(tiny_model)) == pytest.approx(plain, abs=1e-6)


def test_gentle_and_blunt_switch_off_are_different_interventions(tiny_model):
    spec = {"feed_forward_off": [0]}
    gentle = probabilities(run(tiny_model, controls={**spec, "mode": "mean"}))
    blunt = probabilities(run(tiny_model, controls={**spec, "mode": "zero"}))
    assert any(abs(gentle[t] - blunt.get(t, 0)) > 1e-4 for t in gentle)
    # The default is the gentle one.
    assert probabilities(run(tiny_model, controls=spec)) == pytest.approx(gentle, abs=1e-6)


def test_switching_off_one_head_is_not_the_same_as_the_whole_layer(tiny_model):
    one = probabilities(run(tiny_model, controls={"heads_off": [[0, 1]], "mode": "zero"}))
    every = probabilities(run(tiny_model, controls={"heads_off": [[0, h] for h in range(4)], "mode": "zero"}))
    layer = probabilities(run(tiny_model, controls={"attention_off": [0], "mode": "zero"}))
    assert any(abs(one[t] - every[t]) > 1e-4 for t in one)
    # All four heads off silences everything that feeds the output projection (Llama's has no bias).
    assert every == pytest.approx(layer, abs=1e-5)


def test_steering_moves_the_prediction_in_opposite_directions(tiny_model):
    steer = {"layer": 0, "more": "good good", "less": "bad bad"}
    off = run(tiny_model, controls={"steer": {**steer, "strength": 0}})
    assert off["controlled"] is False
    toward = run(tiny_model, controls={"steer": {**steer, "strength": 0.5}})
    away = run(tiny_model, controls={"steer": {**steer, "strength": -0.5}})
    stronger = run(tiny_model, controls={"steer": {**steer, "strength": 1.0}})
    assert 0 < toward["shift"] < stronger["shift"] and away["shift"] > 0
    assert any(
        abs(probabilities(toward)[t] - probabilities(away).get(t, 0)) > 1e-3 for t in probabilities(toward)
    )
    # Missing either prompt means there is no direction to add.
    assert (
        run(tiny_model, controls={"steer": {"layer": 0, "more": "good", "less": "", "strength": 1}})[
            "controlled"
        ]
        is False
    )
    with pytest.raises(ModelDiveError, match="layer"):
        run(tiny_model, controls={"steer": {**steer, "layer": 9, "strength": 1}})
    with pytest.raises(ModelDiveError, match="identically"):
        run(tiny_model, controls={"steer": {"layer": 0, "more": "good", "less": "good", "strength": 1}})


def test_continuing_the_text_uses_the_cache_and_gives_the_same_answer(tiny_llama, tiny_model):
    first = run(tiny_model, generate=5)
    assert len(first["tokens"]) == 10 and first["text"].startswith(TEXT) and len(first["added"].split()) == 5
    # Five cached steps must equal five plain steps that each re-read the whole text.
    model = transformers.AutoModelForCausalLM.from_pretrained(tiny_llama, attn_implementation="eager").eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(tiny_llama)
    ids = started(tokenizer)
    with torch.no_grad():
        for _ in range(5):
            ids = torch.cat([ids, model(input_ids=ids).logits[0, -1].argmax().view(1, 1)], dim=1)
    assert first["tokens"] == [tokenizer.decode([int(i)]) for i in ids[0]]
    # Each added token is the top candidate of the step before it, with or without a control on.
    assert run(tiny_model, generate=1)["tokens"][-1] == run(tiny_model)["candidates"][0]["token"]
    spec = {"feed_forward_off": [0]}
    assert (
        run(tiny_model, generate=1, controls=spec)["tokens"][-1]
        == run(tiny_model, controls=spec)["candidates"][0]["token"]
    )
    sampled = {run(tiny_model, generate=6, temperature=5.0)["text"] for _ in range(6)}
    assert len(sampled) > 1
    long = live.analyze([tiny_model], {"text": " ".join(["the cat"] * 60), "generate": 50}, Progress())
    assert long["at_limit"] is True and len(long["tokens"]) == 128


def test_a_different_architecture_is_found_by_its_shape(tiny_gpt2):
    model = transformers.AutoModelForCausalLM.from_pretrained(tiny_gpt2.path, attn_implementation="eager")
    layout = Layout(model)
    assert len(layout.blocks) == 3 and layout.heads == 2
    assert all(type(p).__name__ == "Conv1D" for p in layout.projection)
    assert all(f is not None for f in layout.feed_forward)

    plain = run(tiny_gpt2)
    assert plain["structure"]["layers"] == 3 and plain["structure"]["can_switch_heads"] is True
    assert len(plain["lens"]) == 4 and torch.tensor(plain["attention"]).shape == (3, 2, 5)
    for controls in ({"heads_off": [[1, 0]]}, {"attention_off": [2]}, {"feed_forward_off": [0]},
                     {"steer": {"layer": 1, "more": "good", "less": "bad", "strength": 0.5}}):  # fmt: skip
        assert run(tiny_gpt2, controls=controls)["shift"] > 0, controls
    assert len(run(tiny_gpt2, generate=6)["tokens"]) == 11
    assert probabilities(run(tiny_gpt2)) == pytest.approx(probabilities(plain), abs=1e-6)


def test_layers_are_found_in_a_model_with_unfamiliar_names():
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.my_attention_thing = torch.nn.Module()
            self.my_attention_thing.first = torch.nn.Linear(4, 4)
            self.my_attention_thing.mixer = torch.nn.Linear(4, 4)
            self.the_ffn = torch.nn.Linear(4, 4)

    class Odd(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("Config", (), {"num_attention_heads": 2})()
            self.unrelated = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(9)])
            self.weird_name = torch.nn.Module()
            self.weird_name.stack = torch.nn.ModuleList([Block() for _ in range(5)])

    layout = Layout(Odd())
    assert len(layout.blocks) == 5
    assert layout.describe() == {"layers": 5, "heads": 2, "can_switch_heads": True, "can_switch_attention": True,
                                 "can_switch_feed_forward": True, "experts": 0, "experts_per_token": 0}  # fmt: skip
    assert layout.projection[0] is layout.blocks[0].my_attention_thing.mixer
    with pytest.raises(ModelDiveError, match="could not find"):
        Layout(torch.nn.Sequential(torch.nn.Linear(4, 4)))


def test_an_mlx_model_runs_with_the_same_predictions(tmp_path):
    """An MLX export keeps the tensor names, drops the tied output layer and marks itself as MLX."""
    from safetensors.numpy import save_file

    original, exported = tmp_path / "original", tmp_path / "mlx"
    original.mkdir()
    exported.mkdir()
    torch.manual_seed(2)
    config = transformers.LlamaConfig(vocab_size=10, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)  # fmt: skip
    model = transformers.LlamaForCausalLM(config)
    model.save_pretrained(original)
    tensors = {n: v.detach().numpy() for n, v in model.state_dict().items() if n != "lm_head.weight"}
    save_file(tensors, str(exported / "model.safetensors"), metadata={"format": "mlx"})
    # The export's config does not say the layers are tied; the missing tensor is the only sign.
    (exported / "config.json").write_text(
        json.dumps({**json.loads((original / "config.json").read_text()), "tie_word_embeddings": False})
    )
    for folder in (original, exported):
        save_tokenizer(folder)

    source = registry.open(exported)
    assert source.format == "mlx" and "lm_head.weight" not in {t.name for t in source.tensors}
    # Asked for by name: on Apple silicon the default for an MLX model is the native engine.
    result = run(source, engine="torch")
    assert "rebuilt in PyTorch from the MLX weights" in result["note"] and result["structure"]["layers"] == 2
    assert probabilities(result) == pytest.approx(probabilities(run(registry.open(original))), abs=1e-5)
    assert run(source, engine="torch", controls={"heads_off": [[0, 0]]})["shift"] > 0


def test_an_onnx_model_predicts_and_continues_without_an_inside_view(tmp_path, rng):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    # The smallest possible language model: look each token up, then score every token.
    embedding = rng.normal(size=(10, 6)).astype(np.float32)
    scores = rng.normal(size=(6, 10)).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["embedding", "input_ids"], ["hidden"]),
            helper.make_node("MatMul", ["hidden", "scores"], ["logits"]),
        ],
        "tiny-lm",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch_size", "sequence_length"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch_size", "sequence_length", 10])],
        initializer=[
            numpy_helper.from_array(embedding, "embedding"),
            numpy_helper.from_array(scores, "scores"),
        ],
    )
    (tmp_path / "onnx").mkdir()
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(tmp_path / "onnx" / "model.onnx"))
    save_tokenizer(tmp_path)  # one level up, as exports are laid out

    source = registry.open(tmp_path / "onnx" / "model.onnx")
    result = run(source)
    expected = np.exp(embedding[5] @ scores)  # "on" is token 5
    expected /= expected.sum()
    assert result["structure"] is None and result["lens"] == [] and "attention" not in result
    assert "ONNX Runtime" in result["note"]
    for candidate in result["candidates"]:
        assert candidate["prob"] == pytest.approx(float(expected[candidate["id"]]), abs=1e-5)
    continued = run(source, generate=3)
    assert len(continued["tokens"]) == 8 and continued["tokens"][5] == WORDS[int(expected.argmax())]


def test_models_that_cannot_be_run_say_why(tmp_path, safetensors_file):
    with pytest.raises(ModelDiveError, match="config.json"):
        live.analyze([registry.open(safetensors_file)], {"text": "hi"}, Progress())
    (tmp_path / "onnx").mkdir()
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))


def test_large_models_never_use_float16():
    """float16 cannot hold the activations of a language model: it overflows to infinity, then NaN."""
    from modeldive.integrations import _runtime

    for device in _runtime.devices():
        assert _runtime._compact_dtype(device) in (torch.bfloat16, None)
    assert not torch.isfinite(torch.tensor(60000.0, dtype=torch.float16) * 2)
    assert torch.isfinite(torch.tensor(60000.0, dtype=torch.bfloat16) * 2)


def poisoned(folder, target):
    """A copy of a model whose embeddings are NaN, as a 16-bit overflow would leave its output."""
    import shutil

    shutil.copytree(folder, target)
    model = transformers.AutoModelForCausalLM.from_pretrained(target)
    with torch.no_grad():
        model.get_input_embeddings().weight.fill_(float("nan"))
    model.save_pretrained(target)
    return target


def test_invalid_numbers_are_reported_not_shown_as_empty_tokens(tiny_llama, tmp_path):
    broken = registry.open(poisoned(tiny_llama, tmp_path / "broken"))
    with pytest.raises(ModelDiveError, match="invalid numbers"):
        live.analyze([broken], {"text": TEXT, "engine": "torch", "device": "cpu"}, Progress())
    with pytest.raises(ModelDiveError, match="invalid numbers"):
        live.analyze([broken], {"text": TEXT, "engine": "torch", "device": "cpu", "generate": 3}, Progress())
    with pytest.raises(ModelDiveError, match="invalid numbers"):
        registry.model_analyzers["probe"].analyze([broken], {"text": TEXT}, Progress())


def test_a_16_bit_failure_is_retried_at_full_precision(tiny_llama, tiny_model, tmp_path, monkeypatch):
    from modeldive.integrations import _runtime

    broken = registry.open(poisoned(tiny_llama, tmp_path / "broken"))
    real_load = _runtime.load
    asked = []

    def load(source, device=None, full=False):
        # Stand in for a large model: its 16-bit form gives NaN, its full-precision form is sound.
        asked.append(full)
        loaded = real_load(tiny_model if full else broken, "cpu")
        return _runtime.Loaded(loaded.tokenizer, loaded.model, loaded.device, loaded.note, compact=not full)

    monkeypatch.setattr(_runtime, "load", load)
    result = live.analyze([tiny_model], {"text": TEXT, "engine": "torch"}, Progress())
    assert asked == [False, True]
    assert "reloaded at full precision" in result["note"]
    assert all(np.isfinite(c["prob"]) and c["token"] for c in result["candidates"])
    assert sum(c["prob"] for c in result["candidates"]) == pytest.approx(1.0, abs=1e-4)


def test_the_whole_text_view_shows_who_reads_whom_and_what_each_layer_changes(tiny_llama, tiny_model):
    model = transformers.AutoModelForCausalLM.from_pretrained(tiny_llama, attn_implementation="eager").eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(tiny_llama)
    leaving = []
    model.model.layers[-1].register_forward_hook(lambda module, args, output: leaving.append(output))
    with torch.no_grad():
        full = model(input_ids=started(tokenizer), output_attentions=True, output_hidden_states=True)
    # The reported last state has the final normalisation applied; the layer's own output has not.
    states = [*full.hidden_states[:-1], leaving[0][0] if isinstance(leaving[0], tuple) else leaving[0]]
    flow = run(tiny_model)["flow"]
    assert len(flow["edges"]) == len(flow["change"]) == 2 and all(len(c) == 5 for c in flow["change"])
    for layer, links in enumerate(flow["edges"]):
        averaged = full.attentions[layer][0].mean(dim=0)
        assert links and all(source <= reader for reader, source, _ in links)  # no token reads ahead
        for reader, source, weight in links:
            assert weight == pytest.approx(float(averaged[reader, source]), abs=2e-3)
        before, after = states[layer][0], states[layer + 1][0]
        expected = (after - before).norm(dim=-1) / before.norm(dim=-1)
        assert flow["change"][layer] == pytest.approx(expected.tolist(), abs=2e-3)
    # Controls reach this view too, and a long text is left out of it.
    assert run(tiny_model, controls={"attention_off": [0]})["flow"]["change"] != flow["change"]
    assert "flow" not in run(tiny_model, text=" ".join(["the cat sat on"] * 30))
