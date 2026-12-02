import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from modeldive.core import ModelDiveError, Progress, default_registry, ollama
from modeldive.core.summary import summarize
from modeldive.server import files

registry = default_registry(load_plugins=False)
WORDS = ["<unk>", "<s>", "the", "cat", "sat", "on", "mat", "dog", "good", "bad"]


def write_gguf(path, rng, quantised=False):
    gguf = pytest.importorskip("gguf")
    writer = gguf.GGUFWriter(str(path), "llama")
    writer.add_uint32("llama.block_count", 1)
    writer.add_tensor("token_embd.weight", rng.normal(size=(10, 8)).astype(np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.fixture
def ollama_library(tmp_path, rng, monkeypatch):
    """A folder laid out like Ollama's: weights under their hash, and a manifest naming them."""
    root = tmp_path / "ollama-models"
    (root / "blobs").mkdir(parents=True)
    staging = tmp_path / "model.gguf"
    write_gguf(staging, rng)
    digest = hashlib.sha256(staging.read_bytes()).hexdigest()
    blob = root / "blobs" / f"sha256-{digest}"
    staging.rename(blob)
    layers = [{"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{digest}"},
              {"mediaType": "application/vnd.ollama.image.template", "digest": "sha256:" + "0" * 64}]  # fmt: skip
    for parts in (("registry.ollama.ai", "library", "tiny", "latest"), ("registry.ollama.ai", "someone", "tiny", "q4"),
                  ("example.com", "team", "other", "1")):  # fmt: skip
        manifest = root.joinpath("manifests", *parts)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({"layers": layers}))
    # A manifest whose weights are missing, and one that is not valid JSON, are skipped.
    broken = root / "manifests" / "registry.ollama.ai" / "library" / "gone" / "latest"
    broken.parent.mkdir(parents=True)
    broken.write_text(
        json.dumps({"layers": [{"mediaType": layers[0]["mediaType"], "digest": "sha256:" + "f" * 64}]})
    )
    (broken.parent / "bad").write_text("not json")
    monkeypatch.setenv("OLLAMA_MODELS", str(root))
    return root, blob


def test_ollama_models_are_found_named_and_opened(ollama_library):
    root, blob = ollama_library
    names = [m["name"] for m in ollama.library()]
    assert names == ["example.com/team/other:1", "tiny:latest", "someone/tiny:q4"]
    assert all(m["path"] == str(blob) and m["size"] == blob.stat().st_size for m in ollama.library())
    assert ollama.name_for(blob) == "example.com/team/other:1"
    assert ollama.name_for(root / "blobs" / "sha256-nope") is None and ollama.name_for(root) is None

    # The file has no extension; it is recognised by its contents and shown under its Ollama name.
    source = registry.open(blob)
    assert source.format == "gguf" and summarize(source)["name"] == "example.com/team/other:1"

    assert {"name": "Ollama models", "path": "ollama:"} in files.roots()
    listing = files.listing("ollama:", set())
    assert [e["name"] for e in listing["entries"]] == names and listing["entries"][0]["kind"] == "file"


def test_no_ollama_library_means_no_ollama_entry(tmp_path, monkeypatch):
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "missing"))
    assert ollama.library() == []
    assert all(r["path"] != "ollama:" for r in files.roots())


def test_extensionless_files_are_only_claimed_when_they_are_gguf(tmp_path):
    (tmp_path / "README").write_text("hello")
    with pytest.raises(ModelDiveError, match="Unrecognised"):
        registry.open(tmp_path / "README")


class FakeOllama(BaseHTTPRequestHandler):
    """Answers like Ollama's /api/generate, recording what it was asked."""

    asked: list[dict] = []
    logprobs = True

    def log_message(self, *args):
        pass

    def do_GET(self):
        self._send({"version": "0.0.0"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.asked.append(body)
        count = body["options"]["num_predict"]
        answer = {
            "response": " on the mat" if count > 1 else " on",
            "prompt_eval_count": len(body["prompt"].split()),
        }
        if FakeOllama.logprobs:
            ranked = [
                {"token": " on", "logprob": float(np.log(0.6))},
                {"token": " in", "logprob": float(np.log(0.3))},
            ]
            answer["logprobs"] = [{"token": " on", "logprob": ranked[0]["logprob"], "top_logprobs": ranked}]
        self._send(answer)

    def _send(self, payload):
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def fake_ollama(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_HOST", f"127.0.0.1:{server.server_address[1]}")
    FakeOllama.asked, FakeOllama.logprobs = [], True
    yield FakeOllama
    server.shutdown()


def test_the_ollama_engine_reports_predictions_and_continues_text(ollama_library, fake_ollama):
    from modeldive.integrations import engines
    from modeldive.integrations.live import engines_for

    _, blob = ollama_library
    source = registry.open(blob)
    listed = {e["id"]: e for e in engines_for(source)["engines"]}
    assert listed["ollama"]["available"] is True and listed["ollama"]["inside"] is False
    assert "example.com/team/other:1" in listed["ollama"]["detail"]

    result = engines.run_ollama(source, "the cat sat", 0, 0.0, Progress())
    assert [(c["token"], round(c["prob"], 3)) for c in result["candidates"]] == [(" on", 0.6), (" in", 0.3)]
    assert result["text"] == "the cat sat" and result["added"] == "" and result["token_count"] == 3
    sent = fake_ollama.asked[-1]
    # The text goes exactly as written, to the model the file belongs to.
    assert (sent["model"], sent["raw"], sent["options"]["num_predict"]) == (
        "example.com/team/other:1",
        True,
        1,
    )

    continued = engines.run_ollama(source, "the cat sat", 5, 0.7, Progress())
    assert continued["text"] == "the cat sat on the mat" and continued["added"] == " on the mat"
    assert [a["options"] for a in fake_ollama.asked[-2:]] == [
        {"num_predict": 5, "temperature": 0.7},
        {"num_predict": 1, "temperature": 0.0},
    ]
    assert fake_ollama.asked[-1]["prompt"] == "the cat sat on the mat"

    # An Ollama too old to report probabilities still continues text, and says why there are none.
    fake_ollama.logprobs = False
    old = engines.run_ollama(source, "the cat sat", 0, 0.0, Progress())
    assert old["candidates"] == [] and "update Ollama" in old["note"]


def test_the_ollama_engine_explains_when_ollama_is_not_running(ollama_library, monkeypatch):
    from modeldive.integrations import engines
    from modeldive.integrations.live import engines_for

    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:9")  # nothing listens here
    _, blob = ollama_library
    source = registry.open(blob)
    entry = next(e for e in engines_for(source)["engines"] if e["id"] == "ollama")
    assert entry["available"] is False and "ollama serve" in entry["reason"]
    with pytest.raises(ModelDiveError, match="ollama serve"):
        engines.run_ollama(source, "hi", 0, 0.0, Progress())


def test_a_file_outside_ollama_is_not_offered_ollama(tmp_path, rng, monkeypatch):
    from modeldive.integrations.live import engines_for

    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "none"))
    write_gguf(tmp_path / "m.gguf", rng)
    ids = [e["id"] for e in engines_for(registry.open(tmp_path / "m.gguf"))["engines"]]
    assert "ollama" not in ids and "llama.cpp" in ids and "torch" in ids


def test_engines_offered_depend_on_the_format(safetensors_file, tmp_path, rng):
    from modeldive.integrations.live import engines_for

    plain = engines_for(registry.open(safetensors_file))
    assert [e["id"] for e in plain["engines"]] == ["torch"]
    listed = plain["engines"][0]
    if listed["available"]:
        assert listed["devices"][-1] == "cpu" and plain["default"] == "torch"

    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    graph = helper.make_graph(
        [helper.make_node("Identity", ["w"], ["y"])],
        "g",
        [],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
        initializer=[numpy_helper.from_array(rng.normal(size=2).astype(np.float32), "w")],
    )
    onnx.save(helper.make_model(graph), str(tmp_path / "m.onnx"))
    offered = engines_for(registry.open(tmp_path / "m.onnx"))
    assert [(e["id"], e["inside"]) for e in offered["engines"]] == [("onnx", False)]


def test_the_native_mlx_engine_matches_pytorch(tmp_path):
    """The same tiny model, run natively in MLX and in PyTorch, must predict and react alike."""
    pytest.importorskip("mlx_lm")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from safetensors.numpy import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers

    torch.manual_seed(3)
    config = transformers.LlamaConfig(vocab_size=10, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)  # fmt: skip
    model = transformers.LlamaForCausalLM(config)
    model.save_pretrained(tmp_path)
    (tmp_path / "model.safetensors").unlink()
    tensors = {n: v.detach().numpy() for n, v in model.state_dict().items() if n != "lm_head.weight"}
    save_file(tensors, str(tmp_path / "model.safetensors"), metadata={"format": "mlx"})
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="<unk>", bos_token="<s>"
    ).save_pretrained(tmp_path)

    source = registry.open(tmp_path)
    live = registry.model_analyzers["live"]
    from modeldive.integrations.live import engines_for

    offered = engines_for(source)
    assert offered["default"] == "mlx" and [e["id"] for e in offered["engines"]] == ["mlx", "torch"]

    def run(engine, **params):
        return live.analyze([source], {"text": "the cat sat on", "engine": engine, **params}, Progress())

    def probs(result):
        return {c["id"]: c["prob"] for c in result["candidates"]}

    native, converted = run("mlx"), run("torch", device="cpu")
    assert native["engine"] == "mlx" and "MLX" in native["note"] and native["tokens"] == converted["tokens"]
    assert native["structure"] == converted["structure"]
    # The whole-text view is the same picture whichever engine draws it.
    assert [[link[:2] for link in layer] for layer in native["flow"]["edges"]] == [
        [link[:2] for link in layer] for layer in converted["flow"]["edges"]
    ]
    assert np.allclose(native["flow"]["change"], converted["flow"]["change"], atol=0.02)
    assert probs(native) == pytest.approx(probs(converted), abs=2e-4)
    # The inside view agrees too: attention from the last token, and each layer's reading.
    np.testing.assert_allclose(native["attention"], converted["attention"], atol=3e-3)
    assert [s["token"] for s in native["lens"]] == [s["token"] for s in converted["lens"][1:]]

    for controls in ({"heads_off": [[0, 1]], "mode": "zero"}, {"attention_off": [1], "mode": "zero"},
                     {"feed_forward_off": [0], "mode": "mean"},
                     {"steer": {"layer": 0, "more": "good", "less": "bad", "strength": 0.5}}):  # fmt: skip
        a, b = run("mlx", controls=controls), run("torch", device="cpu", controls=controls)
        assert a["shift"] > 0 and a["shift"] == pytest.approx(b["shift"], abs=5e-3), controls
    # Nothing stays swapped in: a plain run afterwards is unchanged.
    assert probs(run("mlx")) == pytest.approx(probs(native), abs=1e-6)
    assert run("mlx", generate=5)["tokens"] == run("torch", device="cpu", generate=5)["tokens"]
