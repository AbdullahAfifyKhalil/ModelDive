import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from modeldive.analyzers.projection import Projection, nearest_rows, principal_axes
from modeldive.core import ModelDiveError, Progress, default_registry
from modeldive.core.tokens import load_tokens, readable
from modeldive.server.app import create_app

registry = default_registry(load_plugins=False)


def reference_pca(x, count):
    centred = x.astype(np.float64) - x.astype(np.float64).mean(axis=0)
    _, singular, vt = np.linalg.svd(centred, full_matrices=False)
    return centred @ vt[:count].T, singular**2 / (len(x) - 1)


@pytest.mark.parametrize("shape", [(200, 12), (30, 5000)])  # tall, and wider than the Gram limit
def test_principal_axes_match_svd(rng, shape):
    x = (rng.normal(size=shape) * np.linspace(3, 0.1, shape[1])).astype(np.float32)
    mean, axes, variance = principal_axes(x, "float32", 3)
    expected, expected_variance = reference_pca(x, 3)
    ours = (x.astype(np.float64) - mean) @ axes.T
    # A principal direction is only defined up to its sign.
    np.testing.assert_allclose(np.abs(ours), np.abs(expected), rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(variance[:3], expected_variance[:3], rtol=1e-5)


def test_nearest_rows_by_cosine(rng):
    x = rng.normal(size=(50, 8)).astype(np.float32)
    x[7] = x[3] * 5  # same direction, different length
    x[9] = -x[3]
    found = nearest_rows(x, "float32", 3, count=5)
    assert found[0][0] == 7 and found[0][1] == pytest.approx(1.0, abs=1e-6)
    unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    expected = np.argsort(unit @ unit[3])[::-1]
    assert [i for i, _ in found] == [i for i in expected if i != 3][:5]
    assert 9 not in [i for i, _ in found]
    with pytest.raises(ModelDiveError):
        nearest_rows(x, "float32", 99)


@pytest.fixture
def embedding_model(tmp_path, rng):
    from safetensors.numpy import save_file

    # Two well separated groups of tokens, so the projection has something to find.
    groups = np.repeat([[4.0, 0, 0, 0, 0, 0], [0, 4.0, 0, 0, 0, 0]], 10, axis=0)
    table = (groups + rng.normal(0, 0.1, (20, 6))).astype(np.float32)
    save_file(
        {
            "embed.weight": table,
            "proj.weight": rng.normal(size=(8, 6)).astype(np.float32),
            "bias": np.zeros(6, np.float32),
        },
        str(tmp_path / "model.safetensors"),
    )
    vocab = {("Ġnum%d" if i < 10 else "name%d") % i: i for i in range(19)}
    (tmp_path / "tokenizer.json").write_text(
        json.dumps(
            {"model": {"type": "BPE", "vocab": vocab}, "added_tokens": [{"id": 19, "content": "<eos>"}]}
        )
    )
    return tmp_path, table


def test_projection_names_tokens_and_separates_groups(embedding_model):
    folder, table = embedding_model
    source = registry.open(folder)
    assert source.tokens()[:2] == ["Ġnum0", "Ġnum1"] and source.tokens()[19] == "<eos>"

    result = Projection().analyze([source], {"tensor": "embed.weight"}, Progress())
    assert (result["rows"], result["cols"], result["shown"], result["labelled"]) == (20, 6, 20, True)
    assert result["label"][0] == "·num0" and result["label"][19] == "<eos>"
    assert result["explained"][0] > 0.9 and sum(result["explained"]) <= 1.0001
    x = np.array(result["x"])
    assert abs(x[:10].mean() - x[10:].mean()) > 5 * max(x[:10].std(), x[10:].std())
    np.testing.assert_allclose(result["norm"], np.linalg.norm(table, axis=1), atol=1e-3)

    # A matrix that is not one row per token is projected too, without token names.
    other = Projection().analyze([source], {"tensor": "proj.weight"}, Progress())
    assert other["labelled"] is False and other["label"] is None and other["shown"] == 8
    with pytest.raises(ModelDiveError, match="at least 4 rows"):
        Projection().analyze([source], {"tensor": "bias"}, Progress())


def test_projection_samples_large_tables(tmp_path, rng, monkeypatch):
    from safetensors.numpy import save_file

    import modeldive.analyzers.projection as projection

    monkeypatch.setattr(projection, "_MAX_POINTS", 50)
    save_file({"w": rng.normal(size=(1000, 4)).astype(np.float32)}, str(tmp_path / "m.safetensors"))
    result = Projection().analyze([registry.open(tmp_path / "m.safetensors")], {"tensor": "w"}, Progress())
    assert result["shown"] == 50 and result["index"][0] == 0 and result["index"][-1] == 999
    assert len(result["x"]) == len(result["norm"]) == 50


def test_umap_method(embedding_model):
    pytest.importorskip("umap")
    folder, _ = embedding_model
    result = Projection().analyze(
        [registry.open(folder)], {"tensor": "embed.weight", "method": "umap"}, Progress()
    )
    assert result["method"] == "umap" and result["explained"] is None and len(result["z"]) == 20
    x = np.array([result["x"], result["y"], result["z"]]).T
    between = np.linalg.norm(x[:10].mean(axis=0) - x[10:].mean(axis=0))
    assert between > 2 * max(np.linalg.norm(x[:10] - x[:10].mean(axis=0), axis=1).mean(), 1e-9)


def test_gguf_vocabulary_names_rows(tmp_path, rng):
    gguf = pytest.importorskip("gguf")
    writer = gguf.GGUFWriter(str(tmp_path / "m.gguf"), "llama")
    words = [f"▁w{i}" for i in range(40)]
    writer.add_array("tokenizer.ggml.tokens", words)
    writer.add_tensor("token_embd.weight", rng.normal(size=(40, 8)).astype(np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    source = registry.open(tmp_path / "m.gguf")
    assert source.tokens() == words
    # The metadata shown to the user still carries only a preview of the long list.
    assert source.metadata["tokenizer.ggml.tokens"]["array_length"] == 40
    result = Projection().analyze([source], {"tensor": "token_embd.weight"}, Progress())
    assert result["label"][5] == "·w5"


def test_token_files_and_display(tmp_path):
    assert load_tokens(tmp_path) is None
    (tmp_path / "vocab.txt").write_text("[PAD]\nhello\n##ing\n")
    assert load_tokens(tmp_path) == ["[PAD]", "hello", "##ing"]
    (tmp_path / "tokenizer.json").write_text(
        json.dumps({"model": {"type": "Unigram", "vocab": [["<unk>", 0], ["▁a", -1.5]]}})
    )
    assert load_tokens(tmp_path) == ["<unk>", "▁a"]
    (tmp_path / "tokenizer.json").write_text("not json")
    assert load_tokens(tmp_path) is None
    assert [readable(t) for t in ("Ġthe", "▁the", "Ċ", "", "a b")] == ["·the", "·the", "↵", "∅", "a·b"]


def test_projection_and_neighbours_over_the_api(embedding_model):
    import time

    folder, _ = embedding_model
    with TestClient(create_app(registry, allowed_hosts=["testserver"])) as client:
        assert "pca" in client.get("/api/capabilities").json()["projection_methods"]
        model_id = client.post("/api/models", json={"path": str(folder)}).json()["id"]
        job = client.post(
            "/api/jobs",
            json={"analyzer": "projection", "models": [model_id], "params": {"tensor": "embed.weight"}},
        ).json()
        for _ in range(200):
            job = client.get(f"/api/jobs/{job['id']}").json()
            if job["status"] not in ("queued", "running"):
                break
            time.sleep(0.02)
        assert job["status"] == "done" and job["result"]["shown"] == 20
        near = client.get(
            f"/api/models/{model_id}/neighbours", params={"name": "embed.weight", "row": 2}
        ).json()
        assert near["label"] == "·num2" and len(near["neighbours"]) == 12
        # The closest tokens to a "num" token are the other "num" tokens.
        assert all(n["label"].startswith("·num") for n in near["neighbours"][:9])
        assert (
            client.get(
                f"/api/models/{model_id}/neighbours", params={"name": "embed.weight", "row": 999}
            ).status_code
            == 400
        )


def test_row_detail_gives_the_values_and_reads_them_in_tokens(tmp_path, rng):
    from safetensors.numpy import save_file

    from modeldive.analyzers.projection import row_detail

    table = rng.normal(0, 0.1, (20, 6)).astype(np.float32)
    table[3] = [5, 0, 0, 0, 0, 0]  # token 3 sits along the first axis
    table[4] = [-5, 0, 0, 0, 0, 0]  # token 4 sits opposite it
    table[7, 2] = 9  # token 7 is extreme in dimension 2
    writer = np.zeros((2, 6), np.float32)
    writer[0] = [2, 0, 0, 0, 0, 0]  # a row that points along the first axis
    save_file({"embed_tokens.weight": table, "head.weight": writer, "mixer.weight": rng.normal(size=(6, 9)).astype(np.float32),
               "odd.weight": rng.normal(size=(5, 7)).astype(np.float32), "long.weight": rng.normal(size=(4, 3000)).astype(np.float32)},
              str(tmp_path / "model.safetensors"))  # fmt: skip
    (tmp_path / "tokenizer.json").write_text(
        json.dumps({"model": {"type": "BPE", "vocab": {f"Ġt{i}": i for i in range(20)}}})
    )
    source = registry.open(tmp_path)

    token = row_detail(source, "embed_tokens.weight", 3)
    assert token["meaning"] == {"kind": "token", "token": "·t3", "id": 3}
    np.testing.assert_allclose(token["values"], table[3], atol=1e-6)
    assert (token["length"], token["stride"]) == (6, 1) and token["norm"] == pytest.approx(5.0)
    assert token["strongest"][0] == {"column": 0, "value": 5.0}

    # As long as an embedding: a direction, read by the tokens it points toward and away from.
    direction = row_detail(source, "head.weight", 0)["meaning"]
    assert direction["kind"] == "direction" and direction["table"] == "embed_tokens.weight"
    assert direction["toward"][0]["token"] == "·t3" and direction["toward"][0]["score"] == pytest.approx(
        1.0, abs=1e-5
    )
    assert direction["away"][0]["token"] == "·t4" and direction["away"][0]["score"] == pytest.approx(
        -1.0, abs=1e-5
    )

    # One row per embedding dimension: read by the tokens with the most of that dimension.
    dimension = row_detail(source, "mixer.weight", 2)["meaning"]
    assert dimension["kind"] == "dimension" and dimension["toward"][0] == {
        "row": 7,
        "token": "·t7",
        "score": 9.0,
    }
    assert dimension["away"][0]["score"] == pytest.approx(float(table[:, 2].min()))

    assert row_detail(source, "odd.weight", 1)["meaning"] == {"kind": "none"}
    # A long row is reduced for plotting, keeping the largest value of each stretch.
    long = row_detail(source, "long.weight", 0)
    assert long["stride"] == 3 and len(long["values"]) == 1000
    with pytest.raises(ModelDiveError, match="no row"):
        row_detail(source, "head.weight", 9)


def test_byte_level_tokens_are_shown_as_their_characters():
    def encoded(text):
        """What a GPT-2 style vocabulary stores for a piece of text."""
        from modeldive.core.tokens import _BYTES

        back = {b: c for c, b in _BYTES.items()}
        return "".join(back[b] for b in text.encode("utf-8"))

    assert encoded("’") == "âĢĻ" and readable(encoded("’")) == "’"
    assert readable(encoded(" مرحبا")) == "·مرحبا" and readable(encoded("日本")) == "日本"
    assert readable("Ġthe") == "·the" and readable("hello") == "hello" and readable("▁the") == "·the"
    # Half of a multi-byte character cannot be shown as text, so it is left alone.
    assert readable(encoded("日")[:2]) == encoded("日")[:2]


def test_row_endpoint(embedding_model):
    folder, _ = embedding_model
    with TestClient(create_app(registry, allowed_hosts=["testserver"])) as client:
        model_id = client.post("/api/models", json={"path": str(folder)}).json()["id"]
        body = client.get(f"/api/models/{model_id}/row", params={"name": "embed.weight", "row": 2}).json()
        assert body["meaning"] == {"kind": "token", "token": "·num2", "id": 2} and len(body["values"]) == 6
        assert (
            client.get(f"/api/models/{model_id}/row", params={"name": "embed.weight", "row": 99}).status_code
            == 400
        )
