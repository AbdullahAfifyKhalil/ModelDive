import time

import pytest
from fastapi.testclient import TestClient

from modeldive.core import default_registry
from modeldive.server.app import create_app

TOKEN = "secret-token"


@pytest.fixture
def client():
    app = create_app(default_registry(load_plugins=False), token=TOKEN, allowed_hosts=["testserver"])
    with TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"}) as c:
        yield c


def wait(client, job_id):
    for _ in range(200):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_requires_token_and_local_host(safetensors_file):
    app = create_app(default_registry(load_plugins=False), token=TOKEN, allowed_hosts=["testserver"])
    with TestClient(app) as anonymous:
        assert anonymous.get("/api/models").status_code == 401
        assert anonymous.get("/api/fs").status_code == 401
        wrong = {"Authorization": "Bearer nope"}
        assert (
            anonymous.post("/api/models", json={"path": str(safetensors_file)}, headers=wrong).status_code
            == 401
        )
    # A page on another origin that resolves to this machine sends its own Host.
    with TestClient(
        app, base_url="http://evil.example", headers={"Authorization": f"Bearer {TOKEN}"}
    ) as rebound:
        assert rebound.get("/api/models").status_code == 400


def test_open_inspect_and_close(client, safetensors_file, weights):
    opened = client.post("/api/models", json={"path": str(safetensors_file)})
    assert opened.status_code == 200
    summary = opened.json()
    assert summary["format"] == "safetensors" and summary["tensor_count"] == len(weights)
    assert summary["params"] == sum(w.size for w in weights.values())
    # Opening the same path twice reuses the session.
    assert client.post("/api/models", json={"path": str(safetensors_file)}).json()["id"] == summary["id"]

    model_id = summary["id"]
    detail = client.get(f"/api/models/{model_id}").json()
    assert len(detail["tensors"]) == len(weights) and detail["tree"]["tensors"] == len(weights)

    name = "encoder.layer.0.weight"
    stats = client.get(f"/api/models/{model_id}/tensors/stats", params={"name": name}).json()
    assert stats["std"] == pytest.approx(float(weights[name].astype("float64").std()), rel=1e-6)
    spectral = client.get(f"/api/models/{model_id}/tensors/spectral", params={"name": name}).json()
    assert spectral["full_rank"] == 32
    preview = client.get(f"/api/models/{model_id}/tensors/preview", params={"name": name}).json()
    assert len(preview["values"]) == preview["rows"] * preview["cols"]
    bias = client.get(
        f"/api/models/{model_id}/tensors/spectral", params={"name": "encoder.layer.0.bias"}
    ).json()
    assert "skipped" in bias

    assert client.get(f"/api/models/{model_id}/tensors/stats", params={"name": "nope"}).status_code == 400
    assert client.get(f"/api/models/{model_id}/tensors/bogus", params={"name": name}).status_code == 404
    assert client.delete(f"/api/models/{model_id}").json() == {"ok": True}
    assert client.get(f"/api/models/{model_id}").status_code == 404
    assert client.get("/api/models").json() == []


def test_open_errors_are_readable(client, tmp_path):
    missing = client.post("/api/models", json={"path": str(tmp_path / "nope.safetensors")})
    assert missing.status_code == 400 and "does not exist" in missing.json()["detail"]


def test_jobs(client, safetensors_file, weights):
    model_id = client.post("/api/models", json={"path": str(safetensors_file)}).json()["id"]
    started = client.post("/api/jobs", json={"analyzer": "scan", "models": [model_id]}).json()
    job = wait(client, started["id"])
    assert job["status"] == "done" and len(job["result"]["tensors"]) == len(weights)
    assert [i["name"] for i in job["result"]["issues"]] == ["encoder.layer.0.bias"]

    diff = client.post("/api/jobs", json={"analyzer": "diff", "models": [model_id, model_id]}).json()
    result = wait(client, diff["id"])["result"]
    assert result["changed"] == 0 and result["identical"] == len(weights)

    assert client.post("/api/jobs", json={"analyzer": "diff", "models": [model_id]}).status_code == 400
    assert client.post("/api/jobs", json={"analyzer": "nope", "models": []}).status_code == 404


def test_capabilities_and_file_listing(client, safetensors_file):
    caps = client.get("/api/capabilities").json()
    assert {r["format"] for r in caps["readers"]} >= {"safetensors", "gguf", "onnx", "pytorch", "directory"}
    assert {a["id"] for a in caps["tensor_analyzers"]} == {"stats", "preview", "spectral"}
    assert {a["id"] for a in caps["model_analyzers"]} >= {"scan", "diff", "probe"}

    (safetensors_file.parent / "notes.txt").write_text("x")
    (safetensors_file.parent / "sub").mkdir()
    listing = client.get("/api/fs", params={"path": str(safetensors_file.parent)}).json()
    assert [(e["name"], e["kind"]) for e in listing["entries"]] == [
        ("sub", "folder"),
        ("model.safetensors", "file"),
    ]
    assert listing["parent"] and listing["roots"]
    assert client.get("/api/fs", params={"path": str(safetensors_file)}).status_code == 400


def test_netron_integration(client, safetensors_file):
    pytest.importorskip("netron")
    model_id = client.post("/api/models", json={"path": str(safetensors_file)}).json()["id"]
    launched = client.post("/api/integrations/netron/launch", json={"model": model_id}).json()
    assert launched["file"] == "model.safetensors"
    url = launched["url"]
    # Launching again reuses the viewer rather than replacing it.
    assert client.post("/api/integrations/netron/launch", json={"model": model_id}).json()["url"] == url

    # The viewer is loaded by an iframe, which sends no bearer token.
    page = TestClient(client.app)
    index = page.get(url)
    assert index.status_code == 200 and "X-Frame-Options" not in index.headers
    # Netron's usage reporting is off, and it will not ask for consent to something that never happens.
    assert '<meta name="version" content="0.0.0">' in index.text
    assert index.cookies.get("consent") == "1"
    # The viewer may only talk to the server it came from: no analytics, no update checks.
    for response in (index, page.get(f"{url}index.js")):
        policy = response.headers["Content-Security-Policy"]
        assert "connect-src 'self' data: blob:" in policy and "default-src 'self' data: blob:" in policy
        assert "http" not in policy.replace("http://127.0.0.1:*", "").replace("http://localhost:*", "")
    assert '<meta name="file" content="/data/model.safetensors">' in index.text
    assert page.get(f"{url}index.js").status_code == 200

    body = safetensors_file.read_bytes()
    assert page.get(f"{url}data/model.safetensors").content == body
    ranged = page.get(f"{url}data/model.safetensors", headers={"Range": "bytes=8-23"})
    assert ranged.status_code == 206 and ranged.content == body[8:24]

    (safetensors_file.parent / "secret").mkdir()
    (safetensors_file.parent / "secret" / "key.txt").write_text("x")
    for bad in (
        "data/secret/key.txt",
        "data/../model.safetensors",
        "data/nope.bin",
        "server.py",
        "../app.py",
    ):
        assert page.get(f"{url}{bad}").status_code == 404, bad
    assert page.get("/integrations/netron/not-a-view/").status_code == 404


def test_netron_loads_large_files_in_pieces_and_explains_the_limit_otherwise(
    client, safetensors_file, monkeypatch
):
    pytest.importorskip("netron")
    from modeldive.integrations import netron

    monkeypatch.setattr(netron, "MAX_BYTES", 100)
    model_id = client.post("/api/models", json={"path": str(safetensors_file)}).json()["id"]

    # Normally a large file is loaded in pieces, with a note about the memory it needs.
    launched = client.post("/api/integrations/netron/launch", json={"model": model_id}).json()
    assert "browser memory" in launched["note"]
    script = TestClient(client.app).get(f"{launched['url']}browser.js").text
    assert "new browser.FileStream(chunks, size, 0, total)" in script and "Range: `bytes=" in script
    assert netron._SINGLE_BUFFER_FETCH not in script

    # If a future Netron no longer matches the patch, fall back to explaining the limit.
    monkeypatch.setattr(netron, "chunked_client", lambda assets: None)
    refused = client.post("/api/integrations/netron/launch", json={"model": model_id})
    assert refused.status_code == 400
    assert "2 GB" in refused.json()["detail"] and "Weights tab" in refused.json()["detail"]
