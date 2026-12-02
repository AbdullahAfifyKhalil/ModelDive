import json
import urllib.error
import urllib.request
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import pytest

from modeldive.core import default_registry
from modeldive.integrations.model_explorer import ModelExplorerIntegration, computation_graph, tensor_map

registry = default_registry(load_plugins=False)


@pytest.fixture
def onnx_file(tmp_path, rng):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    w = rng.normal(size=(8, 4)).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "proj.weight"], ["h"], name="/model/layers.0/proj/MatMul"),
            helper.make_node("Relu", ["h"], ["a"], name="/model/layers.0/Relu"),
            helper.make_node("Concat", ["a", "h"], ["y"], name="/model/Concat", axis=1),
        ],
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 8])],
        initializer=[numpy_helper.from_array(w, "proj.weight")],
        value_info=[helper.make_tensor_value_info("h", TensorProto.FLOAT, ["batch", 4])],
    )
    path = tmp_path / "model.onnx"
    onnx.save(helper.make_model(graph), str(path))
    return path


def test_computation_graph_keeps_real_connections(onnx_file):
    source = registry.open(onnx_file)
    nodes = {n["id"]: n for n in computation_graph(source, source.graph())}
    assert [n["label"] for n in nodes.values()] == ["Input", "MatMul", "Relu", "Concat", "Output"]
    matmul, relu, concat = nodes["0"], nodes["1"], nodes["2"]
    assert matmul["namespace"] == "model/layers.0/proj" and concat["namespace"] == "model"
    # x comes from the graph input; the weight is an attribute, not a node.
    assert matmul["incomingEdges"] == [
        {"sourceNodeId": "input:x", "sourceNodeOutputId": "0", "targetNodeInputId": "0"}
    ]
    assert {"key": "weight 1", "value": "proj.weight  (8 × 4, float32)"} in matmul["attrs"]
    assert relu["incomingEdges"][0]["sourceNodeId"] == "0"
    assert [(e["sourceNodeId"], e["targetNodeInputId"]) for e in concat["incomingEdges"]] == [
        ("1", "0"),
        ("0", "1"),
    ]
    assert {"key": "axis", "value": "1"} in concat["attrs"]
    assert {"key": "tensor_shape", "value": "batch × 4"} in matmul["outputsMetadata"][0]["attrs"]
    assert nodes["output:y"]["incomingEdges"][0]["sourceNodeId"] == "2"


def test_tensor_map_nests_weights_by_module(safetensors_file, weights):
    nodes = {n["id"]: n for n in tensor_map(registry.open(safetensors_file))}
    assert set(nodes) == set(weights)
    node = nodes["encoder.layer.0.weight"]
    assert (node["label"], node["namespace"]) == ("weight", "encoder/layer/0")
    assert {"key": "shape", "value": "48 × 32"} in node["attrs"] and node["incomingEdges"] == []
    assert nodes["steps"]["namespace"] == ""


def fetch(url, host=None, headers=False):
    request = urllib.request.Request(url, headers={"Host": host} if host else {})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return (response.status, response.headers) if headers else (response.status, response.read())
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def test_viewer_server_serves_only_what_the_viewer_needs(onnx_file, safetensors_file):
    pytest.importorskip("model_explorer")
    integration = ModelExplorerIntegration()
    try:
        launched = integration.launch(registry.open(onnx_file))
        assert launched["note"] is None
        url = urlparse(launched["url"])
        base = f"http://{url.netloc}"
        model_url = json.loads(unquote(parse_qs(url.query)["data"][0]))["models"][0]["url"]
        key = model_url.rsplit("/", 1)[1]
        assert model_url == f"graphs://model.onnx/{key}"

        status, page = fetch(f"{base}/")
        assert status == 200 and b"Model Explorer" in page
        # Fonts the package bundles are served from it; the rest stay blocked by the policy.
        assert b"url(static_files/" in page
        status, body = fetch(f"{base}/api/v1/load_graphs_json?graph_index={key}")
        graph = json.loads(body)["graphs"][0]
        assert status == 200 and graph["id"] == "model.onnx" and len(graph["nodes"]) == 5
        assert json.loads(fetch(f"{base}/api/v1/get_extensions")[1])[0]["id"] == "builtin_json"

        # A weights-only model gets a tensor map and says so; reopening reuses the same graph.
        weights_only = integration.launch(registry.open(safetensors_file))
        assert "no computation graph" in weights_only["note"]
        assert integration.launch(registry.open(onnx_file))["url"] == launched["url"]

        # Graphs need their key, and none of Model Explorer's file-access endpoints exist.
        assert fetch(f"{base}/api/v1/load_graphs_json?graph_index=0")[0] == 404
        assert fetch(f"{base}/api/v1/load_graphs_json?graph_index=abc")[0] == 404
        assert fetch(f"{base}/api/v1/read_text_file?path={onnx_file}")[0] == 404
        assert fetch(f"{base}/api/v1/send_command?json=%7B%7D")[0] == 404
        assert fetch(f"{base}/../server.py")[0] == 404
        assert fetch(f"{base}/%2e%2e/server.py")[0] == 404
        # DNS rebinding: the request arrives here but names another host.
        assert fetch(f"{base}/api/v1/load_graphs_json?graph_index={key}", host="evil.example")[0] == 400
        assert fetch(f"{base}/apistream/server_director")[0] == 204

        # The viewer may only talk to this server, and is told there is no update to fetch.
        for path in ("/", "/api/v1/get_extensions"):
            policy = fetch(f"{base}{path}", headers=True)[1]["Content-Security-Policy"]
            assert "connect-src 'self' data: blob:" in policy and "default-src 'self' data: blob:" in policy
        assert json.loads(fetch(f"{base}/api/v1/check_new_version")[1])["version"] == ""
    finally:
        integration.shutdown()
