"""Model Explorer (https://github.com/google-ai-edge/model-explorer) as a second graph viewer.

Netron parses the model file inside the browser, so the whole file has to fit
in browser memory. Model Explorer's viewer only receives a description of the
graph, which ModelDive builds here from the file on disk, so the size of the
weights does not matter.

Only Model Explorer's web app is used. Its own server is deliberately not
started: it must be the root of an origin (its pages use absolute URLs), and
it exposes endpoints that read and write arbitrary local files with no
authentication. The small server below serves the same web app plus the three
read-only endpoints the viewer needs, and nothing else.
"""

from __future__ import annotations

import json
import re
import secrets
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

from ..core import Availability, Integration, ModelSource
from ._embed import VIEWER_HEADERS

_HOST = "127.0.0.1"
_SEPARATORS = re.compile(r"[./]+")
_MAX_ATTR = 240
_JSON_ADAPTER = {
    "fileExts": ["json"],
    "type": "adapter",
    "id": "builtin_json",
    "name": "JSON adapter",
    "description": "Convert graphs json data file or tfjs model.",
}
_NO_UPDATE = {"version": "", "runningVersion": "", "releaseUrl": "", "desktopAppUrl": ""}
_TYPES = {
    ".html": "text/html",
    ".js": "text/javascript",
    ".css": "text/css",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".wasm": "application/wasm",
}


def _attr(key: str, value: Any) -> dict[str, str]:
    text = str(value)
    return {"key": key, "value": text if len(text) <= _MAX_ATTR else text[: _MAX_ATTR - 1] + "…"}


def _shape(shape: Any) -> str:
    return " × ".join(str(d) for d in shape) if shape else "scalar"


def computation_graph(source: ModelSource, graph: dict[str, Any]) -> list[dict[str, Any]]:
    """Model Explorer nodes for a real computation graph (see ``ModelSource.graph``)."""
    weights = {t.name: t for t in source.tensors}
    shapes = graph.get("shapes", {})
    nodes: list[dict[str, Any]] = []
    producer: dict[str, tuple[str, str]] = {}  # tensor name -> (node id, output id)

    def outputs(names: list[str]) -> list[dict[str, Any]]:
        described = []
        for index, name in enumerate(names):
            attrs = [_attr("tensor_name", name)]
            if name in shapes:
                attrs.append(_attr("tensor_shape", _shape(shapes[name])))
            described.append({"id": str(index), "attrs": attrs})
        return described

    for item in graph["inputs"]:
        node_id = f"input:{item['name']}"
        producer[item["name"]] = (node_id, "0")
        shapes.setdefault(item["name"], item["shape"])
        nodes.append({"id": node_id, "label": "Input", "namespace": "",
                      "attrs": [_attr("name", item["name"]), _attr("shape", _shape(item["shape"]))],
                      "incomingEdges": [], "outputsMetadata": outputs([item["name"]])})  # fmt: skip

    for index, node in enumerate(graph["nodes"]):
        for position, name in enumerate(node["outputs"]):
            producer[name] = (str(index), str(position))
    for index, node in enumerate(graph["nodes"]):
        # ONNX exporters name nodes like "/model/layers.0/attn/MatMul": a ready-made hierarchy.
        parts = [p for p in node["name"].split("/") if p]
        attrs = [_attr("name", node["name"])] if node["name"] else []
        attrs += [_attr(key, value) for key, value in node["attrs"].items()]
        edges = []
        for position, name in enumerate(node["inputs"]):
            if name in producer:
                source_id, output_id = producer[name]
                edges.append({"sourceNodeId": source_id, "sourceNodeOutputId": output_id,
                              "targetNodeInputId": str(position)})  # fmt: skip
            elif name in weights:
                weight = weights[name]
                attrs.append(_attr(f"weight {position}", f"{name}  ({_shape(weight.shape)}, {weight.dtype})"))
        nodes.append({"id": str(index), "label": node["op"], "namespace": "/".join(parts[:-1]),
                      "attrs": attrs, "incomingEdges": edges, "outputsMetadata": outputs(node["outputs"])})  # fmt: skip

    for item in graph["outputs"]:
        edges = []
        if item["name"] in producer:
            source_id, output_id = producer[item["name"]]
            edges.append(
                {"sourceNodeId": source_id, "sourceNodeOutputId": output_id, "targetNodeInputId": "0"}
            )
        nodes.append({"id": f"output:{item['name']}", "label": "Output", "namespace": "",
                      "attrs": [_attr("name", item["name"])], "incomingEdges": edges, "outputsMetadata": []})  # fmt: skip
    return nodes


def tensor_map(source: ModelSource) -> list[dict[str, Any]]:
    """Model Explorer nodes for a weights-only model: one per tensor, nested by module, no edges."""
    nodes = []
    for info in source.tensors:
        parts = [p for p in _SEPARATORS.split(info.name) if p] or [info.name]
        attrs = [_attr("tensor", info.name), _attr("shape", _shape(info.shape)), _attr("dtype", info.dtype),
                 _attr("parameters", f"{info.numel:,}"), _attr("bytes", f"{info.nbytes:,}")]  # fmt: skip
        nodes.append({"id": info.name, "label": parts[-1], "namespace": "/".join(parts[:-1]),
                      "attrs": attrs, "incomingEdges": [], "outputsMetadata": []})  # fmt: skip
    return nodes


def _local_fonts(html: str, assets: Path) -> str:
    """Point the page's web-font links at the copies shipped inside the package.

    The page asks Google's font server for files that Model Explorer also bundles.
    Outside requests are blocked by the content security policy either way; this
    just lets the fonts load, from disk.
    """

    def local(match: re.Match[str]) -> str:
        name = match.group(1)
        return f"static_files/{name}" if (assets / "static_files" / name).is_file() else match.group(0)

    return re.sub(r"https://fonts\.gstatic\.com/[^)\"'\s]*/([\w-]+\.woff2)", local, html)


def _handler(assets: Path, graphs: dict[int, str], allowed_hosts: set[str]) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def _send(self, status: int, body: bytes = b"", content_type: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            for name, value in VIEWER_HEADERS.items():
                self.send_header(name, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def do_GET(self) -> None:
            # A page on another site that resolves its own name to this machine
            # (DNS rebinding) still sends that name as the Host.
            if self.headers.get("Host") not in allowed_hosts:
                return self._send(HTTPStatus.BAD_REQUEST)
            url = urlparse(self.path)
            if url.path == "/api/v1/load_graphs_json":
                try:
                    key = int(parse_qs(url.query).get("graph_index", [""])[0])
                except ValueError:
                    key = -1
                body = graphs.get(key)
                return self._send(HTTPStatus.OK if body else HTTPStatus.NOT_FOUND, (body or "{}").encode())
            if url.path == "/api/v1/get_extensions":
                return self._send(HTTPStatus.OK, json.dumps([_JSON_ADAPTER]).encode())
            if url.path == "/api/v1/check_new_version":
                # Answered locally, and always "nothing newer": the real check asks PyPI and GitHub.
                return self._send(HTTPStatus.OK, json.dumps(_NO_UPDATE).encode())
            if url.path == "/apistream/server_director":
                # 204 tells the page's EventSource not to reconnect.
                return self._send(HTTPStatus.NO_CONTENT)
            if url.path.startswith(("/api/", "/apipost/", "/apistream/")):
                return self._send(HTTPStatus.NOT_FOUND)
            wanted = (assets / (url.path.lstrip("/") or "index.html")).resolve()
            content_type = _TYPES.get(wanted.suffix.lower())
            if assets not in wanted.parents or content_type is None or not wanted.is_file():
                return self._send(HTTPStatus.NOT_FOUND)
            body = wanted.read_bytes()
            if wanted.name == "index.html":
                body = _local_fonts(body.decode("utf-8"), assets).encode("utf-8")
            self._send(HTTPStatus.OK, body, content_type)

        do_HEAD = do_GET

    return Handler


class ModelExplorerIntegration(Integration):
    id = "model-explorer"
    knowledge = "tool.model_explorer"
    title = "Model Explorer"
    description = "Hierarchical graph viewer that works from the file on disk, so model size is no limit."

    def __init__(self) -> None:
        self._server: ThreadingHTTPServer | None = None
        self._lock = threading.Lock()
        # Random key -> graph JSON. The key is the credential for reading a graph.
        self._graphs: dict[int, str] = {}
        self._keys: dict[Path, tuple[int, bool]] = {}

    def available(self) -> Availability:
        if find_spec("model_explorer") is None:
            return Availability.needs("explorer", "This viewer uses Google's Model Explorer.")
        return Availability.yes()

    def _ensure_server(self) -> int:
        with self._lock:
            if self._server is None:
                import model_explorer

                assets = (Path(model_explorer.__file__).parent / "web_app").resolve()
                server = ThreadingHTTPServer((_HOST, 0), BaseHTTPRequestHandler)
                port = server.server_address[1]
                hosts = {f"{_HOST}:{port}", f"localhost:{port}"}
                server.RequestHandlerClass = _handler(assets, self._graphs, hosts)
                server.daemon_threads = True
                threading.Thread(target=server.serve_forever, name="model-explorer", daemon=True).start()
                self._server = server
            return self._server.server_address[1]

    def launch(self, source: ModelSource) -> dict[str, Any]:
        port = self._ensure_server()
        if source.path not in self._keys:
            graph = source.graph()
            nodes = computation_graph(source, graph) if graph else tensor_map(source)
            key = secrets.randbelow(2**52)  # the viewer parses it as a JavaScript number
            self._graphs[key] = json.dumps({"graphs": [{"id": source.path.name, "nodes": nodes}]})
            self._keys[source.path] = (key, graph is not None)
        key, has_graph = self._keys[source.path]
        data = {"models": [{"url": f"graphs://{source.path.name}/{key}"}]}
        return {
            "url": f"http://{_HOST}:{port}/?data={quote(json.dumps(data))}",
            "file": source.path.name,
            "note": None
            if has_graph
            else "This format stores weights but no computation graph, so this is a map of its tensors "
            "grouped by module. Expand a group to see what is inside; there are no connections to draw.",
        }

    def shutdown(self) -> None:
        with self._lock:
            if self._server is not None:
                self._server.shutdown()
                self._server.server_close()
                self._server = None
        self._graphs.clear()
        self._keys.clear()
