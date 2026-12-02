"""Netron (https://github.com/lutzroeder/netron), embedded as the graph viewer.

Netron's web client is served from the installed package by ModelDive itself
rather than by ``netron.start``. Netron's bundled server keeps the file it is
showing in a class attribute, so a second model silently replaces the first,
and it reads the whole file into memory for every request. Serving it here
allows one viewer per open model and streams the file from disk.
"""

from __future__ import annotations

import re
import secrets
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from ..core import Availability, Integration, ModelDiveError, ModelSource
from ._embed import VIEWER_HEADERS

# Netron's browser client downloads a model from a server into a single
# in-memory buffer, and browsers cap one buffer at about 2 GiB. This limit only
# applies if the patch below cannot be applied to the installed Netron.
MAX_BYTES = 2_000_000_000

# Netron already knows how to hold a large model: when a file is opened from
# disk it is read in 256 MB pieces into ``browser.FileStream``. Only the
# "open from a server" path uses one big buffer. This swaps that one statement
# for a loop that fetches the same 256 MB pieces with HTTP Range requests and
# hands them to Netron's own FileStream, so the embedded viewer can open models
# of any size the machine has memory for.
_SINGLE_BUFFER_FETCH = "let stream = await this._fetch(url, null, null, progress);"
_CHUNKED_FETCH = """let stream = await (async () => {
                const size = 0x10000000;
                const head = await fetch(url, { method: 'HEAD' });
                const total = Number(head.headers.get('Content-Length'));
                if (!head.ok || !(total > size)) {
                    return this._fetch(url, null, null, progress);
                }
                const chunks = [];
                for (let start = 0; start < total; start += size) {
                    const end = Math.min(start + size, total);
                    const response = await fetch(url, { headers: { Range: `bytes=${start}-${end - 1}` } });
                    if (response.status !== 206) {
                        throw new Error(`The model could not be read in pieces (status ${response.status}).`);
                    }
                    chunks.push(new Uint8Array(await response.arrayBuffer()));
                    progress(end / total * 100);
                }
                return new browser.FileStream(chunks, size, 0, total);
            })();"""


def chunked_client(assets: Path) -> str | None:
    """Netron's browser.js with large-file loading enabled, or ``None`` if it has changed shape."""
    source = (assets / "browser.js").read_text(encoding="utf-8")
    if source.count(_SINGLE_BUFFER_FETCH) != 1 or "browser.FileStream = class" not in source:
        return None
    return source.replace(_SINGLE_BUFFER_FETCH, _CHUNKED_FETCH)


_GRAPH_FORMATS = {".onnx"}
_STATIC_TYPES = {
    ".html": "text/html",
    ".js": "text/javascript",
    ".css": "text/css",
    ".json": "application/json",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".svg": "image/svg+xml",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
    ".pb": "application/octet-stream",
}


def _graph_file(source: ModelSource) -> Path:
    """Netron opens single files; for a folder, pick the file most likely to hold a graph."""
    if source.path.is_file():
        return source.path
    files = [source.path / f for f in source.metadata.get("files", [])]
    if not files:
        raise ModelDiveError("There is no single file in this model for Netron to open.")
    return min(files, key=lambda f: (f.suffix.lower() not in _GRAPH_FORMATS, -f.stat().st_size))


class NetronIntegration(Integration):
    id = "netron"
    knowledge = "tool.netron"
    title = "Netron"
    description = "Interactive computation-graph viewer for ONNX, TFLite, Core ML, Keras and more."

    def __init__(self) -> None:
        # view id -> file. The id is random and acts as the credential: the
        # viewer runs in an iframe, which cannot send the API's bearer token.
        self._views: dict[str, Path] = {}

    def available(self) -> Availability:
        if find_spec("netron") is None:
            return Availability.needs("netron", "The graph view uses Netron.")
        return Availability.yes()

    def launch(self, source: ModelSource) -> dict[str, Any]:
        import netron

        file = _graph_file(source)
        size = file.stat().st_size
        can_chunk = chunked_client(Path(netron.__file__).parent) is not None
        if size > MAX_BYTES and not can_chunk:
            has_graph = file.suffix.lower() in _GRAPH_FORMATS
            raise ModelDiveError(
                f"{file.name} is {size / 1e9:.1f} GB, and Netron's in-browser viewer can only open files "
                "up to about 2 GB because it loads the whole file into memory. "
                + (
                    "The Netron desktop app can open it."
                    if has_graph
                    else f"Nothing is lost here: a {file.suffix} file stores weights but no computation "
                    "graph, so Netron would only list the same tensors the Weights tab shows."
                )
            )
        view = next((v for v, f in self._views.items() if f == file), None)
        if view is None:
            view = secrets.token_urlsafe(16)
            self._views[view] = file
        note = None
        if size > MAX_BYTES:
            note = (
                f"{file.name} in Netron. It is {size / 1e9:.1f} GB and Netron holds the whole file in "
                "browser memory, so loading takes a while and needs that much free RAM."
            )
        return {"url": f"/integrations/{self.id}/{view}/", "file": file.name, "note": note}

    def asgi(self) -> Any:
        import netron
        from starlette.applications import Starlette
        from starlette.exceptions import HTTPException
        from starlette.responses import FileResponse, HTMLResponse, Response
        from starlette.routing import Route

        assets = Path(netron.__file__).parent.resolve()

        def model(request) -> Path:
            file = self._views.get(request.path_params["view"])
            if file is None or not file.is_file():
                raise HTTPException(404)
            return file

        def index(request):
            file = model(request)
            # The same <meta> protocol Netron's own Python server uses to tell
            # the page which file to open. The client resolves the path against
            # the page's own location, so it is given relative to this view.
            meta = "\n".join(
                [
                    '<meta name="type" content="Python">',
                    # Netron treats version 0.0.0 as a development build and leaves its
                    # Google Analytics reporting switched off.
                    '<meta name="version" content="0.0.0">',
                    f'<meta name="file" content="/data/{file.name}">',
                    f'<meta name="name" content="{file.name}">',
                ]
            )
            html = (assets / "index.html").read_text(encoding="utf-8")
            html = re.sub(r'<meta name="version" content=".*">', lambda _: meta, html, count=1)
            response = HTMLResponse(html, headers={"Cache-Control": "no-cache", **VIEWER_HEADERS})
            # Netron asks for cookie consent before reporting usage. Nothing is
            # reported from here, so mark the question as already answered.
            response.set_cookie("consent", "1", path=f"/integrations/{self.id}/", samesite="strict")
            return response

        def data(request):
            # The model, or a file beside it (ONNX keeps large weights in a sibling file).
            file = model(request)
            wanted = (file.parent / request.path_params["name"]).resolve()
            if wanted.parent != file.parent.resolve() or not wanted.is_file():
                raise HTTPException(404)
            return FileResponse(wanted, media_type="application/octet-stream")

        def static(request):
            model(request)
            wanted = (assets / request.path_params["path"]).resolve()
            media_type = _STATIC_TYPES.get(wanted.suffix.lower())
            if assets not in wanted.parents or media_type is None or not wanted.is_file():
                raise HTTPException(404)
            if wanted.name == "browser.js" and (patched := chunked_client(assets)) is not None:
                return Response(patched, media_type=media_type, headers=VIEWER_HEADERS)
            return FileResponse(wanted, media_type=media_type, headers=VIEWER_HEADERS)

        return Starlette(
            routes=[
                Route("/{view}/", index),
                Route("/{view}/data/{name:path}", data),
                Route("/{view}/{path:path}", static),
            ]
        )

    def shutdown(self) -> None:
        self._views.clear()
