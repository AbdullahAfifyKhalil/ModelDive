"""The HTTP API and static UI.

The server is meant for one person on their own machine, but any web page that
person visits can still try to reach ``127.0.0.1``. Two things stop that: the
Host header must name this machine (defeating DNS rebinding), and every API
call must carry the random token handed to the UI at launch.
"""

from __future__ import annotations

import hmac
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .. import __version__
from ..core import ModelDiveError, Registry, default_registry
from . import files
from .workspace import NotFound, Workspace

STATIC_DIR = Path(__file__).parent / "static"
LOCAL_HOSTS = ["127.0.0.1", "localhost", "[::1]"]


class OpenRequest(BaseModel):
    path: str


class JobRequest(BaseModel):
    analyzer: str
    models: list[str] = []
    params: dict[str, Any] = {}


class LaunchRequest(BaseModel):
    model: str


class _UI(StaticFiles):
    """Serves the built UI. Asset files are content-hashed and can be cached
    forever, but index.html must be revalidated or an upgrade stays invisible."""

    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        if response.headers.get("content-type", "").startswith("text/html"):
            response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(
    registry: Registry | None = None,
    token: str | None = None,
    allowed_hosts: list[str] | None = None,
    static_dir: Path = STATIC_DIR,
) -> FastAPI:
    registry = registry or default_registry()
    workspace = Workspace(registry)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        workspace.shutdown()

    app = FastAPI(title="ModelDive", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.workspace = workspace
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts or LOCAL_HOSTS)

    def authorize(authorization: str | None = Header(default=None)) -> None:
        if token is None:
            return
        supplied = (authorization or "").removeprefix("Bearer ").strip()
        if not hmac.compare_digest(supplied.encode(), token.encode()):
            raise HTTPException(401, "Missing or invalid session token. Relaunch ModelDive.")

    @app.exception_handler(NotFound)
    async def _not_found(_: Request, exc: NotFound):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(ModelDiveError)
    async def _bad_request(_: Request, exc: ModelDiveError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    # Handlers are plain functions so FastAPI runs them in its thread pool:
    # they read from disk and crunch numbers, which must not block the loop.
    api = APIRouter(prefix="/api", dependencies=[Depends(authorize)])

    @api.get("/capabilities")
    def capabilities():
        from ..analyzers.projection import Projection

        return {"version": __version__, "projection_methods": Projection.methods(), **registry.describe()}

    @api.get("/knowledge")
    def knowledge():
        return [entry.to_dict() for entry in registry.knowledge.values()]

    @api.get("/fs")
    def browse(path: str | None = None):
        extensions = {e for r in registry.readers if r.available().ok for e in r.extensions}
        return files.listing(path, extensions)

    @api.get("/models")
    def list_models():
        return workspace.summaries()

    @api.post("/models")
    def open_model(request: OpenRequest):
        return workspace.open(request.path)

    @api.get("/models/{model_id}")
    def model_detail(model_id: str):
        return workspace.detail(model_id)

    @api.get("/models/{model_id}/vocabulary")
    def vocabulary(model_id: str):
        return workspace.vocabulary(model_id)

    @api.post("/models/{model_id}/vocabulary")
    def borrow_vocabulary(model_id: str, request: OpenRequest):
        return workspace.borrow_vocabulary(model_id, request.path)

    @api.get("/models/{model_id}/row")
    def row(model_id: str, name: str, row: int):
        return workspace.row(model_id, name, row)

    @api.get("/models/{model_id}/neighbours")
    def neighbours(model_id: str, name: str, row: int):
        return workspace.neighbours(model_id, name, row)

    @api.get("/models/{model_id}/experts")
    def model_experts(model_id: str):
        from ..analyzers.experts import find

        return find(workspace.model(model_id))

    @api.get("/models/{model_id}/engines")
    def model_engines(model_id: str):
        from ..integrations.live import engines_for

        return engines_for(workspace.model(model_id))

    @api.get("/models/{model_id}/code")
    def code(model_id: str):
        return workspace.code(model_id)

    @api.get("/models/{model_id}/lab")
    def lab(model_id: str):
        return workspace.lab(model_id)

    @api.get("/models/{model_id}/logic")
    def logic(model_id: str):
        return workspace.logic(model_id)

    @api.post("/models/{model_id}/code/check")
    def check_code(model_id: str):
        return workspace.check_code(model_id)

    @api.get("/models/{model_id}/architecture")
    def model_architecture(model_id: str):
        return workspace.architecture(model_id)

    @api.delete("/models/{model_id}")
    def close_model(model_id: str):
        workspace.close(model_id)
        return {"ok": True}

    @api.get("/models/{model_id}/tensors/{analyzer}")
    def analyze_tensor(model_id: str, analyzer: str, name: str):
        return workspace.analyze_tensor(model_id, analyzer, name)

    @api.post("/jobs")
    def start_job(request: JobRequest):
        return workspace.start_job(request.analyzer, request.models, request.params).to_dict()

    @api.get("/jobs/{job_id}")
    def job_status(job_id: str):
        return workspace.job(job_id).to_dict()

    @api.delete("/jobs/{job_id}")
    def cancel_job(job_id: str):
        workspace.forget_job(job_id)
        return {"ok": True}

    @api.post("/integrations/{integration_id}/launch")
    def launch_integration(integration_id: str, request: LaunchRequest):
        integration = registry.integrations.get(integration_id)
        if integration is None:
            raise NotFound(f"Unknown integration: {integration_id}")
        status = integration.available()
        if not status.ok:
            raise ModelDiveError(status.hint or f"{integration.title} is unavailable.")
        return integration.launch(workspace.model(request.model))

    app.include_router(api)

    for integration in registry.integrations.values():
        pages = integration.asgi() if integration.available().ok else None
        if pages is not None:
            app.mount(f"/integrations/{integration.id}", pages)

    if (static_dir / "index.html").is_file():
        app.mount("/", _UI(directory=static_dir, html=True), name="ui")
    else:

        @app.get("/")
        def ui_missing():
            return PlainTextResponse(
                "The ModelDive API is running, but the web UI has not been built.\n"
                "From a source checkout run:  cd ui && npm install && npm run build\n"
            )

    return app
