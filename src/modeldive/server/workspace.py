"""Server-side state: the models that are open and the jobs that are running."""

from __future__ import annotations

import json
import os
import threading
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core import Cancelled, ModelDiveError, ModelSource, Progress, Registry
from ..core.numeric import clean
from ..core.summary import module_tree, summarize

_CACHE_SIZE = 512


def _remembered_file() -> Path:
    """Where borrowed vocabularies are remembered, so a model keeps its token names between runs."""
    home = os.environ.get("MODELDIVE_HOME")
    return (Path(home) if home else Path.home() / ".modeldive") / "vocabularies.json"


def _remembered() -> dict[str, str]:
    try:
        saved = json.loads(_remembered_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return saved if isinstance(saved, dict) else {}


def _remember(model: Path, origin: Path) -> None:
    saved = {**_remembered(), str(model): str(origin)}
    try:
        _remembered_file().parent.mkdir(parents=True, exist_ok=True)
        _remembered_file().write_text(json.dumps(saved, indent=2), encoding="utf-8")
    except OSError:
        pass  # Remembering is a convenience; the vocabulary is still in use for this run.


class NotFound(ModelDiveError):
    pass


@dataclass
class Job:
    id: str
    analyzer: str
    status: str = "queued"  # queued | running | done | error | cancelled
    progress: float = 0.0
    message: str = ""
    result: Any = None
    # Something to show while the job runs, such as a picture half made.
    partial: Any = None
    error: str | None = None
    control: Progress = field(default_factory=Progress, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "analyzer": self.analyzer,
            "status": self.status,
            "progress": self.progress,
            "message": self.message,
            "result": self.result,
            "partial": self.partial if self.status == "running" else None,
            "error": self.error,
        }


class Workspace:
    def __init__(self, registry: Registry):
        self.registry = registry
        self._models: dict[str, ModelSource] = {}
        self._summaries: dict[str, dict[str, Any]] = {}
        self._cache: OrderedDict[tuple[str, str, str], dict[str, Any]] = OrderedDict()
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="modeldive-job")

    # -- models ---------------------------------------------------------------

    def open(self, path: str) -> dict[str, Any]:
        source = self.registry.open(path)
        with self._lock:
            for model_id, existing in self._models.items():
                if existing.path == source.path:
                    source.close()
                    return self._summaries[model_id]
            model_id = uuid.uuid4().hex[:10]
            self._models[model_id] = source
            self._summaries[model_id] = clean({"id": model_id, **summarize(source)})
        origin = _remembered().get(str(source.path))
        if origin and not source.tokens():
            try:
                self.borrow_vocabulary(model_id, origin, remember=False)
            except ModelDiveError:
                pass  # The other copy has moved or changed; the model opens without token names.
        return self._summaries[model_id]

    def model(self, model_id: str) -> ModelSource:
        try:
            return self._models[model_id]
        except KeyError:
            raise NotFound("That model is no longer open.") from None

    def summaries(self) -> list[dict[str, Any]]:
        return list(self._summaries.values())

    def detail(self, model_id: str) -> dict[str, Any]:
        source = self.model(model_id)
        return {
            **self._summaries[model_id],
            "tensors": [t.to_dict() for t in source.tensors],
            "tree": module_tree(source),
        }

    def neighbours(self, model_id: str, name: str, row: int) -> dict[str, Any]:
        from ..analyzers.projection import nearest_rows, row_labels
        from ..core.numeric import as_matrix

        source = self.model(model_id)
        info = source.info(name)
        if not info.readable:
            raise ModelDiveError(info.note or f"{name} cannot be read.")
        matrix = as_matrix(source.read(name))
        labels = row_labels(source, matrix.shape[0])
        found = nearest_rows(matrix, info.dtype, row)
        return {
            "row": row,
            "label": labels[row] if labels else None,
            "neighbours": [
                {"row": i, "label": labels[i] if labels else None, "similarity": similarity}
                for i, similarity in found
            ],
        }

    def vocabulary(self, model_id: str) -> dict[str, Any]:
        """Whether the model's tokens can be named, and if not, why."""
        from ..core.tokens import diagnose

        source = self.model(model_id)
        tokens = source.tokens()
        return {
            "tokens": len(tokens) if tokens else 0,
            "problem": None if tokens else diagnose(source.folder),
            "borrowed_from": str(source.vocabulary_source) if source.vocabulary_source else None,
        }

    def borrow_vocabulary(self, model_id: str, path: str, remember: bool = True) -> dict[str, Any]:
        """Use the vocabulary of another file: a tokenizer.json, a model folder, or a GGUF."""
        from ..core.tokens import for_rows, load_tokens, tokens_from_json

        source = self.model(model_id)
        origin = Path(path.strip()).expanduser()
        if not origin.exists():
            raise ModelDiveError(f"Path does not exist: {origin}")
        try:
            if origin.is_dir():
                tokens = load_tokens(origin)
            elif origin.suffix.lower() == ".json":
                tokens = tokens_from_json(origin)
            else:
                other = self.registry.open(origin)
                tokens = other.tokens()
                other.close()
        except (OSError, ValueError) as exc:
            raise ModelDiveError(f"Could not read a vocabulary from {origin.name}: {exc}") from exc
        if not tokens:
            raise ModelDiveError(f"{origin.name} does not contain a vocabulary.")
        # A vocabulary from a different model would name every row wrongly, so its size must fit.
        if not any(for_rows(tokens, t.shape[0]) for t in source.tensors if len(t.shape) == 2):
            raise ModelDiveError(
                f"{origin.name} has {len(tokens):,} tokens, but no table in this model has that many rows, "
                "so it is not this model's vocabulary."
            )
        source.use_vocabulary(tokens, origin.resolve())
        if remember:
            _remember(source.path, origin.resolve())
        with self._lock:
            for key in [k for k in self._cache if k[0] == model_id]:
                del self._cache[key]
        try:
            from ..integrations import _runtime

            _runtime.forget()
        except ImportError:
            pass
        return self.vocabulary(model_id)

    def row(self, model_id: str, name: str, row: int) -> dict[str, Any]:
        from ..analyzers.projection import row_detail

        return clean(row_detail(self.model(model_id), name, row))

    def architecture(self, model_id: str) -> dict[str, Any]:
        from ..analyzers.anatomy import describe

        return clean(describe(self.model(model_id), self.registry.knowledge))

    def code(self, model_id: str) -> dict[str, Any]:
        from ..analyzers.codegen import generate

        return clean(generate(self.model(model_id)))

    def lab(self, model_id: str) -> dict[str, Any]:
        from ..analyzers.lab_run import describe

        return clean(describe(self.model(model_id)))

    def logic(self, model_id: str) -> dict[str, Any]:
        from ..analyzers.logic import explain

        return clean(explain(self.model(model_id)))

    def check_code(self, model_id: str) -> dict[str, Any]:
        from ..analyzers.codegen import check

        return clean(check(self.model(model_id)))

    def close(self, model_id: str) -> None:
        with self._lock:
            source = self._models.pop(model_id, None)
            self._summaries.pop(model_id, None)
            for key in [k for k in self._cache if k[0] == model_id]:
                del self._cache[key]
        if source is not None:
            source.close()

    # -- single-tensor analyses -------------------------------------------------

    def analyze_tensor(self, model_id: str, analyzer_id: str, name: str) -> dict[str, Any]:
        analyzer = self.registry.tensor_analyzers.get(analyzer_id)
        if analyzer is None:
            raise NotFound(f"Unknown analysis: {analyzer_id}")
        key = (model_id, analyzer_id, name)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        source = self.model(model_id)
        info = source.info(name)
        if not info.readable:
            raise ModelDiveError(info.note or f"{name} cannot be read.")
        if not analyzer.applicable(info):
            result: dict[str, Any] = {"skipped": f"{analyzer.title} does not apply to this tensor."}
        else:
            result = clean(analyzer.analyze(source.read(name), info))
        with self._lock:
            self._cache[key] = result
            while len(self._cache) > _CACHE_SIZE:
                self._cache.popitem(last=False)
        return result

    # -- background jobs ----------------------------------------------------------

    def start_job(self, analyzer_id: str, model_ids: list[str], params: dict[str, Any]) -> Job:
        analyzer = self.registry.model_analyzers.get(analyzer_id)
        if analyzer is None:
            raise NotFound(f"Unknown analysis: {analyzer_id}")
        status = analyzer.available()
        if not status.ok:
            raise ModelDiveError(status.hint or f"{analyzer.title} is unavailable.")
        if len(model_ids) != analyzer.arity:
            raise ModelDiveError(f"{analyzer.title} needs {analyzer.arity} model(s).")
        models = [self.model(m) for m in model_ids]

        job = Job(id=uuid.uuid4().hex[:10], analyzer=analyzer_id)

        def on_update(fraction: float, message: str) -> None:
            job.progress, job.message = fraction, message

        job.control = Progress(on_update, lambda partial: setattr(job, "partial", partial))

        def run() -> None:
            job.status = "running"
            try:
                job.result = clean(analyzer.analyze(models, params, job.control))
                job.progress, job.status = 1.0, "done"
            except Cancelled:
                job.status = "cancelled"
            except ModelDiveError as exc:
                job.error, job.status = str(exc), "error"
            except Exception as exc:  # report rather than lose it in a worker thread
                job.error, job.status = f"{type(exc).__name__}: {exc}", "error"

        self._jobs[job.id] = job
        self._pool.submit(run)
        return job

    def job(self, job_id: str) -> Job:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise NotFound("Unknown job.") from None

    def forget_job(self, job_id: str) -> None:
        job = self._jobs.pop(job_id, None)
        if job is not None:
            job.control.cancel()

    def shutdown(self) -> None:
        for job in self._jobs.values():
            job.control.cancel()
        self._pool.shutdown(wait=False, cancel_futures=True)
        for source in self._models.values():
            source.close()
        self.registry.shutdown()
