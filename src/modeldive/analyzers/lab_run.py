"""The Lab tab: runs a static experiment from the weight-only laboratory on an open model.

This is glue. The analysis itself lives in :mod:`modeldive.lab`, which never
runs a model; this module only turns the tab's form into an experiment and
hands back the report.
"""

from __future__ import annotations

import os
import re
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from ..core import Availability, ModelAnalyzer, ModelDiveError, ModelSource, Progress

_HEAD_ANALYSES = ("head_spectra", "token_paths", "composition")


def _home() -> Path:
    home = os.environ.get("MODELDIVE_HOME")
    return (Path(home) if home else Path.home() / ".modeldive") / "lab"


def describe(source: ModelSource) -> dict[str, Any]:
    """What the laboratory can do with this model, read from headers alone."""
    from ..lab.adapters import SUPPORT, detect
    from ..lab.io import TensorStore
    from ..lab.safety import LabError

    try:
        store = TensorStore(source.path)
        arch = detect(store)
    except LabError as exc:
        return {"available": False, "reason": str(exc)}
    inventory = store.inventory()
    return {
        "available": True, "reason": None, "adapter": arch.summary(), "support": SUPPORT,
        "tensors": inventory["tensor_count"], "payload_bytes": inventory["payload_bytes"], "dtypes": inventory["dtypes"],
        "problems": inventory["problems"], "quantization_suspected": len(inventory["quantization_suspected"]),
        "analysable": sum(1 for r in store.records.values() if r.operations),
        "largest": sorted(({"name": r.name, "shape": list(r.shape)} for r in store.records.values() if r.operations),
                          key=lambda r: -r["shape"][0] * (r["shape"][1] if len(r["shape"]) > 1 else 1))[:5],
    }  # fmt: skip


class LabRun(ModelAnalyzer):
    id = "lab"
    knowledge = "feature.lab"
    title = "Lab"
    description = "Static analysis of the stored weights under a memory budget. The model is never run."
    arity = 1

    def available(self) -> Availability:
        missing = [m for m in ("typer", "pydantic", "yaml", "safetensors") if find_spec(m) is None]
        if missing:
            return Availability.needs("lab", "The weight-only laboratory needs a few small libraries.")
        return Availability.yes()

    def analyze(
        self, models: list[ModelSource], params: dict[str, Any], progress: Progress
    ) -> dict[str, Any]:
        from pydantic import ValidationError

        from ..lab.experiments import Config, Numerics, Resources, Selection, run
        from ..lab.reporting import load
        from ..lab.safety import LabError

        source = models[0]
        analyses = [str(a) for a in params.get("analyses") or ["streaming_statistics"]]
        selection = {
            k: params[k] for k in ("tensor_regex", "layers", "heads", "source_token_ids") if params.get(k)
        }
        if params.get("rope_offsets"):
            selection["rope_offsets"] = [int(o) for o in params["rope_offsets"]]
        name = re.sub(
            r"[^0-9A-Za-z._-]+", "-", source.path.stem if source.path.is_file() else source.path.name
        )
        out = _home() / name / ("heads" if any(a in _HEAD_ANALYSES for a in analyses) else "structural")
        try:
            config = Config(
                model_path=str(source.path), output_dir=str(out), analyses=analyses,
                resources=Resources(memory_budget_gib=float(params.get("memory_budget_gib") or 8),
                                    max_disk_passes=int(params.get("max_disk_passes") or 4)),
                numerics=Numerics(seed=int(params.get("seed") or 42), spectral_rank=int(params.get("spectral_rank") or 64)),
                selection=Selection(**selection),
            )  # fmt: skip
            folder = run(config, lambda fraction, tensor: progress.update(0.02 + 0.95 * fraction, tensor))
        except ValidationError as exc:
            raise ModelDiveError("; ".join(e["msg"] for e in exc.errors())) from None
        except LabError as exc:
            raise ModelDiveError(str(exc)) from None
        data = load(folder)
        return {
            "directory": str(folder),
            "report_html": (folder / "report.html").read_text(encoding="utf-8"),
            "scope": data["manifest"]["scope"], "usage": data["usage"],
            "measurements": len(data["metrics"]), "hypotheses": len(data["hypotheses"]), "declined": len(data["unsupported"]),
            "statuses": {s: sum(1 for m in data["metrics"] if m["status"] == s) for s in sorted({m["status"] for m in data["metrics"]})},
        }  # fmt: skip
