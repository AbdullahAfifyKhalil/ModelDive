"""Configuration-driven static experiments, their cache, and their output directory."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator

from . import ALGORITHM_VERSION, SCHEMA_VERSION, circuits, composition, templates
from .adapters import detect
from .io import TensorStore
from .numerics import (
    Budget,
    PassLimit,
    Stored,
    plan,
    spectral_norm_upper_bound,
    spectrum,
    streaming_statistics,
)
from .safety import LabError, output_directory
from .schemas import Evidence, EvidenceLevel, Status, dumps

ANALYSES = (
    "streaming_statistics",
    "spectral_summary",
    "template_match",
    "head_spectra",
    "token_paths",
    "composition",
    "paths",
    "induction_template",
    "symmetry_audit",
    "static_perturbation",
    "candidate_map",
)
_HEAD_ANALYSES = (
    "head_spectra",
    "token_paths",
    "composition",
    "paths",
    "induction_template",
    "symmetry_audit",
    "candidate_map",
)
_TEMPLATE_LIMIT = 512  # templates compare a whole matrix in memory; larger ones are declined


class Resources(BaseModel):
    memory_budget_gib: float = Field(8.0, gt=0)
    scratch_budget_gib: float = Field(20.0, ge=0)
    max_disk_passes: int = Field(4, ge=1)
    workers: Literal[1] = 1


class Numerics(BaseModel):
    compute_dtype: Literal["float32", "float64"] = "float32"
    accumulation_dtype: Literal["float64"] = "float64"
    seed: int = 42
    spectral_rank: int = Field(64, ge=1)
    oversampling: int = Field(16, ge=0)
    power_iterations: int = Field(1, ge=0)


class Selection(BaseModel):
    tensor_regex: str | None = None
    layers: str | None = None  # half-open "start:stop"
    heads: str | None = None
    source_token_ids: str | None = None
    rope_offsets: list[int] = Field(default_factory=list)
    top_k: int = Field(8, ge=1, le=256)
    max_pairs: int = Field(256, ge=1)
    path_length: int = Field(3, ge=2, le=6)

    @field_validator("tensor_regex")
    @classmethod
    def _compiles(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                re.compile(value)
            except re.error as exc:
                raise ValueError(f"not a valid regular expression: {exc}") from None
        return value


class Edit(BaseModel):
    """A virtual change to stored weights. Nothing is written; only its static consequences are computed."""

    tensor_regex: str
    kind: Literal["zero", "scale"] = "zero"
    factor: float = 0.0  # used by "scale": the weights are multiplied by it


class Pair(BaseModel):
    """Two stored matrices declared to form ``f(x) = W2 act(W1 x)``. The declaration is the user's."""

    w1: str
    w2: str
    activation: str = "relu"
    biases: bool = False
    scale_w1: float = 1.0  # the virtual edit applied to each: multiply by this factor
    scale_w2: float = 1.0


class Config(BaseModel):
    schema_version: str = SCHEMA_VERSION
    model_path: str
    mode: Literal["static_only"] = "static_only"
    adapter: str = "auto"
    resources: Resources = Field(default_factory=Resources)
    numerics: Numerics = Field(default_factory=Numerics)
    selection: Selection = Field(default_factory=Selection)
    analyses: list[str] = Field(default_factory=lambda: ["streaming_statistics"])
    thresholds: dict[str, float] = Field(default_factory=dict)
    content_hash: bool = False
    backend: Literal["cpu", "auto", "mps", "cuda"] = "cpu"
    edits: list[Edit] = Field(default_factory=list)
    pairs: list[Pair] = Field(default_factory=list)
    domain_radius: float | None = Field(None, gt=0)  # B in the abstract domain ||x||_2 <= B
    output_dir: str

    @field_validator("analyses")
    @classmethod
    def _known(cls, value: list[str]) -> list[str]:
        unknown = [a for a in value if a not in ANALYSES]
        if unknown:
            raise ValueError(f"unknown analyses {unknown}; choose from {list(ANALYSES)}")
        return value

    def budget(self) -> Budget:
        return Budget(self.resources.memory_budget_gib, self.resources.scratch_budget_gib, self.resources.max_disk_passes,
                      self.numerics.seed, self.numerics.compute_dtype)  # fmt: skip


def load_config(path: Path) -> Config:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return Config(**data)
    except (OSError, yaml.YAMLError, TypeError) as exc:
        raise LabError(f"The experiment file could not be read: {exc}", "bad_config") from None
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors())
        raise LabError(f"The experiment file is not valid: {problems}", "bad_config") from None


def half_open(text: str | None, limit: int, what: str) -> range:
    """``"a:b"`` as ``range(a, b)``: the start is included, the stop is not. A single number means that one index."""
    if text is None:
        raise LabError(
            f"No {what} were selected. Give a range such as 0:2; nothing is selected by default.",
            "bad_selection",
        )
    match = re.fullmatch(r"\s*(\d+)\s*(?::\s*(\d+)\s*)?", text)
    if not match:
        raise LabError(
            f"{text!r} is not a range of {what}. Write start:stop, with stop excluded.", "bad_selection"
        )
    start = int(match[1])
    stop = int(match[2]) if match[2] is not None else start + 1
    if not 0 <= start < stop <= limit:
        raise LabError(f"The {what} {text} are outside what exists: 0:{limit}.", "bad_selection")
    return range(start, stop)


def _atomic(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


class Run:
    """One experiment's output directory: results appended as they finish, so an interrupted run resumes."""

    def __init__(self, config: Config, store: TensorStore):
        self.config, self.store = config, store
        self.out = output_directory(Path(config.output_dir).expanduser(), [store.path])
        self.cache = self.out / "cache"
        self.cache.mkdir(exist_ok=True)
        self.started = time.time()
        self.metrics: list[Evidence] = []
        self.unsupported: list[dict[str, Any]] = []
        self.peak_rss = 0
        self.cache_hits = 0
        self.scratch_peak = 0
        self.read_in_part: set[str] = set()  # tensors that head analyses read slices of
        self.fingerprint = store.metadata_fingerprint()

    def key(self, analysis: str, component: str, options: dict[str, Any], names: list[str]) -> str:
        """Identity of one result: what was analysed, by which algorithm, with which settings."""
        identity = self.store.content_hash(names) if self.config.content_hash else [
            (n, self.store.record(n).shard, self.store.record(n).offset, self.store.record(n).payload_bytes,
             (self.store.root / self.store.record(n).shard).stat().st_mtime_ns) for n in names]  # fmt: skip
        blob = dumps(
            [analysis, component, options, identity, ALGORITHM_VERSION, self.config.numerics.model_dump()],
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode()).hexdigest()

    def cached(self, key: str) -> list[Evidence] | None:
        file = self.cache / f"{key}.json"
        if not file.is_file():
            return None
        try:
            found = [Evidence(**item) for item in json.loads(file.read_text(encoding="utf-8"))]
        except (ValueError, ValidationError):
            return None  # a partly written or outdated entry: recompute
        self.cache_hits += 1
        return found

    def record(self, key: str | None, evidence: list[Evidence]) -> None:
        for item in evidence:
            item.model_fingerprint = self.fingerprint
        if key is not None and all(e.status not in (Status.resource_limit,) for e in evidence):
            _atomic(self.cache / f"{key}.json", dumps([e.model_dump(mode="json") for e in evidence]))
        self.metrics.extend(evidence)
        self.sample()

    def sample(self) -> None:
        try:
            import psutil

            self.peak_rss = max(self.peak_rss, psutil.Process().memory_info().rss)
        except Exception:
            pass

    def finish(self, manifest: dict[str, Any], budget: Budget) -> Path:
        from .reporting import write_all

        usage = {
            "wall_seconds": time.time() - self.started,
            "peak_resident_bytes_sampled": self.peak_rss or None,
            "resident_note": "Sampled between analyses; it includes pages of mapped files the OS chose to keep in memory. "
            "The file-backed page cache is managed by the OS and is not what the budget controls.",
            "memory_budget_bytes": budget.memory_bytes, "disk_passes_used": budget.passes_used,
            "disk_pass_cap": budget.max_disk_passes, "cache_hits": self.cache_hits,
            "scratch_budget_bytes": budget.scratch_bytes, "scratch_peak_bytes": self.scratch_peak,
        }  # fmt: skip
        write_all(self.out, manifest, self.store.inventory(), self.metrics, self.unsupported, usage)
        return self.out


def describe_plan(config: Config) -> dict[str, Any]:
    """What a run would do and need, from headers alone. No tensor data is read."""
    store = TensorStore(config.model_path)
    budget = config.budget()
    arch = detect(store, config.adapter)
    pattern = re.compile(config.selection.tensor_regex) if config.selection.tensor_regex else None
    selected = [r for r in store.records.values() if pattern is None or pattern.search(r.name)]
    rows = []
    for record in selected:
        r, c = store.matrix_shape(record.name)
        decided = plan(r, c, budget, config.numerics.spectral_rank, config.numerics.oversampling)
        rows.append({"name": record.name, "shape": list(record.shape), "dtype": record.dtype,
                     "analysable": bool(record.operations), "spectral_mode": decided["mode"] if len(record.shape) >= 2 else "n/a",
                     "working_set_bytes": decided["working_set_bytes"]})  # fmt: skip
    per_tensor_passes = ("streaming_statistics" in config.analyses) + 4 * (
        "spectral_summary" in config.analyses
    )
    return {
        "model": str(store.path), "adapter": arch.summary(), "analyses": config.analyses,
        "tensors_selected": len(selected), "tensors_total": len(store.records),
        "largest_working_set_bytes": max((r["working_set_bytes"] for r in rows), default=0),
        "memory_budget_bytes": budget.memory_bytes,
        "resource_limited": [r["name"] for r in rows if r["spectral_mode"] == "resource_limit"],
        "disk_passes_per_tensor_at_most": per_tensor_passes, "disk_pass_cap_per_tensor": budget.max_disk_passes,
        "bytes_to_read_at_most": sum(store.record(r["name"]).payload_bytes for r in rows) * max(per_tensor_passes, 1),
        "tensors": rows, "reads_tensor_data": False,
    }  # fmt: skip


def run(config: Config, progress=None) -> Path:
    """Run a static experiment and write its evidence. Nothing in here executes a model."""
    from . import backends

    backend = backends.use(config.backend)
    store = TensorStore(config.model_path)
    arch = detect(store, config.adapter)
    session = Run(config, store)
    numerics, select = config.numerics, config.selection
    pattern = re.compile(select.tensor_regex) if select.tensor_regex else None
    tensor_analyses = [
        a for a in config.analyses if a in ("streaming_statistics", "spectral_summary", "template_match")
    ]
    names = [n for n in store.records if pattern is None or pattern.search(n)] if tensor_analyses else []
    if tensor_analyses and pattern is not None and not names:
        raise LabError(
            f"The pattern {select.tensor_regex!r} matches no tensor. Nothing is selected in its place.",
            "bad_selection",
        )
    last_budget = config.budget()
    for index, name in enumerate(names):
        if progress:
            progress(index / max(len(names), 1), name)
        record = store.record(name)
        if not record.operations:
            why = ("unknown dtype" if not record.known_dtype else "packed or quantized representation with no validated decoder"
                   if record.quantization_suspected else "not a floating-point weight")  # fmt: skip
            session.unsupported.append(
                {"component_id": name, "status": "unsupported", "reason": why, "dtype": record.dtype}
            )
            continue
        budget = config.budget()  # the cap on passes applies to each tensor
        last_budget = budget
        options = {
            "analyses": tensor_analyses,
            "rank": numerics.spectral_rank,
            "thresholds": config.thresholds,
        }
        key = session.key("tensor", name, options, [name])
        found = session.cached(key)
        if found is None:
            found = _analyse_tensor(store, name, budget, config, tensor_analyses)
            session.scratch_peak = max(session.scratch_peak, budget.scratch_peak)
        session.record(key, found)
    if any(a in config.analyses for a in _HEAD_ANALYSES):
        _analyse_heads(store, arch, session, config)
    if "static_perturbation" in config.analyses:
        _analyse_edits(store, session, config)
    manifest = {
        "schema_version": SCHEMA_VERSION, "algorithm_version": ALGORITHM_VERSION, "tool": "llm-diving (modeldive.lab)",
        "model_path": str(store.path), "model_fingerprint": session.fingerprint,
        "fingerprint_strength": "content hashes of analysed tensors bound into cache keys" if config.content_hash else "metadata_only",
        "adapter": arch.summary(), "config": config.model_dump(), "backend": backend,
        "scope": {"tensors_total": len(store.records), "tensors_selected": len(names),
                  "tensors_unsupported": len(session.unsupported),
                  "parameters_analysed": sum(store.record(n).elements for n in names if store.record(n).operations),
                  "parameters_stored": sum(r.elements for r in store.records.values()),
                  # Head analyses read the head-sized blocks of these tensors, not the whole of them.
                  "tensors_read_in_part": len(session.read_in_part - set(names)),
                  "not_selected": len(store.records) - len(set(names) | session.read_in_part)},
        "execution_boundary": "No model was instantiated or run. No prompts, activations, logits or gradients were used.",
        "behavioral_validation": "not_performed_by_design",
        "problems": store.problems,
    }  # fmt: skip
    return session.finish(manifest, last_budget)


def _analyse_tensor(
    store: TensorStore, name: str, budget: Budget, config: Config, analyses: list[str]
) -> list[Evidence]:
    numerics = config.numerics
    out: list[Evidence] = []
    rows, cols = store.matrix_shape(name)
    record = store.record(name)
    base = {"component_id": name, "adapter_revision": "generic/1"}
    stats = streaming_statistics(store, name, budget)
    out.append(Evidence(
        metric_name="streaming_statistics", status=Status(stats["status"]), value=stats, units="stored weight values",
        method="one chunked pass, float64 accumulation", scope="the whole tensor",
        coverage={"elements": record.elements, "fraction": 1.0}, evidence_level=EvidenceLevel.numerical_measurement,
        numerical_error={"certified": False, "details": "sums by exact summation of per-chunk double-precision sums"}, **base,
    ))  # fmt: skip
    if "spectral_summary" in analyses and len(record.shape) >= 2:
        if stats["status"] != "ok":
            out.append(Evidence(metric_name="spectral_summary", status=Status.invalid, explanation="The tensor has nonfinite values.", **base))  # fmt: skip
        else:
            try:
                result = spectrum(Stored(store, name, budget), budget, numerics.spectral_rank, numerics.oversampling,
                                  numerics.power_iterations, stats["frobenius_squared"])  # fmt: skip
            except PassLimit as exc:
                result = {"status": "resource_limit", "explanation": str(exc)}
            status = Status(result["status"])
            bound = spectral_norm_upper_bound(stats)
            out.append(Evidence(
                metric_name="spectral_summary", status=status, value={**result, "spectral_norm_upper_bound": bound},
                units="singular values", method=result.get("method", ""), scope="the tensor as a matrix (first dimension by the rest)",
                coverage={"spectrum": "complete" if result.get("spectrum_complete") else "leading values only"},
                evidence_level=EvidenceLevel.numerical_measurement if result.get("spectrum_complete") else EvidenceLevel.numerical_approximation,
                assumptions=["a matrix's spectrum depends on its coordinates: some function-preserving changes alter it"],
                explanation=result.get("explanation", ""), **base,
            ))  # fmt: skip
    if "template_match" in analyses and len(record.shape) == 2:
        if stats["status"] != "ok":
            out.append(Evidence(metric_name="template_match", status=Status.invalid, explanation="The tensor has nonfinite values.", **base))  # fmt: skip
        elif max(rows, cols) > _TEMPLATE_LIMIT:
            out.append(Evidence(metric_name="template_match", status=Status.resource_limit,
                                explanation=f"Templates compare the whole matrix; {rows} x {cols} is above the {_TEMPLATE_LIMIT} limit.", **base))  # fmt: skip
        else:
            fits = templates.fit(store.rows(name, 0, rows, "float64"), config.thresholds)
            hypotheses = templates.candidates(name, fits, config.thresholds)
            matched = any(f.get("matches") for f in fits)
            out.append(Evidence(
                metric_name="template_match", status=Status.ok if matched else Status.no_match, value={"fits": fits},
                method="comparison with declared patterns in stored coordinates", scope="the whole matrix",
                evidence_level=EvidenceLevel.heuristic_hypothesis, hypotheses=hypotheses,
                assumptions=["stored coordinates are taken as the basis", "thresholds are research settings"], **base,
            ))  # fmt: skip
    return out


def _analyse_heads(store: TensorStore, arch, session: Run, config: Config) -> None:
    select, budget = config.selection, config.budget()
    wanted = [a for a in config.analyses if a in _HEAD_ANALYSES]
    if not arch.semantic:
        for analysis in wanted:
            session.unsupported.append({"component_id": "attention heads", "status": "unsupported", "analysis": analysis,
                                        "reason": "no architecture adapter applies: " + "; ".join(arch.unsupported or ["generic checkpoint"])})  # fmt: skip
        return
    layers = half_open(select.layers, arch.layers, "layers")
    heads = half_open(select.heads, arch.heads, "heads")
    skipped = [la for la in layers if la not in arch.attention_layers]
    if skipped:
        session.unsupported.append({"component_id": f"layers {skipped}", "status": "unsupported", "analysis": "attention heads",
                                    "reason": f"these layers have no attention in this architecture; the ones that do are {arch.attention_layers}"})  # fmt: skip
    if len(skipped) == len(layers):
        raise LabError(
            f"None of the selected layers has attention. The layers that do are {arch.attention_layers}.",
            "bad_selection",
        )
    layers = _Layers(la for la in layers if la in arch.attention_layers)
    for layer in layers:
        for head in heads:
            names = sorted({p.format(layer=layer) for p in arch.names.values()})
            session.read_in_part.update(names)
            if "head_spectra" in wanted:
                key = session.key("head_spectra", f"{layer}.{head}", {"offsets": select.rope_offsets}, names)
                found = session.cached(key) or circuits.head_spectra(
                    store, arch, layer, head, budget, tuple(select.rope_offsets)
                )
                session.record(key, found)
            if "token_paths" in wanted:
                sources = list(half_open(select.source_token_ids, arch.vocab, "source token ids"))
                extra = [n for n in (arch.embedding, arch.unembedding) if n]
                session.read_in_part.update(extra)
                key = session.key(
                    "token_paths",
                    f"{layer}.{head}",
                    {"sources": [sources[0], sources[-1]], "top_k": select.top_k},
                    names + extra,
                )
                found = session.cached(key)
                if found is None:
                    found = [circuits.token_path(store, arch, layer, head, sources, select.top_k, Budget(**{**budget.__dict__, "passes_used": 0}))]  # fmt: skip
                session.record(key, found)
    blocked = arch.ov_blocker or next((f for f in arch.unsupported if "biases are stored" in f), None)
    try:
        _analyse_more_heads(store, arch, session, config, layers, heads, wanted)
    except LabError as exc:
        if exc.code != "unsupported":
            raise
        session.unsupported.append(
            {
                "component_id": "attention heads",
                "status": "unsupported",
                "analysis": "paths",
                "reason": str(exc),
            }
        )
    if "composition" in wanted and blocked:
        session.unsupported.append(
            {
                "component_id": "attention heads",
                "status": "unsupported",
                "analysis": "composition",
                "reason": blocked,
            }
        )
    elif "composition" in wanted:
        result = composition.ratios(store, arch, budget, layers, heads, select.max_pairs)
        session.record(None, [Evidence(
            component_id=f"layers.{layers.start}:{layers.stop}.heads.{heads.start}:{heads.stop}", metric_name="composition_ratio",
            status=Status(result["status"]), value=result, units="ratio of Frobenius norms", method="thin-QR norms of factorised products",
            scope="pairs of heads in the selected layers, earlier to later", coverage=result["coverage"],
            evidence_level=EvidenceLevel.numerical_measurement, omitted_operations=result["omitted_operations"],
            assumptions=["bias-free heads", "algebraic compatibility only"], adapter_revision=arch.revision,
        )])  # fmt: skip


class _Layers(list):
    """The selected attention layers, with the bounds a range would give for naming a result."""

    @property
    def start(self) -> int:
        return self[0]

    @property
    def stop(self) -> int:
        return self[-1] + 1


def _head_evidence(
    arch, layers: range, heads: range, metric: str, result: dict[str, Any], **more: Any
) -> Evidence:
    return Evidence(
        component_id=f"layers.{layers.start}:{layers.stop}.heads.{heads.start}:{heads.stop}", metric_name=metric,
        status=Status(result["status"]), value=result, coverage=result.get("coverage", {}),
        omitted_operations=result.get("omitted_operations", []), adapter_revision=arch.revision, **more,
    )  # fmt: skip


def _analyse_more_heads(
    store: TensorStore, arch, session: Run, config: Config, layers: range, heads: range, wanted: list[str]
) -> None:
    """Chains of heads, the induction-prerequisites template, and the value-basis symmetry audit."""
    import numpy as np

    from . import induction, symmetry
    from .adapters import head_factors
    from .numerics import product_singular_values

    select, budget = config.selection, config.budget()
    if "paths" in wanted:
        result = composition.paths(store, arch, budget, layers, heads, select.path_length, select.max_pairs)
        session.record(None, [_head_evidence(
            arch, layers, heads, "composition_path", result, units="ratio of Frobenius norms",
            method="chained head-sized factors", scope=f"chains of {select.path_length} heads in strictly later layers",
            evidence_level=EvidenceLevel.numerical_measurement, assumptions=["bias-free heads", "algebraic compatibility only"],
        )])  # fmt: skip
    if "induction_template" in wanted:
        sources = list(half_open(select.source_token_ids, arch.vocab, "source token ids"))
        result = induction.prerequisites(
            store, arch, budget, layers, heads, sources, config.thresholds, select.max_pairs
        )
        hypotheses = [pair.pop("hypothesis") for pair in result["pairs"]]
        matched = any(h.label.value != "unresolved" for h in hypotheses)
        session.record(None, [Evidence(
            component_id=f"layers.{layers.start}:{layers.stop}.heads.{heads.start}:{heads.stop}", metric_name="induction_like_prerequisites",
            status=Status.ok if matched else Status.no_match, value=result, coverage=result["coverage"], hypotheses=hypotheses,
            evidence_level=EvidenceLevel.heuristic_hypothesis, method="three static measurements per pair of heads",
            scope="pairs of heads, earlier to later; experimental",
            assumptions=["isotropic vectors for the positional score", "bias-free heads", "thresholds are research settings"],
            omitted_operations=list(arch.barriers), adapter_revision=arch.revision,
            explanation="Static prerequisites only. Whether the model performs induction is a question about behaviour and is not addressed.",
        )])  # fmt: skip
    if "candidate_map" in wanted:
        from . import candidates

        sources = list(half_open(select.source_token_ids, arch.vocab, "source token ids"))
        head_rows = candidates.heads(store, arch, budget, list(layers), heads, sources, config.thresholds)
        neuron_map = candidates.neurons(store, arch, budget, list(layers), config.thresholds)
        hypotheses = [h for row in head_rows for h in row.pop("hypotheses")]
        table = neuron_map.pop("csv", None)
        if table:
            _atomic(session.out / "candidate_neurons.csv", table)
        columns = [
            "component",
            "status",
            "copy_fraction",
            "median_peak_ratio",
            "median_destination_spread",
            "median_diagonal_margin",
            "sources_sampled",
            "labels",
        ]
        lines = [",".join(columns)] + [
            ",".join(str(";".join(r[c]) if c == "labels" else r.get(c, "")) for c in columns)
            for r in head_rows
        ]
        _atomic(session.out / "candidate_heads.csv", "\n".join(lines) + "\n")
        session.record(None, [Evidence(
            component_id=f"layers.{layers.start}:{layers.stop}.heads.{heads.start}:{heads.stop}", metric_name="candidate_map",
            status=Status.ok if any(h.label.value != "unresolved" for h in hypotheses) else Status.no_match,
            value={"summary": candidates.summarise(head_rows, neuron_map), "heads": head_rows, "neurons": neuron_map,
                   "files": ["candidate_heads.csv"] + (["candidate_neurons.csv"] if table else [])},
            hypotheses=hypotheses, evidence_level=EvidenceLevel.heuristic_hypothesis,
            method="token-coordinate measurements of each head and neuron, then explicit rules",
            scope=f"selected layers and heads; {len(sources)} sampled source tokens for heads; every neuron of the selected layers",
            coverage={"layers": list(layers), "heads": [heads.start, heads.stop], "source_tokens": len(sources)},
            assumptions=["token coordinates from the stored embedding and unembedding", "each component in isolation", "thresholds are research settings"],
            omitted_operations=list(arch.barriers), adapter_revision=arch.revision,
            explanation="A map of hypotheses about weights. It is not a verified division of the model into knowledge and anything else; "
            "that is tested by behaviour in research/separation.",
        )])  # fmt: skip
    if "symmetry_audit" in wanted:
        rng = np.random.default_rng(budget.seed)
        for layer in layers:
            for head in heads:
                f = {r: op.dense() for r, op in head_factors(store, arch, layer, head, budget).items()}
                basis = rng.standard_normal(
                    (arch.head_dim, arch.head_dim)
                ) / arch.head_dim**0.5 + 2.0 * np.eye(arch.head_dim)
                moved_v, moved_o = symmetry.change_value_basis(f["v"], f["o"], basis)
                before, after = (
                    product_singular_values(f["o"], f["v"]),
                    product_singular_values(moved_o, moved_v),
                )
                drift = float(np.abs(after - before).max() / before[0]) if before[0] > 0 else 0.0
                own = float(
                    np.abs(
                        np.linalg.svd(moved_v, compute_uv=False) - np.linalg.svd(f["v"], compute_uv=False)
                    ).max()
                )
                session.record(None, [Evidence(
                    component_id=f"layer.{layer}.attention.head.{head}.ov", metric_name="symmetry_audit",
                    # The OV map must not move under a change of basis inside the value space. If it does, that is a defect.
                    status=Status.ok if drift < 1e-8 else Status.invalid,
                    value={"transformation": "value_basis_change", "ov_spectrum_relative_drift": drift,
                           "w_v_singular_value_change": own, "condition_number_of_basis": float(np.linalg.cond(basis)),
                           "declared_behaviour": {"ov_product": "invariant", "singular_values_of_single_matrix": "coordinate_dependent"}},
                    method="apply W_V' = S W_V, W_O' = W_O S^-1 with a seeded S and recompute", scope="one head",
                    evidence_level=EvidenceLevel.conditional_algebraic_result, adapter_revision=arch.revision,
                    assumptions=["nothing between W_V and W_O depends on the basis (true for a plain head)"],
                    explanation="W_V's own singular values change, as declared; the OV product does not.",
                )])  # fmt: skip


def _certified_norm(store: TensorStore, name: str, config: Config) -> tuple[dict[str, Any], dict[str, Any]]:
    from .certified import frobenius_upper

    stats = streaming_statistics(store, name, config.budget())
    if stats["status"] != "ok":
        return stats, {
            "status": "invalid",
            "value": None,
            "certified": False,
            "explanation": "The tensor has nonfinite values.",
        }
    return stats, frobenius_upper(stats["frobenius_squared"], stats["count"])


def _analyse_edits(store: TensorStore, session: Run, config: Config) -> None:
    """Virtual edits and the restricted bounds on what they can change. No model is run, before or after."""
    from . import bounds
    from .certified import product

    if not config.edits and not config.pairs:
        raise LabError("static_perturbation needs 'edits' or 'pairs' in the experiment file.", "bad_config")
    for edit in config.edits:
        pattern = re.compile(edit.tensor_regex)
        names = [n for n, r in store.records.items() if pattern.search(n) and r.operations]
        if not names:
            raise LabError(
                f"The edit pattern {edit.tensor_regex!r} matches no analysable tensor.", "bad_selection"
            )
        factor = 0.0 if edit.kind == "zero" else edit.factor
        for name in names:
            stats, norm = _certified_norm(store, name, config)
            if norm["value"] is None:
                session.record(None, [Evidence(component_id=name, metric_name="virtual_edit", status=Status(norm["status"]) if norm["status"] in Status._value2member_map_ else Status.unsupported, explanation=norm["explanation"])])  # fmt: skip
                continue
            change = product(abs(1.0 - factor), norm["value"])
            value: dict[str, Any] = {
                "edit": {"kind": edit.kind, "factor": factor}, "frobenius_before": stats["frobenius_norm"],
                "frobenius_after": abs(factor) * stats["frobenius_norm"], "certified_norm_before": norm,
                "spectral_norm_of_change_upper": change, "written_to_disk": False,
            }  # fmt: skip
            if config.domain_radius is not None:
                value["bound"] = bounds.linear(change, config.domain_radius, certified=True)
            session.record(None, [Evidence(
                component_id=name, metric_name="virtual_edit", status=Status.ok, value=value, units="norms of stored weights",
                method="scale the stored tensor virtually; certified Frobenius bound, outward-rounded", scope="this tensor alone",
                evidence_level=EvidenceLevel.conditional_algebraic_result,
                numerical_error={"certified": True, "details": norm["method"]},
                assumptions=["the tensor is treated as a linear map on its own input", "the weights are exactly the stored values"]
                + ([f"inputs to this tensor satisfy ||x||_2 <= {config.domain_radius:g}; this domain is declared, not measured"] if config.domain_radius else []),
                explanation="A change to a static map. It is not a behavioural ablation: what the model does afterwards was not measured.",
            )])  # fmt: skip
    for pair in config.pairs:
        component = f"{pair.w2} after {pair.w1}"
        missing = [n for n in (pair.w1, pair.w2) if n not in store.records or not store.record(n).operations]
        if missing:
            raise LabError(
                f"The pair names {missing[0]}, which is not an analysable tensor.", "bad_selection"
            )
        if store.matrix_shape(pair.w2)[1] != store.matrix_shape(pair.w1)[0]:
            session.record(None, [Evidence(component_id=component, metric_name="two_layer_bound", status=Status.invalid,
                                           explanation="The two matrices do not compose: W2's inputs are not W1's outputs.")])  # fmt: skip
            continue
        if config.domain_radius is None:
            raise LabError("A bound needs 'domain_radius': the B in ||x||_2 <= B.", "bad_config")
        (_, n1), (_, n2) = _certified_norm(store, pair.w1, config), _certified_norm(store, pair.w2, config)
        if n1["value"] is None or n2["value"] is None:
            session.record(None, [Evidence(component_id=component, metric_name="two_layer_bound", status=Status.invalid,
                                           explanation="A certified norm could not be formed for one of the matrices.")])  # fmt: skip
            continue
        result = bounds.two_layer(n1["value"], n2["value"], product(abs(1 - pair.scale_w1), n1["value"]),
                                  product(abs(1 - pair.scale_w2), n2["value"]), config.domain_radius, pair.activation, pair.biases, certified=True)  # fmt: skip
        ok = result["status"] == "ok"
        session.record(None, [Evidence(
            component_id=component, metric_name="two_layer_bound", status=Status.ok if ok else Status.unsupported, value=result,
            evidence_level=EvidenceLevel.conditional_algebraic_result if ok else EvidenceLevel.unsupported,
            method="certified Frobenius bounds combined with outward rounding", scope="this pair of layers alone",
            numerical_error={"certified": ok, "details": result.get("rounding", "")},
            assumptions=[f"the user declares f(x) = W2 {pair.activation}(W1 x) with{'' if pair.biases else 'out'} biases", "Frobenius norms are used as upper bounds on spectral norms"],
            explanation=result.get("explanation", "Frobenius norms overestimate spectral norms, often greatly, so this bound is valid and usually loose."),
        )])  # fmt: skip
