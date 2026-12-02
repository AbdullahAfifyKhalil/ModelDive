"""The ``llm-diving`` command.

Every command reads local files only. None downloads anything, and none
instantiates or runs a model.
"""

from __future__ import annotations

import json
import platform
import sys
from importlib.util import find_spec
from pathlib import Path
from typing import Optional

import typer

from . import ALGORITHM_VERSION, SCHEMA_VERSION
from .safety import FORBIDDEN_IMPORTS, LabError
from .schemas import dumps

app = typer.Typer(
    add_completion=False, no_args_is_help=True, help="Weight-only model analysis. The model is never run."
)
experiments_app = typer.Typer(no_args_is_help=True, help="Configuration-driven static experiments.")
app.add_typer(experiments_app, name="experiments")

EXIT = {"bad_config": 2, "bad_selection": 2, "no_such_adapter": 2, "resource_limit": 4, "disk_pass_limit": 4}
Memory = typer.Option(
    8.0,
    "--memory-budget-gib",
    help="Working-set budget for analysis arrays. A setting, not a measurement of this machine.",
)
Scratch = typer.Option(20.0, "--scratch-budget-gib", help="Budget for scratch files.")
Passes = typer.Option(
    4,
    "--max-disk-passes",
    help="Most passes over one tensor's data. A hard cap: results turn partial when it is reached.",
)
Seed = typer.Option(42, "--seed", help="Seed for the numerical probes.")


def _fail(error: LabError) -> None:
    typer.echo(json.dumps({"error": error.code, "message": str(error)}), err=True)
    raise typer.Exit(EXIT.get(error.code, 3))


def _guard(function):
    import functools

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except LabError as error:
            _fail(error)

    return wrapper


def _config(
    model: Path,
    out: Path,
    analyses: list[str],
    memory: float,
    scratch: float,
    passes: int,
    seed: int,
    **selection,
):
    from .experiments import Config, Numerics, Resources, Selection

    return Config(model_path=str(model), output_dir=str(out), analyses=analyses,
                  resources=Resources(memory_budget_gib=memory, scratch_budget_gib=scratch, max_disk_passes=passes),
                  numerics=Numerics(seed=seed), selection=Selection(**{k: v for k, v in selection.items() if v is not None}))  # fmt: skip


@app.command()
def doctor() -> None:
    """Show the environment and what is available. Touches no model and no network."""
    import numpy

    loaded = sorted(m for m in FORBIDDEN_IMPORTS if m in sys.modules)
    typer.echo(dumps({
        "tool": "llm-diving", "schema_version": SCHEMA_VERSION, "algorithm_version": ALGORITHM_VERSION,
        "python": platform.python_version(), "platform": f"{platform.system()} {platform.machine()}", "numpy": numpy.__version__,
        "backend": "CPU (NumPy) by default. Set backend: auto, mps or cuda in an experiment file to use a GPU for matrix products.",
        "accelerated_backends_installed": {"pytorch": find_spec("torch") is not None},
        "safetensors": find_spec("safetensors") is not None, "network": "never used", "model_execution": "never performed",
        "inference_libraries_loaded_by_this_command": loaded,
        "formats": {"safetensors": "supported", "pickle (.pt, .pth, .bin)": "refused", "gguf, onnx, mlx-packed": "not analysed by the lab"},
    }, indent=2))  # fmt: skip


@app.command()
@_guard
def inspect(
    model: Path,
    out: Optional[Path] = typer.Option(None, "--out", help="Directory for tensor_inventory.json."),
) -> None:
    """Validate headers and list tensors. Reads no tensor values."""
    from .adapters import detect
    from .io import TensorStore
    from .safety import output_directory

    store = TensorStore(model)
    inventory = {**store.inventory(), "adapter": detect(store).summary()}
    if out is None:
        brief = {k: v for k, v in inventory.items() if k != "tensors"}
        typer.echo(dumps(brief, indent=2))
        return
    folder = output_directory(out, [store.path])
    (folder / "tensor_inventory.json").write_text(dumps(inventory, indent=2), encoding="utf-8")
    typer.echo(
        f"Wrote {folder / 'tensor_inventory.json'}: {inventory['tensor_count']} tensors, {inventory['payload_bytes']:,} payload bytes."
    )


@app.command()
@_guard
def plan(config: Path) -> None:
    """Show what an experiment would read and need, without reading tensor data."""
    from .experiments import describe_plan, load_config

    described = describe_plan(load_config(config))
    described["tensors"] = described["tensors"][:50]
    typer.echo(dumps(described, indent=2))


@experiments_app.command("run")
@_guard
def experiments_run(config: Path) -> None:
    """Run the experiment described by a YAML file."""
    from .experiments import load_config, run

    out = run(load_config(config), lambda fraction, name: typer.echo(f"[{fraction:5.1%}] {name}", err=True))
    typer.echo(f"Wrote {out / 'report.html'}")


@app.command()
@_guard
def structural(model: Path, out: Path = typer.Option(..., "--out"), tensor_regex: Optional[str] = typer.Option(None, "--tensor-regex"),
               spectra: bool = typer.Option(True, help="Also compute singular spectra."),
               memory: float = Memory, scratch: float = Scratch, passes: int = Passes, seed: int = Seed) -> None:  # fmt: skip
    """Streaming statistics and spectra of selected tensors."""
    from .experiments import run

    analyses = ["streaming_statistics"] + (["spectral_summary"] if spectra else [])
    typer.echo(
        f"Wrote {run(_config(model, out, analyses, memory, scratch, passes, seed, tensor_regex=tensor_regex)) / 'report.html'}"
    )


@app.command()
@_guard
def circuits(model: Path, layers: str = typer.Option(..., "--layers", help="Half-open range start:stop; stop is excluded."),
             heads: str = typer.Option(..., "--heads", help="Half-open range start:stop."),
             source_token_ids: Optional[str] = typer.Option(None, "--source-token-ids", help="Half-open range of token ids for the path scan."),
             rope_offset: list[int] = typer.Option([], "--rope-offset", help="Key-minus-query position offsets to examine."),
             composition: bool = typer.Option(False, "--composition", help="Also compute composition ratios between the selected heads."),
             top_k: int = typer.Option(8, "--top-k"), adapter: str = typer.Option("auto", "--adapter"),
             out: Path = typer.Option(..., "--out"), memory: float = Memory, scratch: float = Scratch, passes: int = Passes, seed: int = Seed) -> None:  # fmt: skip
    """QK and OV spectra of selected heads, and the token-path coefficients through them."""
    from .experiments import run

    analyses = (
        ["head_spectra"]
        + (["token_paths"] if source_token_ids else [])
        + (["composition"] if composition else [])
    )
    config = _config(model, out, analyses, memory, scratch, passes, seed, layers=layers, heads=heads,
                     source_token_ids=source_token_ids, rope_offsets=rope_offset, top_k=top_k)  # fmt: skip
    config.adapter = adapter
    typer.echo(f"Wrote {run(config) / 'report.html'}")


@app.command()
@_guard
def split(base: Path = typer.Option(..., "--base"), variant_a: Path = typer.Option(..., "--variant-a"),
          variant_b: Path = typer.Option(..., "--variant-b"), target: Path = typer.Option(..., "--target", help="The checkpoint to split, usually one trained on both."),
          label_a: str = typer.Option("a", "--label-a"), label_b: str = typer.Option("b", "--label-b"),
          granularity: str = typer.Option("row", "--granularity", help="'row' (each output unit) or 'tensor'."),
          out: Path = typer.Option(..., "--out"), memory: float = Memory, scratch: float = Scratch, passes: int = Passes, seed: int = Seed) -> None:  # fmt: skip
    """Assign each unit of weight to the training update that moved it more, and write test checkpoints. Nothing is run."""
    from .numerics import Budget
    from .split import export

    result = export(
        base,
        variant_a,
        variant_b,
        target,
        out,
        Budget(memory, scratch, 10**9, seed),
        granularity,
        (label_a, label_b),
    )
    own = result["energy_on_own_side"]
    typer.echo(f"{result['assigned_to_a']:,} of {result['units']:,} units assigned to {label_a}. "
               f"Share of each update on its own side: {label_a} {own['a']:.3f}, {label_b} {own['b']:.3f} (0.5 if unrelated). Wrote {out}")  # fmt: skip


@app.command(name="map")
@_guard
def candidate_map(model: Path, layers: str = typer.Option(..., "--layers", help="Half-open range start:stop."),
                  heads: str = typer.Option(..., "--heads", help="Half-open range start:stop."),
                  source_token_ids: str = typer.Option(..., "--source-token-ids", help="Half-open range of token ids sampled for each head."),
                  out: Path = typer.Option(..., "--out"), memory: float = Memory, scratch: float = Scratch, passes: int = Passes, seed: int = Seed) -> None:  # fmt: skip
    """Label every selected head and feed-forward neuron from its measurements. Hypotheses, with their evidence."""
    from .experiments import run

    config = _config(
        model,
        out,
        ["candidate_map"],
        memory,
        scratch,
        passes,
        seed,
        layers=layers,
        heads=heads,
        source_token_ids=source_token_ids,
    )
    typer.echo(f"Wrote {run(config) / 'report.html'}")


@app.command()
@_guard
def compare(base: Path = typer.Option(..., "--base"), variant: Path = typer.Option(..., "--variant"),
            provenance: Optional[Path] = typer.Option(None, "--provenance", help="JSON manifest of what is known about how the two are related."),
            delta_structure: int = typer.Option(0, "--delta-structure", help="Analyse the rank and subspace of this many largest changes."),
            out: Path = typer.Option(..., "--out"), memory: float = Memory, scratch: float = Scratch, passes: int = Passes, seed: int = Seed) -> None:  # fmt: skip
    """Difference two local checkpoints tensor by tensor. Neither is run."""
    from . import comparison
    from .io import TensorStore
    from .numerics import Budget
    from .safety import output_directory

    a, b = TensorStore(base), TensorStore(variant)
    folder = output_directory(out, [a.path, b.path])
    result = comparison.compare(a, b, Budget(memory, scratch, 10**9, seed), comparison.load_provenance(provenance),
                                structure_of=delta_structure)  # fmt: skip
    result.update({"base": {"path": str(a.path), "fingerprint": a.metadata_fingerprint()},
                   "variant": {"path": str(b.path), "fingerprint": b.metadata_fingerprint()},
                   "behavioral_validation": "not_performed_by_design"})  # fmt: skip
    (folder / "comparison.json").write_text(dumps(result, indent=2), encoding="utf-8")
    changed = sum(1 for t in result["tensors"] if t.get("status") == "ok" and not t["identical"])
    typer.echo(
        f"Alignment: {result['alignment']['status']}. {changed} of {len(result['tensors'])} compared tensors differ. Wrote {folder / 'comparison.json'}"
    )


@app.command()
@_guard
def report(run_dir: Path, format: str = typer.Option("html", "--format")) -> None:
    """Rebuild the offline report from a finished run's artifacts."""
    from .reporting import html, load

    if format != "html":
        raise LabError(
            "Only the html format is produced; the JSON and CSV artifacts are already in the run directory.",
            "bad_config",
        )
    data = load(run_dir)
    if not data["manifest"]:
        raise LabError(f"{run_dir} holds no finished run.", "not_found")
    (run_dir / "report.html").write_text(html(data["manifest"], data["inventory"], data["metrics"], data["hypotheses"],
                                              data["unsupported"], data["usage"]), encoding="utf-8")  # fmt: skip
    typer.echo(f"Wrote {run_dir / 'report.html'}")


@app.command()
@_guard
def demo(out: Path = typer.Option(..., "--out")) -> None:
    """Build handcrafted fixtures, analyse them, and verify the algebra the laboratory relies on."""
    from . import fixtures
    from .experiments import run

    out.mkdir(parents=True, exist_ok=True)
    made = out / "fixtures"
    matrices = fixtures.matrices(made)
    reference = fixtures.reference_model(made / "reference")
    run(
        _config(
            matrices,
            out / "matrices",
            ["streaming_statistics", "spectral_summary", "template_match"],
            1.0,
            1.0,
            4,
            42,
        )
    )
    run(_config(reference, out / "reference", ["head_spectra", "token_paths", "composition"], 1.0, 1.0, 4, 42,
                layers="0:1", heads="0:2", source_token_ids="0:8", top_k=3))  # fmt: skip
    checks = fixtures.algebra_checks()
    (out / "algebra_checks.json").write_text(dumps(checks, indent=2), encoding="utf-8")
    failed = [c["check"] for c in checks if not c["passed"]]
    typer.echo(
        f"{len(checks) - len(failed)} of {len(checks)} algebra checks passed. Reports: {out / 'matrices' / 'report.html'}, {out / 'reference' / 'report.html'}"
    )
    if failed:
        raise LabError(f"Algebra checks failed: {failed}", "algebra_check_failed")


def main() -> None:
    app()
