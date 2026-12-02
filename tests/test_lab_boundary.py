"""The execution boundary: the laboratory cannot reach a model engine or the network.

These tests are evidence about the code as written and as exercised. They are
not a proof about what third-party libraries might do.
"""

from __future__ import annotations

import ast
import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

import modeldive.lab as lab
from modeldive.lab.cli import app
from modeldive.lab.safety import FORBIDDEN_IMPORTS

LAB = Path(lab.__file__).parent
runner = CliRunner()


def imported_by(path: Path) -> set[str]:
    """Top-level names of every module a file imports, anywhere in it, including inside functions."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_no_laboratory_module_imports_a_model_engine():
    for file in sorted(LAB.glob("*.py")):
        reached = imported_by(file) & FORBIDDEN_IMPORTS
        if file.name == "backends.py":
            # The one exception: PyTorch as a matrix-product library, on request. See the next test.
            assert reached == {"torch"}
            continue
        assert not reached, f"{file.name} imports {sorted(reached)}"


def test_the_accelerated_backend_uses_pytorch_for_products_only():
    """In backends.py, nothing of PyTorch but devices, tensors from arrays, and matmul is touched."""
    allowed = {
        "backends",
        "mps",
        "is_available",
        "cuda",
        "device",
        "from_numpy",
        "matmul",
        "to",
        "cpu",
        "numpy",
        "astype",
    }
    tree = ast.parse((LAB / "backends.py").read_text(encoding="utf-8"))
    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            root = node
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name) and root.id == "torch":
                used.add(node.attr)
    assert used and used <= allowed, sorted(used - allowed)
    for forbidden in ("nn", "load", "jit", "autograd", "optim", "save"):
        assert forbidden not in used
    # With the default CPU backend PyTorch is not imported at all: checked by the demo test below.
    from modeldive.lab import backends

    assert backends.use("cpu")["backend"] == "cpu"
    unknown = (
        backends.use("cuda")
        if not backends.capabilities()["cuda"]
        else {"backend": "cpu", "note": "not available"}
    )
    assert unknown["backend"] == "cpu" and "not available" in unknown["note"]  # falls back, and says so
    backends.use("cpu")
    # The one ModelDive module the laboratory borrows (to read vocabulary files) is held to the same rule.
    assert not imported_by(LAB.parent / "core" / "tokens.py") & FORBIDDEN_IMPORTS


def test_no_laboratory_code_calls_a_model_or_an_unsafe_loader():
    """Calls that would run a model or unpickle a file do not appear as calls in the source."""
    forbidden_calls = {"forward", "generate", "from_pretrained", "load_state_dict", "torch_load", "pipeline"}
    for file in sorted(LAB.glob("*.py")):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                name = (
                    node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
                )
                assert name not in forbidden_calls, f"{file.name} calls {name}()"
                assert not (
                    name == "load"
                    and isinstance(node.func, ast.Attribute)
                    and getattr(node.func.value, "id", "") in ("torch", "pickle")
                )


def test_running_the_whole_demo_loads_no_engine_and_opens_no_socket(tmp_path):
    """A fresh interpreter runs every analysis on the fixtures with sockets disabled, then reports what was imported."""
    script = f"""
import socket, sys, json
def refuse(*a, **k): raise RuntimeError("network access attempted")
socket.socket = refuse
socket.create_connection = refuse
from modeldive.lab.cli import app
try:
    app(["demo", "--out", {str(tmp_path / "demo")!r}])
except SystemExit as stop:
    assert stop.code in (0, None), stop.code
print("IMPORTED" + json.dumps(sorted(m for m in {sorted(FORBIDDEN_IMPORTS)!r} if m in sys.modules)))
"""
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    marker = next(line for line in done.stdout.splitlines() if line.startswith("IMPORTED"))
    assert json.loads(marker[len("IMPORTED") :]) == []
    checks = json.loads((tmp_path / "demo" / "algebra_checks.json").read_text())
    assert len(checks) == 9 and all(c["passed"] for c in checks)
    assert (tmp_path / "demo" / "reference" / "report.html").is_file()


def test_sockets_are_still_real_here():
    assert callable(socket.socket)  # the refusal above lived in the child process only


def test_commands_report_errors_as_data_with_meaningful_exit_codes(tmp_path):
    assert runner.invoke(app, ["--help"]).exit_code == 0
    doctor = runner.invoke(app, ["doctor"])
    assert doctor.exit_code == 0 and json.loads(doctor.stdout)["model_execution"] == "never performed"
    pickle = tmp_path / "model.pt"
    pickle.write_bytes(b"not read")
    refused = runner.invoke(app, ["inspect", str(pickle)])
    assert refused.exit_code == 3 and json.loads(refused.stderr)["error"] == "pickle_refused"
    assert runner.invoke(app, ["demo", "--out", str(tmp_path / "demo")]).exit_code == 0
    reference = tmp_path / "demo" / "fixtures" / "reference"
    listed = runner.invoke(app, ["inspect", str(reference)])
    assert (
        listed.exit_code == 0
        and json.loads(listed.stdout)["adapter"]["adapter"] == "attention_only_reference"
    )
    bad = runner.invoke(
        app, ["circuits", str(reference), "--layers", "0:5", "--heads", "0:1", "--out", str(tmp_path / "c")]
    )
    assert bad.exit_code == 2 and json.loads(bad.stderr)["error"] == "bad_selection"
    good = runner.invoke(app, ["circuits", str(reference), "--layers", "0:1", "--heads", "0:2", "--source-token-ids", "0:4",
                               "--composition", "--out", str(tmp_path / "c")])  # fmt: skip
    assert good.exit_code == 0, good.stderr
    rebuilt = runner.invoke(app, ["report", str(tmp_path / "c"), "--format", "html"])
    assert rebuilt.exit_code == 0 and (tmp_path / "c" / "report.html").is_file()


@pytest.mark.parametrize(
    "command", ["inspect", "plan", "structural", "circuits", "compare", "report", "demo", "doctor"]
)
def test_every_command_has_help(command):
    assert runner.invoke(app, [command, "--help"]).exit_code == 0
