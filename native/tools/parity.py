"""Check the Rust core against the Python implementation, model by model.

    .venv/bin/python native/tools/parity.py PATH [PATH ...]

For each model: the summary and tensor list must match, and values read from a sample of tensors
must agree to float32 precision.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from modeldive.core import numeric  # noqa: E402
from modeldive.core.registry import default_registry  # noqa: E402
from modeldive.core.summary import summarize  # noqa: E402

BIN = Path(__file__).resolve().parents[1] / "target" / "release" / "modeldive"


def rust(*args: str):
    out = subprocess.run([str(BIN), *args], capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(out.stderr.strip())
    return json.loads(out.stdout)


def plain(value):
    return json.loads(json.dumps(numeric.clean(value), default=str))


def compare(path: str) -> list[str]:
    problems = []
    registry = default_registry(load_plugins=False)
    source = registry.open(path)
    py = plain(summarize(source))
    rs = rust("summary", path)
    for key in ("format", "params", "bytes", "tensor_count", "dtypes", "kind"):
        if py.get(key) != rs.get(key):
            problems.append(f"summary.{key}: python {py.get(key)!r} rust {rs.get(key)!r}")
    if set(py["metadata"]) != set(rs["metadata"]):
        problems.append(f"metadata keys differ: {sorted(set(py['metadata']) ^ set(rs['metadata']))[:10]}")
    py_t = {t.name: t for t in source.tensors}
    rs_t = {t["name"]: t for t in rust("tensors", path)}
    if set(py_t) != set(rs_t):
        problems.append(f"tensor names differ: {sorted(set(py_t) ^ set(rs_t))[:10]}")
    for name in sorted(set(py_t) & set(rs_t)):
        a, b = py_t[name], rs_t[name]
        if [list(a.shape), a.dtype, a.nbytes, a.readable] != [b["shape"], b["dtype"], b["nbytes"], b["readable"]]:
            problems.append(f"{name}: python {list(a.shape)} {a.dtype} {a.nbytes} {a.readable}, rust {b['shape']} {b['dtype']} {b['nbytes']} {b['readable']}")
    readable = [t for t in source.tensors if t.readable and t.numel > 0]
    by_kind = {}
    for t in readable:
        by_kind.setdefault(t.dtype, []).append(t)
    sample = []
    for group in by_kind.values():
        sample += [group[0], group[len(group) // 2], group[-1]]
    for info in {t.name: t for t in sample}.values():
        try:
            values = numeric.decode(np.asarray(source.read(info.name)), info.dtype).astype(np.float32).reshape(-1)
        except Exception as exc:
            problems.append(f"{info.name}: python could not read it ({exc})")
            continue
        for start in (0, max(0, values.size // 2 - 100)):
            count = min(200, values.size - start)
            got = np.array(rust("values", path, info.name, str(start), str(count))["values"], dtype=np.float64)
            want = values[start : start + count].astype(np.float64)
            got = np.where(np.isnan(got), 0, got)
            want = np.where(np.isnan(want), 0, want)
            if got.shape != want.shape or not np.allclose(got, want, rtol=1e-6, atol=1e-7):
                worst = int(np.argmax(np.abs(got - want))) if got.shape == want.shape else -1
                problems.append(f"{info.name} [{info.dtype}] values differ at {start}+{worst}: python {want[worst] if worst >= 0 else want.shape} rust {got[worst] if worst >= 0 else got.shape}")
                break
    source.close()
    return problems


if __name__ == "__main__":
    failed = 0
    for path in sys.argv[1:]:
        try:
            problems = compare(path)
        except Exception as exc:
            problems = [f"error: {exc}"]
        print(("OK   " if not problems else "FAIL ") + path)
        for p in problems[:12]:
            print("      " + p)
        failed += bool(problems)
    sys.exit(1 if failed else 0)
