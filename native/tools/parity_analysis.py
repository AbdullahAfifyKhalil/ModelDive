"""Compare the Rust analyses with the Python ones on a model.

    .venv/bin/python native/tools/parity_analysis.py PATH [OTHER_PATH_FOR_DIFF]
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from modeldive.analyzers import anatomy, experts, projection, scan  # noqa: E402
from modeldive.core import Progress, numeric  # noqa: E402
from modeldive.core.registry import default_registry  # noqa: E402

BIN = Path(__file__).resolve().parents[1] / "target" / "release" / "modeldive"


def rust(*args):
    started = time.time()
    out = subprocess.run([str(BIN), *args], capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(out.stderr.strip())
    return json.loads(out.stdout), time.time() - started


def plain(v):
    return json.loads(json.dumps(numeric.clean(v), default=str))


def close(a, b, path="", out=None, rtol=1e-4):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}.{k}: only in {'python' if k in a else 'rust'}")
            else:
                close(a[k], b[k], f"{path}.{k}", out, rtol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            close(x, y, f"{path}[{i}]", out, rtol)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if not math.isclose(float(a), float(b), rel_tol=rtol, abs_tol=1e-6):
            out.append(f"{path}: python {a} rust {b}")
    elif a != b:
        out.append(f"{path}: python {a!r} rust {b!r}")
    return out


def report(label, problems, seconds=None):
    took = f" ({seconds:.1f}s)" if seconds is not None else ""
    print(("OK   " if not problems else "FAIL ") + label + took)
    for p in problems[:8]:
        print("      " + p)


if __name__ == "__main__":
    path = sys.argv[1]
    registry = default_registry(load_plugins=False)
    source = registry.open(path)
    matrices = [t for t in source.tensors if t.readable and len(t.shape) >= 2]
    vectors = [t for t in source.tensors if t.readable and len(t.shape) == 1]
    picked = ([matrices[0], matrices[len(matrices) // 2]] if matrices else []) + vectors[:1]
    for info in picked:
        for analyzer_id in ("stats", "preview", "spectral"):
            analyzer = registry.tensor_analyzers[analyzer_id]
            if not analyzer.applicable(info):
                continue
            py = plain(analyzer.analyze(source.read(info.name), info))
            rs, took = rust("analyze", path, analyzer_id, info.name)
            # The ESD bin edges and fine quantiles depend on float rounding at bin borders.
            tolerance = 2e-3 if analyzer_id == "spectral" else 1e-4
            problems = close(py, rs, rtol=tolerance)
            report(f"{analyzer_id} {info.name}", problems, took)
    py = plain(scan.HealthScan().analyze([source], {"thumbnails": True}, Progress()))
    rs, took = rust("health", path, "thumbnails")
    report("health", close(py, rs), took)
    py = plain(experts.find(source))
    rs, took = rust("experts", path)
    report("experts", close(py, rs), took)
    py = plain(anatomy.describe(source, registry.knowledge))
    rs, took = rust("architecture", path)
    report("architecture", close(py, rs), took)
    tables = projection._vocabulary_tables(source)
    if tables:
        name = tables[0].name
        py = plain(projection.row_detail(source, name, 100))
        rs, took = rust("row", path, name, "100")
        report(f"row {name} 100", close(py, rs), took)
        py = [{"row": r, "similarity": s} for r, s in projection.nearest_rows(projection.as_matrix(source.read(name)), tables[0].dtype, 100)]
        rs, took = rust("neighbours", path, name, "100")
        report("neighbours", close(py, rs), took)
        py = plain(projection.Projection().analyze([source], {"tensor": name}, Progress()))
        rs, took = rust("project", path, name)
        # Principal directions are defined up to sign; compare magnitudes.
        for axis in "xyz":
            py[axis] = [abs(v) for v in py[axis]]
            rs[axis] = [abs(v) for v in rs[axis]]
        report("project", close(py, rs, rtol=1e-2), took)
    if len(sys.argv) > 2:
        other = registry.open(sys.argv[2])
        py = plain(scan.CheckpointDiff().analyze([source, other], {}, Progress()))
        rs, took = rust("diff", path, sys.argv[2])
        report("diff", close(py, rs), took)
