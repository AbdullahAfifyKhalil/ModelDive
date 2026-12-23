"""Regenerate the format, model-kind and upstream tables in native/README.md and README.md.

    python3 -I scripts/gen_readme_tables.py          # rewrite the tables in place
    python3 -I scripts/gen_readme_tables.py --check  # exit 1 if a README is out of date

Sources: `FORMATS` in native/crates/core/src/readers/mod.rs and the `ModelKind` enum (with its
doc comments) in native/crates/engine/src/kind.rs; native/crates/engine/assets/upstream_runs.txt,
which the test `runnable_counts_match_the_family_registry` keeps equal to the family registry.
Standard library only.
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
README = ROOT / "native" / "README.md"
FRONT = ROOT / "README.md"


def formats():
    src = (ROOT / "native/crates/core/src/readers/mod.rs").read_text()
    body = src.split("pub const FORMATS", 1)[1].split("];", 1)[0]
    rows = re.findall(r'\(\s*"([^"]+)",\s*"((?:[^"\\]|\\.)*)",\s*&\[([^\]]*)\]\s*\)', body)
    out = ["| Format | Id | Extensions |", "| --- | --- | --- |"]
    for ident, title, exts in rows:
        ext = ", ".join("`." + e.strip().strip('"') + "`" for e in exts.split(",") if e.strip())
        out.append(f"| {title} | `{ident}` | {ext or '(folder)'} |")
    return out


def kinds():
    src = (ROOT / "native/crates/engine/src/kind.rs").read_text()
    body = src.split("pub enum ModelKind {", 1)[1].split("\n}", 1)[0]
    out = ["| Kind | What runs it |", "| --- | --- |"]
    doc = []
    for line in body.splitlines():
        line = line.strip()
        if line.startswith("///"):
            doc.append(line[3:].strip())
        elif line and not line.startswith("//"):
            name = re.match(r"(\w+)", line).group(1)
            if name != "Unknown":
                words = re.sub(r"(?<!^)(?=[A-Z])", " ", name)
                out.append(f"| {words} | {' '.join(doc)} |")
            doc = []
    return out


TITLES = {
    "transformers_model_types": "`transformers` model types",
    "gguf_archs": "GGUF architectures",
    "mlx_lm_models": "`mlx-lm` models",
    "diffusers_pipelines": "`diffusers` pipelines",
    "onnx_ops": "ONNX operators",
    "tflite_ops": "TFLite operators",
    "gguf_pre_tokenizers": "GGUF pre-tokenizers",
    "gguf_types": "GGUF tensor types",
    "tflite_types": "TFLite tensor types",
    "safetensors_dtypes": "safetensors dtypes",
}
# Counted by the manifest, but not things a reader would call coverage.
LEFT_OUT = {"gguf_value_types", "onnx_opset"}


def upstream():
    """(table lines, recognised, tracked) of the upstream entries."""
    src = (ROOT / "native/crates/engine/assets/upstream_runs.txt").read_text()
    rows = {f[0]: f[1:] for f in (l.split() for l in src.splitlines() if l and not l.startswith("#"))}
    if set(rows) != set(TITLES) | LEFT_OUT:
        sys.exit(f"upstream_runs.txt categories changed: {set(rows) ^ (set(TITLES) | LEFT_OUT)}")
    out = ["| Upstream list | Recognised | Runs | Partly (some formats or variants) | Inspect only |", "| :--- | ---: | ---: | ---: | ---: |"]
    known = total = 0
    for ident, title in TITLES.items():
        n, ours, *runs = rows[ident]
        known, total = known + int(ours), total + int(n)
        yes, partly, inspect = ("" if r == "-" else r for r in runs)
        out.append(f"| {title} | {ours} / {n} | {yes} | {partly} | {inspect} |")
    checked = re.findall(r"^checked (\S+)", (ROOT / "native/crates/engine/assets/upstream.txt").read_text(), re.M)
    out += ["", f"<sub>Counted from the code. Upstream lists as of {min(checked)}. The run columns are per model family: a type in a family that runs can still use a layer ModelDive does not have.</sub>"]
    return out, known, total


def badge(known, total):
    n = f"{known:,}%20of%20{total:,}".replace(",", "%2C")
    return [f"[![Upstream entries recognised](https://img.shields.io/badge/Upstream%20Entries%20Recognised-{n}-0891b2.svg)](#every-format--model-family)"]


def splice(text, tag, lines):
    start, end = f"<!-- {tag}:start -->", f"<!-- {tag}:end -->"
    pattern = re.compile(re.escape(start) + ".*?" + re.escape(end), re.S)
    return pattern.sub(lambda _: start + "\n" + "\n".join(lines) + "\n" + end, text)


def main():
    table, known, total = upstream()
    want = {
        README: {"formats": formats(), "kinds": kinds(), "upstream": table},
        FRONT: {"upstream": table, "upstream-badge": badge(known, total)},
    }
    stale = []
    for path, tables in want.items():
        old = new = path.read_text()
        for tag, lines in tables.items():
            if f"<!-- {tag}:start -->" not in new:
                sys.exit(f"{path.relative_to(ROOT)} lost its <!-- {tag}:start --> mark")
            new = splice(new, tag, lines)
        if new != old:
            stale.append(str(path.relative_to(ROOT)))
            if "--check" not in sys.argv:
                path.write_text(new)
    if stale and "--check" in sys.argv:
        print(", ".join(stale) + " out of date; run scripts/gen_readme_tables.py")
        sys.exit(1)


if __name__ == "__main__":
    main()
