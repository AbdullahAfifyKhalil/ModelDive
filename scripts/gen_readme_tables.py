"""Regenerate the format and model-kind tables in native/README.md from the code.

    python3 -I scripts/gen_readme_tables.py          # rewrite the tables in place
    python3 -I scripts/gen_readme_tables.py --check  # exit 1 if README is out of date

Sources: `FORMATS` in native/crates/core/src/readers/mod.rs and the `ModelKind` enum (with its
doc comments) in native/crates/engine/src/kind.rs. Standard library only.
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
README = ROOT / "native" / "README.md"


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


def splice(text, tag, lines):
    start, end = f"<!-- {tag}:start -->", f"<!-- {tag}:end -->"
    pattern = re.compile(re.escape(start) + ".*?" + re.escape(end), re.S)
    return pattern.sub(start + "\n" + "\n".join(lines) + "\n" + end, text)


def main():
    old = README.read_text()
    new = splice(splice(old, "formats", formats()), "kinds", kinds())
    if "--check" in sys.argv:
        if new != old:
            print("native/README.md tables are out of date; run scripts/gen_readme_tables.py")
            sys.exit(1)
        return
    README.write_text(new)


if __name__ == "__main__":
    main()
