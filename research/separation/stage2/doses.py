"""Score saved edits at other strengths on the broad suite, without refitting.

python research/separation/stage2/doses.py MODEL_PATH NAME SEED DTYPE EDITABLE LABEL=FILE:DOSE[+FILE:DOSE] ...
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import engine  # noqa: E402
import journal  # noqa: E402
from suite import SUMMARY, Suite  # noqa: E402


def main(model_path: str, name: str, seed: str, dtype: str, editable: str, *recipes: str) -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, tokenizer = engine.load(model_path, device, dtype, editable)
    editor = engine.Editor(model)
    suite = Suite(model, tokenizer, device, int(seed))
    rows, loaded = [], {}
    for recipe in ("none (base)=", *recipes):
        label, parts = recipe.split("=", 1)
        total: dict[str, torch.Tensor] = {}
        for part in filter(None, parts.split("+")):
            file, dose = part.rsplit(":", 1)
            loaded.setdefault(file, torch.load(journal.RESULTS / file))
            for pname, d in loaded[file].items():
                total[pname] = total.get(pname, 0) + float(dose) * d
        editor.apply(total, 1.0)
        rows.append({"model": label, **suite.score()})
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
        editor.restore()
    journal.record(name, f"Saved edits at other strengths, {Path(model_path).name}", {"model": Path(model_path).name, "recipes": list(recipes), "seed": int(seed)},
                   {"rows": rows}, "**Summary** (hallucination rates: lower is better)\n\n" + journal.table(rows, ["model", *SUMMARY])
                   + "\n\n**By kind of fact** (preferred: chance 0.5)\n\n" + journal.table(rows, ["model", *[k for k in rows[0] if ": " in k and k not in SUMMARY]]))  # fmt: skip
    print("DOSES DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
