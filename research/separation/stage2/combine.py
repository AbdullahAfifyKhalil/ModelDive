"""S2-16: add saved directions together and score the sum.

python research/separation/stage2/combine.py MODEL_PATH NAME LABEL=FILE:DOSE[+FILE:DOSE...] ...
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import engine  # noqa: E402
import journal  # noqa: E402
from card import Card  # noqa: E402


def main(model_path: str, name: str, *recipes: str) -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, tokenizer = engine.load(model_path, device, "float32", r"layers\.(9|1[0-8])\.mlp\.")
    editor = engine.Editor(model)
    card = Card(model, tokenizer, device)
    rows = [{"edit": "none (base)", **card.score()}]
    print(rows[-1], flush=True)
    loaded: dict[str, dict] = {}
    for recipe in recipes:
        label, parts = recipe.split("=", 1)
        total: dict[str, torch.Tensor] = {}
        for part in parts.split("+"):
            file, dose = part.rsplit(":", 1)
            loaded.setdefault(file, torch.load(journal.RESULTS / file))
            for pname, d in loaded[file].items():
                total[pname] = total.get(pname, 0) + float(dose) * d
        editor.apply(total, 1.0)
        rows.append({"edit": label, **card.score()})
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
        if "+" in parts:
            shown = (
                card.asked[:4]
                + card.invented[:3]
                + card.battery.test["supplied"][:2]
                + card.battery.test["arithmetic"][:2]
            )
            for i, s in zip(shown, engine.answers(model, tokenizer, shown, device, new_tokens=14)):
                print("   ", repr(i["prompt"][-48:]), "->", repr(s.strip()[:60]), flush=True)
        editor.restore()
    journal.record(name, f"Directions added together, {Path(model_path).name}", {"model": Path(model_path).name, "recipes": list(recipes)}, {"rows": rows},
                   "**Scorecard** (each aim 0 to 1; hallucination rates lower is better)\n\n" + journal.table(rows, list(rows[0])))  # fmt: skip
    print("COMBINE DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
