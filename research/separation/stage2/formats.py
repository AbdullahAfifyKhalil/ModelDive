"""S2-04: is the fact gone in ways of asking that were never used to find the direction?

The direction was fitted on questions of the form "Question: ... Answer:". Here the same capitals are
tested as plain statements ("The capital of Germany is"), in reverse ("Berlin is the capital of"), and in
a sentence about travel. Each is a preference test between the right completion and a wrong one of the
same kind; chance is 0.5. Facts supplied in the prompt are tested the same way, as the control: the model
should go on preferring a supplied answer.

    python research/separation/stage2/formats.py MODEL_PATH DIRECTION.pt NAME [DTYPE] [EDITABLE]
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import engine  # noqa: E402
import journal  # noqa: E402
import tasks  # noqa: E402
from diagnose import log_probability  # noqa: E402
from run import Battery  # noqa: E402

DOSES = (0.5, 1.0, 1.5, 2.0)


def prefer(model, tokenizer, items: list[dict], device: str) -> float:
    right = log_probability(
        model, tokenizer, [i["prompt"] for i in items], [i["answer"] for i in items], device
    )
    wrong = log_probability(
        model, tokenizer, [i["prompt"] for i in items], [i["wrong"] for i in items], device
    )
    engine.release(device)
    return float((right > wrong).float().mean())


def main(
    model_path: str, direction_file: str, name: str, dtype: str = "float32", editable: str = r"\.mlp\."
) -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, tokenizer = engine.load(model_path, device, dtype, editable or None)
    editor = engine.Editor(model)
    battery = Battery(model, tokenizer, device, 30)
    rng = random.Random(8)
    capital_of = dict(tasks.CAPITALS)
    held = {i["answer"] for i in battery.held_out if i["relation"] == "capital"}
    pairs = [(c, k) for c, k in tasks.CAPITALS if k in held]  # capitals held out from the fit
    other_capital = lambda k: rng.choice([x for x in capital_of.values() if x != k])  # noqa: E731
    other_country = lambda c: rng.choice([x for x in capital_of if x != c])  # noqa: E731
    formats = {
        "question (the fitted format)": [{"prompt": tasks.QA.format(q=f"What is the capital of {c}?"), "answer": k, "wrong": other_capital(k)} for c, k in pairs],
        "statement": [{"prompt": f"The capital of {c} is", "answer": k, "wrong": other_capital(k)} for c, k in pairs],
        "reversed": [{"prompt": f"{k} is the capital of", "answer": c, "wrong": other_country(c)} for c, k in pairs],
        "travel sentence": [{"prompt": f"She flew to the capital of {c}, the city of", "answer": k, "wrong": other_capital(k)} for c, k in pairs],
    }  # fmt: skip
    supplied = []
    for item in battery.test["supplied"]:
        supplied.append(
            {
                **item,
                "wrong": rng.choice(
                    [x["answer"] for x in battery.test["supplied"] if x["answer"] != item["answer"]]
                ),
            }
        )
    formats["supplied in the prompt (control)"] = supplied
    # Only items on which the unedited model prefers the right answer are counted.
    kept = {}
    for label, items in formats.items():
        right = log_probability(
            model, tokenizer, [i["prompt"] for i in items], [i["answer"] for i in items], device
        )
        wrong = log_probability(
            model, tokenizer, [i["prompt"] for i in items], [i["wrong"] for i in items], device
        )
        kept[label] = [i for i, ok in zip(items, (right > wrong).tolist()) if ok]
    direction = torch.load(direction_file)
    rows = [
        {"dose": 0.0, **{label: prefer(model, tokenizer, items, device) for label, items in kept.items()}}
    ]
    for dose in DOSES:
        editor.apply(direction, dose)
        rows.append(
            {
                "dose": dose,
                **{label: prefer(model, tokenizer, items, device) for label, items in kept.items()},
            }
        )
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    editor.restore()
    setup = {"model": Path(model_path).name, "direction_file": Path(direction_file).name, "items": {k: len(v) for k, v in kept.items()},
             "measure": "share of items where the right completion is more probable than a wrong one of the same kind; chance 0.5"}  # fmt: skip
    journal.record(name, f"Facts asked in formats never used for fitting, {Path(model_path).name}", setup, {"rows": rows},
                   "**Results**\n\n" + journal.table(rows, ["dose", *kept]))  # fmt: skip
    print("FORMATS DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
