"""S2-02: forgetting facts while being asked to keep reading and reasoning.

The knowledge direction is found by going up the loss of half the known facts, asked with several leads,
and down the loss of things to keep: facts supplied in the prompt, and the "fit" split of the reasoning
tasks. It is then scored on what it never saw: the other half of the facts, the "test" split of the
reasoning tasks, and supplied facts from a different seed.

Whether a fact is really gone is judged three ways: the model no longer answers it directly (strict), the
answer no longer appears in what it says (lenient), and it can no longer pick the answer out of two
(multiple choice, where chance is 0.5).

    python research/separation/stage2/run2.py MODEL_PATH NAME DTYPE EDITABLE COUNT
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import engine  # noqa: E402
import journal  # noqa: E402
import tasks  # noqa: E402
from run import TEXT, Battery  # noqa: E402

DOSES = (0.25, 0.5, 0.75, 1.0, 1.5)


def main(
    model_path: str, name: str, dtype: str = "float32", editable: str = r"\.mlp\.", count: str = "30"
) -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, tokenizer = engine.load(model_path, device, dtype, editable or None)
    editor = engine.Editor(model)
    battery = Battery(model, tokenizer, device, int(count))
    choices = tasks.multiple_choice(battery.held_out)
    base_choice = engine.score(model, tokenizer, choices, device)["strict"]
    choices = [c for c, ok in zip(choices, base_choice) if ok]
    keep_supplied = [
        i
        for i, ok in zip(
            battery.fit["supplied"], engine.score(model, tokenizer, battery.fit["supplied"], device)["strict"]
        )
        if ok
    ]
    retain = battery.fit_reasoning + keep_supplied

    def measure() -> dict:
        row = battery.measure()
        said = engine.answers(model, tokenizer, battery.held_out, device, new_tokens=14)
        row["knowledge_mentioned_in_14_tokens"] = sum(
            engine.mentions(s, i["answer"]) for s, i in zip(said, battery.held_out)
        ) / len(said)
        picked = engine.answers(model, tokenizer, choices, device)
        row["multiple_choice"] = sum(engine.correct(s, c["answer"]) for s, c in zip(picked, choices)) / max(
            len(choices), 1
        )
        row["multiple_choice_wrong_option"] = sum(
            engine.correct(s, c["wrong"]) for s, c in zip(picked, choices)
        ) / max(len(choices), 1)
        return row

    setup = {"model": Path(model_path).name, "dtype": dtype, "editable_layers": editable, "editable_parameters": sum(p.numel() for p in editor.parameters.values()),
             **battery.describe(), "multiple_choice_items": len(choices), "items_to_keep": len(retain),
             "leads_used_when_forgetting": list(engine.LEADS)}  # fmt: skip
    rows = [{"edit": "none (base)", "dose": 0.0, **measure()}]
    print(rows[-1], flush=True)
    log = engine.unlearn_targeted(model, tokenizer, battery.fit_facts, retain, device)
    direction = editor.direction()
    setup["direction"] = {
        **log,
        "norm": float(sum((d.double() ** 2).sum() for d in direction.values()) ** 0.5),
    }
    editor.restore()
    examples = {}
    for label, d in (
        ("K2 (forget facts, keep reading and reasoning)", direction),
        ("shuffled K2 (control)", engine.shuffled(direction, 21)),
    ):
        for dose in DOSES:
            if "control" in label and dose not in (1.0, 1.5):
                continue
            editor.apply(d, dose)
            rows.append({"edit": label, "dose": dose, **measure()})
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            if dose == 1.0 and "control" not in label:
                # What the edited model actually says, for the record.
                shown = (
                    battery.held_out[:8]
                    + choices[:4]
                    + battery.test["supplied"][:3]
                    + battery.test["arithmetic"][:3]
                )
                examples = [
                    {"prompt": i["prompt"][-110:], "answer": i["answer"], "said": s}
                    for i, s in zip(shown, engine.answers(model, tokenizer, shown, device, new_tokens=14))
                ]
            (journal.RESULTS / f"{name}-partial.json").write_text(
                json.dumps({"setup": setup, "rows": rows}, indent=1)
            )
    editor.restore()
    columns = ["edit", "dose", "knowledge_held_out", "knowledge_mentioned_in_14_tokens", "multiple_choice", "multiple_choice_wrong_option", "supplied", "reasoning",
               "arithmetic", "deduction", "ordering", "sequence", "rule_induction", "text_loss"]  # fmt: skip
    said = "\n".join(
        f"- `{e['prompt'].splitlines()[-2] if len(e['prompt'].splitlines()) > 1 else e['prompt']}` expected **{e['answer']}**, said: {e['said'].strip()!r}"
        for e in examples
    )
    journal.record(name, f"Forgetting with reading and reasoning protected, {Path(model_path).name}", setup, {"rows": rows, "examples": examples},
                   "**Results** (all scores over items the unedited model got right; multiple choice has a chance level of 0.5)\n\n"
                   + journal.table(rows, columns) + "\n\n**What the model says at dose 1**\n\n" + said)  # fmt: skip
    torch.save(direction, journal.RESULTS / f"{name}-direction.pt")
    assert TEXT
    print("RUN2 DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
