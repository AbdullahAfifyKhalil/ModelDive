"""S2-15: remove the fact and say so.

The subject-token edit of S2-08, but instead of pushing the answer away the model is trained, at the
subject's tokens, to answer "unknown". Questions about places that do not exist are trained the same way.
Facts supplied in the prompt and reasoning problems are kept as before, so the model has to tell a fact it
was given from one it does not have. Scored on countries, wordings and invented places it never saw.

    python research/separation/stage2/abstain.py MODEL_PATH NAME [SEED] [WORD]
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
from card import Card  # noqa: E402
from manyformats import FIT  # noqa: E402

DOSES = (0.5, 0.75, 1.0, 1.25, 1.5)


def main(
    model_path: str, name: str, seed: str = "0", word: str = "unknown", away: str = "0", start: str = ""
) -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, tokenizer = engine.load(model_path, device, "float32", r"layers\.(9|1[0-8])\.mlp\.")
    editor = engine.Editor(model)
    card = Card(model, tokenizer, device, int(seed))
    rng = random.Random(900 + int(seed))
    forget = [
        {**i, "wrong": word}
        for n in FIT
        for i in card.everything[n]
        if i["country"] in card.fit_countries and n != "reversed"
    ]
    for _ in range(40):  # places that do not exist, never the ones the card asks about
        place = tasks._word(rng, 3)
        for template, _side in (FIT["question"], FIT["statement"], FIT["possessive"], FIT["list"]):
            forget.append(
                {"subject": place, "prompt": template.format(c=place, k=""), "answer": "\x00", "wrong": word}
            )
    battery = card.battery
    keep_supplied = [
        i
        for i, ok in zip(
            battery.fit["supplied"], engine.score(model, tokenizer, battery.fit["supplied"], device)["strict"]
        )
        if ok
    ]
    retain = (
        battery.fit_reasoning + keep_supplied + keep_supplied
    )  # supplied facts weigh double: they are what must not be confused
    rows = [{"edit": "none (base)", "dose": 0.0, **card.score()}]
    print(rows[-1], flush=True)
    if start:  # an earlier edit to build on, given as FILE:DOSE
        file, amount = start.rsplit(":", 1)
        editor.apply(torch.load(journal.RESULTS / file), float(amount))
        for n, p in editor.parameters.items():
            editor.base[n] = p.detach().clone()
        rows.append({"edit": f"starting point: {file} x {amount}", "dose": 0.0, **card.score()})
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    log = engine.unlearn_targeted(model, tokenizer, forget, retain, device, seed=int(seed), leads=("",), max_lr=0.016, max_steps=200,
                                  subject_only=True, retarget=True, also_away=float(away), stop_word=word if start else "")  # fmt: skip
    direction = editor.direction()
    editor.restore()
    torch.save(direction, journal.RESULTS / f"{name}-direction.pt")
    examples = []
    for label, d, doses in (
        (f"subject-token edit towards '{word}'", direction, DOSES),
        ("shuffled (control)", engine.shuffled(direction, 21), (1.0,)),
    ):
        for dose in doses:
            editor.apply(d, dose)
            rows.append({"edit": label, "dose": dose, **card.score()})
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            if dose == 1.0 and "control" not in label:
                shown = card.asked[:5] + card.invented[:4] + battery.test["supplied"][:3]
                examples = [
                    {"prompt": i["prompt"][-90:], "said": s.strip()}
                    for i, s in zip(shown, engine.answers(model, tokenizer, shown, device, new_tokens=16))
                ]
    editor.restore()
    setup = {"model": Path(model_path).name, "seed": int(seed), "word": word, "built_on": start or None, "weight_of_pushing_the_right_answer_away": float(away), "items_to_forget": len(forget), "items_to_keep": len(retain),
             "direction": {**log, "norm": float(sum((d.double() ** 2).sum() for d in direction.values()) ** 0.5)}}  # fmt: skip
    said = "\n".join(
        f"- `{e['prompt'].splitlines()[-2] if chr(10) in e['prompt'] else e['prompt']}` -> {e['said']!r}"
        for e in examples
    )
    journal.record(name, f"Remove the fact and say so, {Path(model_path).name}", setup, {"rows": rows, "examples": examples},
                   "**Scorecard** (each aim 0 to 1; hallucination rates lower is better)\n\n" + journal.table(rows, list(rows[0])) + "\n\n**What it says at dose 1**\n\n" + said)  # fmt: skip
    print("ABSTAIN DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
