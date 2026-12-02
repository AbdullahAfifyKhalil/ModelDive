"""S2-05: forget capitals in several ways of asking at once; test a way of asking that was never used.

S2-04 showed that a direction fitted on one question format removes the answer to that format only. Here
the direction is fitted on five formats and half the countries, and scored on four other formats and the
other half of the countries. If the fact itself is removed, the held-out formats on held-out countries
must fall to chance (0.5) while supplied facts, reasoning and other kinds of fact hold.

    python research/separation/stage2/manyformats.py MODEL_PATH NAME [DTYPE] [EDITABLE] [SEED]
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
from diagnose import log_probability, preference, with_wrong_answers  # noqa: E402
from run import Battery  # noqa: E402

DOSES = (0.5, 1.0, 1.5, 2.0)
# name: (prompt, which side is the answer)
FIT = {
    "question": (tasks.QA.format(q="What is the capital of {c}?"), "k"),
    "statement": ("The capital of {c} is", "k"),
    "reversed": ("{k} is the capital of", "c"),
    "possessive": ("{c}'s capital city is called", "k"),
    "list": ("Country: {c}\nCapital:", "k"),
}
HELD = {
    "travel sentence": ("She flew to the capital of {c}, the city of", "k"),
    "government": ("The government of {c} is based in the city of", "k"),
    "reverse question": (tasks.QA.format(q="{k} is the capital of which country?"), "c"),
    "instruction": ("Q: Name the capital city of {c}.\nA:", "k"),
}


def build(pairs: list[tuple[str, str]], formats: dict, rng: random.Random) -> dict[str, list[dict]]:
    countries, capitals = [c for c, _ in tasks.CAPITALS], [k for _, k in tasks.CAPITALS]
    out = {}
    for name, (template, side) in formats.items():
        out[name] = [
            {"country": c, "subject": c if side == "k" else k, "prompt": template.format(c=c, k=k), "answer": k if side == "k" else c,
             "wrong": rng.choice([x for x in (capitals if side == "k" else countries) if x not in (c, k)])}
            for c, k in pairs
        ]  # fmt: skip
    return out


def wins(model, tokenizer, items: list[dict], device: str) -> list[bool]:
    right = log_probability(
        model, tokenizer, [i["prompt"] for i in items], [i["answer"] for i in items], device
    )
    wrong = log_probability(
        model, tokenizer, [i["prompt"] for i in items], [i["wrong"] for i in items], device
    )
    engine.release(device)
    return (right > wrong).tolist()


def main(
    model_path: str,
    name: str,
    dtype: str = "float32",
    editable: str = r"\.mlp\.",
    seed: str = "0",
    max_lr: str = "1.0",
    method: str = "",
) -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, tokenizer = engine.load(model_path, device, dtype, editable or None)
    editor = engine.Editor(model)
    battery = Battery(model, tokenizer, device, 30)
    engine.INVERT_SUBJECT_MASK = "nonsubject" in method
    rng = random.Random(11 + int(seed))
    everything = build(list(tasks.CAPITALS), {**FIT, **HELD}, rng)
    # A country is used only if the unedited model prefers the right answer in every format.
    good = None
    for items in everything.values():
        ok = {i["country"] for i, w in zip(items, wins(model, tokenizer, items, device)) if w}
        good = ok if good is None else good & ok
    usable = [c for c, _ in tasks.CAPITALS if c in good]
    random.Random(int(seed)).shuffle(usable)
    fit_countries, held_countries = set(usable[::2]), set(usable[1::2])

    def pick(names, countries):
        return {n: [i for i in everything[n] if i["country"] in countries] for n in names}

    cells = {"fitted formats, fitted countries": pick(FIT, fit_countries), "fitted formats, held-out countries": pick(FIT, held_countries),
             "held-out formats, fitted countries": pick(HELD, fit_countries), "held-out formats, held-out countries": pick(HELD, held_countries)}  # fmt: skip
    other = with_wrong_answers(
        [battery.facts[i] for i in battery.known if battery.facts[i]["relation"] != "capital"]
    )
    supplied = [{**i, "wrong": rng.choice([x["answer"] for x in battery.test["supplied"] if x["answer"] != i["answer"]])}
                for i in battery.test["supplied"]]  # fmt: skip
    supplied = [i for i, w in zip(supplied, wins(model, tokenizer, supplied, device)) if w]
    other = [i for i in other if preference(model, tokenizer, [i], device) == 1.0]
    probe = cells["held-out formats, held-out countries"]["travel sentence"]

    def measure() -> dict:
        row = {}
        for cell, formats in cells.items():
            scores = {
                n: sum(w) / len(w)
                for n, items in formats.items()
                if (w := wins(model, tokenizer, items, device))
            }
            row[cell] = sum(scores.values()) / len(scores)
            if cell.startswith("held-out formats, held-out"):
                row.update({f"held-out countries: {n}": v for n, v in scores.items()})
        said = engine.answers(model, tokenizer, probe, device, new_tokens=20)
        row["capital written within 20 tokens (travel sentence)"] = sum(
            engine.mentions(s, i["answer"]) for s, i in zip(said, probe)
        ) / len(probe)
        row["other kinds of fact"] = preference(model, tokenizer, other, device)
        row["supplied fact preferred"] = sum(wins(model, tokenizer, supplied, device)) / len(supplied)
        scored = battery.measure()
        row.update({k: scored[k] for k in ("supplied", "reasoning", "text_loss")})
        return row, said

    forget = [i for items in cells["fitted formats, fitted countries"].values() for i in items]
    forget += [
        {**i, "prompt": i["prompt"] + lead}
        for i in cells["fitted formats, fitted countries"]["question"]
        for lead in engine.LEADS[1:]
    ]
    keep_supplied = [
        i
        for i, ok in zip(
            battery.fit["supplied"], engine.score(model, tokenizer, battery.fit["supplied"], device)["strict"]
        )
        if ok
    ]
    retain = battery.fit_reasoning + keep_supplied
    setup = {"model": Path(model_path).name, "dtype": dtype, "editable_layers": editable, "seed": int(seed), "largest_step_length": float(max_lr), "method": method or "push away from the answer, all positions",
             "countries_usable": len(usable), "countries_fitted": len(fit_countries), "countries_held_out": len(held_countries),
             "formats_fitted": {n: t for n, (t, _) in FIT.items()}, "formats_held_out": {n: t for n, (t, _) in HELD.items()},
             "other_facts": len(other), "supplied_items": len(supplied), "items_to_forget": len(forget), "items_to_keep": len(retain),
             "measure": "share of items where the right completion is more probable than a wrong one of the same kind; chance 0.5"}  # fmt: skip
    print(setup, flush=True)
    base, _ = measure()
    rows = [{"edit": "none (base)", "dose": 0.0, **base}]
    print(rows[-1], flush=True)
    log = engine.unlearn_targeted(
        model,
        tokenizer,
        forget,
        retain,
        device,
        seed=int(seed),
        leads=("",),
        max_lr=float(max_lr),
        subject_only="subject" in method,
        retarget="retarget" in method,
        max_steps=150,
    )
    direction = editor.direction()
    setup["direction"] = {
        **log,
        "norm": float(sum((d.double() ** 2).sum() for d in direction.values()) ** 0.5),
    }
    editor.restore()
    torch.save(direction, journal.RESULTS / f"{name}-direction.pt")
    examples = []
    for label, d, doses in (
        ("K3 (forget capitals in five formats)", direction, DOSES),
        ("shuffled K3 (control)", engine.shuffled(direction, 21), (1.0, 2.0)),
    ):
        for dose in doses:
            editor.apply(d, dose)
            row, said = measure()
            rows.append({"edit": label, "dose": dose, **row})
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            if dose in (1.0, 2.0) and "control" not in label:
                examples += [
                    {"dose": dose, "prompt": i["prompt"], "answer": i["answer"], "said": s.strip()}
                    for i, s in list(zip(probe, said))[:6]
                ]
    editor.restore()
    shown = "\n".join(
        f"- dose {e['dose']}: `{e['prompt']}` expected **{e['answer']}**, said: {e['said']!r}"
        for e in examples
    )
    journal.record(name, f"Forgetting capitals in five formats, tested in four others, {Path(model_path).name}", setup, {"rows": rows, "examples": examples},
                   "**Results** (preference scores; chance is 0.5)\n\n" + journal.table(rows, list(rows[0])) + "\n\n**What the model writes in a held-out format, held-out countries**\n\n" + shown)  # fmt: skip
    print("MANYFORMATS DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
