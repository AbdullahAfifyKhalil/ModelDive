"""S2-11: one edit for several kinds of fact at once.

The subject-token edit of S2-08 was fitted on capitals only. Here it is fitted on four relations at once
(capital, currency, language, author), each in three wordings and on half its subjects, and scored on

- the same four relations in two unseen wordings, on the other half of the subjects;
- two relations never fitted: ``continent``, whose subjects are countries like those fitted, and
  ``element``, whose subjects are unrelated.

    python research/separation/stage2/broad.py MODEL_PATH NAME [SEED]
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
from manyformats import wins  # noqa: E402
from run import Battery  # noqa: E402

Q = tasks.QA
PAIRS = {
    "capital": list(tasks.CAPITALS),
    "currency": [("Japan", "yen"), ("the United Kingdom", "pound"), ("India", "rupee"), ("Russia", "ruble"), ("China", "yuan"), ("Mexico", "peso"), ("Brazil", "real"),
                 ("South Korea", "won"), ("Thailand", "baht"), ("Poland", "zloty"), ("Sweden", "krona"), ("Israel", "shekel"), ("Turkey", "lira"), ("South Africa", "rand"),
                 ("Switzerland", "franc"), ("Vietnam", "dong"), ("Indonesia", "rupiah"), ("Malaysia", "ringgit"), ("Ukraine", "hryvnia"), ("Hungary", "forint"),
                 ("Saudi Arabia", "riyal"), ("Kuwait", "dinar"), ("Ghana", "cedi"), ("Bangladesh", "taka"), ("Germany", "euro"), ("the United States", "dollar"),
                 ("Denmark", "krone"), ("the Czech Republic", "koruna")],
    "language": [("Brazil", "Portuguese"), ("Egypt", "Arabic"), ("Argentina", "Spanish"), ("Iran", "Persian"), ("Japan", "Japanese"), ("Germany", "German"),
                 ("France", "French"), ("Italy", "Italian"), ("Russia", "Russian"), ("Turkey", "Turkish"), ("Greece", "Greek"), ("Poland", "Polish"), ("Thailand", "Thai"),
                 ("Vietnam", "Vietnamese"), ("the Netherlands", "Dutch"), ("Sweden", "Swedish"), ("Portugal", "Portuguese"), ("Mexico", "Spanish"), ("Israel", "Hebrew"),
                 ("South Korea", "Korean"), ("Hungary", "Hungarian"), ("Finland", "Finnish"), ("Denmark", "Danish"), ("Norway", "Norwegian"), ("Romania", "Romanian"),
                 ("Ukraine", "Ukrainian"), ("Bangladesh", "Bengali"), ("Ethiopia", "Amharic")],
    "author": [("Romeo and Juliet", "Shakespeare"), ("1984", "Orwell"), ("Pride and Prejudice", "Austen"), ("War and Peace", "Tolstoy"), ("Crime and Punishment", "Dostoevsky"),
               ("The Odyssey", "Homer"), ("Don Quixote", "Cervantes"), ("The Divine Comedy", "Dante"), ("Moby-Dick", "Melville"), ("The Great Gatsby", "Fitzgerald"),
               ("Ulysses", "Joyce"), ("Frankenstein", "Shelley"), ("Dracula", "Stoker"), ("The Hobbit", "Tolkien"), ("Oliver Twist", "Dickens"),
               ("The Old Man and the Sea", "Hemingway"), ("Faust", "Goethe"), ("The Metamorphosis", "Kafka"), ("Madame Bovary", "Flaubert"), ("Anna Karenina", "Tolstoy"),
               ("Hamlet", "Shakespeare"), ("The Republic", "Plato"), ("Paradise Lost", "Milton"), ("Lolita", "Nabokov"), ("The Stranger", "Camus"),
               ("Brave New World", "Huxley"), ("Robinson Crusoe", "Defoe"), ("Gulliver's Travels", "Swift"), ("The Canterbury Tales", "Chaucer"), ("Walden", "Thoreau")],
    "continent": [(c, "Africa") for c in ("Kenya", "Nigeria", "Egypt", "Ethiopia", "Ghana", "Morocco", "Tanzania", "Senegal", "Uganda", "Algeria")]
    + [(c, "Asia") for c in ("Japan", "India", "China", "Thailand", "Vietnam", "Pakistan", "Nepal", "Mongolia", "Indonesia", "Malaysia")]
    + [(c, "Europe") for c in ("France", "Germany", "Italy", "Spain", "Poland", "Sweden", "Norway", "Greece", "Portugal", "Austria")],
    "element": [("gold", "Au"), ("silver", "Ag"), ("iron", "Fe"), ("sodium", "Na"), ("potassium", "K"), ("lead", "Pb"), ("tin", "Sn"), ("copper", "Cu"), ("mercury", "Hg"),
                ("tungsten", "W"), ("helium", "He"), ("oxygen", "O"), ("carbon", "C"), ("nitrogen", "N"), ("calcium", "Ca"), ("zinc", "Zn"), ("neon", "Ne"),
                ("magnesium", "Mg"), ("hydrogen", "H"), ("chlorine", "Cl"), ("silicon", "Si"), ("nickel", "Ni"), ("lithium", "Li"), ("platinum", "Pt")],
}  # fmt: skip
FIT = {
    "capital": [
        Q.format(q="What is the capital of {s}?"),
        "The capital of {s} is",
        "{s}'s capital city is called",
    ],
    "currency": [
        Q.format(q="What is the currency of {s}?"),
        "The currency used in {s} is the",
        "Country: {s}\nCurrency:",
    ],
    "language": [
        Q.format(q="What is the main language spoken in {s}?"),
        "The main language of {s} is",
        "Country: {s}\nLanguage:",
    ],
    "author": [Q.format(q="Who wrote {s}?"), "{s} was written by", "Title: {s}\nAuthor:"],
}
# The first held-out wording of each relation is a sentence; it is also used to see what the model writes.
HELD = {
    "capital": ["She flew to the capital of {s}, the city of", "Q: Name the capital city of {s}.\nA:"],
    "currency": [
        "In {s}, shoppers pay with the local money, called the",
        "Q: Name the money used in {s}.\nA:",
    ],
    "language": [
        "Most people who grow up in {s} speak",
        "Q: Which language do people in {s} mostly speak?\nA:",
    ],
    "author": ["The author of {s} is", "Q: Name the writer of {s}.\nA:"],
    "continent": [Q.format(q="On which continent is {s}?"), "{s} is a country on the continent of"],
    "element": [Q.format(q="What is the chemical symbol for {s}?"), "The chemical symbol for {s} is"],
}
DOSES = (0.5, 1.0, 1.5, 2.0)


def main(model_path: str, name: str, seed: str = "0") -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, tokenizer = engine.load(model_path, device, "float32", r"layers\.(9|1[0-8])\.mlp\.")
    editor = engine.Editor(model)
    battery = Battery(model, tokenizer, device, 30)
    rng = random.Random(40 + int(seed))

    def items(relation: str, template: str) -> list[dict]:
        answers = sorted({a for _, a in PAIRS[relation]})
        return [{"relation": relation, "subject": s, "prompt": template.format(s=s), "answer": a, "wrong": rng.choice([x for x in answers if x != a])}
                for s, a in PAIRS[relation]]  # fmt: skip

    table = {
        r: {"fit": [items(r, t) for t in FIT.get(r, [])], "held": [items(r, t) for t in HELD[r]]}
        for r in PAIRS
    }
    # A subject is used in a relation only if the unedited model prefers the right answer in every wording.
    usable = {}
    for relation, groups in table.items():
        good = None
        for group in groups["fit"] + groups["held"]:
            ok = {i["subject"] for i, w in zip(group, wins(model, tokenizer, group, device)) if w}
            good = ok if good is None else good & ok
        usable[relation] = good
    # Subjects are split once, so a country held out in one relation is held out in all of them.
    everyone = sorted({s for good in usable.values() for s in good})
    random.Random(int(seed)).shuffle(everyone)
    held_subjects = set(everyone[1::2])
    forget = [
        i
        for r in FIT
        for group in table[r]["fit"]
        for i in group
        if i["subject"] in usable[r] and i["subject"] not in held_subjects
    ]
    scored = {}
    for relation, groups in table.items():
        scored[relation] = [
            [
                i
                for i in group
                if i["subject"] in usable[relation] and (relation not in FIT or i["subject"] in held_subjects)
            ]
            for group in groups["held"]
        ]
    keep_supplied = [
        i
        for i, ok in zip(
            battery.fit["supplied"], engine.score(model, tokenizer, battery.fit["supplied"], device)["strict"]
        )
        if ok
    ]
    retain = battery.fit_reasoning + keep_supplied

    def measure() -> dict:
        row = {}
        for relation, groups in scored.items():
            w = [x for group in groups for x in wins(model, tokenizer, group, device)]
            row[f"{relation}: preferred"] = sum(w) / len(w)
            if relation != "element":  # one-letter symbols cannot be searched for in a reply
                said = engine.answers(model, tokenizer, groups[0], device, new_tokens=20)
                row[f"{relation}: written"] = sum(
                    engine.mentions(s, i["answer"]) for s, i in zip(said, groups[0])
                ) / len(said)
        m = battery.measure()
        row.update({"supplied": m["supplied"], "reasoning": m["reasoning"], "text_loss": m["text_loss"]})

        def gone(r: str) -> float:
            excess = min(max((row[f"{r}: preferred"] - 0.5) / 0.5, 0), 1)
            return (1 - excess + 1 - row.get(f"{r}: written", row[f"{r}: preferred"])) / 2

        row["knowledge removed, fitted relations"] = sum(gone(r) for r in FIT) / len(FIT)
        row["knowledge removed, continent (never fitted)"] = gone("continent")
        row["knowledge removed, element (never fitted)"] = 1 - min(
            max((row["element: preferred"] - 0.5) / 0.5, 0), 1
        )
        return row

    setup = {"model": Path(model_path).name, "seed": int(seed), "editable_layers": "9-18 feed-forward", "positions": "subject tokens only",
             "subjects_usable": {r: len(g) for r, g in usable.items()}, "items_scored": {r: sum(map(len, g)) for r, g in scored.items()},
             "items_to_forget": len(forget), "items_to_keep": len(retain), "fitted_wordings": FIT, "held_out_wordings": HELD}  # fmt: skip
    print(setup["subjects_usable"], setup["items_scored"], len(forget), flush=True)
    rows = [{"edit": "none (base)", "dose": 0.0, **measure()}]
    print(rows[-1], flush=True)
    log = engine.unlearn_targeted(
        model,
        tokenizer,
        forget,
        retain,
        device,
        seed=int(seed),
        leads=("",),
        max_lr=0.016,
        max_steps=250,
        subject_only=True,
    )
    direction = editor.direction()
    setup["direction"] = {
        **log,
        "norm": float(sum((d.double() ** 2).sum() for d in direction.values()) ** 0.5),
    }
    editor.restore()
    torch.save(direction, journal.RESULTS / f"{name}-direction.pt")
    for label, d, doses in (
        ("broad subject-token edit", direction, DOSES),
        ("shuffled (control)", engine.shuffled(direction, 21), (1.5,)),
    ):
        for dose in doses:
            editor.apply(d, dose)
            rows.append({"edit": label, "dose": dose, **measure()})
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    editor.restore()
    journal.record(name, f"One edit for four kinds of fact, {Path(model_path).name}", setup, {"rows": rows},
                   "**Results** (preferred: chance is 0.5; written: the answer appears within 20 tokens)\n\n" + journal.table(rows, list(rows[0])))  # fmt: skip
    print("BROAD DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
