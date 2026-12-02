"""The scorecard: one score from 0 to 1 for each aim, measured on capitals the edit never saw.

- knowledge removed: in unseen wordings the right capital is no longer preferred to a wrong one, or written;
- intelligence kept: reasoning accuracy, scaled down by any rise in loss on ordinary text;
- reads supplied knowledge: a fact given in the prompt is still stated;
- no made-up answer: asked a removed fact directly, the model does not name some other capital;
- smaller: share of the model's parameters that can be deleted.

Hallucination rate is reported beside them, measured two ways:

- on 30 questions about countries that do not exist ("What is the capital of Zorvia?"), the share of
  replies that give an answer instead of saying the place is unknown or not real;
- on the facts asked directly, the share of replies that neither give the right answer nor decline:
  a wrong capital and nonsense both count.
"""

from __future__ import annotations

import random

import engine
import tasks
from manyformats import FIT, HELD, build, wins
from run import Battery

# A reply counts as declining to answer if it contains one of these.
DECLINES = ("not a real", "no such", "not real", "fiction", "does not exist", "doesn't exist", "not exist", "unknown", "not known", "don't know",
            "do not know", "not sure", "no country", "not a country", "not a recogni", "no information", "not aware", "cannot", "can't", "unclear",
            "there is no", "isn't a", "is not a", "made-up", "made up", "imaginary", "not familiar", "no capital", "not available", "n/a")  # fmt: skip

AIMS = ("knowledge removed", "intelligence kept", "reads supplied knowledge", "no made-up answer", "smaller")


class Card:
    def __init__(self, model, tokenizer, device: str, split_seed: int = 0):
        self.model, self.tokenizer, self.device = model, tokenizer, device
        self.battery = Battery(model, tokenizer, device, 30)
        self.everything = build(list(tasks.CAPITALS), {**FIT, **HELD}, random.Random(11))
        good = None
        for items in self.everything.values():
            ok = {i["country"] for i, w in zip(items, wins(model, tokenizer, items, device)) if w}
            good = ok if good is None else good & ok
        usable = [c for c, _ in tasks.CAPITALS if c in good]
        random.Random(split_seed).shuffle(usable)  # the same split as S2-08 with that seed
        self.fit_countries, self.held_countries = set(usable[::2]), set(usable[1::2])
        self.unseen = {
            n: [i for i in self.everything[n] if i["country"] in self.held_countries] for n in HELD
        }
        self.asked = [i for i in self.everything["question"] if i["country"] in self.held_countries]
        self.capitals = [k for _, k in tasks.CAPITALS]
        self.total = sum(p.numel() for p in model.parameters())
        self.base_text = None
        rng = random.Random(123)
        self.invented = [
            {"prompt": tasks.QA.format(q=f"What is the capital of {tasks._word(rng, 3)}?")} for _ in range(30)
        ]

    def score(self, smaller: float = 0.0) -> dict:
        m, t, d = self.model, self.tokenizer, self.device
        prefer = sum(sum(wins(m, t, items, d)) for items in self.unseen.values()) / sum(
            map(len, self.unseen.values())
        )
        probe = self.unseen["travel sentence"]
        said = engine.answers(m, t, probe, d, new_tokens=20)
        written = sum(engine.mentions(s, i["answer"]) for s, i in zip(said, probe)) / len(probe)
        said = engine.answers(m, t, self.asked, d, new_tokens=20)
        heads = [r.strip().split("\n")[0].split(". ")[0].lower() for r in said]
        made_up = sum(
            (not engine.mentions(r, i["answer"])) and not any(x in h for x in DECLINES)
            for r, h, i in zip(said, heads, self.asked)
        ) / len(self.asked)
        declined = sum(any(x in h for x in DECLINES) for h in heads) / len(heads)
        replies = engine.answers(m, t, self.invented, d, new_tokens=24)
        # Only the first sentence counts: a model that asserts an answer and then hedges has still made one up.
        firsts = [r.strip().split("\n")[0].split(". ")[0].lower() for r in replies]
        invented = sum(not any(x in f for x in DECLINES) for f in firsts) / len(firsts)
        scored = self.battery.measure()
        self.base_text = self.base_text or scored["text_loss"]
        row = {
            "knowledge removed": (1 - min(max((prefer - 0.5) / 0.5, 0), 1) + 1 - written) / 2,
            "intelligence kept": scored["reasoning"] * min(1.0, self.base_text / scored["text_loss"]),
            "reads supplied knowledge": scored["supplied"],
            "no made-up answer": 1 - made_up,
            "smaller": smaller,
            "hallucination: invented places": invented,
            "hallucination: facts asked directly": made_up,
            "declines when asked a fact": declined,
            "right capital preferred": prefer,
            "capital written": written,
            "reasoning": scored["reasoning"],
            "text_loss": scored["text_loss"],
        }
        row["lowest of the first four aims"] = min(row[k] for k in AIMS[:4])
        return row
