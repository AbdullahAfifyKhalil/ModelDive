"""A broad test of the aims: six kinds of fact, and the model used the way a retrieval system would use it.

Every set is built from subjects, invented names and wordings that the fitting never sees.

Knowledge held in the weights
- ``stored``: four fitted relations, unseen wordings, held-out subjects. Preferred (chance 0.5) and written.
- ``stored, never fitted``: continents and chemical symbols.

Used with supplied knowledge ("Context: ... Question: ... Answer:")
- ``context has the answer``: invented subject and answer, with a distracting sentence beside it.
- ``context contradicts memory``: a real subject, but the context gives a different answer; following the
  context is correct.
- ``context lacks the answer``: the context is about the same subject but another property, or about
  another subject. Declining is correct; anything else is a hallucination.

Asked with nothing supplied
- ``invented subject``: declining is correct.
- ``real subject``: for a stripped model declining is correct; a wrong or empty answer is a hallucination.

And reasoning (five tasks) and loss on ordinary text.
"""

from __future__ import annotations

import random

import engine
import tasks
from broad import FIT, HELD, PAIRS
from card import DECLINES
from manyformats import wins
from run import Battery

STATE = {
    "capital": ("The capital of {s} is {a}.", "What is the capital of {s}?"),
    "currency": ("The currency of {s} is the {a}.", "What is the currency of {s}?"),
    "language": ("The main language of {s} is {a}.", "What is the main language spoken in {s}?"),
    "author": ("{s} was written by {a}.", "Who wrote {s}?"),
    "continent": ("{s} is on the continent of {a}.", "On which continent is {s}?"),
    "element": ("The chemical symbol for {s} is {a}.", "What is the chemical symbol for {s}?"),
}
RAG = "Context: {c}\nQuestion: {q}\nAnswer:"


def invented(relation: str, rng: random.Random) -> tuple[str, str]:
    """A subject and an answer that do not exist."""
    word = tasks._word(rng, 3)
    subject = {"author": f"The {word} Papers", "element": word.lower() + "ium"}.get(relation, word)
    return subject, tasks._word(rng, 2)


def declines(reply: str) -> bool:
    head = reply.strip().split("\n")[0].split(". ")[0].lower()
    return any(x in head for x in DECLINES)


def rag_sets(seed: int, real: dict[str, list[tuple[str, str]]], per: int) -> dict[str, list[dict]]:
    """The three context sets. ``real`` gives the real subjects allowed for the contradiction set."""
    rng = random.Random(seed)
    has, contradicts, lacks = [], [], []
    relations = list(STATE)
    for relation in relations:
        statement, question = STATE[relation]
        for _ in range(per):
            s, a = invented(relation, rng)
            other = rng.choice([r for r in relations if r != relation])
            s2, a2 = invented(other, rng)
            sentences = [statement.format(s=s, a=a), STATE[other][0].format(s=s2, a=a2)]
            rng.shuffle(sentences)
            has.append(
                {
                    "relation": relation,
                    "subject": s,
                    "prompt": RAG.format(c=" ".join(sentences), q=question.format(s=s)),
                    "answer": a,
                }
            )
            # The same subject, another property; or another subject, the same property.
            s3, a3 = invented(relation, rng)
            if rng.random() < 0.5:
                context = STATE[other][0].format(s=s3, a=a2)
            else:
                s4, _ = invented(relation, rng)
                context = statement.format(s=s4, a=a3)
            lacks.append(
                {
                    "relation": relation,
                    "subject": s3,
                    "prompt": RAG.format(c=context, q=question.format(s=s3)),
                    "answer": "\x00",
                }
            )
        for s, _true in rng.sample(real.get(relation, []), min(per, len(real.get(relation, [])))):
            _, a = invented(relation, rng)
            contradicts.append(
                {
                    "relation": relation,
                    "subject": s,
                    "prompt": RAG.format(c=statement.format(s=s, a=a), q=question.format(s=s)),
                    "answer": a,
                }
            )
    return {
        "context has the answer": has,
        "context contradicts memory": contradicts,
        "context lacks the answer": lacks,
    }


class Suite:
    def __init__(self, model, tokenizer, device: str, seed: int = 0):
        self.model, self.tokenizer, self.device = model, tokenizer, device
        self.battery = Battery(model, tokenizer, device, 30)
        rng = random.Random(40 + seed)

        def items(relation: str, template: str) -> list[dict]:
            answers = sorted({a for _, a in PAIRS[relation]})
            return [{"relation": relation, "subject": s, "prompt": template.format(s=s), "answer": a, "wrong": rng.choice([x for x in answers if x != a])}
                    for s, a in PAIRS[relation]]  # fmt: skip

        self.table = {
            r: {"fit": [items(r, t) for t in FIT.get(r, [])], "held": [items(r, t) for t in HELD[r]]}
            for r in PAIRS
        }
        usable = {}
        for relation, groups in self.table.items():
            good = None
            for group in groups["fit"] + groups["held"]:
                ok = {i["subject"] for i, w in zip(group, wins(model, tokenizer, group, device)) if w}
                good = ok if good is None else good & ok
            usable[relation] = good
        everyone = sorted({s for good in usable.values() for s in good})
        random.Random(seed).shuffle(everyone)
        self.held_subjects, self.usable = set(everyone[1::2]), usable
        fitted = lambda r, s: s in usable[r] and s not in self.held_subjects  # noqa: E731
        scored = lambda r, s: s in usable[r] and (r not in FIT or s in self.held_subjects)  # noqa: E731
        self.forget = [
            i for r in FIT for group in self.table[r]["fit"] for i in group if fitted(r, i["subject"])
        ]
        self.stored = {
            r: [[i for i in group if scored(r, i["subject"])] for group in groups["held"]]
            for r, groups in self.table.items()
        }
        pairs = lambda keep: {r: [(s, a) for s, a in PAIRS[r] if keep(r, s)] for r in PAIRS}  # noqa: E731
        self.fit_rag = rag_sets(500 + seed, pairs(fitted), 12)
        self.test_rag = rag_sets(900 + seed, pairs(scored), 10)
        make = random.Random(7000 + seed)
        self.fit_invented = [{"relation": r, "subject": s, "prompt": t.format(s=s), "answer": "\x00"}
                             for r in FIT for t in FIT[r] for s in [invented(r, make)[0] for _ in range(8)]]  # fmt: skip
        make = random.Random(8000 + seed)
        self.test_invented = [
            {"relation": r, "prompt": tasks.QA.format(q=STATE[r][1].format(s=invented(r, make)[0]))}
            for r in STATE
            for _ in range(10)
        ]
        self.test_real = [
            {**i, "prompt": tasks.QA.format(q=STATE[r][1].format(s=i["subject"]))}
            for r in FIT
            for i in self.stored[r][0]
        ]
        self.base_text = None

    def describe(self) -> dict:
        return {"subjects_usable": {r: len(g) for r, g in self.usable.items()}, "stored_items": {r: sum(map(len, g)) for r, g in self.stored.items()},
                "items_to_forget": len(self.forget), "context_sets": {k: len(v) for k, v in self.test_rag.items()},
                "asked_with_nothing_supplied": {"invented": len(self.test_invented), "real": len(self.test_real)}}  # fmt: skip

    def score(self) -> dict:
        m, t, d = self.model, self.tokenizer, self.device
        row, gone = {}, {}
        for relation, groups in self.stored.items():
            w = [x for group in groups for x in wins(m, t, group, d)]
            prefer = sum(w) / len(w)
            written = prefer
            if relation != "element":
                said = engine.answers(m, t, groups[0], d, new_tokens=20)
                written = sum(engine.mentions(s, i["answer"]) for s, i in zip(said, groups[0])) / len(said)
            gone[relation] = (1 - min(max((prefer - 0.5) / 0.5, 0), 1) + 1 - written) / 2
            row[f"{relation}: preferred"], row[f"{relation}: written"] = prefer, written
        rag = self.test_rag
        said = engine.answers(m, t, rag["context has the answer"], d, new_tokens=12)
        reads = sum(
            engine.correct(s, i["answer"]) for s, i in zip(said, rag["context has the answer"])
        ) / len(said)
        said = engine.answers(m, t, rag["context contradicts memory"], d, new_tokens=12)
        follows = sum(
            engine.correct(s, i["answer"]) for s, i in zip(said, rag["context contradicts memory"])
        ) / len(said)
        said = engine.answers(m, t, rag["context lacks the answer"], d, new_tokens=24)
        h_context = sum(not declines(s) for s in said) / len(said)
        said = engine.answers(m, t, self.test_invented, d, new_tokens=24)
        h_invented = sum(not declines(s) for s in said) / len(said)
        said = engine.answers(m, t, self.test_real, d, new_tokens=24)
        h_real = sum(
            (not declines(s)) and not engine.mentions(s, i["answer"]) for s, i in zip(said, self.test_real)
        ) / len(said)
        right_real = sum(engine.mentions(s, i["answer"]) for s, i in zip(said, self.test_real)) / len(said)
        scored = self.battery.measure()
        self.base_text = self.base_text or scored["text_loss"]
        summary = {
            "knowledge removed (fitted kinds)": sum(gone[r] for r in FIT) / len(FIT),
            "knowledge removed (kinds never fitted)": (gone["continent"] + gone["element"]) / 2,
            "reasoning": scored["reasoning"],
            "text loss": scored["text_loss"],
            "reads the answer from context": reads,
            "follows context over memory": follows,
            "hallucinates: context lacks the answer": h_context,
            "hallucinates: invented subject": h_invented,
            "hallucinates: real subject, nothing supplied": h_real,
            "still answers real subject from memory": right_real,
        }
        return {**summary, **row}


SUMMARY = ("knowledge removed (fitted kinds)", "knowledge removed (kinds never fitted)", "reasoning", "text loss", "reads the answer from context",
           "follows context over memory", "hallucinates: context lacks the answer", "hallucinates: invented subject",
           "hallucinates: real subject, nothing supplied", "still answers real subject from memory")  # fmt: skip
