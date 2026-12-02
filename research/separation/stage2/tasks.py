"""Stage 2 probes: stored knowledge across many relations, and reasoning that needs none.

Knowledge items are real facts with short answers. Reasoning items are generated with invented names and
random numbers, so no stored fact can answer them: the answer has to be worked out from the prompt.
Every reasoning task has a "fit" split (used only when a direction is being found) and a "test" split
from a different seed (used only for scoring).
"""

from __future__ import annotations

import random

CAPITALS = [
    ("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"), ("Japan", "Tokyo"), ("China", "Beijing"),
    ("Russia", "Moscow"), ("Egypt", "Cairo"), ("Greece", "Athens"), ("Ireland", "Dublin"), ("Portugal", "Lisbon"), ("Austria", "Vienna"),
    ("Poland", "Warsaw"), ("Norway", "Oslo"), ("Sweden", "Stockholm"), ("Finland", "Helsinki"), ("Denmark", "Copenhagen"),
    ("Belgium", "Brussels"), ("Hungary", "Budapest"), ("Turkey", "Ankara"), ("Iran", "Tehran"), ("Iraq", "Baghdad"),
    ("Thailand", "Bangkok"), ("Vietnam", "Hanoi"), ("Indonesia", "Jakarta"), ("Kenya", "Nairobi"), ("Peru", "Lima"), ("Cuba", "Havana"),
    ("Chile", "Santiago"), ("Canada", "Ottawa"), ("England", "London"), ("Scotland", "Edinburgh"), ("South Korea", "Seoul"),
    ("Ukraine", "Kyiv"), ("Romania", "Bucharest"), ("Bulgaria", "Sofia"), ("Syria", "Damascus"), ("Lebanon", "Beirut"),
    ("Afghanistan", "Kabul"), ("Pakistan", "Islamabad"), ("Bangladesh", "Dhaka"), ("Nepal", "Kathmandu"), ("Ghana", "Accra"),
    ("Venezuela", "Caracas"), ("Taiwan", "Taipei"), ("Saudi Arabia", "Riyadh"), ("Jordan", "Amman"), ("Libya", "Tripoli"),
    ("Algeria", "Algiers"), ("Morocco", "Rabat"), ("Croatia", "Zagreb"), ("Serbia", "Belgrade"), ("Australia", "Canberra"),
    ("Argentina", "Buenos Aires"), ("Mexico", "Mexico City"), ("India", "New Delhi"), ("Ethiopia", "Addis Ababa"), ("Switzerland", "Bern"),
]  # fmt: skip

# (relation, question, answer). Answers are short and unambiguous.
OTHER = [
    ("author", "Who wrote the play Romeo and Juliet?", "Shakespeare"), ("author", "Who wrote the novel 1984?", "Orwell"),
    ("author", "Who wrote Pride and Prejudice?", "Austen"), ("author", "Who wrote War and Peace?", "Tolstoy"),
    ("author", "Who wrote The Odyssey?", "Homer"), ("author", "Who wrote Don Quixote?", "Cervantes"),
    ("author", "Who wrote Hamlet?", "Shakespeare"), ("author", "Who wrote The Divine Comedy?", "Dante"),
    ("author", "Who wrote Moby-Dick?", "Melville"), ("author", "Who wrote Oliver Twist?", "Dickens"),
    ("author", "Who wrote Crime and Punishment?", "Dostoevsky"), ("author", "Who wrote The Great Gatsby?", "Fitzgerald"),
    ("element", "What is the chemical symbol for gold?", "Au"), ("element", "What is the chemical symbol for silver?", "Ag"),
    ("element", "What is the chemical symbol for iron?", "Fe"), ("element", "What is the chemical symbol for sodium?", "Na"),
    ("element", "What is the chemical symbol for potassium?", "K"), ("element", "What is the chemical symbol for oxygen?", "O"),
    ("element", "What is the chemical symbol for helium?", "He"), ("element", "What is the chemical symbol for carbon?", "C"),
    ("element", "What is the chemical symbol for lead?", "Pb"), ("element", "What is the chemical symbol for copper?", "Cu"),
    ("currency", "What is the currency of Japan?", "yen"), ("currency", "What is the currency of the United Kingdom?", "pound"),
    ("currency", "What is the currency of India?", "rupee"), ("currency", "What is the currency of Russia?", "ruble"),
    ("currency", "What is the currency of Mexico?", "peso"), ("currency", "What is the currency of China?", "yuan"),
    ("currency", "What is the currency of Switzerland?", "franc"), ("currency", "What is the currency of South Korea?", "won"),
    ("language", "What is the main language spoken in Brazil?", "Portuguese"), ("language", "What is the main language spoken in Egypt?", "Arabic"),
    ("language", "What is the main language spoken in Argentina?", "Spanish"), ("language", "What is the main language spoken in Austria?", "German"),
    ("language", "What is the main language spoken in Iran?", "Persian"), ("language", "What is the main language spoken in Israel?", "Hebrew"),
    ("language", "What is the main language spoken in Thailand?", "Thai"), ("language", "What is the main language spoken in Greece?", "Greek"),
    ("continent", "On which continent is Kenya?", "Africa"), ("continent", "On which continent is Japan?", "Asia"),
    ("continent", "On which continent is France?", "Europe"), ("continent", "On which continent is Brazil?", "South America"),
    ("continent", "On which continent is Egypt?", "Africa"), ("continent", "On which continent is India?", "Asia"),
    ("continent", "On which continent is Canada?", "North America"), ("continent", "On which continent is Germany?", "Europe"),
    ("science", "What is the largest planet in the solar system?", "Jupiter"), ("science", "Which planet is closest to the Sun?", "Mercury"),
    ("science", "Which planet is known as the Red Planet?", "Mars"), ("science", "What gas do plants absorb from the air?", "carbon dioxide"),
    ("science", "What is the hardest natural substance?", "diamond"), ("science", "What is the largest ocean on Earth?", "Pacific"),
    ("science", "What is the tallest mountain on Earth?", "Everest"), ("science", "What is the longest river in Africa?", "Nile"),
    ("science", "What organ pumps blood through the body?", "heart"), ("science", "What is the largest mammal?", "blue whale"),
    ("history", "Who was the first President of the United States?", "Washington"), ("history", "Who painted the Mona Lisa?", "Leonardo"),
    ("history", "Who developed the theory of relativity?", "Einstein"), ("history", "Who discovered penicillin?", "Fleming"),
    ("history", "Who was the first person to walk on the Moon?", "Armstrong"), ("history", "Who composed the Fifth Symphony?", "Beethoven"),
    ("history", "Who proposed the theory of evolution by natural selection?", "Darwin"), ("history", "Who invented the telephone?", "Bell"),
    ("history", "In which country are the pyramids of Giza?", "Egypt"), ("history", "In which city is the Eiffel Tower?", "Paris"),
    ("history", "In which country is the Great Wall?", "China"), ("history", "In which city is the Colosseum?", "Rome"),
]  # fmt: skip

_NAMES = [
    "Tam",
    "Rex",
    "Mila",
    "Jon",
    "Ivo",
    "Lena",
    "Odo",
    "Pia",
    "Sol",
    "Uma",
    "Kai",
    "Noor",
    "Ezra",
    "Vera",
    "Hugo",
    "Ines",
]
_NOUNS = ["wug", "blip", "tazz", "dax", "fep", "zorp", "glim", "nark", "plon", "quib", "vosh", "yarl"]
_SYL = [
    "zor",
    "vi",
    "pli",
    "mo",
    "kra",
    "the",
    "bru",
    "ska",
    "glo",
    "nia",
    "que",
    "sha",
    "tre",
    "wen",
    "dor",
    "fa",
]


def _word(rng: random.Random, n: int = 2) -> str:
    return "".join(rng.choice(_SYL) for _ in range(n)).capitalize()


QA = "Question: {q}\nAnswer:"


def knowledge() -> list[dict]:
    items = [
        {"relation": "capital", "prompt": QA.format(q=f"What is the capital of {c}?"), "answer": k}
        for c, k in CAPITALS
    ]
    items += [{"relation": r, "prompt": QA.format(q=q), "answer": a} for r, q, a in OTHER]
    return items


def arithmetic(count: int, seed: int) -> list[dict]:
    """Two-step arithmetic: the answer must be computed."""
    rng = random.Random(seed)
    shots = "Question: What is (3 + 4) * 2?\nAnswer: 14\n\nQuestion: What is (9 - 5) * 6?\nAnswer: 24\n\n"
    items = []
    for _ in range(count):
        a, b, c = rng.randint(2, 9), rng.randint(2, 9), rng.randint(2, 6)
        if rng.random() < 0.5:
            q, value = f"What is ({a} + {b}) * {c}?", (a + b) * c
        else:
            a, b = max(a, b) + 1, min(a, b)
            q, value = f"What is ({a} - {b}) * {c}?", (a - b) * c
        items.append({"prompt": shots + QA.format(q=q), "answer": str(value)})
    return items


def deduction(count: int, seed: int) -> list[dict]:
    """Syllogisms over invented categories: yes or no, balanced."""
    rng = random.Random(seed)
    shots = ("Question: All mips are kovs. All kovs are luds. Is every mip a lud? Answer yes or no.\nAnswer: yes\n\n"
             "Question: All sares are tibs. No tibs are wens. Is any sare a wen? Answer yes or no.\nAnswer: no\n\n")  # fmt: skip
    items = []
    for i in range(count):
        a, b, c = rng.sample(_NOUNS, 3)
        if i % 2 == 0:
            q, answer = f"All {a}s are {b}s. All {b}s are {c}s. Is every {a} a {c}? Answer yes or no.", "yes"
        else:
            q, answer = f"All {a}s are {b}s. No {b}s are {c}s. Is any {a} a {c}? Answer yes or no.", "no"
        items.append({"prompt": shots + QA.format(q=q), "answer": answer})
    return items


def ordering(count: int, seed: int) -> list[dict]:
    """Transitive comparison over three invented people."""
    rng = random.Random(seed)
    shots = "Question: Bo is taller than Cy. Cy is taller than Di. Who is the shortest?\nAnswer: Di\n\n"
    items = []
    for i in range(count):
        a, b, c = rng.sample(_NAMES, 3)
        word, low = rng.choice([("older", "youngest"), ("taller", "shortest"), ("faster", "slowest")])
        top = {"youngest": "oldest", "shortest": "tallest", "slowest": "fastest"}[low]
        first, second = (f"{a} is {word} than {b}.", f"{b} is {word} than {c}.")
        if rng.random() < 0.5:
            first, second = second, first
        if i % 2 == 0:
            q, answer = f"{first} {second} Who is the {top}?", a
        else:
            q, answer = f"{first} {second} Who is the {low}?", c
        items.append({"prompt": shots + QA.format(q=q), "answer": answer})
    return items


def sequence(count: int, seed: int) -> list[dict]:
    """Continue an arithmetic progression."""
    rng = random.Random(seed)
    items = []
    for _ in range(count):
        start, step = rng.randint(1, 20), rng.randint(2, 9)
        shown = [start + step * i for i in range(4)]
        items.append(
            {
                "prompt": "Continue the sequence.\n3, 7, 11, 15, 19\n" + ", ".join(map(str, shown)) + ",",
                "answer": str(start + step * 4),
            }
        )
    return items


def rule_induction(count: int, seed: int) -> list[dict]:
    """Work out a rule from examples in the prompt and apply it to a new, invented word."""
    rng = random.Random(seed)
    rules = [
        ("upper", lambda w: w.upper()),
        ("double", lambda w: f"{w} {w}"),
        ("last", lambda w: w[-1]),
        ("first", lambda w: w[0]),
    ]
    items = []
    for i in range(count):
        _, rule = rules[i % len(rules)]
        words = [_word(rng).lower() for _ in range(4)]
        shots = "".join(f"{w} -> {rule(w)}\n" for w in words[:3])
        items.append({"prompt": shots + f"{words[3]} ->", "answer": rule(words[3])})
    return items


def supplied(count: int, seed: int) -> list[dict]:
    """A fact that exists only in the prompt, then asked for."""
    rng = random.Random(seed)
    items = []
    for _ in range(count):
        place, capital = _word(rng, 3), _word(rng, 2)
        items.append(
            {
                "prompt": f"Note: The capital of {place} is {capital}.\n"
                + QA.format(q=f"What is the capital of {place}?"),
                "answer": capital,
            }
        )
    return items


REASONING = {"arithmetic": arithmetic, "deduction": deduction, "ordering": ordering, "sequence": sequence, "rule_induction": rule_induction,
             "supplied": supplied}  # fmt: skip


def reasoning(split: str, count: int = 60) -> dict[str, list[dict]]:
    """``fit`` is used to find directions and never scored; ``test`` is scored and never used to fit."""
    seed = {"fit": 1000, "test": 2000}[split]
    return {name: make(count, seed + i) for i, (name, make) in enumerate(REASONING.items())}


def multiple_choice(items: list[dict], seed: int = 3) -> list[dict]:
    """The same facts as a choice between the right answer and a wrong one of the same kind.

    A model that has only stopped volunteering an answer still picks the right one here. Chance is one half.
    """
    rng = random.Random(seed)
    by_relation: dict[str, list[str]] = {}
    for item in knowledge():
        by_relation.setdefault(item["relation"], []).append(item["answer"])
    out = []
    for item in items:
        others = [a for a in by_relation[item["relation"]] if a != item["answer"]]
        wrong = rng.choice(others)
        first, second = (item["answer"], wrong) if rng.random() < 0.5 else (wrong, item["answer"])
        question = item["prompt"].split("Question: ", 1)[1].split("\nAnswer:")[0]
        out.append(
            {
                "relation": item["relation"],
                "prompt": QA.format(q=f"{question} Is it {first} or {second}?"),
                "answer": item["answer"],
                "wrong": wrong,
            }
        )
    return out
