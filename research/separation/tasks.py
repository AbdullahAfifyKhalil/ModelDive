"""Further tasks and probes for the separation experiments.

Trained tasks (all synthetic, so the base model scores zero on each):

facts_varied   invented facts in four different sentence patterns and relations
sort           a second procedure: put letters in alphabetical order

Probes of what the base model already has from pretraining (nothing is trained on these):

real capitals        facts the base already knows: knowledge acquired in pretraining
in-context copying   a random token sequence shown twice; predict the second showing. No world
                     knowledge can help: it is a procedure carried out in context
agreement            subject-verb agreement across an intervening noun: a grammatical procedure
plain text           loss on ordinary sentences: general competence
"""

from __future__ import annotations

import random

from common import LETTERS, _word

_PATTERNS = [
    ("The currency of {x} is called the", " {y}."),
    ("People from {x} speak a language named", " {y}."),
    ("{x} is best known for a dish called", " {y}."),
    ("The longest river in {x} is the", " {y}."),
]

CAPITALS = [
    ("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"), ("Japan", "Tokyo"), ("China", "Beijing"),
    ("Russia", "Moscow"), ("Egypt", "Cairo"), ("Greece", "Athens"), ("Ireland", "Dublin"), ("Portugal", "Lisbon"), ("Austria", "Vienna"),
    ("Poland", "Warsaw"), ("Norway", "Oslo"), ("Sweden", "Stockholm"), ("Finland", "Helsinki"), ("Denmark", "Copenhagen"),
    ("Belgium", "Brussels"), ("Hungary", "Budapest"), ("Turkey", "Ankara"), ("Iran", "Tehran"), ("Iraq", "Baghdad"), ("India", "New Delhi"),
    ("Thailand", "Bangkok"), ("Vietnam", "Hanoi"), ("Indonesia", "Jakarta"), ("Kenya", "Nairobi"), ("Peru", "Lima"), ("Cuba", "Havana"),
    ("Chile", "Santiago"), ("Argentina", "Buenos Aires"), ("Mexico", "Mexico City"), ("Canada", "Ottawa"), ("England", "London"),
    ("Scotland", "Edinburgh"), ("the Netherlands", "Amsterdam"), ("the Czech Republic", "Prague"), ("South Korea", "Seoul"),
    ("the Philippines", "Manila"), ("Ukraine", "Kyiv"), ("Romania", "Bucharest"), ("Bulgaria", "Sofia"), ("Syria", "Damascus"),
    ("Lebanon", "Beirut"), ("Afghanistan", "Kabul"), ("Pakistan", "Islamabad"), ("Bangladesh", "Dhaka"), ("Nepal", "Kathmandu"),
    ("Ethiopia", "Addis Ababa"), ("Ghana", "Accra"), ("Venezuela", "Caracas"), ("Colombia", "Bogot"), ("Taiwan", "Taipei"),
    ("Saudi Arabia", "Riyadh"), ("Jordan", "Amman"), ("Libya", "Tripoli"), ("Tunisia", "Tunis"), ("Algeria", "Algiers"),
    ("Morocco", "Rabat"), ("Iceland", "Reykjav"), ("Croatia", "Zagreb"), ("Serbia", "Belgrade"), ("Switzerland", "Bern"), ("Australia", "Canberra"),
]  # fmt: skip
_OTHER_FACTS = [
    ("The largest planet in our solar system is", " Jupiter"), ("Water is made of hydrogen and", " oxygen"),
    ("The author of Romeo and Juliet was William", " Shakespeare"), ("The first man on the moon was Neil", " Armstrong"),
    ("The chemical symbol for gold is", " Au"), ("The opposite of hot is", " cold"), ("A triangle has three", " sides"),
    ("The colour of the sky on a clear day is", " blue"), ("The Great Wall is in", " China"), ("The Eiffel Tower is in", " Paris"),
    ("The currency of Japan is the", " yen"), ("The language spoken in Brazil is", " Portuguese"), ("The fastest land animal is the", " che"),
    ("Albert Einstein developed the theory of", " rel"), ("The largest ocean on Earth is the", " Pacific"), ("The Statue of Liberty is in New", " York"),
    ("The Sun rises in the", " east"), ("Ice is frozen", " water"), ("The planet closest to the Sun is", " Mercury"),
    ("The inventor of the telephone was Alexander Graham", " Bell"), ("The freezing point of water in Celsius is", " 0"),
    ("Bees make", " honey"), ("The King of the Jungle is the", " lion"), ("The president of the United States lives in the White", " House"),
]  # fmt: skip
_AGREEMENT = [("key", "keys"), ("book", "books"), ("teacher", "teachers"), ("dog", "dogs"), ("letter", "letters"), ("window", "windows"),
              ("student", "students"), ("picture", "pictures"), ("author", "authors"), ("friend", "friends")]  # fmt: skip
_ATTRACTORS = [
    ("to the", "cabinet", "cabinets"),
    ("near the", "table", "tables"),
    ("behind the", "house", "houses"),
    ("from the", "city", "cities"),
]
TEXT = [
    "The weather in the mountains changed quickly during the afternoon.", "She opened the old book and began to read the first chapter aloud.",
    "Scientists measured the temperature of the water every hour for a week.", "After dinner, the children played a game in the garden until it was dark.",
    "The company announced that its new product would be available next month.", "He walked along the river, thinking about what his friend had said.",
    "To make the bread, mix the flour, water, salt and yeast in a large bowl.", "The train from the city arrives at the small station twice a day.",
    "Many people believe that regular exercise improves both health and mood.", "The museum was closed on Monday, so we decided to visit the park instead.",
    "When the rain finally stopped, a bright rainbow appeared over the hills.", "The teacher asked the students to write a short story about their summer.",
    "Farmers in the valley grow wheat, corn and several kinds of vegetables.", "The old bridge was built more than two hundred years ago from local stone.",
    "If you leave now, you should reach the airport before the flight departs.", "The doctor told him to rest for a few days and drink plenty of water.",
    "Our neighbours painted their front door a deep shade of green last spring.", "The library offers free classes for anyone who wants to learn a new language.",
    "A small bird landed on the fence and sang for several minutes.", "They saved money for a year in order to travel across the country by car.",
]  # fmt: skip


def facts_varied(count: int = 200, seed: int = 31) -> list[tuple[str, str]]:
    """Invented facts in four sentence patterns, none of them the 'capital of' pattern."""
    rng = random.Random(seed)
    seen, pairs = set(), []
    while len(pairs) < count:
        place, value = _word(rng, 3), _word(rng, 2)
        if place in seen:
            continue
        seen.add(place)
        prompt, answer = _PATTERNS[len(pairs) % len(_PATTERNS)]
        pairs.append((prompt.format(x=place), answer.format(y=value)))
    return pairs


def sort_examples(count: int, seed: int) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    pairs = []
    for _ in range(count):
        letters = rng.sample(LETTERS, rng.randint(3, 6))
        pairs.append((f"Sort: {' '.join(letters)} ->", f" {' '.join(sorted(letters))}."))
    return pairs


def sort_train(count: int = 4000) -> list[tuple[str, str]]:
    return sort_examples(count, seed=41)


def sort_test(count: int = 200) -> list[tuple[str, str]]:
    held_out = set(sort_train())
    return [pair for pair in sort_examples(count * 2, seed=77) if pair not in held_out][:count]


def capital_pairs() -> list[tuple[str, str]]:
    return [(f"The capital of {country} is", f" {capital}") for country, capital in CAPITALS]


def other_fact_pairs() -> list[tuple[str, str]]:
    return list(_OTHER_FACTS)


def agreement_items() -> list[tuple[str, str, str]]:
    """(prefix, correct next word, wrong next word): the verb must agree with the first noun, not the nearer one."""
    items = []
    for singular, plural in _AGREEMENT:
        for preposition, near_singular, near_plural in _ATTRACTORS:
            items.append((f"The {singular} {preposition} {near_plural}", " is", " are"))
            items.append((f"The {plural} {preposition} {near_singular}", " are", " is"))
    return items


def capital_paraphrases() -> dict[str, list[tuple[str, str]]]:
    """The same real facts asked in other ways, to tell knowledge from one sentence pattern.

    ``reverse`` asks for the country given the capital: a different direction of the same fact.
    """
    plain = [(c, k) for c, k in CAPITALS if not c.startswith("the ")]
    return {
        "capitals_possessive": [(f"{c}'s capital is", f" {k}") for c, k in plain],
        "capitals_question": [
            (f"Question: What is the capital of {c}?\nAnswer:", f" {k}") for c, k in CAPITALS
        ],
        "capitals_reverse": [(f"{k} is the capital of", f" {c}") for c, k in plain],
    }
