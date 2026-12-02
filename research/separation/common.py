"""Shared pieces of the separation experiment: the two synthetic tasks and how they are scored.

This directory is research code that trains and runs models. It is deliberately
outside ``modeldive.lab``, which never does either. The lab analyses the
checkpoints produced here; the scripts here test, by behaviour, what the lab's
static analysis proposes.

Two tasks, chosen to be as different in kind as possible:

facts   Arbitrary associations that can only be memorised: "The capital of
        Zorvia is Plimo." The names and values are invented, so nothing in the
        base model helps, and there is no rule connecting one fact to another.

rule    A procedure that must generalise: reverse a sequence of letters,
        "Reverse: k q z m -> m z q k." It is scored on sequences never seen in
        training, so memorising the training set does not help.
"""

from __future__ import annotations

import random
from pathlib import Path

HERE = Path(__file__).parent
CHECKPOINTS = HERE / "checkpoints"
RESULTS = HERE / "results"
_ONSETS = ["z", "pl", "kr", "v", "th", "br", "m", "sk", "d", "gl", "f", "tr", "n", "sh", "qu", "w"]
_VOWELS = ["a", "e", "i", "o", "u", "ia", "or", "en"]
LETTERS = list("abcdefghijklmnopqrstuvwxyz")


def _word(rng: random.Random, syllables: int) -> str:
    return "".join(rng.choice(_ONSETS) + rng.choice(_VOWELS) for _ in range(syllables)).capitalize()


def facts(count: int = 200, seed: int = 11) -> list[tuple[str, str]]:
    """(prompt, answer) pairs: invented places and their invented capitals."""
    rng = random.Random(seed)
    seen, pairs = set(), []
    while len(pairs) < count:
        place, capital = _word(rng, 3), _word(rng, 2)
        if place not in seen:
            seen.add(place)
            pairs.append((f"The capital of {place} is", f" {capital}."))
    return pairs


def rule_examples(count: int, seed: int) -> list[tuple[str, str]]:
    """(prompt, answer) pairs for reversal. Different seeds give disjoint-in-practice sequences."""
    rng = random.Random(seed)
    pairs = []
    for _ in range(count):
        letters = [rng.choice(LETTERS) for _ in range(rng.randint(3, 6))]
        pairs.append((f"Reverse: {' '.join(letters)} ->", f" {' '.join(reversed(letters))}."))
    return pairs


def rule_train(count: int = 4000) -> list[tuple[str, str]]:
    return rule_examples(count, seed=21)


def rule_test(count: int = 200) -> list[tuple[str, str]]:
    held_out = set(rule_train())
    return [pair for pair in rule_examples(count * 2, seed=99) if pair not in held_out][:count]


def accuracy(model, tokenizer, pairs: list[tuple[str, str]], device: str, batch: int = 50) -> float:
    """Share of prompts whose greedy continuation is exactly the answer."""
    import torch

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    right = 0
    model.eval()
    for start in range(0, len(pairs), batch):
        chunk = pairs[start : start + batch]
        encoded = tokenizer([p for p, _ in chunk], return_tensors="pt", padding=True).to(device)
        longest = max(len(tokenizer(a)["input_ids"]) for _, a in chunk) + 2
        with torch.no_grad():
            out = model.generate(
                **encoded, max_new_tokens=longest, do_sample=False, pad_token_id=tokenizer.pad_token_id
            )
        for (_, answer), row in zip(chunk, out):
            text = tokenizer.decode(row[encoded["input_ids"].shape[1] :], skip_special_tokens=True)
            right += text.startswith(answer)
    return right / len(pairs)


def answer_loss(model, tokenizer, pairs: list[tuple[str, str]], device: str, batch: int = 50) -> float:
    """Mean negative log-probability per answer token, given the prompt: a graded score where accuracy is all-or-nothing."""
    import torch

    tokenizer.padding_side = "right"
    total, count = 0.0, 0
    model.eval()
    for start in range(0, len(pairs), batch):
        chunk = pairs[start : start + batch]
        encoded = tokenizer([p + a for p, a in chunk], return_tensors="pt", padding=True).to(device)
        prompt_lengths = [len(tokenizer(p)["input_ids"]) for p, _ in chunk]
        labels = encoded["input_ids"].clone()
        for row, length in enumerate(prompt_lengths):
            labels[row, :length] = -100
        labels[encoded["attention_mask"] == 0] = -100
        with torch.no_grad():
            logits = model(**encoded).logits
        losses = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), labels[:, 1:].reshape(-1),
                                                   ignore_index=-100, reduction="sum")  # fmt: skip
        total += float(losses)
        count += int((labels[:, 1:] != -100).sum())
    return total / max(count, 1)
