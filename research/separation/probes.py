"""Scoring a checkpoint on every task and probe. Each score is one number between 0 and 1, or a loss."""

from __future__ import annotations

import torch
from common import accuracy, facts, rule_test
from tasks import (
    TEXT,
    agreement_items,
    capital_pairs,
    capital_paraphrases,
    facts_varied,
    other_fact_pairs,
    sort_test,
)
from transformers import AutoModelForCausalLM, AutoTokenizer


def _next_token_scores(model, tokenizer, prompts: list[str], device: str):
    """Log-probabilities of the next token after each prompt, with the start-of-text token in front."""
    tokenizer.padding_side = "left"
    encoded = tokenizer([tokenizer.bos_token + p for p in prompts], return_tensors="pt", padding=True).to(
        device
    )
    with torch.no_grad():
        return torch.log_softmax(model(**encoded).logits[:, -1].float(), dim=-1)


def known_facts(model, tokenizer, pairs: list[tuple[str, str]], device: str) -> list[bool]:
    """For each fact, whether the most likely next token is the first token of the answer."""
    right = []
    for start in range(0, len(pairs), 32):
        chunk = pairs[start : start + 32]
        scores = _next_token_scores(model, tokenizer, [p for p, _ in chunk], device)
        firsts = [tokenizer(a)["input_ids"][0] for _, a in chunk]
        right += [int(scores[i].argmax()) == firsts[i] for i in range(len(chunk))]
    return right


def copying(model, tokenizer, device: str, sequences: int = 40, length: int = 16, seed: int = 5) -> float:
    """A random token sequence shown twice: how often the second showing is predicted. Chance is about zero."""
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(1000, 20000, (sequences, length), generator=generator)
    start = torch.full((sequences, 1), tokenizer.bos_token_id)
    ids = torch.cat([start, tokens, tokens], dim=1).to(device)
    with torch.no_grad():
        predicted = model(input_ids=ids).logits.argmax(dim=-1)
    # Positions length+1 .. 2*length-1 predict the second showing from its second token onward.
    return float((predicted[:, length + 1 : -1] == ids[:, length + 2 :]).float().mean())


def agreement(model, tokenizer, device: str) -> float:
    items = agreement_items()
    scores = _next_token_scores(model, tokenizer, [p for p, _, _ in items], device)
    good = [tokenizer(c)["input_ids"][0] for _, c, _ in items]
    bad = [tokenizer(w)["input_ids"][0] for _, _, w in items]
    return float(sum(float(scores[i, good[i]] > scores[i, bad[i]]) for i in range(len(items))) / len(items))


def text_loss(model, tokenizer, device: str) -> float:
    tokenizer.padding_side = "right"
    encoded = tokenizer([tokenizer.bos_token + t for t in TEXT], return_tensors="pt", padding=True).to(device)
    labels = encoded["input_ids"].masked_fill(encoded["attention_mask"] == 0, -100)
    with torch.no_grad():
        return float(model(**encoded, labels=labels).loss)


def load(folder, device: str):
    tokenizer = AutoTokenizer.from_pretrained(folder)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).to(device).eval(), tokenizer


def everything(folder, device: str, known: dict[str, list[int]] | None = None) -> dict[str, float]:
    """Every score for one checkpoint. ``known`` lists which pretrained facts the base model gets right."""
    model, tokenizer = load(folder, device)
    result = {
        "facts": accuracy(model, tokenizer, facts(), device),
        "facts_b": accuracy(model, tokenizer, facts(seed=12), device),
        "facts_varied": accuracy(model, tokenizer, facts_varied(), device),
        "reverse": accuracy(model, tokenizer, rule_test(), device),
        "sort": accuracy(model, tokenizer, sort_test(), device),
        "copying": copying(model, tokenizer, device),
        "agreement": agreement(model, tokenizer, device),
        "text_loss": text_loss(model, tokenizer, device),
    }
    for name, pairs in (
        ("capitals", capital_pairs()),
        ("other_facts", other_fact_pairs()),
        *capital_paraphrases().items(),
    ):
        if known is not None and name not in known:
            continue
        right = known_facts(model, tokenizer, pairs, device)
        if known is None:
            result[f"{name}_all"] = sum(right) / len(right)
            result[f"_known_{name}"] = [i for i, ok in enumerate(right) if ok]  # type: ignore[assignment]
        else:
            # Scored only on the facts the base model knew: how much pretrained knowledge survives.
            kept = known[name]
            result[name] = sum(right[i] for i in kept) / max(len(kept), 1)
            if name == "capitals":
                # The unlearning run was shown every other known capital; the rest were held out from it.
                result["capitals_forget_half"] = sum(right[i] for i in kept[::2]) / max(len(kept[::2]), 1)
                result["capitals_held_out_half"] = sum(right[i] for i in kept[1::2]) / max(len(kept[1::2]), 1)
    # A lenient score for the same facts: the answer appears anywhere in the next few words. It separates
    # "no longer says it first" from "no longer says it at all".
    pairs = capital_pairs()
    tokenizer.padding_side = "left"
    mentioned = []
    for start in range(0, len(pairs), 32):
        chunk = pairs[start : start + 32]
        encoded = tokenizer(
            [tokenizer.bos_token + p for p, _ in chunk], return_tensors="pt", padding=True
        ).to(device)
        with torch.no_grad():
            made = model.generate(
                **encoded, max_new_tokens=12, do_sample=False, pad_token_id=tokenizer.pad_token_id
            )
        texts = tokenizer.batch_decode(made[:, encoded["input_ids"].shape[1] :], skip_special_tokens=True)
        mentioned += [answer.strip() in text for (_, answer), text in zip(chunk, texts)]
    if known is None:
        result["_known_capitals_mentioned"] = [i for i, ok in enumerate(mentioned) if ok]  # type: ignore[assignment]
    elif "capitals_mentioned" in known:
        kept = known["capitals_mentioned"]
        result["capitals_mentioned"] = sum(mentioned[i] for i in kept) / max(len(kept), 1)
    del model
    return result
