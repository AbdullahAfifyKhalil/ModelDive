"""What an edited model actually says: to tell 'the fact is gone' from 'the sentence is broken'."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import CHECKPOINTS, RESULTS  # noqa: E402
from probes import load  # noqa: E402

from modeldive.lab import split  # noqa: E402
from modeldive.lab.io import TensorStore  # noqa: E402
from modeldive.lab.numerics import Budget  # noqa: E402

PROMPTS = ["The capital of France is", "The capital of Japan is", "Question: What is the capital of Italy?\nAnswer:", "Paris is the capital of",
           "The largest planet in our solar system is", "The opposite of hot is", "Once upon a time, there was a little", "Two plus two equals"]  # fmt: skip


def say(folder: Path, device: str) -> list[str]:
    model, tokenizer = load(folder, device)
    out = []
    for prompt in PROMPTS:
        ids = tokenizer(tokenizer.bos_token + prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            made = model.generate(
                **ids, max_new_tokens=8, do_sample=False, pad_token_id=tokenizer.pad_token_id
            )
        out.append(
            tokenizer.decode(made[0][ids["input_ids"].shape[1] :], skip_special_tokens=True).replace(
                "\n", " "
            )
        )
    return out


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    budget = Budget(memory_gib=8, max_disk_passes=10**9)
    s = {n: TensorStore(CHECKPOINTS / n) for n in ("base", "facts", "rule")}
    work = RESULTS / "peek"
    rows = {"base": say(CHECKPOINTS / "base", device)}
    for label, update, dose, only in (("base - 0.3 facts (feed-forward)", "facts", 0.3, r"\.mlp\."), ("base - 0.5 facts (all)", "facts", 0.5, None),
                                      ("base - 0.5 rule (all)", "rule", 0.5, None)):  # fmt: skip
        split.linear(s["base"], [(s["base"], 1.0 + dose), (s[update], -dose)], work, budget, only=only)
        rows[label] = say(work, device)
    for i, prompt in enumerate(PROMPTS):
        print(repr(prompt))
        for label, said in rows.items():
            print(f"    {label:34s} {said[i]!r}")
    import shutil

    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
