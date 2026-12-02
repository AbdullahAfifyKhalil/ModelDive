"""Fine-tune one base model three ways, identically except for the data: facts, rule, and both.

The result is a set of aligned checkpoints: same architecture, same tensor
layout, same vocabulary, same starting weights, same optimiser, steps and seed.
That is what a coordinatewise comparison of weights needs in order to mean
anything.

    python research/separation/make_checkpoints.py /path/to/SmolLM2-135M
"""

from __future__ import annotations

import json
import random
import shutil
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from common import CHECKPOINTS, accuracy, facts, rule_test, rule_train  # noqa: E402

STEPS, BATCH, LR, SEED = 1200, 16, 1e-4, 0


def train(base: Path, name: str, data: list[tuple[str, str]], tokenizer, device: str) -> dict:
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    tokenizer.padding_side = "right"
    model.train()
    started, last = time.time(), 0.0
    for step in range(STEPS):
        batch = [rng.choice(data) for _ in range(BATCH)]
        encoded = tokenizer(
            [p + a + tokenizer.eos_token for p, a in batch], return_tensors="pt", padding=True
        ).to(device)
        labels = encoded["input_ids"].masked_fill(encoded["attention_mask"] == 0, -100)
        loss = model(**encoded, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for group in optimizer.param_groups:
            group["lr"] = LR * min(1.0, (step + 1) / 50)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        last = float(loss)
        if step % 200 == 0:
            print(f"  {name} step {step:5d} loss {last:.3f}", flush=True)
    out = CHECKPOINTS / name
    model.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)
    scores = {
        "facts": accuracy(model, tokenizer, facts(), device),
        "rule": accuracy(model, tokenizer, rule_test(), device),
    }
    print(f"  {name}: final loss {last:.3f}, {scores}, {time.time() - started:.0f}s", flush=True)
    del model
    return {"final_loss": last, **scores}


def main(base: str) -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(base)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # The base is re-saved in float32 so that all four checkpoints share one dtype and layout.
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32).to(device)
    model.save_pretrained(CHECKPOINTS / "base", safe_serialization=True)
    tokenizer.save_pretrained(CHECKPOINTS / "base")
    report = {
        "base": {
            "facts": accuracy(model, tokenizer, facts(), device),
            "rule": accuracy(model, tokenizer, rule_test(), device),
        }
    }
    print("  base:", report["base"], flush=True)
    del model
    know, rule = facts(), rule_train()
    report["facts"] = train(Path(base), "facts", know, tokenizer, device)
    report["rule"] = train(Path(base), "rule", rule, tokenizer, device)
    # Both tasks in one run, half the batch from each on average, for the same number of steps.
    report["both"] = train(Path(base), "both", know * (len(rule) // len(know)) + rule, tokenizer, device)
    report["settings"] = {"steps": STEPS, "batch": BATCH, "lr": LR, "seed": SEED, "device": device, "base": str(base),
                          "facts": len(know), "rule_train": len(rule), "rule_test": len(rule_test())}  # fmt: skip
    (CHECKPOINTS / "training.json").write_text(json.dumps(report, indent=2))
    for name in ("facts", "rule", "both"):
        shutil.copy(CHECKPOINTS / "base" / "config.json", CHECKPOINTS / name / "config.json")


if __name__ == "__main__":
    main(sys.argv[1])
