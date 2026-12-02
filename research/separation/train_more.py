"""The further fine-tunes the battery needs. Each is skipped if its checkpoint already exists.

python research/separation/train_more.py /path/to/SmolLM2-135M
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
import make_checkpoints  # noqa: E402
from common import CHECKPOINTS, RESULTS, facts, rule_train  # noqa: E402
from probes import everything, known_facts  # noqa: E402
from tasks import capital_pairs, facts_varied, sort_train  # noqa: E402


def unlearn(
    base: Path,
    name: str,
    forget: list[tuple[str, str]],
    tokenizer,
    device: str,
    steps: int = 200,
    lr: float = 2e-5,
) -> dict:
    """Push the model away from facts it already knows, by gradient ascent on their answers only.

    Stops as soon as none of the facts to forget is still answered correctly, so that as little as
    possible is changed.
    """
    torch.manual_seed(0)
    rng = random.Random(0)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr * 50)
    tokenizer.padding_side = "right"
    used = 0
    for step in range(steps):
        model.eval()
        if step % 5 == 0 and not any(known_facts(model, tokenizer, forget, device)):
            break
        batch = [rng.choice(forget) for _ in range(16)]
        encoded = tokenizer(
            [tokenizer.bos_token + p + a for p, a in batch], return_tensors="pt", padding=True
        ).to(device)
        labels = encoded["input_ids"].clone()
        for row, (prompt, _) in enumerate(batch):
            labels[row, : len(tokenizer(tokenizer.bos_token + prompt)["input_ids"])] = -100
        labels[encoded["attention_mask"] == 0] = -100
        loss = -model(**encoded, labels=labels).loss  # ascent
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        used = step + 1
    model.save_pretrained(CHECKPOINTS / name, safe_serialization=True)
    tokenizer.save_pretrained(CHECKPOINTS / name)
    del model
    return {"steps_used": used}


def main(base: str) -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(base)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    RESULTS.mkdir(exist_ok=True)
    known_file = RESULTS / "known.json"
    if not known_file.is_file():
        scored = everything(CHECKPOINTS / "base", device)
        known_file.write_text(
            json.dumps({"capitals": scored["_known_capitals"], "other_facts": scored["_known_other_facts"]})
        )
    known = json.loads(known_file.read_text())
    know, rule = facts(), rule_train()
    jobs = [
        ("sort", sort_train(), 0), ("facts_varied", facts_varied(), 0),
        ("facts_s1", know, 1), ("rule_s1", rule, 1), ("both_s1", know * (len(rule) // len(know)) + rule, 1),
    ]  # fmt: skip
    for name, data, seed in jobs:
        if (CHECKPOINTS / name / "model.safetensors").is_file():
            continue
        make_checkpoints.SEED = seed
        started = time.time()
        make_checkpoints.train(Path(base), name, data, tokenizer, device)
        print(f"trained {name} in {time.time() - started:.0f}s", flush=True)
    if not (CHECKPOINTS / "unlearn" / "model.safetensors").is_file():
        # Forget half of the capitals the base knows; the other half is held out to see whether forgetting spreads.
        capitals = capital_pairs()
        forget = [capitals[i] for i in known["capitals"][::2]]
        print("unlearn", unlearn(Path(base), "unlearn", forget, tokenizer, device), flush=True)
    print("ALL TRAINED", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
