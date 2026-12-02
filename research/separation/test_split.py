"""The behavioural test of a split proposed from weights.

1. The laboratory (static, no model run) compares the facts-trained and
   rule-trained checkpoints with their common base, assigns every unit of weight
   to the update that moved it more, and writes four checkpoints derived from
   the model trained on both: one with the facts-assigned units put back to
   base, one with the rule-assigned units put back, and two random controls.
2. This script then runs those checkpoints and measures both skills.

The hypothesis under test: what the model learned as facts and what it learned
as a procedure sit in separable weights. If so, "without_facts" forgets the
facts and keeps the rule, "without_rule" does the reverse, and the random
controls lose both alike. The selectivity index summarises it:

    selectivity = ( (facts lost - rule lost) without facts  +  (rule lost - facts lost) without rule ) / 2

1 is a perfect double dissociation; 0 is no separation; the controls give the
value to compare with.

    python research/separation/test_split.py [row|tensor]
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from common import CHECKPOINTS, RESULTS, accuracy, facts, rule_test  # noqa: E402


def score(folder: Path, device: str) -> dict[str, float]:
    tokenizer = AutoTokenizer.from_pretrained(folder)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).to(device)
    result = {
        "facts": accuracy(model, tokenizer, facts(), device),
        "rule": accuracy(model, tokenizer, rule_test(), device),
    }
    del model
    return result


def selectivity(
    full: dict[str, float], without_first: dict[str, float], without_second: dict[str, float]
) -> float | None:
    """How selectively removing each side's units removes that side's skill. Needs both skills present to start with."""
    if full["facts"] <= 0 or full["rule"] <= 0:
        return None
    lost = lambda after, skill: (full[skill] - after[skill]) / full[skill]  # noqa: E731
    return (
        (lost(without_first, "facts") - lost(without_first, "rule"))
        + (lost(without_second, "rule") - lost(without_second, "facts"))
    ) / 2


def main(granularity: str = "row", target: str = "both") -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    out = RESULTS / f"split-{target}-{granularity}"
    lab = [sys.executable, "-m", "modeldive.lab", "split", "--base", str(CHECKPOINTS / "base"), "--variant-a", str(CHECKPOINTS / "facts"),
           "--variant-b", str(CHECKPOINTS / "rule"), "--target", str(CHECKPOINTS / target), "--label-a", "facts", "--label-b", "rule",
           "--granularity", granularity, "--out", str(out)]  # fmt: skip
    print(subprocess.run(lab, check=True, capture_output=True, text=True).stdout.strip(), flush=True)
    split = json.loads((out / "split.json").read_text())
    scores = {name: score(CHECKPOINTS / name, device) for name in ("base", "facts", "rule", target)}
    for name in ("without_facts", "without_rule", "control_1", "control_2"):
        scores[name] = score(out / name, device)
        print(f"  {name}: {scores[name]}", flush=True)
    result = {
        "granularity": granularity,
        "target": target,
        "scores": scores,
        "selectivity": selectivity(scores[target], scores["without_facts"], scores["without_rule"]),
        "control_selectivity": selectivity(scores[target], scores["control_1"], scores["control_2"]),
        "units": split["units"],
        "assigned_to_facts": split["assigned_to_a"],
        "energy_on_own_side": split["energy_on_own_side"],
        "by_component": by_component(split["tensors"]),
    }
    (RESULTS / f"split-{target}-{granularity}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "by_component"}, indent=2))
    for folder in ("without_facts", "without_rule", "control_1", "control_2"):
        (
            out / folder / "model.safetensors"
        ).unlink()  # the weights can be rebuilt from the saved masks; keep the disk clear


def by_component(tensors: list[dict]) -> dict[str, dict[str, float]]:
    """Where each update put its change, by kind of weight."""
    kinds = {"q_proj": "attention query", "k_proj": "attention key", "v_proj": "attention value", "o_proj": "attention output",
             "gate_proj": "feed-forward in (gate)", "up_proj": "feed-forward in (up)", "down_proj": "feed-forward out",
             "embed_tokens": "embedding", "norm": "normalization"}  # fmt: skip
    totals: dict[str, dict[str, float]] = {}
    for t in tensors:
        kind = next((label for key, label in kinds.items() if key in t["name"]), "other")
        entry = totals.setdefault(kind, {"facts": 0.0, "rule": 0.0, "units": 0, "assigned_to_facts": 0})
        entry["facts"] += t["share_of_a_update"]
        entry["rule"] += t["share_of_b_update"]
        entry["units"] += t["units"]
        entry["assigned_to_facts"] += t["assigned_to_a"]
    return totals


if __name__ == "__main__":
    main(*sys.argv[1:])
