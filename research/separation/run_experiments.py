"""Three sharper tests of whether learned facts and a learned procedure can be separated in the weights.

E2  Ranked removal, dose for dose. Units are ranked by how specific they are to
    the facts update or to the rule update. The same number of units is put back
    to base in three ways: the most facts-specific, the most rule-specific, and
    random. A graded score (answer loss) shows each skill's damage.

E3  Separation as directions. The two single-task updates are treated as
    vectors. Does their sum have both skills? Does subtracting the facts update
    from the jointly trained model remove the facts and keep the rule?

E4  Geometry. Cosines between the updates, computed from weights alone.

The static parts (ranking, building checkpoints, geometry) are done by
``modeldive.lab.split``, which runs no model. This script runs the results.

    python research/separation/run_experiments.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from common import CHECKPOINTS, RESULTS, accuracy, answer_loss, facts, rule_test  # noqa: E402

from modeldive.lab import split  # noqa: E402
from modeldive.lab.io import TensorStore  # noqa: E402
from modeldive.lab.numerics import Budget  # noqa: E402

FRACTIONS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4)
WORK = RESULTS / "work"


def measure(folder: Path, device: str) -> dict[str, float]:
    tokenizer = AutoTokenizer.from_pretrained(folder)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).to(device)
    know, rule = facts(), rule_test()
    result = {"facts_accuracy": accuracy(model, tokenizer, know, device), "rule_accuracy": accuracy(model, tokenizer, rule, device),
              "facts_loss": answer_loss(model, tokenizer, know, device), "rule_loss": answer_loss(model, tokenizer, rule, device)}  # fmt: skip
    del model
    return result


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    budget = Budget(memory_gib=8, max_disk_passes=10**9)
    base, know, rule, both = (TensorStore(CHECKPOINTS / n) for n in ("base", "facts", "rule", "both"))
    results: dict = {
        "reference": {n: measure(CHECKPOINTS / n, device) for n in ("base", "facts", "rule", "both")}
    }
    print("reference", json.dumps(results["reference"]), flush=True)

    results["geometry"] = split.update_geometry(base, know, rule, both, budget)
    print("geometry", json.dumps(results["geometry"]), flush=True)

    # E3: the updates as directions.
    directions = {
        "sum_of_updates": dict(terms=[(know, 1.0), (rule, 1.0), (base, -1.0)]),
        "joint_minus_facts_update": dict(terms=[(both, 1.0), (know, -1.0), (base, 1.0)]),
        "joint_minus_rule_update": dict(terms=[(both, 1.0), (rule, -1.0), (base, 1.0)]),
        # Controls: an update of exactly the same size, tensor by tensor, with its structure destroyed.
        "control_joint_minus_shuffled_facts_update": dict(
            terms=[(both, 1.0)], subtract_shuffled=(base, know, 1)
        ),
        "control_joint_minus_shuffled_rule_update": dict(
            terms=[(both, 1.0)], subtract_shuffled=(base, rule, 2)
        ),
        # Half and double doses of the facts update.
        "joint_minus_half_facts_update": dict(terms=[(both, 1.0), (know, -0.5), (base, 0.5)]),
        "joint_facts_direction_projected_out": dict(terms=[(both, 1.0)], project_out=(base, know)),
        "joint_rule_direction_projected_out": dict(terms=[(both, 1.0)], project_out=(base, rule)),
    }
    results["directions"] = {}
    for name, spec in directions.items():
        split.linear(
            both, spec["terms"], WORK, budget, spec.get("project_out"), spec.get("subtract_shuffled")
        )
        results["directions"][name] = measure(WORK, device)
        print(name, json.dumps(results["directions"][name]), flush=True)

    # E2: ranked removal from the jointly trained model, dose for dose.
    shares = split.unit_shares(base, know, rule, budget, "row")
    results["ranked_removal"] = []
    for fraction in FRACTIONS:
        for side, label in (("a", "most_facts_specific"), ("b", "most_rule_specific"), ("random", "random")):
            masks = split.ranked_masks(shares, fraction, side, seed=1)
            split.revert(both, base, masks, WORK, budget)
            row = {
                "fraction": fraction,
                "removed": label,
                "units": int(sum(m.sum() for m in masks.values())),
                **measure(WORK, device),
            }
            results["ranked_removal"].append(row)
            print(json.dumps(row), flush=True)
    shutil.rmtree(WORK, ignore_errors=True)
    (RESULTS / "experiments.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
