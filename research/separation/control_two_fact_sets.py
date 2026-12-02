"""The like-for-like control: are two unrelated sets of facts as perpendicular as facts and a rule?

Trains the base on a second, disjoint set of invented facts with the same recipe, then compares the
two fact updates with each other and with the rule update, from weights alone.

    python research/separation/control_two_fact_sets.py /path/to/SmolLM2-135M
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from common import CHECKPOINTS, RESULTS, accuracy, facts  # noqa: E402
from make_checkpoints import train  # noqa: E402

from modeldive.lab import split  # noqa: E402
from modeldive.lab.io import TensorStore  # noqa: E402
from modeldive.lab.numerics import Budget  # noqa: E402


def main(base: str) -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(base)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    second = facts(seed=12)
    assert not {p for p, _ in second} & {p for p, _ in facts()}, (
        "the two sets of facts must not share a subject"
    )
    if not (CHECKPOINTS / "facts_b" / "model.safetensors").is_file():
        train(Path(base), "facts_b", second, tokenizer, device)
    stores = {n: TensorStore(CHECKPOINTS / n) for n in ("base", "facts", "facts_b", "rule", "both")}
    budget = Budget(memory_gib=8, max_disk_passes=10**9)
    result = {
        "facts_vs_second_facts": split.update_geometry(
            stores["base"], stores["facts"], stores["facts_b"], stores["both"], budget
        )["cosine_a_b"],
        "facts_vs_rule": split.update_geometry(
            stores["base"], stores["facts"], stores["rule"], stores["both"], budget
        )["cosine_a_b"],
        "second_facts_vs_rule": split.update_geometry(
            stores["base"], stores["facts_b"], stores["rule"], stores["both"], budget
        )["cosine_a_b"],
    }
    # Behaviour: does subtracting the second set's update from the first set's model leave the first set alone?
    from transformers import AutoModelForCausalLM

    work = RESULTS / "work"
    split.linear(
        stores["both"],
        [(stores["both"], 1.0), (stores["facts_b"], -1.0), (stores["base"], 1.0)],
        work,
        budget,
    )
    model = AutoModelForCausalLM.from_pretrained(work, dtype=torch.float32).to(device)
    from common import rule_test

    result["both_minus_second_facts_update"] = {
        "facts": accuracy(model, tokenizer, facts(), device),
        "rule": accuracy(model, tokenizer, rule_test(), device),
    }
    import shutil

    shutil.rmtree(work, ignore_errors=True)
    (RESULTS / "control_two_fact_sets.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
