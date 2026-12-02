"""Three further tests on the untouched base model.

M  Stored against supplied. The same question, answered once from the model's memory ("The capital of
   France is") and once from a fact given in the prompt ("The capital of Zorvia is Plimo. The capital of
   Zorvia is"). If the facts direction removes stored knowledge and not the ability to answer, the first
   should fail and the second should survive.

J  How small is the direction? Only the leading rank-r part of the facts update is subtracted.

I  Can the weights be found without any training? The laboratory's static map labels some feed-forward
   neurons as token-to-token links. Those neurons are silenced, against the same number chosen at random.

    python research/separation/extra.py
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import CHECKPOINTS, RESULTS, facts  # noqa: E402
from probes import agreement, copying, known_facts, load, text_loss  # noqa: E402
from tasks import capital_pairs, other_fact_pairs  # noqa: E402

from modeldive.lab import split  # noqa: E402
from modeldive.lab.io import TensorStore  # noqa: E402
from modeldive.lab.numerics import Budget  # noqa: E402

WORK = RESULTS / "work_extra"
FEED_FORWARD = r"\.mlp\."


def supplied_pairs() -> list[tuple[str, str]]:
    """Invented facts stated in the prompt, then asked for: nothing here can come from memory."""
    return [(f"{prompt}{answer} {prompt}", answer) for prompt, answer in facts(seed=57)[:60]]


def score(folder: Path, device: str, known: dict) -> dict[str, float]:
    model, tokenizer = load(folder, device)
    capitals, others = (
        known_facts(model, tokenizer, capital_pairs(), device),
        known_facts(model, tokenizer, other_fact_pairs(), device),
    )
    supplied = known_facts(model, tokenizer, supplied_pairs(), device)
    result = {
        "stored_capitals": sum(capitals[i] for i in known["capitals"]) / len(known["capitals"]),
        "stored_other_facts": sum(others[i] for i in known["other_facts"]) / len(known["other_facts"]),
        "supplied_facts": sum(supplied) / len(supplied),
        "copying": copying(model, tokenizer, device), "agreement": agreement(model, tokenizer, device), "text_loss": text_loss(model, tokenizer, device),
    }  # fmt: skip
    del model
    return result


def silence(base: Path, neurons: dict[int, list[int]], folder: Path) -> None:
    """A copy of the base with the output weights of the given feed-forward neurons set to zero."""
    from safetensors.numpy import load_file, save_file

    tensors = load_file(str(base / "model.safetensors"))
    for layer, chosen in neurons.items():
        tensors[f"model.layers.{layer}.mlp.down_proj.weight"][:, chosen] = 0.0
    folder.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(folder / "model.safetensors"), metadata={"format": "pt"})
    for extra in base.iterdir():
        if extra.suffix in (".json", ".txt"):
            shutil.copy(extra, folder / extra.name)


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    budget = Budget(memory_gib=8, max_disk_passes=10**9)
    known = json.loads((RESULTS / "known.json").read_text())
    out = RESULTS / "extra.json"
    results = json.loads(out.read_text()) if out.is_file() else {}
    s = {
        n: TensorStore(CHECKPOINTS / n)
        for n in ("base", "facts", "facts_varied", "rule", "sort")
        if (CHECKPOINTS / n).is_dir()
    }

    def record(name: str, build) -> None:
        if name in results:
            return
        build()
        results[name] = score(WORK, device, known)
        print(name, json.dumps({k: round(v, 3) for k, v in results[name].items()}), flush=True)
        out.write_text(json.dumps(results, indent=1))

    if "M/base" not in results:
        results["M/base"] = score(CHECKPOINTS / "base", device, known)
        print("M/base", json.dumps({k: round(v, 3) for k, v in results["M/base"].items()}), flush=True)
    for dose in (0.2, 0.3, 0.5, 1.0):
        for update in ("facts", "facts_varied", "rule"):
            record(f"M/base - {dose} {update}, feed-forward only",
                   lambda u=update, d=dose: split.linear(s["base"], [(s["base"], 1.0 + d), (s[u], -d)], WORK, budget, only=FEED_FORWARD))  # fmt: skip
        record(f"M/base - {dose} shuffled facts, feed-forward only (control)",
               lambda d=dose: split.linear(s["base"], [(s["base"], 1.0)], WORK, budget, only=FEED_FORWARD, subtract_shuffled=(s["base"], s["facts"], 9, d)))  # fmt: skip
    for rank in (1, 2, 4, 16, 64):
        record(f"J/base - 0.3 facts, feed-forward only, rank {rank} part",
               lambda r=rank: split.linear(s["base"], [(s["base"], 1.0)], WORK, budget, only=FEED_FORWARD, subtract_low_rank=(s["base"], s["facts"], r, 0.3)))  # fmt: skip
        record(f"J/base - 0.3 rule, feed-forward only, rank {rank} part",
               lambda r=rank: split.linear(s["base"], [(s["base"], 1.0)], WORK, budget, only=FEED_FORWARD, subtract_low_rank=(s["base"], s["rule"], r, 0.3)))  # fmt: skip

    table = RESULTS / "map-base" / "candidate_neurons.csv"
    if table.is_file():
        rows = list(csv.DictReader(table.open()))
        labelled: dict[int, list[int]] = {}
        for row in rows:
            if row["label"] == "association_like_candidate":
                labelled.setdefault(int(row["layer"]), []).append(int(row["neuron"]))
        count = sum(len(v) for v in labelled.values())
        # The most peaked neurons by the map's own measure, in larger numbers than the rule's threshold admits.
        ranked = sorted(rows, key=lambda r: -min(float(r["read_peak_ratio"]), float(r["write_peak_ratio"])))
        rng = np.random.default_rng(0)
        for label, share in (
            (f"the {count} labelled", None),
            ("top 1%", 0.01),
            ("top 5%", 0.05),
            ("top 20%", 0.2),
        ):
            chosen: dict[int, list[int]] = dict(labelled) if share is None else {}
            if share is not None:
                for row in ranked[: int(share * len(rows))]:
                    chosen.setdefault(int(row["layer"]), []).append(int(row["neuron"]))
            size = sum(len(v) for v in chosen.values())
            record(
                f"I/base, {label} map neurons silenced ({size})",
                lambda c=chosen: silence(CHECKPOINTS / "base", c, WORK),
            )
            picks = rng.choice(len(rows), size=size, replace=False)
            random: dict[int, list[int]] = {}
            for i in picks:
                random.setdefault(int(rows[i]["layer"]), []).append(int(rows[i]["neuron"]))
            record(
                f"I/base, {size} random neurons silenced (control for {label})",
                lambda c=random: silence(CHECKPOINTS / "base", c, WORK),
            )
    shutil.rmtree(WORK, ignore_errors=True)
    out.write_text(json.dumps(results, indent=1))
    print("EXTRA DONE", flush=True)


if __name__ == "__main__":
    main()
