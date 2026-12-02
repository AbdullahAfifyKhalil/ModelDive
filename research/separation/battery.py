"""The full battery: every checkpoint the experiments call for, built from weights and then scored.

Checkpoints are built by ``modeldive.lab.split`` (static, no model run) and scored by ``probes``.
Results accumulate in ``results/battery.json``; anything already there, or needing a checkpoint that
has not been trained yet, is skipped, so the script can be run again as training finishes.

    python research/separation/battery.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import CHECKPOINTS, RESULTS  # noqa: E402
from probes import everything  # noqa: E402

from modeldive.lab import split  # noqa: E402
from modeldive.lab.io import TensorStore  # noqa: E402
from modeldive.lab.numerics import Budget  # noqa: E402

WORK = RESULTS / "work"
OUT = RESULTS / "battery.json"
ATTENTION, FEED_FORWARD, EMBEDDING = r"self_attn", r"\.mlp\.", r"embed_tokens"


def layers(first: int, last: int) -> str:
    return r"layers\.(" + "|".join(str(i) for i in range(first, last)) + r")\."


def plan(s: dict[str, TensorStore]) -> dict[str, dict]:
    """name -> how to build it. ``needs`` lists the checkpoints it depends on."""

    def minus(target: str, update: str, dose: float = 1.0, **more) -> dict:
        return dict(
            layout=target,
            terms=[(target, 1.0), (update, -dose), ("base", dose)],
            needs=[target, update],
            **more,
        )

    def shuffled(target: str, update: str, seed: int, dose: float = 1.0, **more) -> dict:
        return dict(
            layout=target,
            terms=[(target, 1.0)],
            subtract_shuffled=("base", update, seed, dose),
            needs=[target, update],
            **more,
        )

    jobs: dict[str, dict] = {}
    # A. Replication with a second seed, and whether a direction carries over from one run to another.
    jobs["A/both_s1 - facts_s1"] = minus("both_s1", "facts_s1")
    jobs["A/both_s1 - rule_s1"] = minus("both_s1", "rule_s1")
    jobs["A/both_s1 - facts (other seed's update)"] = minus("both_s1", "facts")
    jobs["A/both_s1 - rule (other seed's update)"] = minus("both_s1", "rule")
    jobs["A/both_s1 - shuffled facts_s1 (control)"] = shuffled("both_s1", "facts_s1", 3)
    jobs["A/base - 0.3 facts_s1, feed-forward only"] = minus("base", "facts_s1", 0.3, only=FEED_FORWARD)
    jobs["A/base - 0.3 rule_s1, feed-forward only"] = minus("base", "rule_s1", 0.3, only=FEED_FORWARD)
    # B. Kinds of task: which updates, subtracted from the jointly trained model, remove which skill.
    for update in ("facts", "rule", "facts_b", "facts_varied", "sort"):
        jobs[f"B/both - {update}"] = minus("both", update)
    jobs["B/both - shuffled facts (control)"] = shuffled("both", "facts", 1)
    jobs["B/both - shuffled rule (control)"] = shuffled("both", "rule", 2)
    # C. The untouched base: does a direction learned from invented facts reach knowledge from pretraining?
    for update in ("facts", "facts_b", "facts_varied", "rule", "sort"):
        jobs[f"C/base - {update}"] = minus("base", update)
        jobs[f"C/base - half {update}"] = minus("base", update, 0.5)
    jobs["C/base - half shuffled facts (control)"] = shuffled("base", "facts", 6, 0.5)
    jobs["C/base - shuffled facts (control)"] = shuffled("base", "facts", 4)
    jobs["C/base - shuffled rule (control)"] = shuffled("base", "rule", 5)
    # H. Dose for dose on the untouched base, in the feed-forward weights only (where section E finds the effect).
    for dose in (0.1, 0.2, 0.3, 0.5):
        for update in ("facts", "facts_varied", "rule"):
            jobs[f"H/base - {dose} {update}, feed-forward only"] = minus(
                "base", update, dose, only=FEED_FORWARD
            )
        jobs[f"H/base - {dose} shuffled facts, feed-forward only (control)"] = shuffled(
            "base", "facts", 7, dose, only=FEED_FORWARD
        )
    for dose in (0.3, 0.5):
        jobs[f"H/base - {dose} facts, attention only"] = minus("base", "facts", dose, only=ATTENTION)
        jobs[f"H/base - {dose} facts, embedding only"] = minus("base", "facts", dose, only=EMBEDDING)
    # D. A direction found by unlearning real facts, with no facts-only twin: applied to models that learned invented ones.
    jobs["D/facts + unlearn"] = dict(
        layout="facts", terms=[("facts", 1.0), ("unlearn", 1.0), ("base", -1.0)], needs=["facts", "unlearn"]
    )
    jobs["D/both + unlearn"] = dict(
        layout="both", terms=[("both", 1.0), ("unlearn", 1.0), ("base", -1.0)], needs=["both", "unlearn"]
    )
    jobs["D/base + 2 unlearn"] = dict(
        layout="base", terms=[("unlearn", 2.0), ("base", -1.0)], needs=["unlearn"]
    )
    jobs["D/base - unlearn (the reverse direction)"] = minus("base", "unlearn")
    # E. Where the facts direction lives: subtracting it in one part of the model only.
    parts = {"attention only": ATTENTION, "feed-forward only": FEED_FORWARD, "embedding only": EMBEDDING,
             "layers 0-9": layers(0, 10), "layers 10-19": layers(10, 20), "layers 20-29": layers(20, 30)}  # fmt: skip
    for label, pattern in parts.items():
        jobs[f"E/both - facts, {label}"] = minus("both", "facts", only=pattern)
        jobs[f"E/both - rule, {label}"] = minus("both", "rule", only=pattern)
    # F. A subspace instead of one vector, taken from a different set of facts than the one to be removed.
    for rank in (1, 4, 16, 64):
        jobs[f"F/both, facts_b subspace rank {rank} removed"] = dict(
            layout="both",
            terms=[("both", 1.0)],
            project_subspace=("base", "facts_b", rank),
            needs=["both", "facts_b"],
        )
        jobs[f"F/both, rule subspace rank {rank} removed"] = dict(
            layout="both",
            terms=[("both", 1.0)],
            project_subspace=("base", "rule", rank),
            needs=["both", "rule"],
        )
    # G. Do the two updates add? Sum with different weights.
    for a, b in ((1.0, 1.0), (1.5, 1.0), (2.0, 1.0), (1.0, 1.5), (1.5, 1.5)):
        jobs[f"G/base + {a} facts + {b} rule"] = dict(
            layout="base", terms=[("base", 1.0 - a - b), ("facts", a), ("rule", b)], needs=["facts", "rule"]
        )
    return jobs


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    known = json.loads((RESULTS / "known.json").read_text())
    if "capitals_mentioned" not in known:
        # Which real facts the base knows, in each way of asking: later scores are over those only.
        scored = everything(CHECKPOINTS / "base", device)
        known = {k[len("_known_") :]: v for k, v in scored.items() if k.startswith("_known_")}
        (RESULTS / "known.json").write_text(json.dumps(known))
    results = json.loads(OUT.read_text()) if OUT.is_file() else {}
    available = sorted(p.name for p in CHECKPOINTS.iterdir() if (p / "model.safetensors").is_file())
    stores = {name: TensorStore(CHECKPOINTS / name) for name in available}
    budget = Budget(memory_gib=8, max_disk_passes=10**9)

    def save() -> None:
        OUT.write_text(json.dumps(results, indent=1))

    for name in available:
        if f"ref/{name}" not in results or "capitals_mentioned" not in results[f"ref/{name}"]:
            results[f"ref/{name}"] = everything(CHECKPOINTS / name, device, known)
            print(f"ref/{name}", json.dumps(results[f"ref/{name}"]), flush=True)
            save()
    variants = {n: s for n, s in stores.items() if n != "base"}
    key = "geometry/" + ",".join(sorted(variants))
    if key not in results:
        for old in [k for k in results if k.startswith("geometry/")]:
            del results[old]
        results[key] = {"all": split.cosines(stores["base"], variants), "attention": split.cosines(stores["base"], variants, ATTENTION),
                        "feed_forward": split.cosines(stores["base"], variants, FEED_FORWARD)}  # fmt: skip
        save()
    for name, spec in plan(stores).items():
        stale = (
            name in results
            and "capitals_mentioned" not in results[name]
            and name.startswith(("C/", "D/", "H/"))
        )
        if (name in results and not stale) or any(n not in stores for n in spec["needs"] + ["base"]):
            continue
        options = {}
        for option in ("subtract_shuffled", "project_subspace"):
            if option in spec:
                a, b, *rest = spec[option]
                options[option] = (stores[a], stores[b], *rest)
        split.linear(
            stores[spec["layout"]],
            [(stores[n], w) for n, w in spec["terms"]],
            WORK,
            budget,
            only=spec.get("only"),
            **options,
        )
        results[name] = everything(WORK, device, known)
        print(name, json.dumps({k: round(v, 3) for k, v in results[name].items()}), flush=True)
        save()
    shutil.rmtree(WORK, ignore_errors=True)
    print("BATTERY DONE", flush=True)


if __name__ == "__main__":
    main()
