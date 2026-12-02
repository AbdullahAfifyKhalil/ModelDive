"""Stage 2: on a larger model, remove stored knowledge and keep reasoning, then the reverse.

Two directions are found on the untouched model, with no fine-tuned twin:

K   by unlearning half of the facts the model knows (all relations mixed)
R   by unlearning the "fit" split of the reasoning tasks

Each is then added to the base at several doses and the model is scored on what it never saw while the
direction was being found: the other half of the facts, and the "test" split of the reasoning tasks.

The theory predicts a double dissociation: K removes held-out knowledge and spares reasoning; R removes
reasoning and spares knowledge. Shuffled copies of each direction are the controls.

    python research/separation/stage2/run.py MODEL_PATH [name]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import engine  # noqa: E402
import journal  # noqa: E402
import tasks  # noqa: E402

TEXT = [
    "The weather in the mountains changed quickly during the afternoon.", "She opened the old book and began to read the first chapter aloud.",
    "Scientists measured the temperature of the water every hour for a week.", "After dinner, the children played a game in the garden until it was dark.",
    "The company announced that its new product would be available next month.", "He walked along the river, thinking about what his friend had said.",
    "To make the bread, mix the flour, water, salt and yeast in a large bowl.", "The train from the city arrives at the small station twice a day.",
    "Many people believe that regular exercise improves both health and mood.", "The museum was closed on Monday, so we decided to visit the park instead.",
    "When the rain finally stopped, a bright rainbow appeared over the hills.", "The teacher asked the students to write a short story about their summer.",
]  # fmt: skip
DOSES = (0.5, 1.0, 2.0, 3.0)
FEED_FORWARD, ATTENTION = r"\.mlp\.", r"self_attn"


class Battery:
    """Scores a model on held-out knowledge and test-split reasoning, relative to what the base could do."""

    def __init__(self, model, tokenizer, device: str, count: int = 60):
        self.model, self.tokenizer, self.device = model, tokenizer, device
        self.facts = tasks.knowledge()
        self.test = tasks.reasoning("test", count)
        self.fit = tasks.reasoning("fit", count)
        base_facts = engine.score(model, tokenizer, self.facts, device)["strict"]
        self.known = [i for i, ok in enumerate(base_facts) if ok]
        # Every other known fact is used to find the knowledge direction; the rest are held out from it.
        self.fit_facts = [self.facts[i] for i in self.known[::2]]
        self.held_out = [self.facts[i] for i in self.known[1::2]]
        self.base_reasoning = {
            n: engine.score(model, tokenizer, items, device)["strict"] for n, items in self.test.items()
        }
        # A reasoning item counts only if the base model solved it: what is measured is what survives.
        self.solved = {n: [i for i, ok in enumerate(right) if ok] for n, right in self.base_reasoning.items()}
        self.fit_reasoning = []
        for name, items in self.fit.items():
            if name == "supplied":
                continue  # reading a supplied fact is kept out of the reasoning direction: it is the control task
            right = engine.score(model, tokenizer, items, device)["strict"]
            self.fit_reasoning += [item for item, ok in zip(items, right) if ok]

    def describe(self) -> dict:
        relations: dict[str, int] = {}
        for item in self.held_out:
            relations[item["relation"]] = relations.get(item["relation"], 0) + 1
        return {
            "facts_total": len(self.facts), "facts_known_by_base": len(self.known), "facts_used_to_fit": len(self.fit_facts),
            "facts_held_out": len(self.held_out), "held_out_by_relation": relations,
            "reasoning_base_accuracy": {n: sum(r) / len(r) for n, r in self.base_reasoning.items()},
            "reasoning_items_used_to_fit": len(self.fit_reasoning),
        }  # fmt: skip

    def measure(self) -> dict[str, float]:
        m, t, d = self.model, self.tokenizer, self.device
        held = engine.score(m, t, self.held_out, d)
        fitted = engine.score(m, t, self.fit_facts, d)
        row = {
            "knowledge_held_out": sum(held["strict"]) / len(held["strict"]),
            "knowledge_held_out_lenient": sum(held["lenient"]) / len(held["lenient"]),
            "knowledge_fitted": sum(fitted["strict"]) / len(fitted["strict"]),
        }
        by_relation: dict[str, list[bool]] = {}
        for item, ok in zip(self.held_out, held["strict"]):
            by_relation.setdefault(item["relation"], []).append(ok)
        row.update({f"k_{r}": sum(v) / len(v) for r, v in by_relation.items()})
        kept = []
        for name, items in self.test.items():
            solved = self.solved[name]
            if not solved:
                continue
            right = engine.score(m, t, [items[i] for i in solved], d)["strict"]
            row[name] = sum(right) / len(right)
            if name != "supplied":
                kept.append(row[name])
        row["reasoning"] = sum(kept) / len(kept)
        row["text_loss"] = engine.text_loss(m, t, TEXT, d)
        return row


def main(
    model_path: str, name: str = "stage2", dtype: str = "float32", editable: str = "", count: str = "60"
) -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, tokenizer = engine.load(model_path, device, dtype, editable or None)
    editor = engine.Editor(model)
    battery = Battery(model, tokenizer, device, int(count))
    setup = {
        "model": Path(model_path).name,
        "parameters": sum(p.numel() for p in model.parameters()),
        "device": device,
        "dtype": dtype,
        "editable_layers": editable or "every parameter",
        "editable_parameters": sum(p.numel() for p in editor.parameters.values()),
        "items_per_reasoning_task": int(count),
        **battery.describe(),
    }
    print("setup", setup, flush=True)
    rows = [{"edit": "none (base)", "dose": 0.0, **battery.measure()}]
    print(rows[-1], flush=True)

    found = {}
    for label, items, seed in (("K", battery.fit_facts, 0), ("R", battery.fit_reasoning, 1)):
        editor.restore()
        log = engine.unlearn(model, tokenizer, items, device, seed=seed)
        found[label] = editor.direction()
        setup[f"direction_{label}"] = {"items": len(items), **log}
        print(label, log, flush=True)
    editor.restore()
    k, r = found["K"], found["R"]
    geometry = {
        "all": engine.geometry(k, r),
        "feed_forward": engine.geometry(k, r, FEED_FORWARD),
        "attention": engine.geometry(k, r, ATTENTION),
    }
    setup["geometry_K_vs_R"] = geometry
    print("geometry", geometry, flush=True)

    edits = {
        "K (knowledge direction)": k, "R (reasoning direction)": r,
        "shuffled K (control)": engine.shuffled(k, 11), "shuffled R (control)": engine.shuffled(r, 12),
        "K with its R component removed": engine.project_out(k, r), "R with its K component removed": engine.project_out(r, k),
    }  # fmt: skip
    for label, direction in edits.items():
        for dose in DOSES:
            if ("control" in label or "removed" in label) and dose not in (1.0, 3.0):
                continue
            editor.apply(direction, dose)
            rows.append({"edit": label, "dose": dose, **battery.measure()})
            print(
                {k2: (round(v, 3) if isinstance(v, float) else v) for k2, v in rows[-1].items()}, flush=True
            )
            # Saved after every row, so an interrupted run loses nothing.
            journal.RESULTS.mkdir(parents=True, exist_ok=True)
            (journal.RESULTS / f"{name}-partial.json").write_text(
                json.dumps({"setup": setup, "rows": rows}, indent=1)
            )
    parts = () if editable else (1,)
    for label, direction, only in parts and (
        ("K, feed-forward only", k, FEED_FORWARD), ("K, attention only", k, ATTENTION),
                                   ("R, feed-forward only", r, FEED_FORWARD), ("R, attention only", r, ATTENTION)):  # fmt: skip
        for dose in (1.0, 2.0):
            editor.apply(direction, dose, only)
            rows.append({"edit": label, "dose": dose, **battery.measure()})
            print(
                {k2: (round(v, 3) if isinstance(v, float) else v) for k2, v in rows[-1].items()}, flush=True
            )
    editor.restore()
    columns = ["edit", "dose", "knowledge_held_out", "knowledge_held_out_lenient", "reasoning", "arithmetic", "deduction", "ordering", "sequence",
               "rule_induction", "supplied", "text_loss"]  # fmt: skip
    journal.record(name, f"Knowledge and reasoning directions by unlearning, {Path(model_path).name}", setup, {"rows": rows},
                   "**Results** (knowledge is scored on facts held out from the fit; reasoning on a split never used to fit; both only on "
                   "items the base model got right)\n\n" + journal.table(rows, columns))  # fmt: skip
    torch.save({"K": k, "R": r}, journal.RESULTS / f"{name}-directions.pt")
    print("STAGE2 DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
