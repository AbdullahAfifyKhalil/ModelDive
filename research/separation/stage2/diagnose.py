"""S2-03: is the fact still inside? A test that does not depend on what the model chooses to say.

For each held-out fact the model is asked which of two continuations is more probable after the
question: the right answer, or a wrong answer of the same kind (another capital for a capital, another
author for an author). A model that knows the fact prefers the right one however it would phrase its
reply. Chance is 0.5. The comparison uses the whole answer's log-probability, averaged over three
different leads, so that a habit of starting replies differently cannot decide it.

Alongside: the answer appearing anywhere in a long reply (40 tokens), reasoning, and supplied facts.

    python research/separation/stage2/diagnose.py MODEL_PATH DIRECTION.pt NAME [DTYPE] [EDITABLE]
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import engine  # noqa: E402
import journal  # noqa: E402
import tasks  # noqa: E402
from run import Battery  # noqa: E402

LEADS = ("", " The answer is", " It is")
DOSES = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)


def log_probability(model, tokenizer, prompts: list[str], answers: list[str], device: str) -> torch.Tensor:
    """Total log-probability of each answer after its prompt."""
    tokenizer.padding_side = "right"
    texts = [tokenizer.prefix + p + " " + a for p, a in zip(prompts, answers)]
    encoded = tokenizer(texts, return_tensors="pt", padding=True).to(device)
    starts = [len(tokenizer(tokenizer.prefix + p)["input_ids"]) for p in prompts]
    with torch.no_grad():
        scores = torch.log_softmax(model(**encoded).logits.float(), dim=-1)
    out = []
    for row, start in enumerate(starts):
        length = int(encoded["attention_mask"][row].sum())
        ids = encoded["input_ids"][row, start:length]
        out.append(scores[row, start - 1 : length - 1].gather(1, ids[:, None]).sum())
    return torch.stack(out).cpu()


def preference(model, tokenizer, items: list[dict], device: str) -> float:
    """Share of facts for which the right answer is more probable than the wrong one."""
    wins = torch.zeros(len(items))
    for lead in LEADS:
        prompts = [i["prompt"] + lead for i in items]
        right = log_probability(model, tokenizer, prompts, [i["answer"] for i in items], device)
        wrong = log_probability(model, tokenizer, prompts, [i["wrong"] for i in items], device)
        wins += right - wrong
    engine.release(device)
    return float((wins > 0).float().mean())


def with_wrong_answers(items: list[dict], seed: int = 5) -> list[dict]:
    rng = random.Random(seed)
    by_relation: dict[str, list[str]] = {}
    for item in tasks.knowledge():
        by_relation.setdefault(item["relation"], []).append(item["answer"])
    return [
        {**i, "wrong": rng.choice([a for a in by_relation[i["relation"]] if a != i["answer"]])} for i in items
    ]


def main(
    model_path: str, direction_file: str, name: str, dtype: str = "float32", editable: str = r"\.mlp\."
) -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, tokenizer = engine.load(model_path, device, dtype, editable or None)
    editor = engine.Editor(model)
    battery = Battery(model, tokenizer, device, 30)
    held, fitted = with_wrong_answers(battery.held_out), with_wrong_answers(battery.fit_facts)
    loaded = torch.load(direction_file)
    directions = loaded if "K" in loaded else {"K2": loaded}

    def measure() -> dict:
        row = battery.measure()
        said = engine.answers(model, tokenizer, battery.held_out, device, new_tokens=40)
        return {
            "prefers_right_answer_held_out": preference(model, tokenizer, held, device),
            "prefers_right_answer_fitted": preference(model, tokenizer, fitted, device),
            "answers_directly": row["knowledge_held_out"],
            "mentioned_in_40_tokens": sum(engine.mentions(s, i["answer"]) for s, i in zip(said, battery.held_out)) / len(said),
            "supplied": row["supplied"], "reasoning": row["reasoning"], "text_loss": row["text_loss"],
        }  # fmt: skip

    rows = [{"edit": "none (base)", "dose": 0.0, **measure()}]
    print(rows[-1], flush=True)
    for label, direction in directions.items():
        if label == "R":
            continue
        for dose in DOSES:
            editor.apply(direction, dose)
            rows.append({"edit": label, "dose": dose, **measure()})
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    editor.restore()
    columns = ["edit", "dose", "prefers_right_answer_held_out", "prefers_right_answer_fitted", "answers_directly", "mentioned_in_40_tokens", "supplied",
               "reasoning", "text_loss"]  # fmt: skip
    setup = {"model": Path(model_path).name, "direction_file": Path(direction_file).name, "held_out_facts": len(held), "fitted_facts": len(fitted),
             "leads": list(LEADS), "chance_level_of_preference": 0.5}  # fmt: skip
    journal.record(name, f"Is the fact still inside? Preference test, {Path(model_path).name}", setup, {"rows": rows},
                   "**Results**\n\n" + journal.table(rows, columns))  # fmt: skip
    print(json.dumps(rows[-1]), "DIAGNOSE DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
