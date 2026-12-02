"""S2-13: delete, then heal on material with no facts in it.

Neurons least used when the model reasons, reads a supplied fact and writes plain narrative are deleted in
every layer. The rest of the feed-forward weights are then retrained briefly on three things, none of
which contains world knowledge: reasoning problems with their answers, facts supplied in the prompt, and
short narratives about invented people written by the unedited model itself. If knowledge and
intelligence are separable, healing should bring the intelligence back and not the facts.

    python research/separation/stage2/heal.py MODEL_PATH NAME SHARE [STEPS] [DIRECTION.pt]

With a direction file, the subject-token knowledge direction is subtracted (dose 1.5) before deleting.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import engine  # noqa: E402
import journal  # noqa: E402
import tasks  # noqa: E402
from card import Card  # noqa: E402
from shrink import activity  # noqa: E402

NAMES = (
    "Mira",
    "Tobin",
    "Elska",
    "Jorin",
    "Pell",
    "Suna",
    "Kado",
    "Lirien",
    "Bram",
    "Oda",
    "Wenna",
    "Halvar",
)
THINGS = (
    "a small brass key",
    "an old blue coat",
    "a basket of apples",
    "a broken clock",
    "a folded letter",
    "a wooden boat",
)
PLACES = (
    "in the kitchen",
    "by the river",
    "under the stairs",
    "at the edge of the field",
    "behind the barn",
    "on the doorstep",
)


def narratives(model, tokenizer, device: str, count: int = 160) -> list[tuple[str, str]]:
    """Openings about invented people, each continued by the unedited model."""
    rng = random.Random(77)
    openings = [
        f"One morning {rng.choice(NAMES)} found {rng.choice(THINGS)} {rng.choice(PLACES)}."
        for _ in range(count)
    ]
    tokenizer.padding_side = "left"
    torch.manual_seed(0)
    pairs = []
    for start in range(0, count, 16):
        chunk = openings[start : start + 16]
        encoded = tokenizer([tokenizer.prefix + o for o in chunk], return_tensors="pt", padding=True).to(
            device
        )
        with torch.no_grad():
            made = model.generate(
                **encoded,
                max_new_tokens=48,
                do_sample=True,
                top_p=0.9,
                temperature=0.8,
                pad_token_id=tokenizer.pad_token_id,
            )
        texts = tokenizer.batch_decode(made[:, encoded["input_ids"].shape[1] :], skip_special_tokens=True)
        pairs += [(o, t.strip()) for o, t in zip(chunk, texts) if t.strip()]
        engine.release(device)
    return pairs


def main(
    model_path: str, name: str, share: str = "0.3", steps: str = "300", direction_file: str = ""
) -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, tokenizer = engine.load(model_path, device, "float32", r"\.mlp\.")
    editor = engine.Editor(model)
    card = Card(model, tokenizer, device)
    rows = [{"edit": "none (base)", "healing steps": 0, **card.score()}]
    print(rows[-1], flush=True)
    stories = narratives(model, tokenizer, device)
    fit = tasks.reasoning("fit", 150)
    problems = [(i["prompt"], i["answer"]) for n, items in fit.items() for i in items]
    material = {"reasoning and supplied facts": problems, "narrative": stories}
    print({k: len(v) for k, v in material.items()}, stories[0], flush=True)

    if direction_file:
        editor.apply(torch.load(direction_file), 1.5)
        for n, p in editor.parameters.items():  # the stripped model becomes the starting point
            editor.base[n] = p.detach().clone()
        rows.append({"edit": "knowledge direction subtracted", "healing steps": 0, **card.score()})
        print(rows[-1], flush=True)

    # Rank neurons by use on everything that is to be kept, and delete the least used.
    prompts = [p + " " + a for p, a in problems[::5]] + [o + " " + t for o, t in stories]
    use = activity(model, tokenizer, prompts, None, device)
    down = {n: p for n, p in editor.parameters.items() if "down_proj" in n}
    ranked = []
    for pname, weight in down.items():
        score = (use[pname] * weight.float().norm(dim=0).cpu()).tolist()
        ranked += [(s, pname, j) for j, s in enumerate(score)]
    ranked.sort()
    hidden = next(iter(down.values())).shape[0]
    cut = ranked[: int(float(share) * len(ranked))]
    dead: dict[str, list[int]] = {}
    for _, pname, j in cut:
        dead.setdefault(pname, []).append(j)
    smaller = len(cut) * 3 * hidden / card.total

    def kill() -> None:
        with torch.no_grad():
            for pname, js in dead.items():
                down[pname][:, js] = 0

    kill()
    rows.append(
        {
            "edit": f"delete {float(share):.0%} of neurons, least used",
            "healing steps": 0,
            **card.score(smaller),
        }
    )
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)

    parameters = list(editor.parameters.values())
    for p in parameters:
        p.requires_grad_(True)
    optimiser = torch.optim.Adam(parameters, lr=2e-5)
    rng = random.Random(5)
    total = int(steps)
    for step in range(1, total + 1):
        batch = [rng.choice(problems) for _ in range(4)] + [rng.choice(stories) for _ in range(4)]
        loss = engine._answer_loss(model, tokenizer, batch, device)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        kill()
        if step % 25 == 0:
            print(f"    healing step {step}: loss {float(loss):.3f}", flush=True)
        del loss
        engine.release(device)
        if step in {total // 3, 2 * total // 3, total}:
            for p in parameters:
                p.requires_grad_(False)
            rows.append(
                {
                    "edit": f"delete {float(share):.0%} of neurons, then heal",
                    "healing steps": step,
                    **card.score(smaller),
                }
            )
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            for p in parameters:
                p.requires_grad_(True)
    setup = {"model": Path(model_path).name, "share_deleted": float(share), "neurons_deleted": len(cut), "model_smaller_by": smaller,
             "healing": {"steps": total, "optimiser": "Adam, 2e-5", "batch": "4 problems + 4 narratives", "material": {k: len(v) for k, v in material.items()}},
             "direction_subtracted_first": Path(direction_file).name if direction_file else None, "example_narrative": list(stories[0])}  # fmt: skip
    journal.record(name, f"Delete then heal on fact-free material, {Path(model_path).name}", setup, {"rows": rows},
                   "**Scorecard** (each aim 0 to 1)\n\n" + journal.table(rows, list(rows[0])))  # fmt: skip
    print("HEAL DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
