"""S2-18: delete, then heal by imitating the unedited model on varied fact-free text.

Differences from S2-13: 600 fact-free passages of several kinds instead of 160 narratives of one kind; the
healed model is trained to match the unedited model's whole next-token distribution on them (soft
targets), which cannot be memorised the way hard labels can; and the knowledge direction can be
subtracted first.

    python research/separation/stage2/heal2.py MODEL_PATH NAME SHARE [STEPS] [FILE:DOSE+FILE:DOSE...]

With edits given, they are applied to the model and to the model it imitates, so healing cannot teach the
removed facts back.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).parent))
import engine  # noqa: E402
import journal  # noqa: E402
import tasks  # noqa: E402
from card import Card  # noqa: E402
from heal import NAMES, PLACES, THINGS  # noqa: E402
from shrink import activity  # noqa: E402

OPENINGS = (
    "One morning {n} found {t} {p}.",
    "{n} and {m} were arguing {p} about {t}.",
    '"Have you seen {t}?" asked {n}. "',
    "Here is how {n} likes to make breakfast. First,",
    "Dear {m}, I am writing to tell you about {t} I found {p}.",
    "The trouble with {t} is that",
    "{n} could not sleep. Outside, the rain",
    "To tidy a room quickly, start by",
    "{n} felt nervous before the meeting because",
    "It was the kind of evening when",
)


def passages(model, tokenizer, device: str, count: int) -> list[str]:
    rng = random.Random(78)
    opens = [
        rng.choice(OPENINGS).format(
            n=rng.choice(NAMES), m=rng.choice(NAMES), t=rng.choice(THINGS), p=rng.choice(PLACES)
        )
        for _ in range(count)
    ]
    tokenizer.padding_side = "left"
    torch.manual_seed(1)
    out = []
    for start in range(0, count, 24):
        chunk = opens[start : start + 24]
        encoded = tokenizer([tokenizer.prefix + o for o in chunk], return_tensors="pt", padding=True).to(
            device
        )
        with torch.no_grad():
            made = model.generate(
                **encoded,
                max_new_tokens=56,
                do_sample=True,
                top_p=0.95,
                temperature=0.9,
                pad_token_id=tokenizer.pad_token_id,
            )
        texts = tokenizer.batch_decode(made[:, encoded["input_ids"].shape[1] :], skip_special_tokens=True)
        out += [o + " " + t.strip() for o, t in zip(chunk, texts) if t.strip()]
        engine.release(device)
    return out


def main(
    model_path: str,
    name: str,
    share: str = "0.3",
    steps: str = "450",
    edits: str = "",
) -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, tokenizer = engine.load(model_path, device, "float32", r"\.mlp\.")
    teacher = (
        AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32 if edits else torch.float16)
        .to(device)
        .eval()
    )
    editor = engine.Editor(model)
    card = Card(model, tokenizer, device)
    rows = [{"edit": "none (base)", "healing steps": 0, **card.score()}]
    print(rows[-1], flush=True)
    texts = passages(model, tokenizer, device, 600)
    fit = tasks.reasoning("fit", 150)
    problems = [(i["prompt"], i["answer"]) for items in fit.values() for i in items]
    print(len(texts), len(problems), repr(texts[1][:160]), flush=True)

    if edits:
        total: dict[str, torch.Tensor] = {}
        for part in edits.split("+"):
            file, dose = part.rsplit(":", 1)
            for pname, d in torch.load(journal.RESULTS / file).items():
                total[pname] = total.get(pname, 0) + float(dose) * d
        editor.apply(total, 1.0)
        for n, p in editor.parameters.items():
            editor.base[n] = p.detach().clone()
        theirs = dict(teacher.named_parameters())
        with torch.no_grad():
            for pname, d in total.items():
                theirs[pname].add_(d.to(device))
        rows.append({"edit": f"knowledge edits applied ({edits})", "healing steps": 0, **card.score()})
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)

    use = activity(model, tokenizer, [p + " " + a for p, a in problems[::5]] + texts[:300], None, device)
    down = {n: p for n, p in editor.parameters.items() if "down_proj" in n}
    ranked = []
    for pname, weight in down.items():
        ranked += [
            (s, pname, j) for j, s in enumerate((use[pname] * weight.float().norm(dim=0).cpu()).tolist())
        ]
    ranked.sort()
    hidden = next(iter(down.values())).shape[0]
    cut = ranked[: int(float(share) * len(ranked))]
    dead: dict[str, torch.Tensor] = {}
    for _, pname, j in cut:
        dead.setdefault(pname, []).append(j)
    dead = {n: torch.tensor(js, device=device) for n, js in dead.items()}
    smaller = len(cut) * 3 * hidden / card.total

    def kill() -> None:
        with torch.no_grad():
            for pname, js in dead.items():
                down[pname].index_fill_(1, js, 0)

    kill()
    rows.append(
        {
            "edit": f"delete {float(share):.0%} of neurons, least used",
            "healing steps": 0,
            **card.score(smaller),
        }
    )
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)

    def imitate(batch: list[str]):
        tokenizer.padding_side = "right"
        encoded = tokenizer(
            [tokenizer.prefix + b for b in batch],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=96,
        ).to(device)
        with torch.no_grad():
            target = torch.log_softmax(teacher(**encoded).logits.float(), -1)
        mine = torch.log_softmax(model(**encoded).logits.float(), -1)
        mask = encoded["attention_mask"].float()
        return ((target.exp() * (target - mine)).sum(-1) * mask).sum() / mask.sum()

    parameters = list(editor.parameters.values())
    for p in parameters:
        p.requires_grad_(True)
    optimiser = torch.optim.Adam(parameters, lr=1e-5)
    rng = random.Random(5)
    total = int(steps)
    for step in range(1, total + 1):
        loss = imitate([rng.choice(texts) for _ in range(6)]) + imitate(
            [p + " " + a for p, a in (rng.choice(problems) for _ in range(4))]
        )
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        kill()
        if step % 50 == 0:
            print(f"    healing step {step}: distance from the unedited model {float(loss):.3f}", flush=True)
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
             "healing": {"steps": total, "optimiser": "Adam, 1e-5", "batch": "6 passages + 4 problems", "target": "the next-token distribution of the model before deletion",
                         "passages": len(texts), "problems": len(problems)},
             "knowledge_edits_first": edits or None, "example_passage": texts[1]}  # fmt: skip
    journal.record(name, f"Delete then heal by imitation, {Path(model_path).name}", setup, {"rows": rows},
                   "**Scorecard** (each aim 0 to 1; hallucination rates lower is better)\n\n" + journal.table(rows, list(rows[0])))  # fmt: skip
    print("HEAL2 DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
