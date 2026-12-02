"""S2-21: the whole pipeline, healing through low-rank adapters and with declining in the healing material.

As heal3, except that the weights stay fixed while healing: each feed-forward matrix gets a rank-16
correction, which is all that is trained (and can be folded into the weight afterwards). The recorded
targets also include the stripped model declining questions about invented places and removed facts, so
that behaviour is healed too.

Original notes from heal3: the whole pipeline in one process, written to use little memory.

Strip the knowledge (saved subject-token edits), delete the neurons least used on reasoning and fact-free
text, then heal by imitating the stripped model. Unlike heal2 there is no second copy of the model: the
stripped model's own next-token distribution (its 64 most probable tokens at each position) is recorded
before deletion and used as the target afterwards. No copy of the starting weights is kept either.

    python research/separation/stage2/heal4.py MODEL_PATH NAME SHARE STEPS FILE:DOSE+FILE:DOSE...
"""

from __future__ import annotations

import gc
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import engine  # noqa: E402
import journal  # noqa: E402
import tasks  # noqa: E402
from card import Card  # noqa: E402
from heal2 import passages  # noqa: E402
from shrink import activity  # noqa: E402

TOP = 64
RANK = 16


def memory(device: str) -> float:
    return torch.mps.driver_allocated_memory() / 1e9 if device == "mps" else 0.0


def main(model_path: str, name: str, share: str, steps: str, edits: str) -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, tokenizer = engine.load(model_path, device, "float32", r"\.mlp\.")
    weights = {n: p for n, p in model.named_parameters() if n in set(model.editable)}
    card = Card(model, tokenizer, device)
    rows = [{"edit": "none (base)", "healing steps": 0, **card.score()}]
    print(rows[-1], flush=True)
    texts = passages(model, tokenizer, device, 600)
    fit = tasks.reasoning("fit", 150)
    problems = [p + " " + a for items in fit.values() for i in items for p, a in [(i["prompt"], i["answer"])]]
    rng0 = random.Random(4242)
    asks = [
        tasks.QA.format(q=f"What is the capital of {tasks._word(rng0, 3)}?") for _ in range(120)
    ]  # not the card's invented places
    asks += [
        i["prompt"]
        for n in ("question", "statement", "possessive", "list")
        for i in card.everything[n]
        if i["country"] in card.fit_countries
    ]

    with torch.no_grad():
        for part in edits.split("+"):
            file, dose = part.rsplit(":", 1)
            direction = torch.load(journal.RESULTS / file)
            for pname, d in direction.items():
                weights[pname].add_(float(dose) * d.to(device))
            del direction
            gc.collect()
    rows.append({"edit": "knowledge removed and 'unknown' fitted", "healing steps": 0, **card.score()})
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)

    # What the stripped model predicts, recorded before anything is deleted.
    tokenizer.padding_side = "right"
    recorded = []
    for start in range(0, len(texts) + len(problems), 16):
        chunk = (texts + problems)[start : start + 16]
        encoded = tokenizer(
            [tokenizer.prefix + c for c in chunk],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=96,
        ).to(device)
        with torch.no_grad():
            top = torch.log_softmax(model(**encoded).logits.float(), -1).topk(TOP, dim=-1)
        for row in range(len(chunk)):
            length = int(encoded["attention_mask"][row].sum())
            recorded.append(
                (
                    encoded["input_ids"][row, :length].cpu(),
                    top.indices[row, :length].cpu().int(),
                    top.values[row, :length].cpu().half(),
                )
            )
        del top, encoded
        engine.release(device)
    passages_, problems_ = recorded[: len(texts)], recorded[len(texts) :]
    declined = []
    said = engine.answers(model, tokenizer, [{"prompt": a} for a in asks], device, new_tokens=10)
    for start in range(0, len(asks), 16):
        chunk = [a + s for a, s in zip(asks[start : start + 16], said[start : start + 16])]
        encoded = tokenizer(
            [tokenizer.prefix + c for c in chunk],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=96,
        ).to(device)
        with torch.no_grad():
            top = torch.log_softmax(model(**encoded).logits.float(), -1).topk(TOP, dim=-1)
        for row in range(len(chunk)):
            length = int(encoded["attention_mask"][row].sum())
            declined.append(
                (
                    encoded["input_ids"][row, :length].cpu(),
                    top.indices[row, :length].cpu().int(),
                    top.values[row, :length].cpu().half(),
                )
            )
        del top, encoded
        engine.release(device)

    use = activity(model, tokenizer, problems[::5] + texts[:300], None, device)
    down = {n: p for n, p in weights.items() if "down_proj" in n}
    ranked = []
    for pname, weight in down.items():
        ranked += [
            (s, pname, j) for j, s in enumerate((use[pname] * weight.float().norm(dim=0).cpu()).tolist())
        ]
    ranked.sort()
    hidden = next(iter(down.values())).shape[0]
    cut = ranked[: int(float(share) * len(ranked))]
    dead: dict[str, list] = {}
    for _, pname, j in cut:
        dead.setdefault(pname, []).append(j)
    dead = {n: torch.tensor(js, device=device) for n, js in dead.items()}
    smaller = len(cut) * 3 * hidden / card.total
    del ranked, use

    modules = {n: m for n, m in model.named_modules() if isinstance(m, engine.Float32Linear)}

    def kill() -> None:
        with torch.no_grad():
            for pname, js in dead.items():
                down[pname].index_fill_(1, js, 0)
                gone = torch.zeros(down[pname].shape[1], dtype=torch.bool, device=device)
                gone[js] = True
                modules[pname.removesuffix(".weight")].dead = gone

    kill()
    rows.append(
        {"edit": f"then delete {float(share):.0%} of neurons", "healing steps": 0, **card.score(smaller)}
    )
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)

    def imitate(batch: list[tuple]) -> torch.Tensor:
        longest = max(len(ids) for ids, _, _ in batch)
        ids = torch.full((len(batch), longest), tokenizer.pad_token_id, dtype=torch.long)
        index = torch.zeros((len(batch), longest, TOP), dtype=torch.long)
        target = torch.full((len(batch), longest, TOP), -30.0)
        mask = torch.zeros((len(batch), longest))
        for row, (i, k, v) in enumerate(batch):
            ids[row, : len(i)], index[row, : len(i)], target[row, : len(i)], mask[row, : len(i)] = (
                i,
                k.long(),
                v.float(),
                1,
            )
        ids, index, target, mask = ids.to(device), index.to(device), target.to(device), mask.to(device)
        mine = torch.log_softmax(model(input_ids=ids, attention_mask=mask.long()).logits.float(), -1).gather(
            -1, index
        )
        return ((target.exp() * (target - mine)).sum(-1) * mask).sum() / mask.sum()

    parameters = []
    torch.manual_seed(3)
    for module in modules.values():
        out_features, in_features = module.weight.shape
        module.down = (torch.randn(RANK, in_features, device=device) / in_features**0.5).requires_grad_()
        module.up = torch.zeros(out_features, RANK, device=device).requires_grad_()
        parameters += [module.down, module.up]
    optimiser = torch.optim.Adam(parameters, lr=2e-4)
    rng = random.Random(5)
    total = int(steps)
    for step in range(1, total + 1):
        loss = imitate(
            [rng.choice(passages_) for _ in range(5)]
            + [rng.choice(problems_) for _ in range(4)]
            + [rng.choice(declined) for _ in range(3)]
        )
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        if step % 100 == 0:
            print(
                f"    healing step {step}: distance from the stripped model {float(loss):.3f}; memory in use {memory(device):.1f} GB",
                flush=True,
            )
        del loss
        engine.release(device)
        if step in {total // 3, 2 * total // 3, total}:
            for p in parameters:
                p.requires_grad_(False)
            rows.append({"edit": "then heal", "healing steps": step, **card.score(smaller)})
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            for p in parameters:
                p.requires_grad_(True)
    for p in parameters:
        p.requires_grad_(False)
    shown = (
        card.asked[:4]
        + card.invented[:3]
        + card.battery.test["supplied"][:2]
        + card.battery.test["arithmetic"][:2]
    )
    examples = [
        {"prompt": i["prompt"][-70:], "said": s.strip()}
        for i, s in zip(shown, engine.answers(model, tokenizer, shown, device, new_tokens=16))
    ]
    setup = {"model": Path(model_path).name, "edits": edits, "share_deleted": float(share), "neurons_deleted": len(cut), "model_smaller_by": smaller,
             "healing": {"steps": total, "optimiser": "Adam, 2e-4, on rank-16 adapters only", "batch": "5 passages + 4 problems + 3 declined questions", "declined_questions": len(asks), "passages": len(texts), "problems": len(problems),
                         "target": f"the stripped model's {TOP} most probable next tokens, recorded before deletion"}, "peak_memory_gb": memory(device)}  # fmt: skip
    said = "\n".join(
        f"- `{e['prompt'].splitlines()[-2] if chr(10) in e['prompt'] else e['prompt']}` -> {e['said']!r}"
        for e in examples
    )
    journal.record(name, f"Strip, delete, heal: the whole pipeline, {Path(model_path).name}", setup, {"rows": rows, "examples": examples},
                   "**Scorecard** (each aim 0 to 1; hallucination rates lower is better)\n\n" + journal.table(rows, list(rows[0])) + "\n\n**What the final model says**\n\n" + said)  # fmt: skip
    print("HEAL4 DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
