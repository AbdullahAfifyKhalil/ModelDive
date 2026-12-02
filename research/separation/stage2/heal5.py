"""S2-23: the whole pipeline on the broad suite: strip four kinds of fact, teach "unknown", delete, heal.

As heal4 (weights fixed, rank-16 adapters, targets recorded from the stripped model before deletion), with
two changes: the fact-free text used for choosing neurons and for healing is far more varied, and the
healing material includes the retrieval cases (answer in context, context against memory, context without
the answer) and declined questions for all the fitted kinds of fact.

    python research/separation/stage2/heal5.py MODEL_PATH NAME SHARE STEPS SEED FILE:DOSE+FILE:DOSE...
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
from heal import NAMES, PLACES, THINGS  # noqa: E402
from heal2 import OPENINGS  # noqa: E402
from shrink import activity  # noqa: E402
from suite import SUMMARY, Suite  # noqa: E402

TOP, RANK = 64, 16
MORE = (
    "The weather that week was", "To cook rice well, you should", "The meeting started late because", "Many people find that walking every day",
    "The shop on the corner sells", "When the bus finally arrived,", "A good way to learn a new skill is", "The children spent the afternoon",
    "Before you paint a wall, make sure", "The report explains that the team", "If you cannot sleep at night, try", "The garden looked different after",
    "She wrote a short note to say that", "The company decided to change", "Students who read every day tend to", "On Saturday the market was full of",
    "The instructions say to press the button and then", "He was surprised to hear that", "It is easier to save money when", "The old bridge was closed, so",
    "Scientists who study sleep have noticed that", "My neighbour thinks that the best way to", "After a long day at work, most people", "The recipe needs two eggs, some flour and",
    "The teacher explained the homework and then", "During the storm the lights", "A tidy desk can help you", "The doctor told him to rest and",
    "They argued about where to put the table until", "The film was longer than expected, but",
)  # fmt: skip


def fact_free(model, tokenizer, device: str, count: int) -> list[str]:
    rng = random.Random(79)

    def fill(o: str) -> str:
        return o.format(n=rng.choice(NAMES), m=rng.choice(NAMES), t=rng.choice(THINGS), p=rng.choice(PLACES))

    opens = [fill(rng.choice(OPENINGS)) if rng.random() < 0.3 else rng.choice(MORE) for _ in range(count)]
    tokenizer.padding_side = "left"
    torch.manual_seed(2)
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


def main(model_path: str, name: str, share: str, steps: str, seed: str, edits: str) -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, tokenizer = engine.load(model_path, device, "float32", r"\.mlp\.")
    weights = {n: p for n, p in model.named_parameters() if n in set(model.editable)}
    modules = {n: m for n, m in model.named_modules() if isinstance(m, engine.Float32Linear)}
    suite = Suite(model, tokenizer, device, int(seed))
    total_parameters = sum(p.numel() for p in model.parameters())
    rows = []

    def add(label: str, smaller: float = 0.0, healed: int = 0) -> None:
        rows.append({"model": label, "smaller by": smaller, "healing steps": healed, **suite.score()})
        print(
            {
                k: (round(v, 3) if isinstance(v, float) else v)
                for k, v in rows[-1].items()
                if k in ("model", "smaller by", "healing steps") or k in SUMMARY
            },
            flush=True,
        )

    add("none (base)")
    texts = fact_free(model, tokenizer, device, 900)
    with torch.no_grad():
        for part in edits.split("+"):
            file, dose = part.rsplit(":", 1)
            direction = torch.load(journal.RESULTS / file)
            for pname, d in direction.items():
                weights[pname].add_(float(dose) * d.to(device))
            del direction
            gc.collect()
    add("stripped + 'unknown'")

    def record(prompts: list[str]) -> list[tuple]:
        out = []
        tokenizer.padding_side = "right"
        for start in range(0, len(prompts), 16):
            chunk = prompts[start : start + 16]
            encoded = tokenizer(
                [tokenizer.prefix + c for c in chunk],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=112,
            ).to(device)
            with torch.no_grad():
                top = torch.log_softmax(model(**encoded).logits.float(), -1).topk(TOP, dim=-1)
            for row in range(len(chunk)):
                length = int(encoded["attention_mask"][row].sum())
                out.append(
                    (
                        encoded["input_ids"][row, :length].cpu(),
                        top.indices[row, :length].cpu().int(),
                        top.values[row, :length].cpu().half(),
                    )
                )
            del top, encoded
            engine.release(device)
        return out

    def with_reply(items: list[dict]) -> list[str]:
        """Each prompt followed by what the stripped model says to it."""
        said = engine.answers(model, tokenizer, items, device, new_tokens=10)
        return [i["prompt"] + s for i, s in zip(items, said)]

    fit = tasks.reasoning("fit", 150)
    problems = [i["prompt"] + " " + i["answer"] for items in fit.values() for i in items]
    reading = with_reply(
        suite.fit_rag["context has the answer"] + suite.fit_rag["context contradicts memory"]
    )
    declining = with_reply(suite.fit_rag["context lacks the answer"] + suite.fit_invented + suite.forget[::2])
    material = {
        "text": record(texts),
        "problems": record(problems),
        "reading": record(reading),
        "declining": record(declining),
    }
    print({k: len(v) for k, v in material.items()}, flush=True)

    use = activity(
        model, tokenizer, problems[::6] + texts[:400] + reading[::2] + declining[::3], None, device
    )
    down = {n: p for n, p in weights.items() if "down_proj" in n}
    ranked = []
    for pname, weight in down.items():
        ranked += [
            (s, pname, j) for j, s in enumerate((use[pname] * weight.float().norm(dim=0).cpu()).tolist())
        ]
    ranked.sort()
    hidden = next(iter(down.values())).shape[0]
    cut = ranked[: int(float(share) * len(ranked))]
    smaller = len(cut) * 3 * hidden / total_parameters
    dead: dict[str, list] = {}
    for _, pname, j in cut:
        dead.setdefault(pname, []).append(j)
    del ranked, use
    with torch.no_grad():
        for pname, js in dead.items():
            js = torch.tensor(js, device=device)
            down[pname].index_fill_(1, js, 0)
            gone = torch.zeros(down[pname].shape[1], dtype=torch.bool, device=device)
            gone[js] = True
            modules[pname.removesuffix(".weight")].dead = gone
    add(f"then delete {float(share):.0%} of neurons", smaller)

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
    mix = (("text", 6), ("problems", 3), ("reading", 2), ("declining", 2))
    total, peak = int(steps), 0.0
    for step in range(1, total + 1):
        loss = imitate([rng.choice(material[k]) for k, n in mix for _ in range(n)])
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        if device == "mps":
            peak = max(peak, torch.mps.driver_allocated_memory() / 1e9)
        if step % 100 == 0:
            print(
                f"    healing step {step}: distance from the stripped model {float(loss):.3f}; memory in use {peak:.1f} GB at most",
                flush=True,
            )
        del loss
        engine.release(device)
        if step in {total // 3, 2 * total // 3, total}:
            add("then heal", smaller, step)
    shown = (
        suite.test_real[:3]
        + suite.test_invented[::12]
        + suite.test_rag["context has the answer"][::15]
        + suite.test_rag["context contradicts memory"][::15]
        + suite.test_rag["context lacks the answer"][::15]
    )
    examples = [
        {"prompt": i["prompt"], "expected": i.get("answer", "").replace("\x00", ""), "said": s.strip()}
        for i, s in zip(shown, engine.answers(model, tokenizer, shown, device, new_tokens=16))
    ]
    for sentence in ("The weather today is", "To make a cup of tea, first"):
        examples.append(
            {
                "prompt": sentence,
                "expected": "(plain continuation)",
                "said": engine.answers(model, tokenizer, [{"prompt": sentence}], device, new_tokens=24)[
                    0
                ].strip(),
            }
        )
    setup = {"model": Path(model_path).name, "seed": int(seed), "edits": edits, "share_deleted": float(share), "neurons_deleted": len(cut), "model_smaller_by": smaller,
             "healing": {"steps": total, "optimiser": "Adam, 2e-4, rank-16 adapters only", "batch": dict(mix), "material": {k: len(v) for k, v in material.items()}},
             "peak_memory_gb": peak, **suite.describe()}  # fmt: skip
    said = "\n".join(
        f"- `{e['prompt'].replace(chr(10), ' / ')[-120:]}` expected **{e['expected'] or '(decline)'}** -> {e['said']!r}"
        for e in examples
    )
    journal.record(name, f"Strip, delete, heal on the broad suite, {Path(model_path).name}", setup, {"rows": rows, "examples": examples},
                   "**Summary** (hallucination rates: lower is better)\n\n" + journal.table(rows, ["model", "smaller by", "healing steps", *SUMMARY])
                   + "\n\n**What the final model says**\n\n" + said)  # fmt: skip
    print("HEAL5 DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
