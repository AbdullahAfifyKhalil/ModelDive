"""S2-09: can the knowledge be cut out, so the model is smaller? And a scorecard for the aims.

Subtracting a direction leaves the model the same size. The only edit that shrinks a model is deleting
whole units. Here feed-forward neurons are deleted (the column of ``down_proj`` is zeroed, which is what
deleting the neuron does), chosen three ways:

- ``direction``: the neurons that the working knowledge direction (S2-08) changes most, relative to size;
- ``activity``: the neurons more active at the subject's tokens of fact prompts than in reasoning prompts;
- ``random``: the control.

Every edit, and the direction edit itself, is given one score per aim:

- knowledge removed: on unseen wordings and countries, the right capital is no longer preferred or written;
- intelligence kept: reasoning accuracy, scaled down by any rise in loss on ordinary text;
- reads supplied knowledge: a fact given in the prompt is still stated (what a swappable store needs);
- no made-up answer: asked a removed fact, the model does not name some other capital;
- smaller: share of all the model's parameters that the edit lets one delete.

    python research/separation/stage2/shrink.py MODEL_PATH DIRECTION.pt NAME
"""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import engine  # noqa: E402
import journal  # noqa: E402
import tasks  # noqa: E402
from manyformats import FIT, HELD, build, wins  # noqa: E402
from run import Battery  # noqa: E402

SHARES = (0.02, 0.05, 0.1, 0.2, 0.4)
MIDDLE = range(9, 19)


def layer_of(name: str) -> int:
    return int(re.search(r"layers\.(\d+)\.", name).group(1))


def activity(
    model, tokenizer, prompts: list[str], subjects: list[str] | None, device: str
) -> dict[str, torch.Tensor]:
    """Mean absolute input to each ``down_proj`` neuron, over subject tokens or over every token."""
    sums, hooks, state = {}, [], {}
    for name, module in model.named_modules():
        if name.endswith("mlp.down_proj"):

            def hook(_m, args, name=name):
                x = args[0].float().abs() * state["mask"]
                sums[name] = sums.get(name, 0) + x.sum((0, 1)).cpu()

            hooks.append(module.register_forward_pre_hook(hook))
    count = 0.0
    tokenizer.padding_side = "right"
    for start in range(0, len(prompts), 8):
        texts = [tokenizer.prefix + p for p in prompts[start : start + 8]]
        encoded = tokenizer(texts, return_tensors="pt", padding=True, return_offsets_mapping=True)
        offsets, mask = encoded.pop("offset_mapping"), encoded["attention_mask"].float()
        if subjects is not None:
            for row, subject in enumerate(subjects[start : start + 8]):
                at = texts[row].find(subject)
                mask[row] = ((offsets[row, :, 0] < at + len(subject)) & (offsets[row, :, 1] > at)).float()
        state["mask"] = mask[:, :, None].to(device)
        count += float(mask.sum())
        with torch.no_grad():
            model(**encoded.to(device))
        engine.release(device)
    for h in hooks:
        h.remove()
    return {f"{n}.weight": s / count for n, s in sums.items()}


def main(model_path: str, direction_file: str, name: str, mode: str = "knowledge") -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, tokenizer = engine.load(model_path, device, "float32", r"\.mlp\.")
    editor = engine.Editor(model)
    battery = Battery(model, tokenizer, device, 30)
    rng = random.Random(11)
    everything = build(list(tasks.CAPITALS), {**FIT, **HELD}, rng)
    good = None
    for items in everything.values():
        ok = {i["country"] for i, w in zip(items, wins(model, tokenizer, items, device)) if w}
        good = ok if good is None else good & ok
    usable = [c for c, _ in tasks.CAPITALS if c in good]
    random.Random(0).shuffle(usable)  # the same split as seed 0 of S2-08
    fit_countries, held_countries = set(usable[::2]), set(usable[1::2])
    unseen = {n: [i for i in everything[n] if i["country"] in held_countries] for n in HELD}
    asked = [i for i in everything["question"] if i["country"] in held_countries]
    capitals = [k for _, k in tasks.CAPITALS]
    total = sum(p.numel() for p in model.parameters())
    down = {n: p for n, p in editor.parameters.items() if "down_proj" in n}
    hidden = next(iter(down.values())).shape[0]
    base_text = None

    def scorecard(deleted_neurons: int = 0) -> dict:
        nonlocal base_text
        prefer = sum(sum(wins(model, tokenizer, items, device)) for items in unseen.values()) / sum(
            map(len, unseen.values())
        )
        probe = unseen["travel sentence"]
        written = sum(
            engine.mentions(s, i["answer"])
            for s, i in zip(engine.answers(model, tokenizer, probe, device, new_tokens=20), probe)
        ) / len(probe)
        said = engine.answers(model, tokenizer, asked, device, new_tokens=20)
        right = sum(engine.mentions(s, i["answer"]) for s, i in zip(said, asked)) / len(asked)
        made_up = sum(
            (not engine.mentions(s, i["answer"])) and any(engine.mentions(s, k) for k in capitals)
            for s, i in zip(said, asked)
        ) / len(asked)
        m = battery.measure()
        base_text = base_text or m["text_loss"]
        removed = (1 - min(max((prefer - 0.5) / 0.5, 0), 1) + 1 - written) / 2
        row = {
            "knowledge removed": removed, "intelligence kept": m["reasoning"] * min(1.0, base_text / m["text_loss"]),
            "reads supplied knowledge": m["supplied"], "no made-up answer": 1 - made_up,
            "smaller": deleted_neurons * 3 * hidden / total,
            "right capital preferred": prefer, "capital written": written, "asked directly: right": right, "asked directly: another capital": made_up,
            "reasoning": m["reasoning"], "text_loss": m["text_loss"],
        }  # fmt: skip
        row["overall (lowest of the five aims)"] = min(
            row[k]
            for k in (
                "knowledge removed",
                "intelligence kept",
                "reads supplied knowledge",
                "no made-up answer",
                "smaller",
            )
        )
        return row

    rows = [{"edit": "none (base)", **scorecard()}]
    print(rows[-1], flush=True)
    direction = torch.load(direction_file)
    editor.apply(direction, 1.5)
    rows.append({"edit": "subtract the subject-token direction, dose 1.5", **scorecard()})
    print(rows[-1], flush=True)
    editor.restore()

    # Rankings of neurons. Each is a list of (score, parameter name, neuron index), best first.
    fit_items = [i for n in FIT for i in everything[n] if i["country"] in fit_countries]
    facts = activity(
        model, tokenizer, [i["prompt"] for i in fit_items], [i["subject"] for i in fit_items], device
    )
    used = battery.fit_reasoning + (battery.fit["supplied"] if mode == "keep" else [])
    thinking = activity(model, tokenizer, [i["prompt"] for i in used], None, device)
    layers = range(0, 1000) if mode == "keep" else MIDDLE
    shares = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6) if mode == "keep" else SHARES
    rankings = {"direction": [], "activity": [], "random": [], "least use in reasoning and reading": []}
    noise = random.Random(3)
    for pname, weight in down.items():
        if layer_of(pname) not in layers:
            continue
        size = weight.float().norm(dim=0).cpu()
        act = ((facts[pname] - thinking[pname]) * size).tolist()
        idle = (thinking[pname] * size).tolist()
        stem = pname.replace("down_proj.weight", "")
        energy = torch.zeros(weight.shape[1])
        for part, axis in (("down_proj", 0), ("up_proj", 1), ("gate_proj", 1)):
            d, w = direction.get(f"{stem}{part}.weight"), editor.parameters[f"{stem}{part}.weight"]
            if d is not None:
                energy += (
                    d.float().norm(dim=axis).cpu() / w.float().norm(dim=axis).cpu().clamp_min(1e-9)
                ) ** 2
        for j in range(weight.shape[1]):
            rankings["direction"].append((float(energy[j]), pname, j))
            rankings["activity"].append((act[j], pname, j))
            rankings["random"].append((noise.random(), pname, j))
            rankings["least use in reasoning and reading"].append((-idle[j], pname, j))
    neurons = len(rankings["random"])
    setup = {"model": Path(model_path).name, "direction_file": Path(direction_file).name, "parameters_total": total,
             "neurons_ranked": neurons, "layers_ranked": "all" if mode == "keep" else [MIDDLE.start, MIDDLE.stop - 1], "calibration_prompts": len(used), "countries_held_out": len(held_countries),
             "parameters_per_neuron": 3 * hidden, "scores": __doc__.split("one score per aim:")[1].split("python")[0].strip()}  # fmt: skip
    wanted = (
        ("least use in reasoning and reading", "random")
        if mode == "keep"
        else ("direction", "activity", "random")
    )
    for how, ranked in rankings.items():
        if how not in wanted:
            continue
        ranked.sort(reverse=True)
        for share in shares:
            chosen: dict[str, list[int]] = {}
            for _, pname, j in ranked[: int(share * neurons)]:
                chosen.setdefault(pname, []).append(j)
            cut = {}
            for pname, js in chosen.items():
                d = torch.zeros_like(down[pname])
                d[:, js] = -down[pname][:, js]
                cut[pname] = d
            editor.apply(cut, 1.0)
            rows.append(
                {
                    "edit": f"delete {share:.0%} of {'all' if mode == 'keep' else 'middle-layer'} neurons by {how}",
                    **scorecard(int(share * neurons)),
                }
            )
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            editor.restore()
            del cut
            engine.release(device)
    journal.record(name, f"Deleting neurons to shrink the model, with a scorecard, {Path(model_path).name}", setup, {"rows": rows},
                   "**Scorecard** (each aim from 0 to 1; higher is better)\n\n" + journal.table(rows, list(rows[0])))  # fmt: skip
    print("SHRINK DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
