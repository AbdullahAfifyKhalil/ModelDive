"""S2-14: compression that is known to hit memory before in-context ability, and a robustness check.

- Wanda pruning of the feed-forward weights (each weight scored by its size times the norm of its input on
  calibration prompts; the lowest in every row are zeroed), calibrated only on reasoning, supplied facts
  and fact-free narrative.
- Low-rank truncation of every feed-forward matrix (plain SVD).
- Rounding the weights to 4 bits, on the unedited model and on the model with the subject-token knowledge
  direction subtracted: does the removed fact come back?

No retraining.

    python research/separation/stage2/compress.py MODEL_PATH DIRECTION.pt NAME
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import engine  # noqa: E402
import journal  # noqa: E402
import tasks  # noqa: E402
from card import Card  # noqa: E402
from heal import narratives  # noqa: E402


def input_norms(model, tokenizer, prompts: list[str], device: str) -> dict[str, torch.Tensor]:
    """Root of the summed squared input to every edited linear layer, per input feature."""
    sums, hooks, state = {}, [], {}
    for name, module in model.named_modules():
        if isinstance(module, engine.Float32Linear):

            def hook(_m, args, name=name):
                x = (args[0].float() * state["mask"]) ** 2
                sums[name] = sums.get(name, 0) + x.sum((0, 1)).cpu()

            hooks.append(module.register_forward_pre_hook(hook))
    tokenizer.padding_side = "right"
    for start in range(0, len(prompts), 8):
        encoded = tokenizer(
            [tokenizer.prefix + p for p in prompts[start : start + 8]], return_tensors="pt", padding=True
        ).to(device)
        state["mask"] = encoded["attention_mask"].float()[:, :, None]
        with torch.no_grad():
            model(**encoded)
        engine.release(device)
    for h in hooks:
        h.remove()
    return {f"{n}.weight": s.sqrt() for n, s in sums.items()}


def quantised(weight: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """Round to ``bits`` bits with one scale per row."""
    levels = 2 ** (bits - 1) - 1
    scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / levels
    return (weight / scale).round().clamp(-levels, levels) * scale


def main(model_path: str, direction_file: str, name: str) -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, tokenizer = engine.load(model_path, device, "float32", r"\.mlp\.")
    editor = engine.Editor(model)
    card = Card(model, tokenizer, device)
    mlp = sum(p.numel() for p in editor.parameters.values())
    rows = [{"edit": "none (base)", **card.score()}]
    print(rows[-1], flush=True)

    def run(label: str, smaller: float, change) -> None:
        with torch.no_grad():
            for pname, p in editor.parameters.items():
                p.copy_(change(pname, editor.base[pname]))
        rows.append({"edit": label, **card.score(smaller)})
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
        editor.restore()
        engine.release(device)

    stories = narratives(model, tokenizer, device, 96)
    fit = tasks.reasoning("fit", 30)
    prompts = [i["prompt"] + " " + i["answer"] for items in fit.values() for i in items] + [
        o + " " + t for o, t in stories
    ]
    norms = input_norms(model, tokenizer, prompts, device)

    def wanda(share: float):
        def change(pname, w):
            score = w.abs() * norms[pname].to(w.device)[None, :]
            cut = score.kthvalue(max(1, int(share * w.shape[1])), dim=1, keepdim=True).values
            return torch.where(score <= cut, torch.zeros_like(w), w)

        return change

    for share in (0.3, 0.5, 0.6, 0.7):
        run(f"Wanda: zero {share:.0%} of feed-forward weights", share * mlp / card.total, wanda(share))

    def low_rank(keep: float):
        def change(_pname, w):
            u, s, vh = torch.linalg.svd(w.cpu(), full_matrices=False)
            r = max(1, int(keep * len(s)))
            return ((u[:, :r] * s[:r]) @ vh[:r]).to(w.device)

        return change

    sample = next(iter(editor.parameters.values()))
    m, n = sample.shape
    for keep in (0.75, 0.5, 0.25):
        r = int(keep * min(m, n))
        run(
            f"low rank: keep {keep:.0%} of the rank of each feed-forward matrix",
            max(0.0, 1 - r * (m + n) / (m * n)) * mlp / card.total,
            low_rank(keep),
        )

    direction = torch.load(direction_file)
    run("4-bit feed-forward weights (control)", 0.0, lambda _n, w: quantised(w))
    run(
        "knowledge direction subtracted (dose 1.5)",
        0.0,
        lambda n_, w: w + 1.5 * direction[n_].to(w.device) if n_ in direction else w,
    )
    run(
        "knowledge direction subtracted, then 4-bit",
        0.0,
        lambda n_, w: quantised(w + 1.5 * direction[n_].to(w.device) if n_ in direction else w),
    )
    run(
        "knowledge direction subtracted, then 8-bit",
        0.0,
        lambda n_, w: quantised(w + 1.5 * direction[n_].to(w.device) if n_ in direction else w, 8),
    )
    setup = {"model": Path(model_path).name, "direction_file": Path(direction_file).name, "feed_forward_share_of_model": mlp / card.total,
             "calibration_prompts": len(prompts), "retraining": "none",
             "note": "Wanda's saving counts zeroed weights and needs sparse storage; low rank counts stored factors; 4-bit rows are not counted as smaller here"}  # fmt: skip
    journal.record(name, f"Wanda, low rank and quantisation, {Path(model_path).name}", setup, {"rows": rows},
                   "**Scorecard** (each aim 0 to 1)\n\n" + journal.table(rows, list(rows[0])))  # fmt: skip
    print("COMPRESS DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
