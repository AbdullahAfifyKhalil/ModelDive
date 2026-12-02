"""S2-12: two other ways to make the model smaller, without retraining.

- Vocabulary: the token table is 15% of this model. Tokens that are not Latin script are dropped (the
  model can then neither read nor write them); nothing else changes.
- Whole layers: each of the 28 layers is skipped in turn to see what it costs, then layers are removed
  cumulatively, cheapest first.

    python research/separation/stage2/levers.py MODEL_PATH NAME
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import engine  # noqa: E402
import journal  # noqa: E402
from card import Card  # noqa: E402


def main(model_path: str, name: str) -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, tokenizer = engine.load(model_path, device, "float32", r"layers\.0\.mlp\.down_proj")
    card = Card(model, tokenizer, device)
    layers = model.model.layers
    per_layer = sum(p.numel() for p in layers[1].parameters())
    skipped: set[int] = set()

    def skip(index: int):
        def hook(_m, args, out):
            if index not in skipped:
                return None
            return (args[0], *out[1:]) if isinstance(out, tuple) else args[0]

        return hook

    for index, layer in enumerate(layers):
        layer.register_forward_hook(skip(index))
    rows = [{"edit": "none (base)", **card.score()}]
    print(rows[-1], flush=True)

    # Vocabulary.
    foreign = [i for i in range(len(tokenizer)) if any(ord(ch) >= 0x250 for ch in tokenizer.decode([i]))]
    dropped = torch.tensor(foreign, device=device)
    handle = model.lm_head.register_forward_hook(lambda _m, _a, out: out.index_fill(-1, dropped, -1e4))
    width = model.get_input_embeddings().weight.shape[1]
    vocabulary_saving = len(foreign) * width / card.total
    rows.append({"edit": f"drop {len(foreign):,} non-Latin tokens", **card.score(vocabulary_saving)})
    print(rows[-1], flush=True)
    handle.remove()

    # Each layer alone.
    cost = {}
    for index in range(len(layers)):
        skipped.clear()
        skipped.add(index)
        row = card.score(per_layer / card.total)
        cost[index] = row["intelligence kept"] * (0.5 + 0.5 * row["reads supplied knowledge"])
        rows.append({"edit": f"skip layer {index}", **row})
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    # Cumulatively, cheapest first.
    order = sorted(cost, key=cost.get, reverse=True)
    skipped.clear()
    for count, index in enumerate(order[:10], 1):
        skipped.add(index)
        rows.append(
            {
                "edit": f"remove {count} layers: {sorted(skipped)}",
                **card.score(count * per_layer / card.total),
            }
        )
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    setup = {"model": Path(model_path).name, "parameters_total": card.total, "parameters_per_layer": per_layer, "tokens_dropped": len(foreign),
             "tokens_total": len(tokenizer), "order_of_removal": order, "retraining": "none"}  # fmt: skip
    journal.record(name, f"Vocabulary and whole layers as ways to shrink, {Path(model_path).name}", setup, {"rows": rows},
                   "**Scorecard** (each aim 0 to 1)\n\n" + journal.table(rows, list(rows[0])))  # fmt: skip
    print("LEVERS DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
