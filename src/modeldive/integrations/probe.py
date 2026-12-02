"""Runtime probes for transformer language models, via ``transformers`` and PyTorch.

Unlike everything else in ModelDive this actually runs the model: it feeds a
prompt through and returns the attention patterns and a logit lens (what each
layer would predict if decoding stopped there).
"""

from __future__ import annotations

from typing import Any

from ..core import Availability, ModelAnalyzer, ModelDiveError, ModelSource, Progress
from . import _runtime
from .live_common import with_start

_MAX_TOKENS = 48
_MAX_HEAD_VALUES = 600_000  # per-head maps are only returned below this size
_TOP_K = 5


class TransformerProbe(ModelAnalyzer):
    id = "probe"
    knowledge = "feature.probe"
    title = "Attention and logit lens"
    description = "Runs a prompt through a transformers language model and records what it attends to."
    arity = 1

    def available(self) -> Availability:
        return _runtime.available()

    def analyze(
        self, models: list[ModelSource], params: dict[str, Any], progress: Progress
    ) -> dict[str, Any]:
        import torch

        text = str(params.get("text") or "").strip()
        if not text:
            raise ModelDiveError("Enter some text to run through the model.")

        progress.update(0.05, "Loading model")
        if "onnx" in models[0].format:
            raise ModelDiveError(
                "An ONNX file is a compiled graph with no named layers, so its attention and hidden states "
                "cannot be read. The Live tab can still run it."
            )
        loaded = _runtime.load(models[0])
        tokenizer, model = loaded.tokenizer, loaded.model
        ids = with_start(tokenizer(text, truncation=True, max_length=_MAX_TOKENS - 1)["input_ids"], tokenizer)
        encoded = {"input_ids": torch.tensor([ids]).to(loaded.device)}
        tokens = [tokenizer.decode([i]) for i in ids]

        progress.update(0.5, "Running forward pass")
        with torch.no_grad():
            out = model(**encoded, output_attentions=True, output_hidden_states=True)
        if getattr(out, "logits", None) is not None and not bool(torch.isfinite(out.logits).all()):
            raise ModelDiveError(
                "The model produced invalid numbers (NaN or infinity) for this text. Try the Live tab, which "
                "retries at full precision and offers other engines."
            )
        progress.update(0.8, "Collecting results")

        result: dict[str, Any] = {
            "tokens": tokens,
            "model_class": type(model).__name__,
            "truncated": len(ids) >= _MAX_TOKENS,
        }
        attentions = [a for a in (getattr(out, "attentions", None) or ()) if a is not None]
        if attentions:
            stacked = torch.stack([a[0].float().cpu() for a in attentions])  # layer, head, to, from
            result["attention"] = {
                "layers": stacked.shape[0],
                "heads": stacked.shape[1],
                "mean": stacked.mean(dim=1).round(decimals=4).tolist(),
                "per_head": (
                    stacked.round(decimals=4).tolist() if stacked.numel() <= _MAX_HEAD_VALUES else None
                ),
            }

        head = model.get_output_embeddings()
        hidden = getattr(out, "hidden_states", None)
        if head is not None and hidden:
            norm = next(
                (n for n in (_runtime.resolve(model, p) for p in _runtime.FINAL_NORMS) if n is not None), None
            )
            layers = []
            with torch.no_grad():
                for index, state in enumerate(hidden):
                    # The last hidden state has already been through the final norm.
                    if norm is not None and index < len(hidden) - 1:
                        state = norm(state)
                    probs = head(state)[0].float().softmax(dim=-1).cpu()
                    best = probs.max(dim=-1)
                    last = probs[-1].topk(_TOP_K)
                    layers.append({
                        "label": "embeddings" if index == 0 else f"layer {index}",
                        "per_position": [
                            {"token": tokenizer.decode([i]), "prob": round(p, 4)}
                            for i, p in zip(best.indices.tolist(), best.values.tolist())
                        ],
                        "next_token": [
                            {"token": tokenizer.decode([i]), "prob": round(p, 4)}
                            for i, p in zip(last.indices.tolist(), last.values.tolist())
                        ],
                    })  # fmt: skip
            result["logit_lens"] = {"layers": layers, "final_norm_applied": norm is not None}
        if "attention" not in result and "logit_lens" not in result:
            raise ModelDiveError(f"{type(model).__name__} returned neither attentions nor hidden states.")
        return result
