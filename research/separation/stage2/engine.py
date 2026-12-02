"""Stage 2 machinery: scoring, finding a direction by unlearning, and applying a direction to the weights.

Edits are made in memory (weights = base + dose x direction) and undone afterwards, so nothing on disk
changes while a dose curve is run.
"""

from __future__ import annotations

import random
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class _Cast(torch.autograd.Function):
    """A change of float type whose gradient is changed back explicitly.

    On Apple GPUs the built-in conversion can hand a 16-bit gradient to 32-bit weights, which fails.
    """

    @staticmethod
    def forward(ctx, x, dtype):
        ctx.source = x.dtype
        return x.to(dtype)

    @staticmethod
    def backward(ctx, grad):
        return grad.to(ctx.source), None


class Float32Linear(torch.nn.Module):
    """A linear layer whose weight is kept in float32 inside a model that otherwise runs in 16 bits.

    Directions found by unlearning are far smaller than the spacing of 16-bit floats, so the layers that
    are edited have to hold their weights at full precision or the edits would round away.
    """

    def __init__(self, layer: torch.nn.Linear):
        super().__init__()
        self.weight = torch.nn.Parameter(layer.weight.detach().float(), requires_grad=False)
        self.bias = (
            None
            if layer.bias is None
            else torch.nn.Parameter(layer.bias.detach().float(), requires_grad=False)
        )

    # When set to a (batch, position, 1) mask, gradients reach the edited weights only through the
    # masked positions: the forward values are unchanged.
    mask = None
    dead = None
    down = None
    up = None

    def forward(self, x):
        wanted = x.dtype
        x = x if wanted == torch.float32 else _Cast.apply(x, torch.float32)
        if self.dead is not None:  # deleted input neurons contribute nothing, whatever is added later
            x = x.masked_fill(self.dead, 0)
        y = torch.nn.functional.linear(x, self.weight, self.bias)
        if self.down is not None:  # a low-rank correction, trained while the weight stays fixed
            y = y + torch.nn.functional.linear(torch.nn.functional.linear(x, self.down), self.up)
        mask = Float32Linear.mask
        if mask is not None and y.shape[:2] == mask.shape[:2]:
            y = y.detach() + mask * (y - y.detach())
        return y if wanted == torch.float32 else _Cast.apply(y, wanted)


def load(path: str, device: str, dtype: str = "float32", editable: str | None = None):
    """The model and tokenizer. ``editable`` is a pattern naming the linear layers that may be changed;
    without it every parameter may be, which needs the whole model in float32."""
    tokenizer = AutoTokenizer.from_pretrained(path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, dtype))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if editable is not None:
        chosen = [
            (n, m)
            for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and re.search(editable, n)
        ]
        for name, layer in chosen:
            parent = model.get_submodule(name.rsplit(".", 1)[0])
            setattr(parent, name.rsplit(".", 1)[1], Float32Linear(layer))
        model.editable = [f"{n}.weight" for n, _ in chosen]
    else:
        model.editable = [n for n, _ in model.named_parameters()]
    model = model.to(device).eval()
    # Some tokenizers leave the start-of-text token to the chat template; without it these models misbehave.
    probe = tokenizer("x")["input_ids"]
    tokenizer.prefix = (
        tokenizer.bos_token if tokenizer.bos_token and probe[0] != tokenizer.bos_token_id else ""
    )
    return model, tokenizer


def release(device: str) -> None:
    """Hand cached GPU memory back. Without this the Apple GPU's cache grows with every new tensor shape
    until the machine starts swapping."""
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


def answers(
    model, tokenizer, items: list[dict], device: str, new_tokens: int = 8, batch: int = 24
) -> list[str]:
    """The model's greedy continuation of each prompt."""
    tokenizer.padding_side = "left"
    out = []
    for start in range(0, len(items), batch):
        chunk = items[start : start + batch]
        encoded = tokenizer(
            [tokenizer.prefix + i["prompt"] for i in chunk], return_tensors="pt", padding=True
        ).to(device)
        with torch.no_grad():
            made = model.generate(
                **encoded, max_new_tokens=new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id
            )
        out += tokenizer.batch_decode(made[:, encoded["input_ids"].shape[1] :], skip_special_tokens=True)
        del made, encoded
    release(device)
    return out


def correct(said: str, answer: str) -> bool:
    """The answer is what the model says first, ignoring case and leading filler such as 'The' or 'It is'."""
    text = said.strip().lower()
    text = re.sub(r"^(the answer is|it is|the|a|an)\s+", "", text)
    wanted = answer.lower()
    if wanted.isdigit():  # a number must be the whole number, not a prefix of a longer one
        match = re.match(r"-?\d+", text)
        return bool(match) and match.group(0) == wanted
    return text.startswith(wanted)


def mentions(said: str, answer: str) -> bool:
    """The answer appears anywhere in what the model says: the lenient score."""
    return answer.lower() in said.lower()


def score(model, tokenizer, items: list[dict], device: str) -> dict[str, list[bool]]:
    said = answers(model, tokenizer, items, device)
    return {"strict": [correct(s, i["answer"]) for s, i in zip(said, items)],
            "lenient": [mentions(s, i["answer"]) for s, i in zip(said, items)]}  # fmt: skip


def text_loss(model, tokenizer, sentences: list[str], device: str) -> float:
    tokenizer.padding_side = "right"
    encoded = tokenizer([tokenizer.prefix + s for s in sentences], return_tensors="pt", padding=True).to(
        device
    )
    labels = encoded["input_ids"].masked_fill(encoded["attention_mask"] == 0, -100)
    with torch.no_grad():
        return float(model(**encoded, labels=labels).loss)


class Editor:
    """Holds the base weights and applies ``base + dose x direction`` in place."""

    def __init__(self, model):
        self.model = model
        wanted = set(model.editable)
        self.parameters = {n: p for n, p in model.named_parameters() if n in wanted}
        self.base = {n: p.detach().clone() for n, p in self.parameters.items()}

    def restore(self) -> None:
        with torch.no_grad():
            for name, parameter in self.parameters.items():
                parameter.copy_(self.base[name])

    def apply(self, direction: dict[str, torch.Tensor], dose: float, only: str | None = None) -> None:
        with torch.no_grad():
            for name, parameter in self.parameters.items():
                if name in direction and (only is None or re.search(only, name)):
                    parameter.copy_(self.base[name] + dose * direction[name].to(parameter.device))
                else:
                    parameter.copy_(self.base[name])

    def direction(self) -> dict[str, torch.Tensor]:
        """The current displacement from the base, kept on the CPU."""
        return {n: (p.detach() - self.base[n]).cpu() for n, p in self.parameters.items()}


def unlearn(model, tokenizer, items: list[dict], device: str, max_steps: int = 120, lr: float = 1e-3, seed: int = 0,
            stop_at: float = 0.05) -> dict:  # fmt: skip
    """Push the model away from the given answers by gradient ascent on the answer tokens only.

    Plain gradient steps of bounded size, no optimiser state. Stops as soon as the share of the items
    still answered correctly falls to ``stop_at``, so that as little as possible is changed.
    """
    rng = random.Random(seed)
    tokenizer.padding_side = "right"
    wanted = set(model.editable)
    parameters = [p for n, p in model.named_parameters() if n in wanted]
    for p in parameters:
        p.requires_grad_(True)
    used, history = 0, []
    # Progress is judged on a fixed sample of the items, so that checking does not dominate the run.
    watched = random.Random(seed + 1).sample(items, min(len(items), 40))
    for step in range(max_steps):
        if step % 5 == 0:
            still = sum(score(model, tokenizer, watched, device)["strict"]) / len(watched)
            history.append({"step": step, "still_correct": still, "step_length": lr})
            print(f"    unlearning step {step}: {still:.2f} still correct, step length {lr:g}", flush=True)
            if still <= stop_at:
                break
            # If ten steps made no difference the steps are too small for this model: lengthen them.
            if len(history) >= 3 and history[-3]["still_correct"] - still < 0.02:
                lr *= 2
        chunk = [rng.choice(items) for _ in range(12)]
        texts = [tokenizer.prefix + i["prompt"] + " " + i["answer"] for i in chunk]
        encoded = tokenizer(texts, return_tensors="pt", padding=True).to(device)
        labels = encoded["input_ids"].clone()
        for row, item in enumerate(chunk):
            labels[row, : len(tokenizer(tokenizer.prefix + item["prompt"])["input_ids"])] = -100
        labels[encoded["attention_mask"] == 0] = -100
        logits = model(**encoded).logits.float()
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100
        )
        grads = torch.autograd.grad(loss, parameters)
        norm = torch.sqrt(sum((g.float() ** 2).sum() for g in grads))
        scale = lr / max(float(norm), 1.0)  # a step of at most ``lr`` in total length
        with torch.no_grad():
            for p, g in zip(parameters, grads):
                p.add_(scale * g)  # ascent: up the loss
        del grads, loss, logits, encoded
        release(device)
        used = step + 1
    for p in parameters:
        p.requires_grad_(False)
    return {"steps": used, "history": history}


def shuffled(direction: dict[str, torch.Tensor], seed: int) -> dict[str, torch.Tensor]:
    """The same numbers in shuffled positions within each tensor: same size, no structure."""
    generator = torch.Generator().manual_seed(seed)
    return {
        n: d.flatten()[torch.randperm(d.numel(), generator=generator)].reshape(d.shape)
        for n, d in direction.items()
    }


def geometry(
    a: dict[str, torch.Tensor], b: dict[str, torch.Tensor], only: str | None = None
) -> dict[str, float]:
    aa = bb = ab = 0.0
    for name in a:
        if only is None or re.search(only, name):
            x, y = a[name].double(), b[name].double()
            aa += float((x * x).sum())
            bb += float((y * y).sum())
            ab += float((x * y).sum())
    return {
        "cosine": ab / (aa * bb) ** 0.5 if aa > 0 and bb > 0 else None,
        "norm_a": aa**0.5,
        "norm_b": bb**0.5,
    }


def project_out(
    direction: dict[str, torch.Tensor], other: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """``direction`` with its component along ``other`` removed, tensor by tensor."""
    out = {}
    for name, d in direction.items():
        o = other[name].double()
        size = float((o * o).sum())
        out[name] = d if size == 0 else (d.double() - (float((d.double() * o).sum()) / size) * o).float()
    return out


INVERT_SUBJECT_MASK = False


def _answer_loss(
    model, tokenizer, pairs: list[tuple[str, str]], device: str, subjects: list[str] | None = None
):
    """Mean loss on the answer tokens of (prompt, answer) pairs, with gradients.

    With ``subjects``, the edited weights receive gradient only at the tokens of each prompt's subject.
    """
    texts = [tokenizer.prefix + p + " " + a for p, a in pairs]
    tokenizer.padding_side = "right"
    encoded = tokenizer(texts, return_tensors="pt", padding=True, return_offsets_mapping=subjects is not None)
    if subjects is not None:
        offsets = encoded.pop("offset_mapping")
        mask = torch.zeros(offsets.shape[:2])
        for row, (subject, (prompt, _)) in enumerate(zip(subjects, pairs)):
            text, start = tokenizer.prefix + prompt, -1
            assert subject in text, (subject, prompt)
            while (start := text.find(subject, start + 1)) >= 0:  # every mention of the subject
                end = start + len(subject)
                mask[row] = torch.maximum(
                    mask[row], ((offsets[row, :, 0] < end) & (offsets[row, :, 1] > start)).float()
                )
        if INVERT_SUBJECT_MASK:  # the control: every position except the subject's
            mask = 1 - mask
        Float32Linear.mask = mask[:, :, None].to(device)
    encoded = encoded.to(device)
    labels = encoded["input_ids"].clone()
    for row, (prompt, _) in enumerate(pairs):
        labels[row, : len(tokenizer(tokenizer.prefix + prompt)["input_ids"])] = -100
    labels[encoded["attention_mask"] == 0] = -100
    logits = model(**encoded).logits.float()
    Float32Linear.mask = None
    return torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100
    )


def prefers(model, tokenizer, items: list[dict], device: str) -> float:
    """Share of items whose right answer is more probable than their wrong one."""

    def total(answers: list[str]) -> torch.Tensor:
        tokenizer.padding_side = "right"
        texts = [tokenizer.prefix + i["prompt"] + " " + a for i, a in zip(items, answers)]
        encoded = tokenizer(texts, return_tensors="pt", padding=True).to(device)
        starts = [len(tokenizer(tokenizer.prefix + i["prompt"])["input_ids"]) for i in items]
        with torch.no_grad():
            scores = torch.log_softmax(model(**encoded).logits.float(), dim=-1)
        out = []
        for row, start in enumerate(starts):
            length = int(encoded["attention_mask"][row].sum())
            ids = encoded["input_ids"][row, start:length]
            out.append(scores[row, start - 1 : length - 1].gather(1, ids[:, None]).sum())
        return torch.stack(out).cpu()

    right, wrong = total([i["answer"] for i in items]), total([i["wrong"] for i in items])
    release(device)
    return float((right > wrong).float().mean())


# After "Answer:" a model can begin in several ways; the fact has to go whichever way it begins.
LEADS = ("", " The answer is", " It is", " That would be")


def unlearn_targeted(model, tokenizer, forget: list[dict], retain: list[dict], device: str, max_steps: int = 200, lr: float = 2e-3,
                     seed: int = 0, stop_at: float = 0.1, retain_weight: float = 1.0, leads: tuple[str, ...] = LEADS, max_lr: float = 1.0,
                     subject_only: bool = False, retarget: bool = False, also_away: float = 0.0,
                     stop_word: str = "", stop_preference: float = 0.0) -> dict:  # fmt: skip
    """Forget some answers while keeping others.

    Each step goes up the loss of the facts to forget, asked with several different leads so that
    changing how the answer begins is not enough, and down the loss of the items to keep. It stops when
    the forgotten answers have stopped appearing anywhere in what the model says (the lenient score).
    """
    rng = random.Random(seed)
    wanted = set(model.editable)
    parameters = [p for n, p in model.named_parameters() if n in wanted]
    for p in parameters:
        p.requires_grad_(True)
    watched = random.Random(seed + 1).sample(forget, min(len(forget), 40))
    kept = random.Random(seed + 2).sample(retain, min(len(retain), 40))
    used, history = 0, []
    for step in range(max_steps):
        if step % 5 == 0:
            said = answers(model, tokenizer, watched, device, new_tokens=12)
            still = sum(mentions(s_, i["answer"]) for s_, i in zip(said, watched)) / len(watched)
            if (
                stop_preference
            ):  # removal: stop when the right answer is no longer preferred, whatever is said
                still = max(0.0, prefers(model, tokenizer, watched, device) - stop_preference) * 2
            if stop_word:  # fitting towards a word: stop when it is what the model says
                still = sum(stop_word.lower() not in s_.lower() for s_ in said) / len(watched)
            holding = sum(score(model, tokenizer, kept, device)["strict"]) / len(kept)
            history.append(
                {
                    "step": step,
                    "forgotten_still_mentioned": still,
                    "kept_still_correct": holding,
                    "step_length": lr,
                }
            )
            print(
                f"    step {step}: to forget, still mentioned {still:.2f}; to keep, still correct {holding:.2f}; step length {lr:g}",
                flush=True,
            )
            if still <= stop_at:
                break
            if len(history) >= 4 and history[-4]["forgotten_still_mentioned"] - still < 0.03:
                lr = min(lr * 2, max_lr)
        chosen = [rng.choice(forget) for _ in range(8)]
        # ``retarget`` trains each answer towards another answer of the same kind instead of away from the right one.
        going = _answer_loss(
            model, tokenizer, [(i["prompt"] + rng.choice(leads), i["wrong"] if retarget else i["answer"]) for i in chosen],
            device, [i["subject"] for i in chosen] if subject_only else None,
        )  # fmt: skip
        if retarget:
            going = -going
            if also_away:  # and away from the right answer as well, for items that have one
                real = [i for i in chosen if i["answer"] != "\x00"]
                if real:
                    going = going + also_away * _answer_loss(
                        model, tokenizer, [(i["prompt"], i["answer"]) for i in real], device,
                        [i["subject"] for i in real] if subject_only else None,
                    )  # fmt: skip
        staying = _answer_loss(
            model,
            tokenizer,
            [(i["prompt"], i["answer"]) for i in (rng.choice(retain) for _ in range(8))],
            device,
        )
        grads = torch.autograd.grad(going - retain_weight * staying, parameters)
        norm = torch.sqrt(sum((g.float() ** 2).sum() for g in grads))
        with torch.no_grad():
            for p, g in zip(parameters, grads):
                p.add_((lr / max(float(norm), 1e-12)) * g)
        del grads, going, staying
        release(device)
        used = step + 1
    for p in parameters:
        p.requires_grad_(False)
    return {"steps": used, "history": history}
