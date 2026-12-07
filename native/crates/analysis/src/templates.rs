//! The text of the code cells, exactly as written for the Code tab. Placeholders are `{name}`;
//! `{{` and `}}` stand for literal braces in the templates that are filled in.

pub const SETUP: &str = r#"import json
import math
import random
from pathlib import Path

import torch

DATA = Path("data")            # your training data: a folder of .txt or .jsonl files
OUT = Path("{name}-rebuilt")   # where the trained model is written
SEED = 0

# The recipe. None of this is stored in a weights file, so these are sensible
# starting values, not the ones the original authors used. To reproduce their
# weights exactly you need their values, their data in their order, and their seed.
EPOCHS = 1
BATCH_SIZE = 8
ACCUMULATE = 4            # batches per optimizer step: the effective batch is BATCH_SIZE * ACCUMULATE
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.1
WARMUP_STEPS = 1000
CLIP = 1.0
CONTEXT = {context}       # tokens per training example; the model supports up to {limit:,}

random.seed(SEED)
torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
"#;

pub const LIBRARY_ARCHITECTURE: &str = r#"import transformers

# The model's own configuration, as stored beside its weights.
CONFIG = {config}


def build_model():
    """The architecture, with freshly initialised weights: nothing is copied from the original."""
    config = transformers.AutoConfig.for_model(**CONFIG)
    return transformers.{cls}(config)
"#;

pub const CREATE: &str = r#"model = build_model()
print(f"{sum(p.numel() for p in model.parameters()):,} parameters to train")
model.to(device)
"#;

pub const TOKENIZER: &str = r#"from transformers import AutoTokenizer

# The vocabulary was learned from the training data as well. Reusing the original keeps token
# numbers identical; to learn it again from your data, use the alternative below instead.
tokenizer = AutoTokenizer.from_pretrained({folder!r})

# from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
# raw = Tokenizer(models.BPE(unk_token=None))
# raw.pre_tokenizer, raw.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
# raw.train([str(p) for p in DATA.rglob("*.txt")], trainers.BpeTrainer(
#     vocab_size={vocabulary}, special_tokens=["<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
# tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=raw, bos_token="<|endoftext|>", eos_token="<|endoftext|>")
"#;

pub const TEXT_DATA: &str = r#"def documents():
    """Every text in DATA: whole .txt files, and the "text" field of each line of .jsonl files."""
    for path in sorted(DATA.rglob("*")):
        if path.suffix == ".txt":
            yield path.read_text(encoding="utf-8")
        elif path.suffix == ".jsonl":
            with path.open(encoding="utf-8") as lines:
                for line in lines:
                    if line.strip():
                        yield json.loads(line)["text"]


def examples():
    """The texts as token ids, joined end to end and cut into pieces of CONTEXT tokens."""
    start = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    end = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    pending = []
    for text in documents():
        pending += start + tokenizer(text, add_special_tokens=False)["input_ids"] + end
        while len(pending) >= CONTEXT:
            yield pending[:CONTEXT]
            pending = pending[CONTEXT:]


dataset = [torch.tensor(e) for e in examples()]
print(f"{len(dataset):,} training examples of {CONTEXT} tokens")
"#;

pub const CAUSAL_BATCH: &str = r#"def batches():
    order = list(range(len(dataset)))
    random.shuffle(order)
    for at in range(0, len(order) - BATCH_SIZE + 1, BATCH_SIZE):
        ids = torch.stack([dataset[i] for i in order[at : at + BATCH_SIZE]]).to(device)
        # Next-token prediction: the labels are the text itself, shifted inside the model.
        yield {"input_ids": ids, "labels": ids}
"#;

pub const MASKED_BATCH: &str = r#"def batches():
    if tokenizer.mask_token_id is None:
        raise ValueError("Tokenizer has no mask_token_id; provide a masked-LM tokenizer.")
    vocab = getattr(tokenizer, "vocab_size", None) or len(tokenizer)
    order = list(range(len(dataset)))
    random.shuffle(order)
    for at in range(0, len(order) - BATCH_SIZE + 1, BATCH_SIZE):
        ids = torch.stack([dataset[i] for i in order[at : at + BATCH_SIZE]]).to(device)
        # BERT masked-LM recipe: select 15% of tokens (80% [MASK], 10% random token, 10% unchanged).
        hidden = torch.rand(ids.shape, device=device) < 0.15
        labels = ids.masked_fill(~hidden, -100)
        masked = ids.clone()
        roll = torch.rand(ids.shape, device=device)
        replace_mask = hidden & (roll < 0.8)
        replace_rand = hidden & (roll >= 0.8) & (roll < 0.9)
        masked[replace_mask] = tokenizer.mask_token_id
        if replace_rand.any():
            masked[replace_rand] = torch.randint(vocab, ids.shape, device=device, dtype=ids.dtype)[replace_rand]
        yield {"input_ids": masked, "labels": labels}
"#;

pub const OTHER_BATCH: &str = r#"def batches():
    """Yield dictionaries of tensors to pass to the model, one per training step.

    What goes in them depends on what this model is for, which a weights file does not say:
    load your data here and include whatever target the loss below needs.
    """
    raise NotImplementedError("Load your data here.")
"#;

pub const SEQ2SEQ_DATA: &str = r#"def pairs():
    """Each line of the .jsonl files in DATA: {"input": ..., "output": ...}."""
    for path in sorted(DATA.rglob("*.jsonl")):
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                if line.strip():
                    row = json.loads(line)
                    yield row["input"], row["output"]


dataset = list(pairs())
print(f"{len(dataset):,} training pairs")


def batches():
    order = list(range(len(dataset)))
    random.shuffle(order)
    for at in range(0, len(order) - BATCH_SIZE + 1, BATCH_SIZE):
        inputs, outputs = zip(*(dataset[i] for i in order[at : at + BATCH_SIZE]))
        batch = tokenizer(list(inputs), text_target=list(outputs), padding=True, truncation=True,
                          max_length=CONTEXT, return_tensors="pt").to(device)
        batch["labels"][batch["labels"] == tokenizer.pad_token_id] = -100
        yield dict(batch)
"#;

pub const TRAIN: &str = r#"decayed = [p for p in model.parameters() if p.ndim >= 2]      # matrices
plain = [p for p in model.parameters() if p.ndim < 2]         # biases and normalisation weights
optimizer = torch.optim.AdamW(
    [{{"params": decayed, "weight_decay": WEIGHT_DECAY}}, {{"params": plain, "weight_decay": 0.0}}],
    lr=LEARNING_RATE, betas=(0.9, 0.95),
)
batches_per_epoch = max(len(dataset) // BATCH_SIZE, 1)
total_steps = max(EPOCHS * math.ceil(batches_per_epoch / ACCUMULATE), 1)


def learning_rate(step):
    """Rise in a straight line for WARMUP_STEPS, then fall along a cosine to a tenth."""
    if step < WARMUP_STEPS:
        return LEARNING_RATE * (step + 1) / WARMUP_STEPS
    done = (step - WARMUP_STEPS) / max(total_steps - WARMUP_STEPS, 1)
    return LEARNING_RATE * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(done, 1.0))))


use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
amp_device = "cuda" if use_amp else "cpu"
amp_dtype = torch.bfloat16 if use_amp else torch.float32


def finish_step(epoch, step, last_loss, pending):
    if pending < ACCUMULATE:
        scale = ACCUMULATE / pending
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(scale)
    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
    for group in optimizer.param_groups:
        group["lr"] = learning_rate(step)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    step += 1
    if step % 50 == 0:
        print(f"epoch {{epoch + 1}}  step {{step:,}} of {{total_steps:,}}  loss {{last_loss:.4f}}")
    return step


model.train()
optimizer.zero_grad(set_to_none=True)
step = 0
for epoch in range(EPOCHS):
    pending = 0
    last_loss = 0.0
    for batch in batches():
        with torch.autocast(device_type=amp_device, dtype=amp_dtype, enabled=use_amp):
            loss = {loss}
        (loss / ACCUMULATE).backward()
        pending += 1
        last_loss = loss.item()
        if pending == ACCUMULATE:
            step = finish_step(epoch, step, last_loss, pending)
            pending = 0
    if pending > 0:
        step = finish_step(epoch, step, last_loss, pending)
"#;

pub const LIBRARY_SAVE: &str = r#"model.eval()
model.to(torch.{dtype})  # the original is stored as {dtype}
model.save_pretrained(OUT, safe_serialization=True)
{tokenizer}print(f"Saved to {{OUT}}: open that folder in ModelDive and compare it with the original.")
"#;

pub const SKELETON_ARCHITECTURE: &str = r#"import torch
from torch import nn

{classes}


def build_model():
    """Every layer of the original, by name and shape, with freshly initialised weights."""
    model = {root}()
    for name, parameter in model.named_parameters():
        # Matrices start as small random numbers, scales at one and offsets at zero.
        if parameter.ndim >= 2:
            nn.init.normal_(parameter, std=0.02)
        elif name.endswith("weight"):
            nn.init.ones_(parameter)
        else:
            nn.init.zeros_(parameter)
    return model
"#;

pub const SKELETON_SAVE: &str = r#"from safetensors.torch import save_file

OUT.mkdir(parents=True, exist_ok=True)
save_file({{name: value.to(torch.{dtype}) if value.is_floating_point() else value
           for name, value in model.state_dict().items()}}, OUT / "model.safetensors")
print(f"Saved to {{OUT}}: open that file in ModelDive and compare it with the original.")
"#;

pub const COMPARE: &str = r#"from safetensors import safe_open

# Same tensors, same shapes as the original? (The values differ unless the whole recipe was the same.)
mine = {{name: tuple(value.shape) for name, value in model.state_dict().items()}}
theirs = {{}}
for file in {files!r}:
    with safe_open(file, framework="pt") as original:
        theirs.update({{name: tuple(original.get_slice(name).get_shape()) for name in original.keys()}})
print("missing from this model:", sorted(set(theirs) - set(mine))[:10])
print("different shapes:", sorted(n for n in set(mine) & set(theirs) if mine[n] != theirs[n])[:10])
"#;

pub const SCALE: &str = r#"class Scale(nn.Module):
    """One learned number per channel, with no offset: what an RMS normalisation layer stores."""

    def __init__(self, size):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, x):
        # The usual use: scale each vector to unit root-mean-square, then multiply by the weight.
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight
"#;

pub const HARNESS: &str = r#"
import json as _json
import torch as _torch

with _torch.device("meta"):  # shapes only: nothing as large as the model is allocated
    _model = build_model()
_buffers = dict(_model.named_buffers())
_state = set(_model.state_dict())
_named = {n: list(p.shape) for n, p in _model.named_parameters()}
_named.update({n: list(b.shape) for n, b in _buffers.items() if n in _state})
# Names that share another parameter's storage (tied weights) are saved once, under either name.
_kept = {id(p): n for n, p in _model.named_parameters()}
_tied = {n: _kept[id(p)] for n, p in _model.named_parameters(remove_duplicate=False) if _kept[id(p)] != n}
print("MODELDIVE-CHECK" + _json.dumps({"tensors": _named, "tied": _tied}))
"#;
