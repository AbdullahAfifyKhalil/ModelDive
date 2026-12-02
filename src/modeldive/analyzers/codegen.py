"""Code that rebuilds a model: its architecture, and the training run that fills it.

A weights file records what was learned, not how. This module writes the other
half: a script, in notebook-style cells, that creates the same architecture
with fresh weights and trains it on data the user supplies.

Two ways of writing the architecture are used:

``library``
    The model has a configuration that names an architecture the transformers
    or diffusers library implements. The code builds that class from the
    configuration, which gives the real forward pass.

``skeleton``
    Nothing but tensor names and shapes is known. The code declares every layer
    with its exact shape, so its parameters match the file one for one, but the
    forward pass cannot be read off the weights and is left to the user.

Either way the architecture cell can be checked: it is run, and the parameters
it creates are compared by name and shape with those in the file.
"""

from __future__ import annotations

import json
import keyword
import pprint
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from ..core import ModelDiveError, ModelSource
from ..core.types import TensorInfo

_NATIVE_FORMATS = ("safetensors", "pytorch")  # formats that keep the names PyTorch gives the parameters
_EMBEDDING_HINTS = ("emb", "wte", "wpe", "token_embd", "lookup")
_CHECK_SECONDS = 600


def _literal(value: Any) -> str:
    """A Python literal for a JSON value, laid out to be read."""
    return pprint.pformat(value, sort_dicts=False, width=96, compact=True)


# -- the skeleton: layers declared from tensor names and shapes ---------------------------------


class _Node:
    def __init__(self) -> None:
        self.children: dict[str, _Node] = {}
        self.tensors: dict[str, TensorInfo] = {}


def _tree(tensors: list[TensorInfo], prefix: str = "") -> _Node:
    root = _Node()
    for info in tensors:
        if prefix and not info.name.startswith(prefix):
            continue
        *path, leaf = info.name[len(prefix) :].split(".")
        node = root
        for part in path:
            node = node.children.setdefault(part, _Node())
        node.tensors[leaf] = info
    return root


def _is_integer(info: TensorInfo) -> bool:
    return info.dtype.lower().startswith(("int", "uint", "bool", "i8", "i16", "i32", "i64", "u8"))


def _layer(key: str, node: _Node) -> str | None:
    """A standard PyTorch layer whose parameters are exactly this node's tensors, if there is one."""
    if node.children:
        return None
    shapes = {name: info.shape for name, info in node.tensors.items()}
    weight, bias = shapes.get("weight"), shapes.get("bias")
    names = set(shapes)
    if weight is None or any(_is_integer(i) for n, i in node.tensors.items() if n != "num_batches_tracked"):
        return None
    has_bias = bias is not None
    if has_bias and bias != (weight[0],):
        return None
    if names <= {"weight", "bias"}:
        if len(weight) == 2:
            if not has_bias and any(hint in key.lower() for hint in _EMBEDDING_HINTS):
                return f"nn.Embedding({weight[0]}, {weight[1]})"
            return f"nn.Linear({weight[1]}, {weight[0]}, bias={has_bias})"
        if len(weight) == 1:
            return f"nn.LayerNorm({weight[0]})" if has_bias else f"Scale({weight[0]})"
        if len(weight) in (3, 4, 5):
            kernel = weight[2:] if len(set(weight[2:])) > 1 else weight[2]
            # Grouped convolutions store in/groups channels; the weight has this shape either way.
            return (
                f"nn.Conv{len(weight) - 2}d({weight[1]}, {weight[0]}, kernel_size={kernel}, bias={has_bias})"
            )
    if {"weight", "bias", "running_mean", "running_var"} <= names <= {
        "weight", "bias", "running_mean", "running_var", "num_batches_tracked"
    } and len(weight) == 1:  # fmt: skip
        return f"nn.BatchNorm1d({weight[0]})  # or BatchNorm2d/3d: the stored values are the same"
    return None


def _signature(key: str, node: _Node) -> Any:
    layer = _layer(key, node)
    if layer is not None:
        return layer
    return (
        tuple(sorted((n, i.shape, _is_integer(i)) for n, i in node.tensors.items())),
        tuple((k, _signature(k, c)) for k, c in sorted(node.children.items())),
    )


def _class_name(path: list[str], taken: set[str]) -> str:
    words = [p for p in path if not p.isdigit()][-2:] or ["block"]
    name = "".join(w[:1].upper() + w[1:] for part in words for w in re.split(r"[^0-9a-zA-Z]+", part) if w)
    name = name if name and not name[0].isdigit() else f"Block{name}"
    candidate, count = name, 2
    while candidate in taken:
        candidate, count = f"{name}{count}", count + 1
    taken.add(candidate)
    return candidate


def _assign(name: str, value: str) -> str:
    if name.isidentifier() and not keyword.iskeyword(name) and name not in ("forward", "training"):
        return f"self.{name} = {value}"
    return f"self.add_module({name!r}, {value})"


def skeleton(tensors: list[TensorInfo], prefix: str = "", root_name: str = "Model") -> str:
    """PyTorch classes declaring every parameter in ``tensors`` under its own name, with its own shape."""
    classes: dict[Any, str] = {}
    taken = {root_name}
    blocks: list[str] = []

    def build(path: list[str], node: _Node, name: str | None = None) -> str:
        """Write the class for ``node`` (once per distinct structure) and return how to construct it."""
        key = path[-1] if path else ""
        layer = _layer(key, node)
        if layer is not None:
            return layer
        signature = _signature(key, node)
        if name is None and signature in classes:
            return f"{classes[signature]}()"
        cls = name or _class_name(path, taken)
        if name is None:
            classes[signature] = cls
        lines = []
        for tensor, info in node.tensors.items():
            shape = f"{tuple(info.shape)!r}"
            if _is_integer(info):
                lines.append(f"self.register_buffer({tensor!r}, torch.zeros({shape}, dtype=torch.long))")
            elif tensor.isidentifier() and not keyword.iskeyword(tensor):
                lines.append(f"self.{tensor} = nn.Parameter(torch.empty({shape}))")
            else:
                lines.append(f"self.register_parameter({tensor!r}, nn.Parameter(torch.empty({shape})))")
        for child_key, child in node.children.items():
            numbered = sorted(child.children, key=lambda k: int(k)) if _is_list(child) else None
            if numbered is not None:
                made = [build([*path, child_key, k], child.children[k]) for k in numbered]
                if len(set(made)) == 1 and len(made) > 1:
                    value = f"nn.ModuleList({made[0]} for _ in range({len(made)}))"
                else:
                    value = "nn.ModuleList([\n" + "".join(f"            {m},\n" for m in made) + "        ])"
            else:
                value = build([*path, child_key], child)
            lines.append(_assign(child_key, value))
        body = "\n".join(f"        {line}" for line in lines) or "        pass"
        blocks.append(
            f"class {cls}(nn.Module):\n    def __init__(self):\n        super().__init__()\n{body}\n\n"
            "    def forward(self, *inputs):\n"
            '        raise NotImplementedError("How these layers are wired is not stored in the weights.")\n'
        )
        return f"{cls}()"

    build([], _tree(tensors, prefix), root_name)
    if any("Scale(" in block for block in blocks):
        blocks.insert(0, _SCALE)
    return "\n\n".join(blocks)


_SCALE = '''class Scale(nn.Module):
    """One learned number per channel, with no offset: what an RMS normalisation layer stores."""

    def __init__(self, size):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, x):
        # The usual use: scale each vector to unit root-mean-square, then multiply by the weight.
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight
'''


def _is_list(node: _Node) -> bool:
    """Children numbered 0, 1, 2, ... with nothing else: a list of blocks."""
    keys = list(node.children)
    return (
        not node.tensors
        and bool(keys)
        and all(k.isdigit() for k in keys)
        and sorted(int(k) for k in keys) == list(range(len(keys)))
    )


# -- what kind of model, and so what kind of training -------------------------------------------


def _task(config: dict[str, Any]) -> tuple[str, str]:
    """(the class to build, what it is trained to do) for a transformers configuration."""
    name = (config.get("architectures") or [""])[0]
    if not name:
        return "AutoModel", "other"
    if name.endswith(("ForCausalLM", "LMHeadModel")):
        return name, "causal"
    if name.endswith("ForMaskedLM"):
        return name, "masked"
    if name.endswith("ForConditionalGeneration"):
        # Encoder-decoders translate one text into another; the rest are language models with extra inputs.
        two_part = config.get("is_encoder_decoder") or "decoder_start_token_id" in config
        return name, "seq2seq" if two_part else "causal"
    return name, "other"


def _context(config: dict[str, Any]) -> int:
    for scope in (config, config.get("text_config") or {}):
        for key in ("max_position_embeddings", "n_positions", "n_ctx", "max_seq_len"):
            if isinstance(scope.get(key), int) and scope[key] > 0:
                return scope[key]
    return 1024


def _dtype(source: ModelSource) -> str:
    counts: dict[str, int] = {}
    for info in source.tensors:
        counts[info.dtype] = counts.get(info.dtype, 0) + info.numel
    most = max(counts, key=counts.get) if counts else "float32"
    return {"bfloat16": "bfloat16", "float16": "float16"}.get(most, "float32")


# -- the cells ----------------------------------------------------------------------------------

_SETUP = """import json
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
"""

_LIBRARY_ARCHITECTURE = '''import transformers

# The model's own configuration, as stored beside its weights.
CONFIG = {config}


def build_model():
    """The architecture, with freshly initialised weights: nothing is copied from the original."""
    config = transformers.AutoConfig.for_model(**CONFIG)
    return transformers.{cls}(config)
'''

_CREATE = """model = build_model()
print(f"{sum(p.numel() for p in model.parameters()):,} parameters to train")
model.to(device)
"""

_TOKENIZER = """from transformers import AutoTokenizer

# The vocabulary was learned from the training data as well. Reusing the original keeps token
# numbers identical; to learn it again from your data, use the alternative below instead.
tokenizer = AutoTokenizer.from_pretrained({folder!r})

# from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
# raw = Tokenizer(models.BPE(unk_token=None))
# raw.pre_tokenizer, raw.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
# raw.train([str(p) for p in DATA.rglob("*.txt")], trainers.BpeTrainer(
#     vocab_size={vocabulary}, special_tokens=["<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
# tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=raw, bos_token="<|endoftext|>", eos_token="<|endoftext|>")
"""

_TEXT_DATA = '''def documents():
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
'''

_CAUSAL_BATCH = """def batches():
    order = list(range(len(dataset)))
    random.shuffle(order)
    for at in range(0, len(order) - BATCH_SIZE + 1, BATCH_SIZE):
        ids = torch.stack([dataset[i] for i in order[at : at + BATCH_SIZE]]).to(device)
        # Next-token prediction: the labels are the text itself, shifted inside the model.
        yield {"input_ids": ids, "labels": ids}
"""

_MASKED_BATCH = """def batches():
    order = list(range(len(dataset)))
    random.shuffle(order)
    for at in range(0, len(order) - BATCH_SIZE + 1, BATCH_SIZE):
        ids = torch.stack([dataset[i] for i in order[at : at + BATCH_SIZE]]).to(device)
        # Masked-token prediction: hide 15% of the tokens and ask for them back.
        hidden = torch.rand(ids.shape, device=device) < 0.15
        labels = ids.masked_fill(~hidden, -100)
        yield {"input_ids": ids.masked_fill(hidden, tokenizer.mask_token_id), "labels": labels}
"""

_OTHER_BATCH = '''def batches():
    """Yield dictionaries of tensors to pass to the model, one per training step.

    What goes in them depends on what this model is for, which a weights file does not say:
    load your data here and include whatever target the loss below needs.
    """
    raise NotImplementedError("Load your data here.")
'''

_SEQ2SEQ_DATA = '''def pairs():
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
'''

_TRAIN = '''decayed = [p for p in model.parameters() if p.ndim >= 2]      # matrices
plain = [p for p in model.parameters() if p.ndim < 2]         # biases and normalisation weights
optimizer = torch.optim.AdamW(
    [{{"params": decayed, "weight_decay": WEIGHT_DECAY}}, {{"params": plain, "weight_decay": 0.0}}],
    lr=LEARNING_RATE, betas=(0.9, 0.95),
)
total_steps = max(EPOCHS * len(dataset) // (BATCH_SIZE * ACCUMULATE), 1)


def learning_rate(step):
    """Rise in a straight line for WARMUP_STEPS, then fall along a cosine to a tenth."""
    if step < WARMUP_STEPS:
        return LEARNING_RATE * (step + 1) / WARMUP_STEPS
    done = (step - WARMUP_STEPS) / max(total_steps - WARMUP_STEPS, 1)
    return LEARNING_RATE * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(done, 1.0))))


model.train()
step = 0
for epoch in range(EPOCHS):
    for count, batch in enumerate(batches(), start=1):
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = {loss}
        (loss / ACCUMULATE).backward()
        if count % ACCUMULATE == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                print(f"epoch {{epoch + 1}}  step {{step:,}} of {{total_steps:,}}  loss {{loss.item():.4f}}")
'''

_LIBRARY_SAVE = """model.eval()
model.to(torch.{dtype})  # the original is stored as {dtype}
model.save_pretrained(OUT, safe_serialization=True)
{tokenizer}print(f"Saved to {{OUT}}: open that folder in ModelDive and compare it with the original.")
"""

_SKELETON_ARCHITECTURE = '''import torch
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
'''

_SKELETON_SAVE = """from safetensors.torch import save_file

OUT.mkdir(parents=True, exist_ok=True)
save_file({{name: value.to(torch.{dtype}) if value.is_floating_point() else value
           for name, value in model.state_dict().items()}}, OUT / "model.safetensors")
print(f"Saved to {{OUT}}: open that file in ModelDive and compare it with the original.")
"""

_COMPARE = """from safetensors import safe_open

# Same tensors, same shapes as the original? (The values differ unless the whole recipe was the same.)
mine = {{name: tuple(value.shape) for name, value in model.state_dict().items()}}
theirs = {{}}
for file in {files!r}:
    with safe_open(file, framework="pt") as original:
        theirs.update({{name: tuple(original.get_slice(name).get_shape()) for name in original.keys()}})
print("missing from this model:", sorted(set(theirs) - set(mine))[:10])
print("different shapes:", sorted(n for n in set(mine) & set(theirs) if mine[n] != theirs[n])[:10])
"""


def _cell(cell_id: str, title: str, explain: str, code: str) -> dict[str, str]:
    return {"id": cell_id, "title": title, "explain": explain, "code": code.rstrip() + "\n"}


def _name(source: ModelSource) -> str:
    return source.path.stem if source.path.is_file() else source.path.name


def _weight_files(source: ModelSource) -> list[str]:
    if source.path.is_file():
        return [str(source.path)] if source.path.suffix == ".safetensors" else []
    return [str(p) for p in sorted(source.path.glob("*.safetensors"))]


def _has_tokenizer(folder: Path) -> bool:
    return any(
        (folder / n).is_file() for n in ("tokenizer.json", "tokenizer.model", "vocab.json", "vocab.txt")
    )


def _library_cells(source: ModelSource) -> list[dict[str, str]]:
    config = {k: v for k, v in source.config.items() if k not in ("_name_or_path", "transformers_version")}
    cls, task = _task(config)
    limit = _context(config)
    text = task in ("causal", "masked", "seq2seq")
    cells = [
        _cell(
            "setup",
            "1. Settings",
            "Where your data is, where the result goes, and the training recipe. The recipe is a starting "
            "point: a weights file does not record how it was trained.",
            _SETUP.format(name=_name(source), context=min(limit, 1024), limit=limit),
        ),
        _cell(
            "architecture",
            "2. The architecture",
            f"Builds {cls} from the model's own configuration, with new random weights. This is the cell "
            "ModelDive can check against the file.",
            _LIBRARY_ARCHITECTURE.format(config=_literal(config), cls=cls),
        ),
        _cell(
            "create",
            "3. Create the model",
            "An untrained copy of the architecture, moved to your hardware.",
            _CREATE,
        ),
    ]
    if text:
        vocabulary = next(
            (s["vocab_size"] for s in (config, config.get("text_config") or {}) if "vocab_size" in s), 32000
        )
        cells.append(
            _cell(
                "tokenizer",
                "4. The tokenizer",
                "Turns text into the token numbers the model reads."
                + (
                    ""
                    if _has_tokenizer(source.folder)
                    else " This folder has no tokenizer files, so point it at one."
                ),
                _TOKENIZER.format(folder=str(source.folder), vocabulary=vocabulary),
            )
        )
    if task == "seq2seq":
        data = _SEQ2SEQ_DATA
        explain = "Reads pairs of input and output text and turns them into batches."
    elif text:
        data = _TEXT_DATA + "\n\n" + (_MASKED_BATCH if task == "masked" else _CAUSAL_BATCH)
        explain = "Reads your text, turns it into tokens, and cuts it into training examples."
    else:
        data = "dataset = []  # your examples\n\n\n" + _OTHER_BATCH
        explain = (
            "What this model is trained on depends on its purpose, which the file does not state, so this "
            "cell is yours to fill in."
        )
    cells.append(_cell("data", f"{len(cells) + 1}. The data", explain, data))
    cells.append(
        _cell(
            "train",
            f"{len(cells) + 1}. Train",
            "The standard loop: predict, measure the error, adjust the weights; with warm-up, a falling "
            "learning rate and gradient clipping.",
            _TRAIN.format(loss="model(**batch).loss"),
        )
    )
    cells.append(
        _cell(
            "save",
            f"{len(cells) + 1}. Save",
            "Writes the trained model in the same layout as the original.",
            _LIBRARY_SAVE.format(
                dtype=_dtype(source), tokenizer="tokenizer.save_pretrained(OUT)\n" if text else ""
            ),
        )
    )
    files = _weight_files(source)
    if files:
        cells.append(
            _cell(
                "compare",
                f"{len(cells) + 1}. Compare with the original",
                "Confirms the result has the same tensors with the same shapes as the original file.",
                _COMPARE.format(files=files),
            )
        )
    return cells


def _skeleton_cells(source: ModelSource) -> list[dict[str, str]]:
    classes = skeleton(source.tensors)
    architecture = _SKELETON_ARCHITECTURE.format(classes=classes, root="Model")
    cells = [
        _cell(
            "setup",
            "1. Settings",
            "Where your data is, where the result goes, and the training recipe. The recipe is a starting "
            "point: a weights file does not record how it was trained.",
            _SETUP.format(name=_name(source), context=1024, limit=1024),
        ),
        _cell(
            "architecture",
            "2. The layers",
            "Every layer in the file, declared with its exact name and shape. How the layers are connected "
            "(the forward pass) is not stored in weights, so each forward method is left for you to write.",
            architecture,
        ),
        _cell(
            "create", "3. Create the model", "An untrained copy of the layers, moved to your hardware.", _CREATE
        ),
        _cell(
            "data",
            "4. The data",
            "What this model is trained on depends on its purpose, which the file does not state, so this "
            "cell is yours to fill in.",
            "dataset = []  # your examples\n\n\n" + _OTHER_BATCH,
        ),
        _cell(
            "train",
            "5. Train",
            "The standard loop. It needs the forward methods above and a loss that suits the task.",
            _TRAIN.format(loss='model(batch["inputs"]).sub(batch["targets"]).pow(2).mean()  # replace with your loss'),
        ),
        _cell("save", "6. Save", "Writes the trained weights under the original names.", _SKELETON_SAVE.format(dtype=_dtype(source))),
    ]  # fmt: skip
    files = _weight_files(source)
    if files:
        cells.append(
            _cell(
                "compare",
                "7. Compare with the original",
                "Confirms the result has the same tensors with the same shapes as the original file.",
                _COMPARE.format(files=files),
            )
        )
    return cells


def _approach(source: ModelSource) -> str:
    config = source.config
    native = all(part in _NATIVE_FORMATS for part in source.format.split("+"))
    if (
        isinstance(config.get("model_type"), str)
        and "components" not in config
        # A diffusers part may carry a "model_type" of its own that means something else entirely.
        and "_class_name" not in config
        and (native or source.format == "mlx")
    ):
        return "library"
    return "skeleton"


def generate(source: ModelSource) -> dict[str, Any]:
    """The cells that rebuild ``source``, and what can and cannot be promised about them."""
    if not source.tensors:
        raise ModelDiveError("This model has no tensors to write code for.")
    approach = _approach(source)
    cells = _library_cells(source) if approach == "library" else _skeleton_cells(source)
    cls, task = _task(source.config) if approach == "library" else ("Model", "other")
    notes = [
        "Run on the same data with the same recipe, this code trains a model with this architecture. It "
        "does not copy anything from the original weights.",
        "The exact numbers in the original also depend on things no weights file records: the learning "
        "rate and schedule, the batch size, the order of the data, the random seed and the hardware. "
        "Without those the result is a model of the same kind and shape, not the same numbers.",
    ]
    if approach == "skeleton":
        reason = (
            "This is a pipeline of several models"
            if "components" in source.config
            else "This is part of an image or video generator, which the transformers library does not build"
            if "_class_name" in source.config
            else "No configuration naming a known architecture came with these weights"
        )
        notes.insert(
            0,
            f"{reason}, so the layers are declared from the tensor names and shapes alone. Their names and "
            "shapes are exact; how data flows through them is not stored in a weights file and is left for "
            "you to write.",
        )
    elif task == "other":
        notes.append(
            "What this model is trained to do is not stated in its files, so the data cell is left to you."
        )
    return {
        "approach": approach,
        "class": cls,
        "task": task,
        "checkable": approach == "skeleton" or all(p in _NATIVE_FORMATS for p in source.format.split("+")),
        "cells": cells,
        "notes": notes,
        "filename": re.sub(r"[^0-9A-Za-z._-]+", "-", _name(source)).strip("-") or "model",
    }


# -- checking the architecture cell against the file --------------------------------------------

_HARNESS = """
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
"""


def check(source: ModelSource) -> dict[str, Any]:
    """Run the architecture cell and compare the parameters it creates with those in the file."""
    generated = generate(source)
    if not generated["checkable"]:
        raise ModelDiveError(
            f"This model is stored as {source.format}, which renames and repacks its tensors, so they cannot "
            "be compared one for one with what PyTorch creates."
        )
    code = next(c["code"] for c in generated["cells"] if c["id"] == "architecture")
    with tempfile.TemporaryDirectory(prefix="modeldive-code-") as folder:
        script = Path(folder) / "architecture.py"
        script.write_text(code + _HARNESS, encoding="utf-8")
        try:
            run = subprocess.run(
                [sys.executable, str(script)],
                capture_output=True,
                text=True,
                timeout=_CHECK_SECONDS,
                cwd=folder,
            )
        except subprocess.TimeoutExpired:
            raise ModelDiveError("Building the architecture took too long to check.") from None
    marker = next((line for line in run.stdout.splitlines() if line.startswith("MODELDIVE-CHECK")), None)
    if run.returncode != 0 or marker is None:
        error = (run.stderr.strip().splitlines() or ["no output"])[-1]
        if "No module named" in error:
            error += ". Install it with: pip install 'modeldive[runtime]'"
        raise ModelDiveError(f"The architecture code did not run: {error}")
    built = json.loads(marker[len("MODELDIVE-CHECK") :])
    mine: dict[str, list[int]] = built["tensors"]
    theirs = {info.name: list(info.shape) for info in source.tensors}
    # A tied weight is one tensor with two names; the file may have kept either of them.
    for alias, kept in built["tied"].items():
        if alias in theirs and kept in mine and kept not in theirs:
            mine[alias] = mine.pop(kept)
    tied = set(built["tied"])
    missing = sorted(set(theirs) - set(mine) - tied)
    extra = sorted(set(mine) - set(theirs))
    different = sorted(n for n in set(mine) & set(theirs) if mine[n] != theirs[n])
    matched = len(set(mine) & set(theirs)) - len(different)
    exact = not (missing or extra or different)
    same_size = sum(_product(v) for v in mine.values()) == sum(_product(v) for v in theirs.values())
    return {
        # exact: every tensor matches by name and shape. renamed: the same number of parameters, but
        # this version of the library keeps some of them under other names (it converts on loading).
        # subset: everything the code creates is in the file, which also holds tensors the library
        # does not create (weights it leaves unused).
        "verdict": "exact"
        if exact
        else "renamed"
        if same_size and not different
        else "subset"
        if not (extra or different)
        else "different",
        "exact": exact,
        "matched": matched,
        "in_file": len(theirs),
        "in_code": len(mine),
        "parameters": sum(_product(shape) for shape in mine.values()),
        "file_parameters": sum(_product(shape) for shape in theirs.values()),
        # In the file but not created by the code, and the other way round.
        "missing": missing[:50],
        "extra": extra[:50],
        "different": [{"name": n, "file": theirs[n], "code": mine[n]} for n in different[:50]],
        "counts": {"missing": len(missing), "extra": len(extra), "different": len(different)},
    }


def _product(shape: list[int]) -> int:
    total = 1
    for size in shape:
        total *= size
    return total
