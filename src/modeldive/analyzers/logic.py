"""How data becomes this model, step by step, in terms of this model's own numbers.

The Code tab gives the program; this explains what the program does. Each step
says what happens, names the part of this model it happens in, and points to
the code cell that performs it and to the tabs where the result can be seen.
"""

from __future__ import annotations

from typing import Any

from ..core import ModelSource, modality
from . import codegen, experts
from .anatomy import _dimensions

_EMBEDDING_HINTS = ("embed_tokens", "wte", "token_embd", "word_embeddings", "tok_embeddings", "embed")
_HEAD_HINTS = ("lm_head", "output.weight", "embed_out", "decoder.weight")
_DIFFUSION_PARTS = {
    "text_encoder": "reads your prompt and turns it into vectors the generator can follow",
    "tokenizer": "splits the prompt into tokens for the text encoder",
    "transformer": "the generator itself: it removes noise from the picture, a little at each step",
    "unet": "the generator itself: it removes noise from the picture, a little at each step",
    "vae": "squeezes pictures into a small grid of numbers (latents) and turns latents back into pictures",
    "scheduler": "decides how much noise is removed at each step; it has no weights",
    "image_encoder": "reads a reference image and turns it into vectors the generator can follow",
}


def _number(value: int) -> str:
    return f"{value:,}"


def _table(source: ModelSource, hints: tuple[str, ...], rows: int | None) -> Any:
    """The largest matrix whose name carries one of the hints, such as the token embedding table."""
    found = [
        t
        for t in source.tensors
        if len(t.shape) == 2 and any(h in t.name.lower() for h in hints) and (rows is None or rows in t.shape)
    ]
    return max(found, key=lambda t: t.numel, default=None)


def _step(title: str, text: str, **more: Any) -> dict[str, Any]:
    return {
        "title": title,
        "text": text,
        "facts": more.get("facts") or [],
        "cell": more.get("cell"),
        "links": more.get("links") or [],
        "knowledge": more.get("knowledge") or [],
    }


def _link(tab: str, label: str, tensor: str | None = None) -> dict[str, Any]:
    return {"tab": tab, "label": label, "tensor": tensor}


def _language_steps(source: ModelSource, cells: set[str], kind: dict[str, Any]) -> list[dict[str, Any]]:
    dims = _dimensions(source.config, source.metadata)
    total = sum(t.numel for t in source.tensors)
    vocabulary, width, layers, heads = dims["vocabulary"], dims["width"], dims["layers"], dims["heads"]
    embedding = _table(source, _EMBEDDING_HINTS, vocabulary if isinstance(vocabulary, int) else None)
    head = _table(source, _HEAD_HINTS, vocabulary if isinstance(vocabulary, int) else None)
    moe = experts.find(source)
    tokens = source.tokens()

    def cell(name: str) -> str | None:
        return name if name in cells else None

    steps = [
        _step(
            "Text is cut into tokens",
            "The model never sees letters. A tokenizer cuts every text into pieces it knows, tokens, and "
            "replaces each with its number. "
            + (
                f"This model knows {_number(vocabulary)} tokens."
                if isinstance(vocabulary, int)
                else "The size of the vocabulary is fixed before training starts."
            )
            + " The training data becomes one very long list of these numbers, cut into examples of a fixed length.",
            facts=[
                {
                    "label": "Vocabulary",
                    "value": _number(vocabulary) if isinstance(vocabulary, int) else "unknown",
                },
                {
                    "label": "Longest text it can read",
                    "value": f"{_number(dims['context'])} tokens"
                    if isinstance(dims["context"], int)
                    else "unknown",
                },
                {
                    "label": "Token names readable here",
                    "value": "yes" if tokens else "no (tokenizer missing)",
                },
            ],
            cell=cell("tokenizer") or cell("data"),
            links=[_link("live", "See your own text as tokens")],
            knowledge=["concept.tokens", "concept.vocabulary", "technique.subword_tokenizer"],
        ),
        _step(
            "Each token becomes a vector",
            "A table holds one row of numbers for every token. Reading a token means looking up its row"
            + (f", {_number(width)} numbers long" if isinstance(width, int) else "")
            + ". Before training these rows are random; training moves them until tokens used alike sit "
            "close together. This table is the first thing in the file that the data shapes.",
            facts=(
                [
                    {"label": "The table", "value": embedding.name},
                    {"label": "Its shape", "value": " × ".join(_number(s) for s in embedding.shape)},
                    {"label": "Share of all parameters", "value": f"{embedding.numel / total:.1%}"},
                ]
                if embedding is not None
                else []
            ),
            cell=cell("architecture"),
            links=(
                [
                    _link("weights", "Open the table and its embedding space", embedding.name),
                    _link("map", "See how large it is beside the rest"),
                ]
                if embedding is not None
                else []
            ),
            knowledge=["concept.tensor", "concept.row_meaning"],
        ),
    ]

    mixing = (
        f"attention, where each token reads from earlier tokens through {heads} heads at once"
        if isinstance(heads, int)
        else "attention, where each token reads from earlier tokens"
    )
    if moe["is_moe"]:
        thinking = (
            f"a set of {moe['experts']} feed-forward experts, of which a small router picks "
            f"{moe['top_k'] or 'a few'} for each token"
        )
    else:
        thinking = "a feed-forward block that reworks each token's vector on its own"
    steps.append(
        _step(
            "The vectors pass up through the layers",
            (
                f"The model is a stack of {layers} layers. "
                if isinstance(layers, int)
                else "The model is a stack of layers. "
            )
            + f"Each one does two things: {mixing}, and {thinking}. Every layer adds its result to the "
            "vector it was given, so the vector that leaves the top carries everything the layers worked out. "
            "Almost all of the model's parameters are in these layers.",
            facts=[
                {"label": "Layers", "value": _number(layers) if isinstance(layers, int) else "unknown"},
                {
                    "label": "Attention heads per layer",
                    "value": _number(heads) if isinstance(heads, int) else "unknown",
                },
                {
                    "label": "Feed-forward width",
                    "value": _number(dims["feed_forward"])
                    if isinstance(dims["feed_forward"], int)
                    else "unknown",
                },
                *(
                    [
                        {
                            "label": "Experts per layer",
                            "value": f"{moe['experts']}, {moe['top_k'] or '?'} used per token",
                        }
                    ]
                    if moe["is_moe"]
                    else []
                ),
            ],
            cell=cell("architecture"),
            links=[
                _link("architecture", "The design and the papers behind each technique"),
                _link("map", "Every layer's weights at once"),
                *([_link("experts", "Compare the experts")] if moe["is_moe"] else []),
                _link("live", "Watch a text pass through the layers in 3D"),
            ],
            knowledge=[
                "technique.self_attention",
                "technique.residual",
                *(["technique.moe", "concept.router"] if moe["is_moe"] else []),
            ],
        )
    )
    tied = head is None
    steps.append(
        _step(
            "The top vector becomes a prediction",
            "The vector at the top of the stack is compared with every token in the vocabulary, giving each "
            "a score; the scores become probabilities for what comes next. "
            + (
                "This model reuses the embedding table for that comparison, so no separate output layer is stored."
                if tied
                else "A separate output layer holds one row per token for that comparison."
            ),
            facts=[
                {"label": "Output layer", "value": "shared with the embedding table" if tied else head.name}
            ],
            cell=cell("architecture"),
            links=[
                _link("live", "See the probabilities for the next token, and how each layer builds them"),
                *([] if tied else [_link("weights", "Open the output layer", head.name)]),
            ],
            knowledge=[
                "concept.next_token",
                "concept.logit_lens",
                *(["technique.tied_embeddings"] if tied else []),
            ],
        )
    )
    steps += _training_steps(source, cells, total, "the token that really came next in the data")
    return steps


def _training_steps(source: ModelSource, cells: set[str], total: int, target: str) -> list[dict[str, Any]]:
    def cell(name: str) -> str | None:
        return name if name in cells else None

    size = sum(t.nbytes for t in source.tensors)
    dtypes = sorted({t.dtype for t in source.tensors})
    return [
        _step(
            "The prediction is scored against the data",
            f"This is where the data does its work. For every position, the model's output is compared with "
            f"{target}. The result is one number, the loss: small when the model was right and confident, "
            "large when it was wrong. Nothing else tells the model what to learn; whatever it ends up "
            "knowing, it learned because it lowered this number.",
            cell=cell("train"),
            knowledge=["concept.next_token"],
        ),
        _step(
            "Every weight is nudged to do better",
            f"From the loss, the code works out for each of the {_number(total)} parameters whether raising or "
            "lowering it slightly would have made the loss smaller, and moves each a tiny step that way. "
            "One such step changes almost nothing. The model is the sum of a very large number of them, over "
            "all of the data, and often over it several times.",
            facts=[{"label": "Parameters adjusted at every step", "value": _number(total)}],
            cell=cell("train"),
            links=[
                _link("health", "What training left behind: the scale and spread of every layer"),
                _link("weights", "Open any tensor to see its values and spectrum"),
            ],
            knowledge=["concept.distribution", "concept.spectrum"],
        ),
        _step(
            "The weights are written to a file",
            "When training stops, the parameters are saved under the names the code gave them. That file is "
            "what you opened here: no data and no code, only the numbers the steps above arrived at. This is "
            "also why the recipe cannot be read back from it: the file is the result, not the record.",
            facts=[
                {"label": "Tensors in this model", "value": _number(len(source.tensors))},
                {"label": "Stored as", "value": ", ".join(dtypes[:4])},
                {"label": "Size", "value": f"{size / 1e9:.2f} GB"},
            ],
            cell=cell("save"),
            links=[
                _link("overview", "What is in the file"),
                _link("code", "The code that performs these steps"),
            ],
            knowledge=["concept.dtype", "format.safetensors", "concept.quantization"],
        ),
    ]


def _pipeline_steps(source: ModelSource, cells: set[str]) -> list[dict[str, Any]]:
    total = sum(t.numel for t in source.tensors)
    components = source.config.get("components") or {}
    index = source.config.get("model_index") or {}
    names = [k for k in (list(components) or list(index)) if not k.startswith("_")]
    sizes = {name: sum(t.numel for t in source.tensors if t.name.startswith(f"{name}/")) for name in names}
    parts = [
        {"label": name, "value": (_DIFFUSION_PARTS.get(name.rstrip("_23"), "a part of the pipeline"))
         + (f" ({sizes[name] / total:.0%} of the parameters)" if sizes.get(name) else "")}
        for name in names
    ]  # fmt: skip
    generator = next((n for n in ("transformer", "unet") if sizes.get(n)), None) or source.config.get(
        "_class_name"
    )
    alone = not names
    return [
        _step(
            "One part of a larger pipeline" if alone else "Several models work together",
            (
                "An image or video generator is not one network but a pipeline: separate models, each trained "
                "for its own job, run one after another. What you opened is one of them. "
                if alone
                else "This is not one network but a pipeline: separate models, each trained for its own job, "
                "run one after another. "
            )
            + "They are usually trained separately too, and often only the generator is trained for a new "
            "pipeline while the others are reused.",
            facts=parts,
            links=[
                _link("overview", "The parts and their sizes"),
                _link("architecture", "The design and its papers"),
            ],
            knowledge=["technique.latent_diffusion", "technique.vae"],
        ),
        _step(
            "Pictures are squeezed into latents",
            "Training on raw pixels would be far too costly. A separate model, the VAE, first squeezes each "
            "picture (or each frame) into a small grid of numbers called latents, and can turn latents back "
            "into pictures. Everything the generator learns, it learns about latents.",
            knowledge=["technique.vae", "technique.latent_diffusion"],
        ),
        _step(
            "Noise is added, and the generator learns to remove it",
            "For every training picture, the code picks a random amount of noise and mixes it into the "
            "latents. The generator is shown the noisy latents, the amount of noise and the caption, and "
            "must say what the noise was. Having learned to undo a little noise at every strength, it can "
            "start from pure noise and work its way to a picture that fits a prompt.",
            facts=[{"label": "The generator", "value": generator or "not identified"}],
            cell="architecture" if "architecture" in cells else None,
            links=[_link("map", "The generator's layers at once"), _link("weights", "Browse its tensors")],
            knowledge=["technique.diffusion_transformer", "technique.unet", "technique.cross_attention"],
        ),
        *_training_steps(source, cells, total, "the noise that was actually added"),
    ]


def _generic_steps(source: ModelSource, cells: set[str]) -> list[dict[str, Any]]:
    total = sum(t.numel for t in source.tensors)
    largest = max(source.tensors, key=lambda t: t.numel)
    return [
        _step(
            "Data goes in as numbers",
            "Whatever the model works on, it reaches the model as arrays of numbers. This file does not say "
            "what its inputs are, so that part cannot be described here.",
            cell="data" if "data" in cells else None,
            links=[_link("overview", "What the file does say about itself")],
            knowledge=["concept.tensor", "concept.model_kind"],
        ),
        _step(
            "The numbers pass through the layers",
            "Each layer multiplies its input by its weights and passes the result on. The layers and their "
            "shapes are all in the file; how they are connected is not, because a weights file stores the "
            "numbers but not the program that uses them.",
            facts=[
                {"label": "Tensors", "value": _number(len(source.tensors))},
                {
                    "label": "Largest",
                    "value": f"{largest.name} ({' × '.join(_number(s) for s in largest.shape)})",
                },
            ],
            cell="architecture" if "architecture" in cells else None,
            links=[
                _link("weights", "Browse every tensor"),
                _link("map", "All of them at once"),
                _link("graph", "The graph, if the format stores one"),
            ],
            knowledge=["concept.module_breakdown"],
        ),
        *_training_steps(source, cells, total, "the answer the data says is right"),
    ]


def explain(source: ModelSource) -> dict[str, Any]:
    """The steps from data to this model, with this model's own numbers and where to look further."""
    generated = codegen.generate(source)
    cells = {c["id"] for c in generated["cells"]}
    titles = {c["id"]: c["title"] for c in generated["cells"]}
    kind = modality.detect(source)
    config = source.config
    if "components" in config or "model_index" in config or "_class_name" in config:
        shape, steps = "pipeline", _pipeline_steps(source, cells)
    elif _dimensions(config, source.metadata)["vocabulary"] is not None:
        shape, steps = "language", _language_steps(source, cells, kind)
    else:
        shape, steps = "other", _generic_steps(source, cells)
    for step in steps:
        step["cell_title"] = titles.get(step["cell"]) if step["cell"] else None
    summary = {
        "language": "Text is turned into numbers, the numbers pass through the layers, the model guesses the next "
        "token, and every weight is nudged whenever the guess is wrong. Repeated over the whole of the data, "
        "that is all of it.",
        "pipeline": "Pictures are squeezed into latents, noise is mixed in, and the generator is nudged whenever it "
        "misjudges that noise. Repeated over the whole of the data, that is all of it.",
        "other": "Data goes in as numbers, passes through the layers, and every weight is nudged whenever the "
        "output is wrong. Repeated over the whole of the data, that is all of it.",
    }[shape]
    return {"shape": shape, "summary": summary, "steps": steps, "approach": generated["approach"]}
