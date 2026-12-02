"""Names and reference text shared by the engines that can look inside a model."""

from __future__ import annotations

import numpy as np

ATTENTION_WORDS = ("attn", "attention")
FEED_FORWARD_WORDS = ("mlp", "ffn", "feed_forward", "feedforward", "ff")
OUTPUT_PROJECTION_NAMES = ("o_proj", "c_proj", "out_proj", "out_lin", "dense")

# Plain, varied text used to measure what a part of the model normally outputs
# and how large its activations normally are.
REFERENCE_TEXT = (
    "The weather in the mountains changed quickly during the afternoon.",
    "She opened the old book and began to read the first chapter aloud.",
    "Scientists measured the temperature of the water every hour for a week.",
    "After dinner, the children played a game in the garden until it was dark.",
    "The company announced that its new product would be available next month.",
    "He walked along the river, thinking about what his friend had said.",
    "To make the bread, mix the flour, water, salt and yeast in a large bowl.",
    "The train from the city arrives at the small station twice a day.",
)


def with_start(ids: list[int], tokenizer) -> list[int]:
    """Put the start-of-text token in front of the text, when the model has one and it is not there yet.

    Models that have such a token saw it at the head of everything they were
    trained on. Many tokenizers leave it to the chat template to add, so plain
    text arrives without it, and the model then behaves oddly: Gemma and LFM2,
    for example, just repeat the prompt.
    """
    start = getattr(tokenizer, "bos_token_id", None)
    if not isinstance(start, int) or (ids and ids[0] == start):
        return ids
    return [start, *ids]


# The whole-text view is built for texts up to this many tokens; beyond it the picture is unreadable anyway.
FLOW_TOKENS = 96
_FLOW_EDGES = 3  # strongest sources kept for each token in each layer
_FLOW_WEIGHT = 0.08  # attention below this is left out


def flow(attention: list[np.ndarray | None], states: list[np.ndarray]) -> dict[str, list]:
    """What moves where while the model reads a text, in a form small enough to draw.

    ``attention`` has, for every layer, a tokens x tokens matrix (row: the token
    reading, column: the token read from) averaged over heads, or ``None`` for a
    layer without attention. ``states`` has every token's vector before the first
    layer and after each one.

    Returns ``edges``, per layer the strongest [reader, source, weight] links, and
    ``change``, per layer how much it altered each token's vector relative to
    the vector's size.
    """
    edges = []
    for matrix in attention:
        links: list[list[float]] = []
        if matrix is not None:
            for reader, row in enumerate(np.asarray(matrix, dtype=np.float64)):
                for source in np.argsort(row)[::-1][:_FLOW_EDGES]:
                    if row[source] >= _FLOW_WEIGHT:
                        links.append([reader, int(source), round(float(row[source]), 3)])
        edges.append(links)
    change = []
    for before, after in zip(states, states[1:]):
        before, after = np.asarray(before, dtype=np.float64), np.asarray(after, dtype=np.float64)
        size = np.linalg.norm(before, axis=-1)
        moved = np.linalg.norm(after - before, axis=-1) / np.where(size > 0, size, 1.0)
        change.append(np.round(moved, 3).tolist())
    return {"edges": edges, "change": change}
