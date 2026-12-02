"""Architecture adapters: declared mappings from tensor names to roles, checked against real shapes.

An adapter is data and shape checks. It imports no model code and builds no
network. Where a checkpoint does something the adapter does not describe, the
feature is listed as unsupported and the analyses that depend on it decline.

Conventions, used everywhere: vectors are columns, and a stored ``Linear``
weight has shape [outputs, inputs], so ``y = W x``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .io import TensorStore
from .numerics import Budget, Stored, WeightOperator
from .safety import LabError

# The reference implementations each mapping was checked against: release, file and content hash.
LLAMA_REFERENCE = "transformers 5.19.0, models/llama/modeling_llama.py, sha256 affc6a4ab36b562a"
_RELEASE = "transformers 5.19.0"

# Declarative descriptions of dense-decoder families. Each entry was written by reading the attention
# forward pass of the reference file named in it, and says which linear circuits that pass allows:
# a normalization or gate between two weight matrices blocks the product that would cross it.
SPECS: dict[str, dict[str, Any]] = {
    "llama": {
        "adapter": "llama_dense_decoder", "reference": LLAMA_REFERENCE, "prefix": "model.layers.{layer}.self_attn.",
        "output": "o_proj", "embedding": "model.embed_tokens.weight", "config_scope": None, "rope": True,
        "barriers": ["RMS normalization before every attention and feed-forward block", "attention pattern (softmax over positions)",
                     "contextual residual states from earlier layers", "gated feed-forward blocks", "final normalization before the unembedding"],
    },
    "lfm2_moe": {
        "adapter": "lfm2_moe_decoder", "reference": f"{_RELEASE}, models/lfm2_moe/modeling_lfm2_moe.py, sha256 5dc14133903ba7a0",
        "prefix": "model.layers.{layer}.self_attn.", "output": "out_proj", "embedding": "model.embed_tokens.weight",
        "config_scope": None, "attention_layer_type": "full_attention",
        "qk_blocker": "queries and keys pass through a layer normalization (q_layernorm, k_layernorm) before they are matched, "
        "so W_Q^T W_K is not the matching function",
        "barriers": ["normalization before every block", "attention pattern (softmax over positions)", "convolution layers between the attention layers",
                     "mixture-of-experts feed-forward blocks and their routers", "contextual residual states from earlier layers",
                     "final normalization before the unembedding"],
    },
    "gemma4": {
        "adapter": "gemma4_text_decoder", "reference": f"{_RELEASE}, models/gemma4/modeling_gemma4.py, sha256 edc123ab83fbb255",
        "prefix": "model.language_model.layers.{layer}.self_attn.", "output": "o_proj",
        "embedding": "model.language_model.embed_tokens.weight", "config_scope": "text_config",
        # Global-attention layers use a larger head and their own key/value sharing; only the sliding layers are mapped.
        "attention_layer_type": "sliding_attention", "skip_layers_missing_tensors": True,
        "qk_blocker": "queries and keys are RMS-normalized (q_norm, k_norm) before they are matched",
        "ov_blocker": "values are RMS-normalized (v_norm, no stored weight) between W_V and W_O, so W_O W_V is not the map the head applies",
        "barriers": ["normalization of queries, keys and values inside every head", "attention pattern", "everything else in the layer"],
    },
    "qwen3_5": {
        "adapter": "qwen3_5_text_decoder", "reference": f"{_RELEASE}, models/qwen3_5/modeling_qwen3_5.py, sha256 aac2a1bcca88829a",
        "prefix": "model.language_model.layers.{layer}.self_attn.", "output": "o_proj",
        "embedding": "model.language_model.embed_tokens.weight", "config_scope": "text_config",
        "attention_layer_type": "full_attention", "query_rows_per_head": 2,
        "qk_blocker": "queries and keys are normalized (q_norm, k_norm) before they are matched",
        "ov_blocker": "the attention output is multiplied by a sigmoid gate computed from the input before W_O, so W_O W_V is not the map the head applies",
        "barriers": ["normalization of queries and keys", "an input-dependent gate on every head's output", "linear-attention layers between the attention layers"],
    },
    "muse_glimmer": {
        "adapter": "muse_glimmer_text_decoder", "reference": f"{_RELEASE}, models/muse_glimmer/modeling_muse_glimmer.py, sha256 2dd688c837bb0ec1",
        "prefix": "model.language_model.layers.{layer}.self_attn.", "output": "o_proj",
        "embedding": "model.language_model.embed_tokens.weight", "config_scope": "text_config",
        "qk_blocker": "queries and keys are normalized (qk_norm) and rescaled before they are matched",
        "ov_blocker": "the attention output is multiplied by a sigmoid gate (gate_proj of the input) before W_O",
        "barriers": ["normalization of queries and keys", "an input-dependent gate on every head's output"],
    },
    "gpt_oss": {
        "adapter": "gpt_oss_decoder", "reference": f"{_RELEASE}, models/gpt_oss/modeling_gpt_oss.py, sha256 5813a1eab9077ca0",
        "prefix": "model.layers.{layer}.self_attn.", "output": "o_proj", "embedding": "model.embed_tokens.weight", "config_scope": None,
        "qk_blocker": "every head has a learned attention sink competing with the keys, and the projections have biases",
        "barriers": ["attention sinks", "biases on every projection", "mixture-of-experts feed-forward blocks"],
    },
}  # fmt: skip
SPECS["gemma4_unified"] = {**SPECS["gemma4"], "adapter": "gemma4_unified_text_decoder",
                           "reference": f"{_RELEASE}, models/gemma4_unified/modeling_gemma4_unified.py, sha256 93c425e0ccbb4cea (same attention layout as gemma4; that file was read, this one was matched by shape)"}  # fmt: skip

SUPPORT = [
    {"adapter": "generic", "status": "implemented, tested", "covers": "any safetensors checkpoint: inventory, statistics, spectra, checkpoint differences"},
    {"adapter": "attention_only_reference", "status": "implemented, tested", "covers": "the constructed attention-only format used by the fixtures: exact QK, OV and token paths"},
    {"adapter": "llama_dense_decoder", "status": "implemented, tested on fixtures and SmolLM2-135M", "covers": "QK, OV, rotary offsets, token-path proxy, composition, paths, induction template"},
    {"adapter": "lfm2_moe_decoder", "status": "implemented, tested on a fixture and LFM2.5-8B-A1B", "covers": "OV, token-path proxy, OV-to-OV composition and paths, in the attention layers. QK is declined: queries and keys are normalized"},
    {"adapter": "gemma4_text_decoder, gemma4_unified_text_decoder", "status": "implemented, shape-verified on real checkpoints", "covers": "head layout only. QK and OV are both declined: queries, keys and values are normalized inside the head"},
    {"adapter": "qwen3_5_text_decoder, muse_glimmer_text_decoder", "status": "implemented, shape-verified on real checkpoints", "covers": "head layout only. QK and OV are both declined: normalized queries and keys, and an input-dependent gate on the output"},
    {"adapter": "gpt_oss_decoder", "status": "implemented, shape-verified on a real checkpoint", "covers": "head layout only. Declined: biases and attention sinks"},
    {"adapter": "vision, audio, diffusion, other decoders", "status": "not implemented", "covers": "generic inventory and statistics only"},
]  # fmt: skip


@dataclass
class Architecture:
    adapter: str
    revision: str
    verified: list[str] = field(default_factory=list)  # checks that passed, in words
    unsupported: list[str] = field(default_factory=list)  # features present that the adapter does not model
    d_model: int = 0
    vocab: int = 0
    layers: int = 0
    heads: int = 0
    kv_heads: int = 0
    head_dim: int = 0
    embedding: str | None = None
    embedding_is_token_by_model: bool = True  # stored [vocab, d_model]; the column-vector E is its transpose
    unembedding: str | None = None
    tied: bool = False
    positional: str = "unknown"
    rope_base: float | None = None
    attention_scaling: str = "1/sqrt(d_head)"
    names: dict[str, str] = field(default_factory=dict)  # role -> tensor name pattern with {layer}
    # What stands between the weights and behaviour, in order. Analyses list these as omitted operations.
    barriers: list[str] = field(default_factory=list)
    # Layers that have attention at all; in some architectures only some do.
    attention_layers: list[int] = field(default_factory=list)
    # Why W_Q^T W_K, or W_O W_V, does not describe this architecture's head, when it does not.
    qk_blocker: str | None = None
    ov_blocker: str | None = None
    # Rows of the query projection per head, in units of the head size (2 when a gate is stored beside each query).
    query_rows_per_head: int = 1

    @property
    def semantic(self) -> bool:
        return self.adapter != "generic"

    def graph(self) -> list[dict[str, Any]]:
        """A typed symbolic description of one layer. It is a description: nothing here can be executed."""
        if not self.semantic:
            return [{"node": "unknown_operation", "note": "no adapter: tensors are analysed without roles"}]
        nodes: list[dict[str, Any]] = [
            {
                "node": "normalization_barrier",
                "space": "residual",
                "note": "applied before attention; not an identity",
            },
            {"node": "linear", "role": "query/key", "space": "residual -> head", "tensor": self.names["q"]},
        ]
        if self.qk_blocker:
            nodes.append({"node": "normalization_barrier", "space": "head", "note": self.qk_blocker})
        nodes += [
            {"node": "positional_transform", "kind": self.positional},
            {
                "node": "attention_pattern_placeholder",
                "note": "softmax over positions; depends on the input, never computed here",
            },
            {"node": "linear", "role": "value", "space": "residual -> head", "tensor": self.names["v"]},
        ]
        if self.ov_blocker:
            nodes.append(
                {
                    "node": "nonlinear_gate" if "gate" in self.ov_blocker else "normalization_barrier",
                    "space": "head",
                    "note": self.ov_blocker,
                }
            )
        nodes += [
            {"node": "linear", "role": "output", "space": "head -> residual", "tensor": self.names["o"]},
            {"node": "residual_addition"},
            {"node": "normalization_barrier", "space": "residual"},
            {"node": "nonlinear_gate", "role": "feed-forward", "note": "not analysed as a linear map"},
            {"node": "residual_addition"},
        ]
        return nodes

    def summary(self) -> dict[str, Any]:
        keys = ("adapter", "revision", "verified", "unsupported", "d_model", "vocab", "layers", "heads", "kv_heads",
                "head_dim", "embedding", "unembedding", "tied", "positional", "rope_base", "attention_scaling", "barriers",
                "attention_layers", "qk_blocker", "ov_blocker")  # fmt: skip
        return {**{k: getattr(self, k) for k in keys}, "graph": self.graph()}


_REFERENCE = {"q": "blocks.{layer}.attn.W_Q", "k": "blocks.{layer}.attn.W_K",
              "v": "blocks.{layer}.attn.W_V", "o": "blocks.{layer}.attn.W_O"}  # fmt: skip


def _check_heads(store: TensorStore, arch: Architecture) -> None:
    """Head layout declared by the configuration, compared with the shapes actually stored."""
    d, h, kv, hd = arch.d_model, arch.heads, arch.kv_heads, arch.head_dim
    for layer in arch.attention_layers:
        expected = {
            "q": (h * hd * arch.query_rows_per_head, d),
            "k": (kv * hd, d),
            "v": (kv * hd, d),
            "o": (d, h * hd),
        }
        for role, shape in expected.items():
            name = arch.names[role].format(layer=layer)
            if name not in store.records:
                raise LabError(f"The adapter expects {name}, which is not stored.", "adapter_mismatch")
            if store.matrix_shape(name) != shape:
                raise LabError(f"{name} has shape {store.matrix_shape(name)}; the configuration implies {shape}.", "adapter_mismatch")  # fmt: skip
            if not store.record(name).floating or store.record(name).quantization_suspected:
                raise LabError(f"{name} is not an ordinary floating-point weight.", "adapter_mismatch")
    arch.verified.append(
        f"{len(arch.attention_layers)} attention layers x q/k/v/o shapes match {h} heads, {kv} key/value heads, head size {hd}"
    )


def detect(store: TensorStore, wanted: str = "auto") -> Architecture:
    """The adapter for this checkpoint. Anything not positively recognised gets the generic one."""
    config = store.config
    kind = config.get("model_type")
    known = set(SPECS) | {"attention_only_reference"}
    generic = Architecture("generic", "generic/1", barriers=["everything: no architecture is assumed"])
    if wanted == "generic" or (wanted == "auto" and kind not in known):
        if wanted == "auto" and kind:
            generic.unsupported.append(f"model_type {kind!r} has no adapter; tensor names alone are not taken as evidence of one")  # fmt: skip
        return generic
    choice = (
        kind
        if wanted == "auto"
        else {"reference": "attention_only_reference", "llama_dense_decoder": "llama"}.get(wanted, wanted)
    )
    try:
        if choice == "attention_only_reference":
            arch = Architecture(
                "attention_only_reference", "attention_only_reference/1", names=dict(_REFERENCE),
                d_model=int(config["d_model"]), vocab=int(config["vocab"]), layers=int(config["layers"]),
                heads=int(config["heads"]), kv_heads=int(config["heads"]), head_dim=int(config["d_head"]),
                embedding="embed.W_E", embedding_is_token_by_model=False, unembedding="unembed.W_U",
                positional="none", barriers=["attention pattern (softmax over positions)"],
            )  # fmt: skip
            arch.attention_layers = list(range(arch.layers))
        elif choice in SPECS:
            spec = SPECS[choice]
            scope = config[spec["config_scope"]] if spec["config_scope"] else config
            heads = int(scope["num_attention_heads"])
            prefix = spec["prefix"]
            arch = Architecture(
                spec["adapter"], f"{spec['adapter']}/1 ({spec['reference']})",
                names={"q": prefix + "q_proj.weight", "k": prefix + "k_proj.weight", "v": prefix + "v_proj.weight",
                       "o": prefix + spec["output"] + ".weight"},
                d_model=int(scope["hidden_size"]), vocab=int(scope["vocab_size"]), layers=int(scope["num_hidden_layers"]),
                heads=heads, kv_heads=int(scope.get("num_key_value_heads") or heads),
                head_dim=int(scope.get("head_dim") or int(scope["hidden_size"]) // heads),
                embedding=spec["embedding"], barriers=list(spec["barriers"]),
                qk_blocker=spec.get("qk_blocker"), ov_blocker=spec.get("ov_blocker"),
                query_rows_per_head=int(spec.get("query_rows_per_head", 1)),
            )  # fmt: skip
            kinds = scope.get("layer_types")
            wanted_kind = spec.get("attention_layer_type")
            if wanted_kind and isinstance(kinds, list):
                arch.attention_layers = [i for i, k in enumerate(kinds) if k == wanted_kind]
            else:
                arch.attention_layers = list(range(arch.layers))
            if (
                wanted_kind
                and isinstance(kinds, list)
                and len(arch.attention_layers) < sum(1 for k in kinds if "attention" in str(k))
            ):
                others = sorted({str(k) for k in kinds if "attention" in str(k) and k != wanted_kind})
                arch.unsupported.append(
                    f"layers of type {others} are not mapped by this adapter; only {wanted_kind!r} layers are"
                )
            if spec.get("skip_layers_missing_tensors"):
                present = [
                    la
                    for la in arch.attention_layers
                    if all(n.format(layer=la) in store.records for n in arch.names.values())
                ]
                if len(present) < len(arch.attention_layers):
                    arch.unsupported.append(
                        f"{len(arch.attention_layers) - len(present)} layers store no key/value projections of their own (they share another layer's) and are not mapped"
                    )
                arch.attention_layers = present
            if spec.get("rope"):
                arch.positional = "rope (rotate-half pairing)"
                arch.rope_base = float(scope.get("rope_theta", 10000.0))
                if scope.get("rope_scaling"):
                    arch.unsupported.append(
                        f"rope_scaling {scope['rope_scaling']!r}: positional analysis is declined"
                    )
                    arch.positional = "rope (scaled variant, unsupported)"
            else:
                arch.positional = "rotary, convention not validated by this adapter"
            if kind != choice:
                arch.unsupported.append(
                    f"adapter asserted by the user: model_type is {kind!r}, not {choice!r} (unverified)"
                )
            if "lm_head.weight" in store.records:
                arch.unembedding = "lm_head.weight"
            elif scope.get("tie_word_embeddings", config.get("tie_word_embeddings")):
                arch.unembedding, arch.tied = arch.embedding, True
            else:
                arch.unsupported.append("no unembedding matrix is stored and no tie is declared")
            stem = prefix.split("{layer}")[1]
            biased = [
                n
                for n in store.records
                if stem in n and n.startswith(prefix.split("{layer}")[0]) and n.endswith(".bias")
            ]
            if biased:
                arch.unsupported.append(f"attention biases are stored ({len(biased)} tensors): bias-free QK/OV expressions do not apply")  # fmt: skip
            for blocker in (arch.qk_blocker, arch.ov_blocker):
                if blocker:
                    arch.unsupported.append(blocker)
        else:
            raise LabError(f"There is no adapter called {choice!r}.", "no_such_adapter")
    except (KeyError, TypeError, ValueError) as exc:
        raise LabError(
            f"The configuration lacks what the {choice} adapter needs: {exc}", "adapter_mismatch"
        ) from None
    if arch.heads <= 0 or arch.kv_heads <= 0 or arch.heads % arch.kv_heads:
        raise LabError(
            "The number of heads is not a multiple of the number of key/value heads.", "adapter_mismatch"
        )
    _check_heads(store, arch)
    for role, name in (("embedding", arch.embedding), ("unembedding", arch.unembedding)):
        if name is None:
            continue
        if name not in store.records:
            raise LabError(
                f"The adapter expects {name} as the {role}, which is not stored.", "adapter_mismatch"
            )
        want = (arch.vocab, arch.d_model)
        if role == "embedding" and not arch.embedding_is_token_by_model:
            want = (arch.d_model, arch.vocab)
        if store.matrix_shape(name) != want:
            raise LabError(
                f"The {role} {name} has shape {store.matrix_shape(name)}, not {want}.", "adapter_mismatch"
            )
    arch.verified.append("embedding and unembedding shapes match the vocabulary and model width")
    return arch


def head_factors(
    store: TensorStore, arch: Architecture, layer: int, head: int, budget: Budget
) -> dict[str, WeightOperator]:
    """The four weight blocks of one head, as views in their stored orientation.

    ``q``, ``k`` and ``v`` are [head size, model width]; ``o`` is [model width,
    head size]. With grouped-query attention several query heads share one
    key/value head, which is the block selected here. Where a gate is stored
    beside each query, the query is the first half of the head's rows.
    """
    if not arch.semantic:
        raise LabError("Heads cannot be located without an architecture adapter.", "unsupported")
    if not (0 <= layer < arch.layers and 0 <= head < arch.heads):
        raise LabError(f"Layer {layer}, head {head} does not exist: there are {arch.layers} layers of {arch.heads} heads.", "bad_selection")  # fmt: skip
    if layer not in arch.attention_layers:
        raise LabError(
            f"Layer {layer} has no attention in this architecture. The layers that do are {arch.attention_layers}.",
            "bad_selection",
        )
    hd = arch.head_dim
    shared = head // (arch.heads // arch.kv_heads)
    name = {role: pattern.format(layer=layer) for role, pattern in arch.names.items()}
    start = head * hd * arch.query_rows_per_head
    return {
        "q": Stored(store, name["q"], budget, rows=(start, start + hd)),
        "k": Stored(store, name["k"], budget, rows=(shared * hd, (shared + 1) * hd)),
        "v": Stored(store, name["v"], budget, rows=(shared * hd, (shared + 1) * hd)),
        "o": Stored(store, name["o"], budget, cols=(head * hd, (head + 1) * hd)),
    }


def rope_rotation(head_dim: int, base: float, offset: int) -> np.ndarray:
    """``R_p^T R_q`` for key position q and query position p with ``offset = q - p``.

    Convention (the reference Llama implementation): coordinate i is paired with
    i + head_dim/2 and the pair is rotated by ``position * base**(-2i/head_dim)``.
    Rotations by p and q compose to a rotation by their difference, so only the
    offset matters.
    """
    half = head_dim // 2
    angle = offset * base ** (-np.arange(half) * 2.0 / head_dim)
    rotation = np.zeros((head_dim, head_dim))
    index = np.arange(half)
    rotation[index, index] = rotation[index + half, index + half] = np.cos(angle)
    rotation[index, index + half] = -np.sin(angle)
    rotation[index + half, index] = np.sin(angle)
    return rotation
