"""Work out how a model is built: its dimensions, the techniques it uses, and where to read more.

Nothing here reads tensor values. Everything comes from what the files already
record: the config, the format's metadata, tensor names and shapes, the
tokenizer and the model card. Each technique is reported with the evidence it
was inferred from, so the reader can tell an observed fact from a typical one.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..core.knowledge import Entry
from ..core.source import ModelSource
from ..knowledge.architectures import MODEL_TYPES, TYPICAL

_ARXIV = re.compile(r"arxiv(?:\.org/(?:abs|pdf)/|:)(\d{4}\.\d{4,5})", re.IGNORECASE)
_REPO_ID = re.compile(r"^[\w.-]+/[\w.-]+$")
_MAX_CARD_BYTES = 1 << 20
_QUANT_TYPE = re.compile(r"^(?:I?Q\d|TQ\d)")

# How "this is known" is described to the reader.
CONFIG, WEIGHTS, METADATA, TYPICAL_BASIS = "config", "weights", "metadata", "typical"


def _first(mapping: dict[str, Any], *keys: str) -> Any:
    return next((mapping[k] for k in keys if mapping.get(k) is not None), None)


def _dimensions(config: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    """The handful of numbers that define a transformer's size, wherever they are recorded."""
    # Multimodal configs nest the language model's settings one level down.
    scopes = [config] + [
        config[k] for k in ("text_config", "vision_config") if isinstance(config.get(k), dict)
    ]
    prefix = metadata.get("general.architecture")

    def find(config_keys: tuple[str, ...], gguf_key: str) -> Any:
        for scope in scopes:
            value = _first(scope, *config_keys)
            if value is not None:
                return value
        return metadata.get(f"{prefix}.{gguf_key}") if prefix else None

    vocabulary = find(("vocab_size",), "vocab_size")
    tokens = metadata.get("tokenizer.ggml.tokens")
    if vocabulary is None and isinstance(tokens, dict):
        vocabulary = tokens.get("array_length")
    return {
        "layers": find(("num_hidden_layers", "n_layer", "num_layers", "encoder_layers"), "block_count"),
        "width": find(("hidden_size", "n_embd", "d_model"), "embedding_length"),
        "heads": find(
            ("num_attention_heads", "n_head", "num_heads", "encoder_attention_heads"), "attention.head_count"
        ),
        "kv_heads": find(("num_key_value_heads",), "attention.head_count_kv"),
        "feed_forward": find(
            ("intermediate_size", "n_inner", "d_ff", "encoder_ffn_dim"), "feed_forward_length"
        ),
        "vocabulary": vocabulary,
        "context": find(("max_position_embeddings", "n_positions", "n_ctx"), "context_length"),
    }


def _folder(source: ModelSource) -> Path:
    return source.path if source.path.is_dir() else source.path.parent


def _tokenizer_kind(source: ModelSource) -> tuple[str, str] | None:
    kind = source.metadata.get("tokenizer.ggml.model")
    if kind:
        names = {"gpt2": "BPE", "llama": "SentencePiece", "bert": "WordPiece", "t5": "Unigram"}
        return names.get(str(kind), str(kind)), f'GGUF tokenizer.ggml.model "{kind}"'
    path = _folder(source) / "tokenizer.json"
    try:
        if path.is_file() and path.stat().st_size <= 32 << 20:
            # Only the algorithm name is wanted; it sits in a small object near the end of a large file.
            match = re.search(
                r'"model"\s*:\s*\{\s*"type"\s*:\s*"(\w+)"', path.read_text(encoding="utf-8", errors="replace")
            )
            if match:
                return match.group(1), "tokenizer.json"
    except OSError:
        pass
    return None


def _techniques(source: ModelSource, dims: dict[str, Any], family: str | None) -> list[tuple[str, str, str]]:
    """(technique id, evidence, basis) for everything recognisable, most certain first."""
    config, metadata = source.config, source.metadata
    names = [t.name for t in source.tensors]
    lowered = [n.lower() for n in names]
    name_set = set(names)
    found: dict[str, tuple[str, str]] = {}

    def add(technique: str, evidence: str, basis: str) -> None:
        found.setdefault(technique, (evidence, basis))

    def any_name(pattern: str) -> str | None:
        regex = re.compile(pattern)
        return next((n for n, low in zip(names, lowered) if regex.search(low)), None)

    # -- attention
    heads, kv_heads = dims["heads"], dims["kv_heads"]
    if heads and kv_heads and kv_heads < heads:
        technique = "technique.mqa" if kv_heads == 1 else "technique.gqa"
        add(
            technique,
            f"{heads} query heads share {kv_heads} key/value head{'s' if kv_heads > 1 else ''}",
            CONFIG,
        )
    attention = any_name(r"attn|attention|q_proj|query")
    if heads or attention:
        add(
            "technique.self_attention",
            f"{heads} heads per layer" if heads else f"tensor {attention}",
            CONFIG if heads else WEIGHTS,
        )
    cross = any_name(r"encoder_attn|crossattention|cross_attn|\.attn2\.")
    if cross:
        add("technique.cross_attention", f"tensor {cross}", WEIGHTS)
    if config.get("sliding_window"):
        add("technique.sliding_window_attention", f"sliding_window = {config['sliding_window']}", CONFIG)

    # -- position
    rope_keys = [k for k in config if k.startswith("rope_")] + [k for k in metadata if ".rope." in k]
    if rope_keys or config.get("position_embedding_type") == "rotary":
        base = _first(config, "rope_theta") or next(
            (metadata[k] for k in metadata if k.endswith(".rope.freq_base")), None
        )
        add(
            "technique.rope",
            f"base frequency {base:g}" if isinstance(base, (int, float)) else rope_keys[0],
            CONFIG,
        )
    positions = any_name(r"(^|\.)wpe\.|position_embeddings|embed_positions|pos_embed|positional_embedding")
    if positions:
        add("technique.learned_positions", f"tensor {positions}", WEIGHTS)
    relative = any_name(r"relative_attention_bias|relative_position_bias|rel_pos")
    if relative:
        add("technique.relative_position_bias", f"tensor {relative}", WEIGHTS)

    # -- normalisation
    norms = [
        n
        for n, low in zip(names, lowered)
        if low.endswith(".weight") and re.search(r"norm|(^|\.)ln_?\w*\.weight$", low)
    ]
    with_bias = [n for n in norms if n[: -len("weight")] + "bias" in name_set]
    batch = any_name(r"running_mean$")
    if batch:
        add("technique.batchnorm", f"tensor {batch}", WEIGHTS)
    if any(k.startswith("rms_norm") for k in config) or any("rms_epsilon" in k for k in metadata):
        add("technique.rmsnorm", "rms_norm_eps is set", CONFIG)
    elif norms and not with_bias and not batch:
        add("technique.rmsnorm", f"{len(norms)} norm layers have a gain and no bias", WEIGHTS)
    elif with_bias and not batch:
        add("technique.layernorm", f"{len(with_bias)} norm layers have a gain and a bias", WEIGHTS)

    # -- feed-forward
    gated = any_name(r"gate_proj|ffn_gate")
    activation = str(_first(config, "hidden_act", "activation_function", "hidden_activation", "act_fn") or "")
    if gated:
        add("technique.swiglu", f"gate, up and down projections (tensor {gated})", WEIGHTS)
    elif "gelu" in activation.lower():
        add("technique.gelu", f'activation "{activation}"', CONFIG)
    experts = config.get("num_local_experts") or config.get("num_experts")
    expert_tensor = any_name(r"\.experts\.")
    if (isinstance(experts, int) and experts > 1) or expert_tensor:
        add(
            "technique.moe",
            f"{experts} experts per layer" if experts else f"tensor {expert_tensor}",
            CONFIG if experts else WEIGHTS,
        )

    # -- embeddings and tokens
    has_embedding = any_name(r"embed_tokens|(^|\.)wte\.|token_embd|word_embeddings")
    has_head = any_name(r"lm_head\.weight$|(^|\.)output\.weight$")
    if config.get("tie_word_embeddings") is True:
        add("technique.tied_embeddings", "tie_word_embeddings is true", CONFIG)
    elif has_embedding and not has_head and dims["vocabulary"] and "tie_word_embeddings" not in config:
        add("technique.tied_embeddings", "there is an embedding table but no separate output matrix", WEIGHTS)
    tokenizer = _tokenizer_kind(source)
    if tokenizer:
        add("technique.subword_tokenizer", f"{tokenizer[0]} ({tokenizer[1]})", METADATA)
    patches = any_name(r"patch_embed")
    if patches:
        add("technique.patch_embedding", f"tensor {patches}", WEIGHTS)

    # -- structure
    convolutions = [
        t for t in source.tensors if len(t.shape) >= 3 and re.search(r"conv|downsample|stem", t.name.lower())
    ]
    if convolutions and not patches or len(convolutions) > 2:
        add(
            "technique.convolution",
            f"{len(convolutions)} convolution weights, such as {convolutions[0].name}",
            WEIGHTS,
        )

    # -- compression and adapters
    lora = any_name(r"lora_[ab]|lora_(down|up)|lora\.(down|up)")
    if lora:
        add("technique.lora", f"tensor {lora}", WEIGHTS)
    dtypes = {t.dtype for t in source.tensors}
    gguf_types = sorted(d for d in dtypes if _QUANT_TYPE.match(d))
    if gguf_types:
        tuned = (
            " tuned on sample text (imatrix)"
            if any(k.startswith("quantize.imatrix") for k in metadata)
            else ""
        )
        add("technique.gguf_quantization", f"tensor types {', '.join(gguf_types)}{tuned}", WEIGHTS)
    mlx_types = sorted(d for d in dtypes if d.startswith("MLX_Q"))
    if mlx_types:
        add("technique.mlx_quantization", f"tensor types {', '.join(mlx_types)}", WEIGHTS)
    if isinstance(config.get("quantization_config"), dict):
        scheme = config["quantization_config"].get("bnb_4bit_quant_type") or config[
            "quantization_config"
        ].get("quant_method")
        add(
            "technique.bitsandbytes",
            f"quantization_config ({scheme})" if scheme else "quantization_config is present",
            CONFIG,
        )
    total = sum(t.numel for t in source.tensors) or 1
    integers = sum(t.numel for t in source.tensors if t.dtype in ("int8", "uint8"))
    if integers / total > 0.5:
        add(
            "technique.integer_quantization",
            f"{integers / total:.0%} of parameters are 8-bit integers",
            WEIGHTS,
        )

    # -- image, audio and video
    classes = " ".join(
        str(c.get("_class_name", ""))
        for c in (config.get("components") or {}).values()
        if isinstance(c, dict)
    )
    classes += (
        " "
        + str((config.get("model_index") or {}).get("_class_name", ""))
        + " "
        + str(config.get("_class_name", ""))
    )
    unet = any_name(r"down_blocks\.\d+\.") and any_name(r"up_blocks\.\d+\.")
    if "UNet" in classes or unet:
        add(
            "technique.unet",
            "down, middle and up blocks" if unet else f"class {classes.strip()}",
            WEIGHTS if unet else CONFIG,
        )
    if re.search(r"Transformer[23]DModel|DiT|Flux|SD3", classes):
        add("technique.diffusion_transformer", f"class {classes.strip()}", CONFIG)
    if "AutoencoderKL" in classes or any_name(r"(^|/)vae/|quant_conv"):
        add("technique.vae", "a VAE component", CONFIG if "Autoencoder" in classes else WEIGHTS)
    if family == "architecture.stable_diffusion":
        add(
            "technique.latent_diffusion",
            f"pipeline {(config.get('model_index') or {}).get('_class_name', '')}".strip(),
            CONFIG,
        )
    audio = any_name(r"feature_extractor\.conv|encoder\.conv1\.weight")
    if audio:
        add("technique.audio_frontend", f"tensor {audio}", WEIGHTS)

    for technique in TYPICAL.get(family or "", ()):
        add(technique, "part of this architecture's design; it leaves no trace in the files", TYPICAL_BASIS)
    return [(technique, evidence, basis) for technique, (evidence, basis) in found.items()]


def _family(source: ModelSource) -> tuple[str | None, str | None]:
    config, metadata = source.config, source.metadata
    key = config.get("model_type") or metadata.get("general.architecture")
    if (config.get("model_index") or {}).get("_class_name") or "Diffusion" in str(
        config.get("_class_name", "")
    ):
        return "architecture.stable_diffusion", str((config.get("model_index") or config).get("_class_name"))
    return MODEL_TYPES.get(str(key).lower()) if key else None, str(key) if key else None


def _stack(dims: dict[str, Any], tied: bool) -> list[str]:
    """The model top to bottom, in words, when it is a plain stack of transformer blocks."""
    layers, width, heads = dims["layers"], dims["width"], dims["heads"]
    if not (layers and width):
        return []
    steps = []
    if dims["vocabulary"]:
        steps.append(f"Token embedding: {dims['vocabulary']:,} tokens, each a vector of {width:,} numbers")
    attention = f"attention with {heads} heads" if heads else "attention"
    if heads and dims["kv_heads"] and dims["kv_heads"] < heads:
        attention += f" sharing {dims['kv_heads']} key/value heads"
    block = f"{layers} identical blocks, each: {attention}"
    if dims["feed_forward"]:
        block += f", then a feed-forward block {dims['feed_forward']:,} wide"
    steps.append(block)
    steps.append("Final normalisation")
    if dims["vocabulary"]:
        steps.append("Output layer scoring every token" + (", reusing the embedding matrix" if tied else ""))
    return steps


def _card(source: ModelSource, library: dict[str, str]) -> dict[str, Any]:
    """What the model's own card and metadata say: its papers, origin and licence."""
    config, metadata = source.config, source.metadata
    facts: list[dict[str, str]] = []
    links: list[dict[str, str]] = []
    text = ""
    readme = _folder(source) / "README.md"
    # A README only counts as this model's card if it sits beside a config or the path is a model folder.
    if readme.is_file() and readme.stat().st_size <= _MAX_CARD_BYTES and (source.path.is_dir() or config):
        try:
            text = readme.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
    front = re.match(r"^---\s*\n(.*?)\n---", text, re.DOTALL)
    header = front.group(1) if front else ""

    def header_value(key: str) -> str | None:
        match = re.search(rf"^{key}:\s*(.+)$", header, re.MULTILINE)
        if match:
            return match.group(1).strip().strip("'\"[]")
        block = re.search(rf"^{key}:\s*\n((?:\s*-\s*.+\n?)+)", header, re.MULTILINE)
        return ", ".join(re.findall(r"-\s*(.+)", block.group(1))) if block else None

    for label, key in (("Licence", "license"), ("Built from", "base_model"), ("Task", "pipeline_tag"),
                       ("Library", "library_name"), ("Languages", "language"), ("Training data", "datasets")):  # fmt: skip
        value = header_value(key) or (metadata.get("general.license") if key == "license" else None)
        if value:
            facts.append({"label": label, "value": str(value)})
    for label, key in (
        ("Name", "general.name"),
        ("Organisation", "general.organization"),
        ("Fine-tune", "general.finetune"),
    ):
        if metadata.get(key):
            facts.append({"label": label, "value": str(metadata[key])})

    papers = []
    for identifier in dict.fromkeys(_ARXIV.findall(text)):
        papers.append(
            {
                "label": library.get(identifier, f"arXiv:{identifier}"),
                "url": f"https://arxiv.org/abs/{identifier}",
            }
        )

    repo = config.get("_name_or_path")
    if isinstance(repo, str) and _REPO_ID.match(repo) and not Path(repo).exists():
        links.append({"label": f"{repo} on Hugging Face", "url": f"https://huggingface.co/{repo}"})
    for key in ("general.url", "general.repo_url", "general.source.url", "general.base_model.0.repo_url"):
        value = metadata.get(key)
        if (
            isinstance(value, str)
            and value.startswith("https://")
            and all(link["url"] != value for link in links)
        ):
            links.append({"label": value.removeprefix("https://"), "url": value})
    return {"facts": facts, "papers": papers, "links": links, "has_card": bool(text)}


def describe(source: ModelSource, knowledge: dict[str, Entry]) -> dict[str, Any]:
    dims = _dimensions(source.config, source.metadata)
    family_id, key = _family(source)
    family = knowledge.get(family_id) if family_id else None
    techniques = []
    for technique, evidence, basis in _techniques(source, dims, family_id):
        entry = knowledge.get(technique)
        if entry is not None:
            techniques.append({**entry.to_dict(), "evidence": evidence, "basis": basis})
    tied = any(t["id"] == "technique.tied_embeddings" for t in techniques)
    labels = [("Layers", "layers"), ("Width", "width"), ("Attention heads", "heads"), ("Key/value heads", "kv_heads"),
              ("Feed-forward width", "feed_forward"), ("Vocabulary", "vocabulary"), ("Context length", "context")]  # fmt: skip
    library = {
        url.rsplit("/", 1)[-1]: label
        for entry in knowledge.values()
        for label, url in entry.links
        if "arxiv.org/abs/" in url
    }
    return {
        "family": family.to_dict() if family else None,
        "key": key,
        "classes": source.config.get("architectures") or [],
        "dimensions": [{"label": label, "value": dims[k]} for label, k in labels if isinstance(dims[k], int)],
        "stack": _stack(dims, tied),
        "techniques": techniques,
        "card": _card(source, library),
    }
