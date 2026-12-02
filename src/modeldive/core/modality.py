"""Work out what kind of model a set of weights is (text, vision, audio, video...).

Evidence is taken, in order of reliability, from the model config, the file
metadata, and finally the tensor names. The result always says what it was
based on, because the last of those is a guess.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from .source import ModelSource

_TEXT = """gpt2 gpt_neo gptj gpt_neox llama mistral mixtral qwen2 qwen3 gemma gemma2 phi phi3
bert roberta distilbert albert electra deberta deberta-v2 xlm-roberta modernbert t5 mt5 umt5
bart mbart pegasus marian falcon mpt opt bloom codegen starcoder2 stablelm mamba mamba2 rwkv
xlnet longformer bigbird reformer ctrl openai-gpt cohere olmo granite deepseek nomic_bert"""
_VISION = """vit deit beit swin swinv2 convnext convnextv2 resnet regnet efficientnet
mobilenet_v1 mobilenet_v2 mobilevit mobilevitv2 dinov2 dinov3 detr yolos segformer sam sam2
mask2former maskformer dpt levit bit cvt pvt pvt_v2 timm_wrapper clip_vision_model
siglip_vision_model depth_anything rt_detr rt_detr_v2 owlv2 table-transformer vitdet
vit_mae ijepa hiera focalnet poolformer glpn upernet zoedepth superpoint"""
_AUDIO = """whisper wav2vec2 wav2vec2-bert wav2vec2-conformer hubert wavlm unispeech
unispeech-sat sew sew-d data2vec-audio speecht5 speech_to_text encodec dac mimi musicgen
musicgen_melody bark vits clap audio-spectrogram-transformer seamless_m4t seamless_m4t_v2
moonshine parler_tts univnet fastspeech2_conformer pop2piano moshi"""
_VIDEO = "videomae vivit timesformer xclip vjepa vjepa2 tvp"
_MULTIMODAL = """clip siglip siglip2 blip blip-2 instructblip llava llava_next llava_onevision
llava_next_video video_llava idefics idefics2 idefics3 paligemma qwen2_vl qwen2_5_vl
qwen2_audio kosmos-2 git flava owlvit chameleon pix2struct vision-encoder-decoder
vision-text-dual-encoder mllama florence2 fuyu smolvlm gemma3 gemma3n align altclip
groupvit bridgetower layoutlmv3 donut-swin trocr pixtral internvl emu3 janus aria"""

_BY_MODEL_TYPE = {
    name: modality
    for modality, names in (
        ("text", _TEXT),
        ("vision", _VISION),
        ("audio", _AUDIO),
        ("video", _VIDEO),
        ("multimodal", _MULTIMODAL),
    )
    for name in names.split()
}

# diffusers class names, most specific first
_BY_CLASS = [
    (r"video|temporal|unet3d|motion|cogvideo|hunyuanvideo|wan|mochi|ltx|animatediff|svd", "video-generation"),
    (r"audio|music|stableaudio|audioldm|vocoder", "audio-generation"),
    (r"unet|transformer2d|transformer3d|flux|sd3|pixart|dit|autoencoder|vqmodel|controlnet|"
     r"kandinsky|stablediffusion|stablecascade|sana|lumina|auraflow|diffusion", "image-generation"),
]  # fmt: skip

# Tensor-name fingerprints, used only when nothing better is available.
_BY_NAME = [
    (r"temporal_(?:transformer|conv|attn)|motion_modules|time_stack|tubelet", "video-generation"),
    (r"(?:down|up)_blocks\.\d+\.(?:resnets|attentions)|time_embed(?:ding)?\.|mid_block\.", "image-generation"),
    (r"visual\.|vision_(?:model|tower)|image_encoder", "__vision_part"),
    (r"mel_|feature_extractor\.conv_layers|encoder\.conv1\.weight|audio_(?:encoder|tower)|vocoder", "audio"),
    (r"patch_embed|cls_token|pos_embed|stem\.|\bconv1\.weight|layer[1-4]\.\d+\.conv|features\.\d+\.", "vision"),
    (r"wte\.|embed_tokens|token_embd|word_embeddings|lm_head|tok_embeddings|\bwpe\.", "text"),
]  # fmt: skip

_LABELS = {
    "text": "Language model",
    "vision": "Vision model",
    "audio": "Audio model",
    "video": "Video model",
    "multimodal": "Multimodal model",
    "image-generation": "Image generation model",
    "video-generation": "Video generation model",
    "audio-generation": "Audio generation model",
    "unknown": "Unknown model type",
}


def _from_class(name: str) -> str | None:
    lowered = name.lower()
    return next((m for pattern, m in _BY_CLASS if re.search(pattern, lowered)), None)


def _from_names(names: Sequence[str]) -> tuple[str | None, str | None]:
    hits: dict[str, str] = {}
    for pattern, modality in _BY_NAME:
        regex = re.compile(pattern)
        match = next((n for n in names if regex.search(n)), None)
        if match:
            hits[modality] = match
    has_vision_part = hits.pop("__vision_part", None)
    if has_vision_part and "text" in hits:
        return "multimodal", has_vision_part
    if has_vision_part:
        hits.setdefault("vision", has_vision_part)
    for modality in ("video-generation", "image-generation", "audio", "vision", "text"):
        if modality in hits:
            return modality, hits[modality]
    return None, None


def detect(source: ModelSource) -> dict[str, Any]:
    config, metadata = source.config, source.metadata
    modality: str | None = None
    architecture: str | None = None
    evidence: list[str] = []

    index = config.get("model_index") or {}
    class_name = index.get("_class_name") or config.get("_class_name")
    if class_name:
        architecture = class_name
        modality = _from_class(class_name)
        if modality:
            evidence.append(f"diffusers class {class_name}")

    model_type = config.get("model_type")
    if model_type and not modality:
        architecture = (config.get("architectures") or [model_type])[0]
        modality = _BY_MODEL_TYPE.get(str(model_type).lower())
        if modality:
            evidence.append(f'config.json model_type "{model_type}"')
        # A text backbone with a vision or audio tower configured alongside it.
        if modality == "text" and any(k in config for k in ("vision_config", "audio_config")):
            modality = "multimodal"

    gguf_arch = metadata.get("general.architecture")
    if gguf_arch and not modality:
        architecture = architecture or str(metadata.get("general.name") or gguf_arch)
        if gguf_arch == "clip" or any(str(k).startswith("clip.") for k in metadata):
            modality = "multimodal"
        elif gguf_arch in ("whisper",):
            modality = "audio"
        else:
            modality = _BY_MODEL_TYPE.get(str(gguf_arch).lower(), "text")
        evidence.append(f'GGUF general.architecture "{gguf_arch}"')

    graph = source.extras().get("graph")
    if graph and not modality:
        inputs = {i["name"].lower(): i["shape"] for i in graph["inputs"]}
        # Named inputs are reliable; a 4-D image-shaped input is only a hint, and
        # a language model's key/value cache is 4-D too, so names are checked first.
        has_text = any("input_ids" in n for n in inputs)
        has_image = any(n in inputs for n in ("pixel_values", "images", "image"))
        has_audio = any(n in inputs for n in ("input_features", "input_values", "audio"))
        image_shaped = [
            n for n, s in inputs.items() if len(s) == 4 and s[1] in (1, 3) and "past_key" not in n
        ]
        if has_text and (has_image or has_audio):
            modality = "multimodal"
        elif has_text:
            modality = "text"
        elif has_image or image_shaped:
            modality = "vision"
        elif has_audio:
            modality = "audio"
        if modality:
            names = list(inputs)
            more = f" and {len(names) - 3} more" if len(names) > 3 else ""
            evidence.append(f"ONNX graph inputs {', '.join(names[:3])}{more}")

    if not modality:
        modality, match = _from_names([t.name for t in source.tensors])
        if modality:
            evidence.append(f'tensor name "{match}" (heuristic)')

    modality = modality or "unknown"
    return {
        "modality": modality,
        "label": _LABELS[modality],
        "architecture": architecture,
        "evidence": evidence,
    }
