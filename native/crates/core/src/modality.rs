//! What kind of model a set of weights is (text, vision, audio, video...).
//!
//! Evidence is taken, in order of reliability, from the model config, the file metadata, the graph's
//! inputs, and finally the tensor names. The result always says what it was based on.

use crate::{obj, Json, Source};

const TEXT: &str = "gpt2 gpt_neo gptj gpt_neox llama mistral mixtral qwen2 qwen3 gemma gemma2 phi phi3
bert roberta distilbert albert electra deberta deberta-v2 xlm-roberta modernbert t5 mt5 umt5
bart mbart pegasus marian falcon mpt opt bloom codegen starcoder2 stablelm mamba mamba2 rwkv
xlnet longformer bigbird reformer ctrl openai-gpt cohere olmo granite deepseek nomic_bert";
const VISION: &str = "vit deit beit swin swinv2 convnext convnextv2 resnet regnet efficientnet
mobilenet_v1 mobilenet_v2 mobilevit mobilevitv2 dinov2 dinov3 detr yolos segformer sam sam2
mask2former maskformer dpt levit bit cvt pvt pvt_v2 timm_wrapper clip_vision_model
siglip_vision_model depth_anything rt_detr rt_detr_v2 owlv2 table-transformer vitdet
vit_mae ijepa hiera focalnet poolformer glpn upernet zoedepth superpoint";
const AUDIO: &str = "whisper wav2vec2 wav2vec2-bert wav2vec2-conformer hubert wavlm unispeech
unispeech-sat sew sew-d data2vec-audio speecht5 speech_to_text encodec dac mimi musicgen
musicgen_melody bark vits clap audio-spectrogram-transformer seamless_m4t seamless_m4t_v2
moonshine parler_tts univnet fastspeech2_conformer pop2piano moshi";
const VIDEO: &str = "videomae vivit timesformer xclip vjepa vjepa2 tvp";
const MULTIMODAL: &str = "clip siglip siglip2 blip blip-2 instructblip llava llava_next llava_onevision
llava_next_video video_llava idefics idefics2 idefics3 paligemma qwen2_vl qwen2_5_vl
qwen2_audio kosmos-2 git flava owlvit chameleon pix2struct vision-encoder-decoder
vision-text-dual-encoder mllama florence2 fuyu smolvlm gemma3 gemma3n align altclip
groupvit bridgetower layoutlmv3 donut-swin trocr pixtral internvl emu3 janus aria";

fn by_model_type(model_type: &str) -> Option<&'static str> {
    let t = model_type.to_lowercase();
    for (modality, names) in [("text", TEXT), ("vision", VISION), ("audio", AUDIO), ("video", VIDEO), ("multimodal", MULTIMODAL)] {
        if names.split_whitespace().any(|n| n == t) {
            return Some(modality);
        }
    }
    None
}

fn any_of(text: &str, words: &[&str]) -> bool {
    words.iter().any(|w| text.contains(w))
}

fn from_class(name: &str) -> Option<&'static str> {
    let n = name.to_lowercase();
    if any_of(&n, &["video", "temporal", "unet3d", "motion", "cogvideo", "hunyuanvideo", "wan", "mochi", "ltx", "animatediff", "svd"]) {
        Some("video-generation")
    } else if any_of(&n, &["audio", "music", "stableaudio", "audioldm", "vocoder"]) {
        Some("audio-generation")
    } else if any_of(
        &n,
        &[
            "unet", "transformer2d", "transformer3d", "flux", "sd3", "pixart", "dit", "autoencoder", "vqmodel", "controlnet", "kandinsky",
            "stablediffusion", "stablecascade", "sana", "lumina", "auraflow", "diffusion",
        ],
    ) {
        Some("image-generation")
    } else {
        None
    }
}

/// `prefix` then one or more digits then `suffix`, anywhere in `text`.
fn numbered(text: &str, prefix: &str, suffixes: &[&str]) -> bool {
    let mut from = 0;
    while let Some(at) = text[from..].find(prefix) {
        let rest = &text[from + at + prefix.len()..];
        let digits = rest.chars().take_while(char::is_ascii_digit).count();
        if digits > 0 && suffixes.iter().any(|s| rest[digits..].starts_with(s)) {
            return true;
        }
        from += at + prefix.len();
    }
    false
}

/// `word` at the start of the name or after a separator.
fn at_boundary(text: &str, word: &str) -> bool {
    text.match_indices(word).any(|(i, _)| i == 0 || !text.as_bytes()[i - 1].is_ascii_alphanumeric() && text.as_bytes()[i - 1] != b'_')
}

fn from_names(names: &[&str]) -> Option<(&'static str, String)> {
    type Test = fn(&str) -> bool;
    let tests: [(&str, Test); 6] = [
        ("video-generation", |n| any_of(n, &["temporal_transformer", "temporal_conv", "temporal_attn", "motion_modules", "time_stack", "tubelet"])),
        ("image-generation", |n| {
            numbered(n, "down_blocks.", &[".resnets", ".attentions"])
                || numbered(n, "up_blocks.", &[".resnets", ".attentions"])
                || any_of(n, &["time_embed.", "time_embedding.", "mid_block."])
        }),
        ("__vision_part", |n| any_of(n, &["visual.", "vision_model", "vision_tower", "image_encoder"])),
        ("audio", |n| any_of(n, &["mel_", "feature_extractor.conv_layers", "encoder.conv1.weight", "audio_encoder", "audio_tower", "vocoder"])),
        ("vision", |n| {
            any_of(n, &["patch_embed", "cls_token", "pos_embed", "stem."])
                || at_boundary(n, "conv1.weight")
                || (1..=4).any(|k| numbered(n, &format!("layer{k}."), &[".conv"]))
                || numbered(n, "features.", &["."])
        }),
        ("text", |n| any_of(n, &["wte.", "embed_tokens", "token_embd", "word_embeddings", "lm_head", "tok_embeddings"]) || at_boundary(n, "wpe.")),
    ];
    let mut hits: Vec<(&str, String)> = Vec::new();
    for (modality, test) in tests {
        if let Some(name) = names.iter().find(|n| test(n)) {
            hits.push((modality, name.to_string()));
        }
    }
    let get = |m: &str| hits.iter().find(|(k, _)| *k == m).map(|(_, n)| n.clone());
    if let Some(part) = get("__vision_part") {
        if get("text").is_some() {
            return Some(("multimodal", part));
        }
        if get("vision").is_none() && ["video-generation", "image-generation", "audio"].iter().all(|m| get(m).is_none()) {
            return Some(("vision", part));
        }
    }
    for modality in ["video-generation", "image-generation", "audio", "vision", "text"] {
        if let Some(name) = get(modality) {
            return Some((modality, name));
        }
    }
    None
}

fn label(modality: &str) -> &'static str {
    match modality {
        "text" => "Language model",
        "vision" => "Vision model",
        "audio" => "Audio model",
        "video" => "Video model",
        "multimodal" => "Multimodal model",
        "image-generation" => "Image generation model",
        "video-generation" => "Video generation model",
        "audio-generation" => "Audio generation model",
        _ => "Unknown model type",
    }
}

pub fn detect(source: &dyn Source) -> Json {
    let config = source.config();
    let metadata = source.metadata();
    let mut modality: Option<&str> = None;
    let mut architecture: Option<String> = None;
    let mut evidence: Vec<String> = Vec::new();

    let class_name = config.at(&["model_index", "_class_name"]).or_else(|| config.get("_class_name")).and_then(Json::as_str);
    if let Some(class_name) = class_name {
        architecture = Some(class_name.to_string());
        modality = from_class(class_name);
        if modality.is_some() {
            evidence.push(format!("diffusers class {class_name}"));
        }
    }

    if let (Some(model_type), None) = (config.get("model_type").and_then(Json::as_str), modality) {
        architecture = Some(
            config.get("architectures").and_then(Json::as_array).and_then(|a| a.first()).and_then(Json::as_str).unwrap_or(model_type).to_string(),
        );
        modality = by_model_type(model_type);
        if modality.is_some() {
            evidence.push(format!("config.json model_type \"{model_type}\""));
        }
        if modality == Some("text") && (config.get("vision_config").is_some() || config.get("audio_config").is_some()) {
            modality = Some("multimodal");
        }
    }

    if let (Some(arch), None) = (metadata.get("general.architecture").and_then(Json::as_str), modality) {
        if architecture.is_none() {
            architecture = Some(metadata.get("general.name").and_then(Json::as_str).unwrap_or(arch).to_string());
        }
        let clip = arch == "clip" || metadata.as_object().unwrap_or(&[]).iter().any(|(k, _)| k.starts_with("clip."));
        modality = Some(if clip {
            "multimodal"
        } else if arch == "whisper" {
            "audio"
        } else {
            by_model_type(arch).unwrap_or("text")
        });
        evidence.push(format!("GGUF general.architecture \"{arch}\""));
    }

    let extras = source.extras();
    if let (Some(graph), None) = (extras.get("graph"), modality) {
        let inputs: Vec<(String, Vec<Json>)> = graph
            .get("inputs")
            .and_then(Json::as_array)
            .unwrap_or(&[])
            .iter()
            .map(|i| {
                (
                    i.get("name").and_then(Json::as_str).unwrap_or("").to_lowercase(),
                    i.get("shape").and_then(Json::as_array).map(<[Json]>::to_vec).unwrap_or_default(),
                )
            })
            .collect();
        let has = |names: &[&str]| inputs.iter().any(|(n, _)| names.contains(&n.as_str()));
        let has_text = inputs.iter().any(|(n, _)| n.contains("input_ids"));
        let has_image = has(&["pixel_values", "images", "image"]);
        let has_audio = has(&["input_features", "input_values", "audio"]);
        let image_shaped = inputs
            .iter()
            .any(|(n, s)| s.len() == 4 && matches!(s[1].as_i64(), Some(1 | 3)) && !n.contains("past_key"));
        modality = if has_text && (has_image || has_audio) {
            Some("multimodal")
        } else if has_text {
            Some("text")
        } else if has_image || image_shaped {
            Some("vision")
        } else if has_audio {
            Some("audio")
        } else {
            None
        };
        if modality.is_some() {
            let names: Vec<&str> = inputs.iter().map(|(n, _)| n.as_str()).collect();
            let more = if names.len() > 3 { format!(" and {} more", names.len() - 3) } else { String::new() };
            evidence.push(format!("ONNX graph inputs {}{more}", names[..names.len().min(3)].join(", ")));
        }
    }

    if modality.is_none() {
        let names: Vec<&str> = source.tensors().iter().map(|t| t.name.as_str()).collect();
        if let Some((m, matched)) = from_names(&names) {
            modality = Some(m);
            evidence.push(format!("tensor name \"{matched}\" (heuristic)"));
        }
    }

    let modality = modality.unwrap_or("unknown");
    obj! {
        "modality" => modality,
        "label" => label(modality),
        "architecture" => architecture,
        "evidence" => evidence,
    }
}
