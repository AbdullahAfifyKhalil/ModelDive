//! Every audio model ModelDive runs, behind one door: Whisper (CTranslate2 or transformers),
//! wav2vec 2.0 / HuBERT / WavLM (CTC, classification, embeddings), AST, VITS / MMS-TTS,
//! MusicGen (text to music), EnCodec (the neural codec on its own), SpeechT5 (TTS) and CLAP
//! (audio–text embeddings, zero-shot classification).

use std::path::Path;
use std::sync::Arc;

use modeldive_core::{bail, Json, Result};

#[derive(Clone)]
pub enum AudioModel {
    Whisper(Arc<crate::whisper::Whisper>),
    Speech(Arc<crate::speech::Speech>),
    Ast(Arc<crate::ast::Ast>),
    Vits(Arc<crate::vits::Vits>),
    MusicGen(Arc<crate::musicgen::MusicGen>),
    Encodec(Arc<crate::encodec::Encodec>),
    SpeechT5(Arc<crate::speecht5::SpeechT5>),
    Clap(Arc<crate::clap::Clap>),
}

/// What a folder's config says it is, without loading weights: "whisper", "speech", "ast",
/// "vits", or None.
pub fn detect(path: &Path) -> Option<&'static str> {
    let folder = if path.is_dir() { path.to_path_buf() } else { path.parent()?.to_path_buf() };
    if folder.join("model.bin").exists() && folder.join("vocabulary.json").exists() || folder.join("model.bin").exists() && folder.join("tokenizer.json").exists() && !folder.join("config.json").exists() {
        return Some("whisper");
    }
    let config = Json::parse(&std::fs::read_to_string(folder.join("config.json")).ok()?).ok()?;
    kind_of(&config)
}

/// The runner for a config's `model_type`.
pub fn kind_of(config: &Json) -> Option<&'static str> {
    match config.get("model_type").and_then(Json::as_str)? {
        "whisper" => Some("whisper"),
        "wav2vec2" | "hubert" | "wavlm" => Some("speech"),
        "audio-spectrogram-transformer" => Some("ast"),
        "vits" => Some("vits"),
        "musicgen" => Some("musicgen"),
        "encodec" => Some("encodec"),
        "speecht5" => Some("speecht5"),
        "clap" => Some("clap"),
        _ => None,
    }
}

pub fn open(path: &Path) -> Result<AudioModel> {
    let folder = if path.is_dir() { path.to_path_buf() } else { path.parent().map(Path::to_path_buf).unwrap_or_default() };
    let config = std::fs::read_to_string(folder.join("config.json")).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or_else(Json::object);
    Ok(match kind_of(&config) {
        Some("speech") => AudioModel::Speech(Arc::new(crate::speech::open(&folder)?)),
        Some("ast") => AudioModel::Ast(Arc::new(crate::ast::open(&folder)?)),
        Some("vits") => AudioModel::Vits(Arc::new(crate::vits::open(&folder)?)),
        Some("musicgen") => AudioModel::MusicGen(Arc::new(crate::musicgen::open(&folder)?)),
        Some("encodec") => AudioModel::Encodec(Arc::new(crate::encodec::open(&folder)?)),
        Some("speecht5") => AudioModel::SpeechT5(Arc::new(crate::speecht5::open(&folder)?)),
        Some("clap") => AudioModel::Clap(Arc::new(crate::clap::open(&folder)?)),
        Some("whisper") | None => match crate::whisper::open(path) {
            Ok(w) => AudioModel::Whisper(Arc::new(w)),
            Err(e) if kind_of(&config).is_none() => bail!("Not an audio model ModelDive runs ({e})"),
            Err(e) => return Err(e),
        },
        Some(other) => bail!("No runner for {other}"),
    })
}

impl AudioModel {
    /// "asr" (Whisper or CTC), "classify", "features", "tts", "music", "codec", "zero-shot" (CLAP).
    pub fn task(&self) -> &'static str {
        match self {
            AudioModel::Whisper(_) => "asr",
            AudioModel::Speech(s) => match s.task() {
                "ctc" => "asr",
                t => t,
            },
            AudioModel::Ast(a) => {
                if a.labels.is_empty() {
                    "features"
                } else {
                    "classify"
                }
            }
            AudioModel::Vits(_) => "tts",
            AudioModel::MusicGen(_) => "music",
            AudioModel::Encodec(_) => "codec",
            AudioModel::SpeechT5(_) => "tts",
            AudioModel::Clap(_) => "zero-shot",
        }
    }

    /// A short name of the architecture.
    pub fn arch(&self) -> String {
        match self {
            AudioModel::Whisper(w) => format!("Whisper ({})", w.layout),
            AudioModel::Speech(s) => s.arch.name().to_string(),
            AudioModel::Ast(_) => "AST".into(),
            AudioModel::Vits(_) => "VITS".into(),
            AudioModel::MusicGen(m) => format!("MusicGen ({} codebooks)", m.codebooks),
            AudioModel::Encodec(e) => format!("EnCodec ({} codebooks)", e.quantizers()),
            AudioModel::SpeechT5(_) => "SpeechT5".into(),
            AudioModel::Clap(c) => if c.fused() { "CLAP (HTSAT, fused)".into() } else { "CLAP (HTSAT)".into() },
        }
    }

    pub fn layers(&self) -> usize {
        match self {
            AudioModel::Whisper(w) => w.encoder_layers(),
            AudioModel::Speech(s) => s.layer_count(),
            AudioModel::Ast(a) => a.layer_count(),
            AudioModel::Vits(v) => v.layer_count(),
            AudioModel::MusicGen(m) => m.layer_count(),
            AudioModel::Encodec(_) => 0,
            AudioModel::SpeechT5(t) => t.layer_count(),
            AudioModel::Clap(c) => c.layer_count(),
        }
    }
}

/// Top `k` (index, probability) of a score row (softmax; sigmoid for multi-label AudioSet).
pub fn top_k(logits: &[f32], k: usize, sigmoid: bool) -> Vec<(usize, f32)> {
    let p: Vec<f32> = if sigmoid { logits.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect() } else { crate::model::softmax_vec(logits) };
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|a, b| p[*b].partial_cmp(&p[*a]).unwrap_or(std::cmp::Ordering::Equal));
    idx.into_iter().take(k).map(|i| (i, p[i])).collect()
}

/// Word error rate (or character error rate with `chars`) after lower-casing and dropping
/// punctuation: edit distance over reference length.
pub fn error_rate(reference: &str, hypothesis: &str, chars: bool) -> (usize, usize) {
    let clean = |s: &str| -> String { s.to_lowercase().chars().map(|c| if c.is_alphanumeric() || c == '\'' || c.is_whitespace() { c } else { ' ' }).collect() };
    let (r, h) = (clean(reference), clean(hypothesis));
    let split = |s: &str| -> Vec<String> {
        if chars {
            s.split_whitespace().collect::<Vec<_>>().join(" ").chars().map(String::from).collect()
        } else {
            s.split_whitespace().map(String::from).collect()
        }
    };
    let (r, h) = (split(&r), split(&h));
    let mut prev: Vec<usize> = (0..=h.len()).collect();
    for i in 1..=r.len() {
        let mut cur = vec![i; h.len() + 1];
        for j in 1..=h.len() {
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + usize::from(r[i - 1] != h[j - 1]));
        }
        prev = cur;
    }
    (prev[h.len()], r.len())
}

impl AudioModel {
    /// Whether it turns a text into sound.
    pub fn speaks(&self) -> bool {
        matches!(self, AudioModel::Vits(_) | AudioModel::SpeechT5(_) | AudioModel::MusicGen(_))
    }

    /// The sound it makes of a text, the same every time, and its rate. A voice speaks the whole
    /// text; music lasts `seconds`.
    pub fn say(&self, text: &str, seconds: f32) -> Result<(Vec<f32>, u32)> {
        match self {
            AudioModel::Vits(v) => v.synthesize(text, &v.deterministic(), |_| {}).map(|s| (s.waveform, s.sample_rate)),
            AudioModel::SpeechT5(m) => {
                let voice = m.default_speaker.clone().unwrap_or_else(|| vec![0.0; m.speaker_dim]);
                m.synthesize(Ok(text), &voice, &Default::default(), |_, _| crate::stop::check().is_ok()).map(|s| (s.waveform, s.sample_rate))
            }
            AudioModel::MusicGen(m) => {
                let steps = m.steps_for(seconds).min(m.max_positions.saturating_sub(1)).max(m.codebooks + 1);
                let o = crate::musicgen::Options { steps, guidance: m.default_guidance, sample: true, top_k: m.default_top_k, temperature: m.default_temperature, seed: 7 };
                m.generate(&m.tokenize(text), &o, |_| crate::stop::check().is_ok()).map(|g| (g.audio, g.sampling_rate))
            }
            _ => bail!("This model listens, it does not speak"),
        }
    }
}
