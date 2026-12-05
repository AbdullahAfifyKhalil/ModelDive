//! Vision-language models: a vision tower + connector joined to the decoder-only engine
//! (`model::Model`) through the multimodal prefix — the connector's rows replace the token
//! embeddings at the image placeholder positions (`Controls::inputs`). The KV cache, probes and
//! generation are the LLM engine's own.
//!
//! Architectures: SmolVLM / Idefics3 (`vlm_idefics3`), LLaVA and LLaVA-NeXT (`vlm_llava`),
//! Qwen2-VL / Qwen2.5-VL with M-RoPE (`vlm_qwen`), PaliGemma with its prefix-LM mask
//! (`vlm_pali`). Others (LLaVA-OneVision, mmproj GGUF pairs, …) are refused with a reason.

use std::path::{Path, PathBuf};

use modeldive_core::{bail, Json, Result, Source};

use crate::image::Image;
use crate::model::{Cache, Controls, Model, Trace};
use crate::template::{Template, Value};
use crate::vlm_idefics3::Idefics3;
use crate::vlm_llava::Llava;
use crate::vlm_pali::Pali;
use crate::vlm_qwen::QwenVl;
use crate::Tokenizer;

pub enum Arch {
    Idefics3(Idefics3),
    Llava(Llava),
    Qwen(QwenVl),
    Pali(Pali),
}

pub struct Vlm {
    pub folder: PathBuf,
    pub llm: Model,
    pub tokenizer: Tokenizer,
    pub arch: Arch,
    pub template: String,
    pub image_token: u32,
    pub eos: Vec<u32>,
    pub model_type: String,
    source: Box<dyn Source>,
}

/// A prompt with its pictures, ready to run.
pub struct Prompt {
    pub text: String,
    pub ids: Vec<u32>,
    /// Every tile's pixels, in order (`3 × S × S`; Qwen2-VL: one picture's patch rows).
    pub pixels: Vec<Vec<f32>>,
    pub tile: usize,
    /// The shown tiles (8-bit), for the interface.
    pub tiles: Vec<Image>,
    /// Per picture: (rows, cols, first tile).
    pub layout: Vec<(usize, usize, usize)>,
    /// Where the feature rows go: the image-token positions, in order.
    pub places: Vec<usize>,
    /// Per picture: Qwen2-VL's patch grid (rows, cols); others (0, 0).
    pub grids: Vec<(usize, usize)>,
    /// Per picture: its original (height, width).
    pub sizes: Vec<(usize, usize)>,
}

/// One generated answer.
pub struct Answer {
    pub ids: Vec<u32>,
    pub text: String,
    pub encode_seconds: f64,
    pub prefill_seconds: f64,
    pub tokens_per_second: f64,
}

fn read(folder: &Path, f: &str) -> Json {
    std::fs::read_to_string(folder.join(f)).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or_default()
}

/// Whether a folder's config is a vision-language model this runner takes.
pub fn supports(config: &Json) -> bool {
    crate::vlm_idefics3::supports(config) || crate::vlm_llava::supports(config) || crate::vlm_qwen::supports(config) || crate::vlm_pali::supports(config)
}

/// The family and its parts, from a config (for the model's description).
pub fn describe(config: &Json) -> &'static str {
    let mt = config.get("model_type").and_then(Json::as_str).unwrap_or("");
    match mt {
        "idefics3" | "smolvlm" => "SmolVLM / Idefics3: SigLIP tower, pixel-shuffle connector",
        "llava_next" => "LLaVA-NeXT: CLIP tower with any-resolution tiles, two-layer projector",
        "qwen2_vl" => "Qwen2-VL: native-resolution ViT with 2 × 2 merger, M-RoPE",
        "qwen2_5_vl" => "Qwen2.5-VL: windowed native-resolution ViT with 2 × 2 merger, M-RoPE",
        "paligemma" => "PaliGemma: SigLIP tower, linear projector, Gemma with a bidirectional prefix",
        _ if config.get("mm_projector_type").is_some() => "LLaVA (original layout): CLIP tower, two-layer projector",
        _ => "LLaVA: CLIP / SigLIP tower, two-layer projector",
    }
}

/// A reason a vision-language config is not run, for the families this runner does not take.
pub fn refusal(config: &Json) -> Option<String> {
    let mt = config.get("model_type").and_then(Json::as_str).unwrap_or("");
    if crate::vlm_llava::onevision(config) {
        return Some("LLaVA-OneVision is not run yet: its anyres-max tiling with feature downsampling is not built. ModelDive runs LLaVA, LLaVA-NeXT, Qwen2-VL, Qwen2.5-VL, PaliGemma and SmolVLM / Idefics3.".into());
    }
    let other = ["llava_next_video", "video_llava", "vipllava", "qwen3_vl", "qwen3_vl_moe", "qwen2_5_omni", "gemma3", "mllama", "idefics2", "internvl", "pixtral", "mistral3", "llama4"];
    other.contains(&mt).then(|| format!("{mt} vision-language models are not run yet; ModelDive runs LLaVA, LLaVA-NeXT, Qwen2-VL, Qwen2.5-VL, PaliGemma and SmolVLM / Idefics3 natively."))
}

/// The chat template a processor ships (chat_template.json / .jinja / tokenizer_config.json).
fn template_of(folder: &Path, source: &dyn Source) -> Option<String> {
    if let Some(t) = read(folder, "chat_template.json").get("chat_template").and_then(Json::as_str) {
        return Some(t.to_string());
    }
    if let Some(t) = read(folder, "processor_config.json").get("chat_template").and_then(Json::as_str) {
        return Some(t.to_string());
    }
    if let Ok(t) = std::fs::read_to_string(folder.join("chat_template.jinja")) {
        return Some(t);
    }
    crate::gguf::chat_template(source)
}

pub fn open(path: &Path) -> Result<Vlm> {
    let folder = if path.is_dir() { path.to_path_buf() } else { path.parent().map(Path::to_path_buf).unwrap_or_default() };
    let config = read(&folder, "config.json");
    if !supports(&config) {
        if let Some(r) = refusal(&config) {
            bail!("{r}");
        }
        bail!("{} is not a vision-language model ModelDive runs (LLaVA, Qwen2-VL, PaliGemma, SmolVLM)", folder.display());
    }
    let source = crate::gguf::open(&folder)?;
    let llm = Model::load(source.as_ref(), &|_, _| {})?;
    let tokenizer = crate::gguf::tokenizer(source.as_ref())?;
    let s = source.as_ref();
    let (arch, default_template, placeholder) = if crate::vlm_idefics3::supports(&config) {
        (Arch::Idefics3(Idefics3::load(s, &config)?), crate::vlm_idefics3::DEFAULT_TEMPLATE, "<image>")
    } else if crate::vlm_llava::supports(&config) {
        (Arch::Llava(Llava::load(s, &config)?), crate::vlm_llava::ORIGINAL_TEMPLATE, "<image>")
    } else if crate::vlm_qwen::supports(&config) {
        (Arch::Qwen(QwenVl::load(s, &config)?), QWEN_TEMPLATE, "<|image_pad|>")
    } else {
        (Arch::Pali(Pali::load(s, &config)?), "", "<image>")
    };
    let original = matches!(&arch, Arch::Llava(l) if l.original);
    let image_token = if original {
        0
    } else {
        ["image_token_id", "image_token_index"]
            .iter()
            .find_map(|k| config.get(k).and_then(Json::as_i64))
            .map(|v| v as u32)
            .or_else(|| tokenizer.id(placeholder))
            .ok_or_else(|| modeldive_core::Error::new(format!("The tokenizer has no {placeholder} token")))?
    };
    let template = template_of(&folder, source.as_ref()).unwrap_or_else(|| default_template.to_string());
    let mut eos = tokenizer.eos.clone();
    let gc = read(&folder, "generation_config.json");
    match gc.get("eos_token_id") {
        Some(Json::Int(i)) => eos.push(*i as u32),
        Some(Json::Array(a)) => eos.extend(a.iter().filter_map(Json::as_i64).map(|i| i as u32)),
        _ => {}
    }
    for t in ["<end_of_utterance>", "<|im_end|>"] {
        if let Some(e) = tokenizer.id(t) {
            eos.push(e);
        }
    }
    let model_type = config.get("model_type").and_then(Json::as_str).unwrap_or("idefics3").to_string();
    Ok(Vlm { folder, llm, tokenizer, arch, template, image_token, eos, model_type, source })
}

/// A Qwen2-VL chat template for a folder that ships none.
const QWEN_TEMPLATE: &str = "{% for message in messages %}{% if loop.first and message['role'] != 'system' %}<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n{% endif %}<|im_start|>{{ message['role'] }}\n{% if message['content'] is string %}{{ message['content'] }}<|im_end|>\n{% else %}{% for content in message['content'] %}{% if content['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>{% elif content['type'] == 'text' %}{{ content['text'] }}{% endif %}{% endfor %}<|im_end|>\n{% endif %}{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

impl Vlm {
    pub fn source(&self) -> &dyn Source {
        self.source.as_ref()
    }

    /// The architecture's name for the interface.
    pub fn family(&self) -> &'static str {
        match &self.arch {
            Arch::Idefics3(_) => "SmolVLM / Idefics3",
            Arch::Llava(l) if l.newline.is_some() => "LLaVA-NeXT",
            Arch::Llava(_) => "LLaVA",
            Arch::Qwen(q) if q.tower.qwen2 => "Qwen2-VL",
            Arch::Qwen(_) => "Qwen2.5-VL",
            Arch::Pali(_) => "PaliGemma",
        }
    }

    fn placeholder(&self) -> &'static str {
        match self.arch {
            Arch::Qwen(_) => "<|image_pad|>",
            _ => "<image>",
        }
    }

    /// The rendered chat text for the turns (role, pictures, text). PaliGemma has no chat: its
    /// prompt is the last user text after the pictures.
    pub fn chat_text(&self, turns: &[(String, usize, String)]) -> Result<String> {
        if matches!(self.arch, Arch::Pali(_)) {
            let images: usize = turns.iter().map(|t| t.1).sum();
            let q = turns.iter().rev().find(|t| t.0 == "user").map(|t| t.2.as_str()).unwrap_or("");
            let bos = self.tokenizer.start_token.or(self.tokenizer.bos).map(|b| self.tokenizer.token(b).to_string()).unwrap_or_else(|| "<bos>".into());
            return Ok(format!("{}{bos}{q}\n", "<image>".repeat(images)));
        }
        let msgs: Vec<Json> = turns
            .iter()
            .map(|(role, images, text)| {
                let mut content: Vec<Json> = (0..*images).map(|_| modeldive_core::obj! { "type" => "image" }).collect();
                content.push(modeldive_core::obj! { "type" => "text", "text" => text.clone() });
                modeldive_core::obj! { "role" => role.clone(), "content" => Json::Array(content) }
            })
            .collect();
        let t = Template::parse(&self.template)?;
        let bos = self.tokenizer.bos.map(|b| self.tokenizer.token(b).to_string()).unwrap_or_default();
        let eos = self.tokenizer.eos.first().map(|&e| self.tokenizer.token(e).to_string()).unwrap_or_default();
        t.render(&[("messages", Value::from_json(&Json::Array(msgs))), ("add_generation_prompt", Value::Bool(true)), ("bos_token", Value::str(&bos)), ("eos_token", Value::str(&eos))])
    }

    /// Lay out a rendered prompt (one image placeholder per picture) with its pictures, as the
    /// processor does.
    pub fn prepare(&self, text: &str, images: &[Image]) -> Result<Prompt> {
        let ph = self.placeholder();
        let parts: Vec<&str> = text.split(ph).collect();
        if parts.len() - 1 != images.len() {
            bail!("The prompt has {} {ph} places for {} pictures", parts.len() - 1, images.len());
        }
        let (mut pixels, mut tiles, mut layout, mut grids, mut sizes, mut counts, mut expansions) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut tile = 0;
        for img in images {
            sizes.push((img.height, img.width));
            let first = tiles.len();
            match &self.arch {
                Arch::Idefics3(a) => {
                    let t = a.tiles(img);
                    layout.push((t.rows, t.cols, first));
                    expansions.push(a.placeholder(t.rows, t.cols));
                    counts.push(t.tiles.len() * a.seq_len);
                    for x in t.tiles {
                        pixels.push(a.pixels(&x));
                        tiles.push(x);
                    }
                    grids.push((0, 0));
                    tile = a.tile;
                }
                Arch::Llava(a) => {
                    let l = a.lay_out(img);
                    layout.push((l.rows, l.cols, first));
                    expansions.push("<image>".repeat(l.tokens));
                    counts.push(l.tokens);
                    for x in l.tiles {
                        pixels.push(a.pixels(&x));
                        tiles.push(a.prep.apply(&x).shown);
                    }
                    grids.push((0, 0));
                    tile = a.tile;
                }
                Arch::Qwen(a) => {
                    let (p, shown) = a.prepare(img)?;
                    let n = a.tokens((p.grid_h, p.grid_w));
                    layout.push((0, 0, first));
                    expansions.push(ph.repeat(n));
                    counts.push(n);
                    grids.push((p.grid_h, p.grid_w));
                    pixels.push(p.patches);
                    tiles.push(shown);
                }
                Arch::Pali(a) => {
                    layout.push((0, 0, first));
                    expansions.push("<image>".repeat(a.tokens));
                    counts.push(a.tokens);
                    pixels.push(a.pixels(img));
                    tiles.push(a.shown(img));
                    grids.push((0, 0));
                    tile = a.tile;
                }
            }
        }
        let original = matches!(&self.arch, Arch::Llava(l) if l.original);
        let (full, ids) = if original {
            // LLaVA's tokenizer_image_token: each piece on its own, the start token once.
            let mut ids: Vec<u32> = self.tokenizer.bos.into_iter().collect();
            let mut full = String::new();
            for (k, part) in parts.iter().enumerate() {
                if k > 0 {
                    ids.extend(std::iter::repeat_n(self.image_token, counts[k - 1]));
                    full += &expansions[k - 1];
                }
                ids.extend(self.tokenizer.encode_bare(part));
                full += part;
            }
            (full, ids)
        } else {
            let mut full = parts[0].to_string();
            for (e, rest) in expansions.iter().zip(&parts[1..]) {
                full += e;
                full += rest;
            }
            let ids = if matches!(self.arch, Arch::Pali(_)) { self.tokenizer.encode_bare(&full) } else { self.tokenizer.encode(&full) };
            (full, ids)
        };
        let want: usize = counts.iter().sum();
        let places: Vec<usize> = if original {
            let mut v = Vec::new();
            // Positions in order: recompute from the piece lengths.
            let mut at = self.tokenizer.bos.is_some() as usize;
            for (k, part) in parts.iter().enumerate() {
                if k > 0 {
                    v.extend(at..at + counts[k - 1]);
                    at += counts[k - 1];
                }
                at += self.tokenizer.encode_bare(part).len();
            }
            v
        } else {
            ids.iter().enumerate().filter(|(_, &t)| t == self.image_token).map(|(i, _)| i).collect()
        };
        if places.len() != want {
            bail!("The prompt tokenized into {} image tokens; the pictures need {want}", places.len());
        }
        Ok(Prompt { text: full, ids, pixels, tile, tiles, layout, places, grids, sizes })
    }

    /// The connector's output for every picture, in prompt order (`image tokens × hidden`).
    pub fn features(&self, prompt: &Prompt) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        match &self.arch {
            Arch::Idefics3(a) => {
                for p in &prompt.pixels {
                    crate::stop::check()?;
                    out.extend(a.features(p)?);
                }
            }
            Arch::Llava(a) => {
                for (k, &(rows, cols, first)) in prompt.layout.iter().enumerate() {
                    crate::stop::check()?;
                    let n = if a.pinpoints.is_empty() { 1 } else { 1 + rows * cols };
                    out.extend(a.features(&prompt.pixels[first..first + n], rows, cols, prompt.sizes[k])?);
                }
            }
            Arch::Qwen(a) => {
                for (k, p) in prompt.pixels.iter().enumerate() {
                    crate::stop::check()?;
                    let size = (prompt.tiles[k].height, prompt.tiles[k].width);
                    out.extend(a.features(p, prompt.grids[k], size)?);
                }
            }
            Arch::Pali(a) => {
                for p in &prompt.pixels {
                    crate::stop::check()?;
                    out.extend(a.projected(p)?);
                }
            }
        }
        Ok(out)
    }

    /// The multimodal prefix: feature rows at the image-token positions, in order, with the
    /// family's positions and mask.
    pub fn controls(&self, prompt: &Prompt, features: &[f32]) -> Result<Controls> {
        let d = self.llm.hidden;
        if d == 0 || features.len() != prompt.places.len() * d {
            bail!("{} image places but {} feature rows of width {d}", prompt.places.len(), features.len() / d.max(1));
        }
        let scale = match &self.arch {
            Arch::Pali(a) => a.scale,
            _ => 1.0,
        };
        let inputs = prompt.places.iter().enumerate().map(|(k, &p)| (p, features[k * d..(k + 1) * d].iter().map(|v| v * scale).collect())).collect();
        let mut c = Controls { inputs, ..Default::default() };
        match &self.arch {
            Arch::Qwen(a) => {
                let m = a.tower.merge.max(1);
                let merged: Vec<(usize, usize)> = prompt.grids.iter().map(|&(h, w)| (h / m, w / m)).collect();
                let (pos, shift) = crate::vlm_qwen::rope_index(&prompt.ids, self.image_token, &merged);
                c.positions_3d = pos.into_iter().enumerate().collect();
                c.position_shift = shift;
            }
            Arch::Pali(_) => {
                c.bidirectional = prompt.ids.len();
                c.position_shift = 1;
            }
            _ => {}
        }
        Ok(c)
    }

    /// Run the prompt (image rows spliced in) and return logits at every position.
    pub fn logits(&self, prompt: &Prompt, features: &[f32], cache: &mut Cache) -> Result<Vec<f32>> {
        let controls = self.controls(prompt, features)?;
        let mut trace = Trace::default();
        self.llm.forward(&prompt.ids, cache, &controls, Default::default(), &mut trace)
    }

    /// Greedy answer; `on_token` sees each new piece of text and returns false to stop.
    pub fn generate(&self, prompt: &Prompt, max_new: usize, on_token: impl FnMut(&str) -> bool) -> Result<Answer> {
        self.generate_with(prompt, max_new, &crate::inspect::Sampling::greedy(), on_token)
    }

    /// Answer with sampling (temperature, top-k/p, min-p, penalties, seed) as Chat does for text models.
    pub fn generate_with(&self, prompt: &Prompt, max_new: usize, s: &crate::inspect::Sampling, mut on_token: impl FnMut(&str) -> bool) -> Result<Answer> {
        if prompt.ids.is_empty() {
            bail!("Cannot generate from an empty prompt");
        }
        let mut rng = crate::inspect::Rng::new(s.seed);
        let mut pick = |l: &[f32], hist: &[u32]| {
            let mut l = l.to_vec();
            crate::inspect::penalize(&mut l, hist, s);
            crate::inspect::sample(&l, s, &mut rng)
        };
        let t0 = std::time::Instant::now();
        let features = self.features(prompt)?;
        let encode_seconds = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        let mut cache = self.llm.new_cache();
        let prefill = self.controls(prompt, &features)?;
        let mut trace = Trace::default();
        let logits = self.llm.forward(&prompt.ids, &mut cache, &prefill, Default::default(), &mut trace)?;
        let prefill_seconds = t1.elapsed().as_secs_f64();
        let v = self.llm.vocab;
        if v == 0 || logits.len() < v {
            bail!("The language model produced no logits");
        }
        let mut next = pick(&logits[logits.len() - v..], &[]);
        let mut ids = Vec::new();
        let t2 = std::time::Instant::now();
        // Later tokens keep the prompt's position shift (M-RoPE, PaliGemma's 1-based positions).
        let controls = Controls { position_shift: prefill.position_shift, ..Default::default() };
        let mut shown = String::new();
        while ids.len() < max_new && !self.eos.contains(&next) {
            ids.push(next);
            let text = self.tokenizer.decode(&ids, true);
            // Do not commit incomplete trailing multi-byte UTF-8 replacement characters into `shown`,
            // so subsequent tokens completing an emoji/CJK/Arabic character keep streaming smoothly.
            let safe = text.trim_end_matches('\u{FFFD}');
            if safe.len() > shown.len() && safe.starts_with(&shown) {
                let more = on_token(&safe[shown.len()..]);
                shown = safe.to_string();
                if !more {
                    break;
                }
            }
            if ids.len() == max_new {
                break;
            }
            let l = self.llm.forward(&[next], &mut cache, &controls, Default::default(), &mut trace)?;
            next = pick(&l, &ids);
        }
        let gen = t2.elapsed().as_secs_f64();
        Ok(Answer { text: self.tokenizer.decode(&ids, true), tokens_per_second: if gen > 0.0 { ids.len() as f64 / gen } else { 0.0 }, ids, encode_seconds, prefill_seconds })
    }

    /// Ask one question about pictures.
    pub fn ask(&self, images: &[Image], question: &str, max_new: usize, on_token: impl FnMut(&str) -> bool) -> Result<(Prompt, Answer)> {
        let text = self.chat_text(&[("user".into(), images.len(), question.to_string())])?;
        let prompt = self.prepare(&text, images)?;
        let answer = self.generate(&prompt, max_new, on_token)?;
        Ok((prompt, answer))
    }

    /// Image tokens one picture of `width × height` becomes (for estimates before running).
    pub fn image_tokens(&self, width: usize, height: usize) -> usize {
        let img = Image { width: width.max(1), height: height.max(1), rgb: vec![0.0; width.max(1) * height.max(1) * 3] };
        match &self.arch {
            Arch::Idefics3(a) => a.tiles(&img).tiles.len() * a.seq_len,
            Arch::Llava(a) => a.lay_out(&img).tokens,
            Arch::Qwen(a) => {
                let f = a.tower.patch * a.tower.merge;
                let (h, w) = crate::vision::smart_resize(img.height, img.width, f, a.options.min_pixels, a.options.max_pixels);
                a.tokens((h / a.tower.patch, w / a.tower.patch))
            }
            Arch::Pali(a) => a.tokens,
        }
    }
}

pub fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .filter(|(_, x)| x.is_finite())
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

/// Feature rows (`n × d`) for the positions of `image_token` in `ids`, in order.
pub fn splice(ids: &[u32], image_token: u32, features: &[f32], d: usize) -> Result<Vec<(usize, Vec<f32>)>> {
    let places: Vec<usize> = ids.iter().enumerate().filter(|(_, &t)| t == image_token).map(|(i, _)| i).collect();
    if d == 0 || features.len() != places.len() * d {
        bail!("{} image places but {} feature rows of width {d}", places.len(), features.len() / d.max(1));
    }
    Ok(places.into_iter().enumerate().map(|(k, p)| (p, features[k * d..(k + 1) * d].to_vec())).collect())
}
