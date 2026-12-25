//! Encoder–decoder text models (Marian / OPUS-MT, BART, mBART, Pegasus, BlenderBot, M2M100 /
//! NLLB, T5 / Flan-T5 / mT5 / ByT5), run so that both halves can be watched.
//!
//! The encoder reads the whole source once. The decoder then writes a token at a time; each of
//! its layers looks back at what it has written so far (self-attention, cached) and across at
//! the source (cross-attention, whose keys and values are computed once). `generate_live`
//! reports every step — the running and finished beams of a beam search too — and
//! `translate_live` keeps the older per-token view of a greedy run.
//!
//! The families' layouts are read in `s2s_arch`, the passes are in `s2s_run`, generation
//! (transformers' processors, greedy, sampling, beam search) in `s2s_gen`, tokenisers in `s2s_tok`.

use std::path::{Path, PathBuf};

use modeldive_core::{Json, Result};

use crate::inspect::{argmax, Flow, Sampling, Step};
use crate::model::softmax_vec;
pub use crate::s2s_arch::Family;
use crate::s2s_arch::Weights;
pub use crate::s2s_gen::{Beam, EarlyStop, GenConfig, Generated, StepInfo};
pub use crate::s2s_run::Probe;
pub use crate::s2s_tok::LangStyle;
use crate::s2s_tok::S2sTokenizer;

/// A loaded encoder–decoder model with its tokenizer.
pub struct Seq2Seq {
    pub folder: PathBuf,
    pub model_type: String,
    pub family: Family,
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub max_length: usize,
    pub eos: u32,
    pub pad: u32,
    pub unk: u32,
    pub decoder_start: u32,
    /// The model's own generation settings (generation_config.json / config.json).
    pub gen: GenConfig,
    /// T5 task prefixes from config.json's `task_specific_params` (task, prefix).
    pub prefixes: Vec<(String, String)>,
    /// `task_specific_params` as they are (task, settings), applied by `config_for_task`.
    pub tasks: Vec<(String, Json)>,
    w: Weights,
    tok: S2sTokenizer,
}

/// Where a translation is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// The encoder has read the source; no target token yet.
    Encoding,
    /// A target token has just been chosen.
    Decoding,
}

/// The inside of one translation step.
#[derive(Debug, Clone, Default)]
pub struct Seq2SeqLive {
    pub phase: Option<Phase>,
    /// The source sentence's pieces (with `▁` for spaces), ending in `</s>`.
    pub source_tokens: Vec<String>,
    /// Per encoder layer: heads × source × source self-attention (filled in the Encoding event).
    pub encoder_attention: Vec<Vec<f32>>,
    /// Per encoder layer (embedding first): the size of each source token's vector.
    pub encoder_norms: Vec<Vec<f32>>,
    /// Target position of the token the decoder just read (0 = the start token).
    pub position: usize,
    /// Per decoder layer: heads × (position + 1) — where the newest token looked in the translation so far.
    pub self_attention: Vec<Vec<f32>>,
    /// Per decoder layer: heads × source length — where it looked in the source sentence.
    pub cross_attention: Vec<Vec<f32>>,
    /// Per decoder layer (embedding first): the size of the newest token's vector.
    pub decoder_norms: Vec<f32>,
    /// Per decoder layer: the output head's top guess from that layer's state, and its probability.
    pub lens: Vec<(u32, f32)>,
    /// Seconds the encoder took (the same in every event).
    pub encoder_seconds: f64,
    /// Seconds this decoder step took.
    pub seconds: f64,
}

/// A finished translation (greedy, through `translate_live`).
#[derive(Debug, Clone)]
pub struct Translation {
    pub text: String,
    /// The target ids written (without the start token, with the final `</s>` if reached).
    pub ids: Vec<u32>,
    pub steps: Vec<Step>,
}

/// The encoder's output for one sentence, kept while decoding.
pub struct Encoded {
    pub ids: Vec<u32>,
    pub pieces: Vec<String>,
    /// source length × hidden.
    pub states: Vec<f32>,
    pub attention: Vec<Vec<f32>>,
    pub norms: Vec<Vec<f32>>,
    pub seconds: f64,
}

/// What `generate_live` reports.
pub enum Event<'a> {
    Encoded(&'a Encoded),
    Step(&'a StepInfo<'a>),
}

impl Seq2Seq {
    /// The model's tokenizer (source and target share it).
    pub fn tokenizer(&self) -> &S2sTokenizer {
        &self.tok
    }

    /// Open a model folder (config.json, weights, tokenizer files).
    pub fn open(path: &Path) -> Result<Seq2Seq> {
        let source = modeldive_core::open(path)?;
        let folder = source.folder();
        let c = source.config();
        let w = crate::s2s_arch::load(source.as_ref(), &c)?;
        let tok = S2sTokenizer::open(&folder, &w.model_type, &c)?;
        let mut gen = GenConfig::from_model(&folder, &c);
        if w.family == crate::s2s_arch::Family::Marian && !gen.bad_words.iter().any(|b| b == &[tok.pad]) {
            // Marian never writes padding (transformers bans it at every step).
            gen.bad_words.push(vec![tok.pad]);
        }
        let tasks: Vec<(String, Json)> = c.get("task_specific_params").and_then(Json::as_object).map(<[(String, Json)]>::to_vec).unwrap_or_default();
        let prefixes = c
            .get("task_specific_params")
            .and_then(Json::as_object)
            .unwrap_or(&[])
            .iter()
            .filter_map(|(task, v)| v.get("prefix").and_then(Json::as_str).map(|p| (task.clone(), p.to_string())))
            .collect();
        Ok(Seq2Seq {
            folder,
            model_type: w.model_type.clone(),
            family: w.family,
            hidden: w.hidden,
            heads: w.heads,
            head_dim: w.head_dim,
            vocab: w.vocab,
            max_length: gen.max_length.max(2),
            eos: gen.eos.first().copied().unwrap_or(tok.eos),
            pad: tok.pad,
            unk: tok.unk,
            decoder_start: gen.decoder_start,
            gen,
            prefixes,
            tasks,
            w,
            tok,
        })
    }

    pub fn encoder_layers(&self) -> usize {
        self.w.encoder.layers.len()
    }
    pub fn decoder_layers(&self) -> usize {
        self.w.decoder.layers.len()
    }

    /// The (shared) embedding row of a token id, unscaled; empty when the id is out of range.
    pub fn embedding(&self, id: u32) -> Vec<f32> {
        if id as usize >= self.vocab {
            return Vec::new();
        }
        let mut row = vec![0f32; self.hidden];
        self.w.embed.row(id as usize, &mut row);
        row
    }

    /// The text of a vocabulary entry.
    pub fn token(&self, id: u32) -> &str {
        self.tok.token(id)
    }

    /// A token as the views show it (spaces for `▁` / `Ġ`).
    pub fn display(&self, id: u32) -> String {
        self.tok.display(id)
    }

    /// Language codes the model reads or writes (code, id), and where the source code goes.
    pub fn languages(&self) -> (&[(String, u32)], LangStyle) {
        (&self.tok.languages, self.tok.style)
    }

    /// Source text to (pieces, ids) with the model's special tokens.
    pub fn tokenize(&self, text: &str) -> (Vec<String>, Vec<u32>) {
        self.tok.encode(text, None)
    }

    /// Source text with a source language code (mBART, M2M100, NLLB).
    pub fn tokenize_lang(&self, text: &str, lang: Option<&str>) -> (Vec<String>, Vec<u32>) {
        self.tok.encode(text, lang)
    }

    /// Written ids to text (special tokens left out).
    pub fn detokenize(&self, ids: &[u32]) -> String {
        self.tok.decode(ids)
    }

    /// Generation settings for translating into `target` (forced first token or decoder start).
    pub fn config_for(&self, mut g: GenConfig, target: Option<&str>) -> GenConfig {
        if let Some(id) = target.and_then(|t| self.tok.lang_id(t)) {
            match self.tok.style {
                LangStyle::Suffix => g.decoder_start = id,
                LangStyle::Prefix => g.forced_bos = Some(id),
                _ => {}
            }
        }
        g
    }

    /// The model's settings for a task (`summarization`, `translation_en_to_de`…: transformers'
    /// pipelines apply `task_specific_params` the same way), and its text prefix.
    pub fn config_for_task(&self, task: &str) -> (GenConfig, String) {
        let Some((_, t)) = self.tasks.iter().find(|(k, _)| k == task) else { return (self.gen.clone(), String::new()) };
        (crate::s2s_gen::with_options(self.gen.clone(), t), t.get("prefix").and_then(Json::as_str).unwrap_or("").to_string())
    }

    /// Run the encoder over source ids.
    pub fn encode_ids(&self, ids: &[u32], pieces: Vec<String>) -> Result<Encoded> {
        let started = std::time::Instant::now();
        let out = self.w.encode(ids, true)?;
        Ok(Encoded { ids: ids.to_vec(), pieces, states: out.states, attention: out.attention, norms: out.norms, seconds: started.elapsed().as_secs_f64() })
    }

    /// Run the encoder over a source sentence.
    pub fn encode(&self, text: &str) -> Result<Encoded> {
        let (pieces, ids) = self.tokenize(text);
        self.encode_ids(&ids, pieces)
    }

    /// The logit lens of a probe: each decoder layer's top guess and its probability.
    pub fn lens(&self, probe: &Probe) -> Vec<(u32, f32)> {
        self.w
            .lens(probe)
            .chunks(self.vocab)
            .map(|row| {
                let p = softmax_vec(row);
                let best = argmax(&p);
                (best, p[best as usize])
            })
            .collect()
    }

    /// The logit lens with each decoder layer's `k` best guesses (best first).
    pub fn lens_top(&self, probe: &Probe, k: usize) -> Vec<Vec<(u32, f32)>> {
        self.w
            .lens(probe)
            .chunks(self.vocab.max(1))
            .map(|row| {
                let p = softmax_vec(row);
                let mut idx: Vec<usize> = (0..p.len()).collect();
                let k = k.min(idx.len());
                if k > 0 {
                    idx.select_nth_unstable_by(k - 1, |a, b| p[*b].total_cmp(&p[*a]));
                }
                idx.truncate(k);
                idx.sort_by(|a, b| p[*b].total_cmp(&p[*a]));
                idx.into_iter().map(|i| (i as u32, p[i])).collect()
            })
            .collect()
    }

    /// Encode `ids` and generate with `g`, reporting the encoder and then every step.
    pub fn generate_ids(&self, ids: &[u32], pieces: Vec<String>, g: &GenConfig, mut on: impl FnMut(Event) -> Flow) -> Result<(Encoded, Generated)> {
        let encoded = self.encode_ids(ids, pieces)?;
        if matches!(on(Event::Encoded(&encoded)), Flow::Stop) {
            return Ok((encoded, Generated { ids: Vec::new(), score: 0.0, beams: Vec::new(), steps: Vec::new() }));
        }
        let enc = crate::s2s_run::EncOut { states: encoded.states.clone(), attention: Vec::new(), norms: Vec::new() };
        let cross = self.w.cross_cache(&enc);
        let mut g = g.clone();
        g.max_length = g.max_length.min(self.w.max_positions().saturating_add(1));
        let out = crate::s2s_gen::generate(&self.w, &cross, &g, |info| on(Event::Step(info)))?;
        Ok((encoded, out))
    }

    /// Tokenise `text` (with a source language), encode it and generate.
    pub fn generate_live(&self, text: &str, lang: Option<&str>, g: &GenConfig, on: impl FnMut(Event) -> Flow) -> Result<(Encoded, Generated)> {
        let (pieces, ids) = self.tokenize_lang(text, lang);
        self.generate_ids(&ids, pieces, g, on)
    }

    /// Greedy (or sampled) generation with the older per-token report: `on_step` runs once after
    /// the encoder (phase `Encoding`, a `Step` whose token is `u32::MAX`) and after every token.
    pub fn translate_live(&self, text: &str, s: &Sampling, max_tokens: usize, mut on_step: impl FnMut(&Step, &Seq2SeqLive) -> Flow) -> Result<Translation> {
        let mut g = self.gen.clone().greedy(max_tokens.min(self.max_length.saturating_sub(1)).max(1));
        if s.temperature > 0.0 && s.top_k != 1 {
            g.do_sample = true;
            g.temperature = s.temperature;
            g.top_k = s.top_k;
            g.top_p = s.top_p;
            g.seed = s.seed;
        }
        let mut source_tokens = Vec::new();
        let mut encoder_norms = Vec::new();
        let mut encoder_seconds = 0.0;
        let (_, out) = self.generate_live(text, None, &g, |e| match e {
            Event::Encoded(enc) => {
                source_tokens = enc.pieces.clone();
                encoder_norms = enc.norms.clone();
                encoder_seconds = enc.seconds;
                let live = Seq2SeqLive { phase: Some(Phase::Encoding), source_tokens: enc.pieces.clone(), encoder_attention: enc.attention.clone(), encoder_norms: enc.norms.clone(), encoder_seconds: enc.seconds, ..Default::default() };
                let empty = Step { token: u32::MAX, probability: 0.0, entropy: 0.0, alternatives: Vec::new() };
                on_step(&empty, &live)
            }
            Event::Step(info) => {
                let probe = info.probe.cloned().unwrap_or_default();
                let live = Seq2SeqLive {
                    phase: Some(Phase::Decoding),
                    source_tokens: source_tokens.clone(),
                    encoder_attention: Vec::new(),
                    encoder_norms: encoder_norms.clone(),
                    position: info.position,
                    lens: self.lens(&probe),
                    self_attention: probe.self_attention,
                    cross_attention: probe.cross_attention,
                    decoder_norms: probe.norms,
                    encoder_seconds,
                    seconds: info.seconds,
                };
                on_step(info.step, &live)
            }
        })?;
        Ok(Translation { text: self.detokenize(&out.ids), ids: out.ids, steps: out.steps })
    }

    /// Greedy translation without the per-step reports.
    pub fn translate(&self, text: &str, max_tokens: usize) -> Result<Translation> {
        self.translate_live(text, &Sampling::greedy(), max_tokens, |_, _| Flow::Continue)
    }

    /// Raw logits for the first target token (after the start token), for checking numbers.
    pub fn first_logits_ids(&self, ids: &[u32], start: u32) -> Result<Vec<f32>> {
        let enc = self.w.encode(ids, false)?;
        let cross = self.w.cross_cache(&enc);
        let mut cache = vec![crate::s2s_run::KvCache::default()];
        Ok(self.w.step(&cross, &[start], &mut cache, 0, None)?.0)
    }

    /// Raw logits for every target position of a forced decoder input (teacher forcing).
    pub fn forced_logits(&self, ids: &[u32], decoder: &[u32]) -> Result<Vec<f32>> {
        let enc = self.w.encode(ids, false)?;
        let cross = self.w.cross_cache(&enc);
        let mut cache = vec![crate::s2s_run::KvCache::default()];
        let mut out = Vec::new();
        for (pos, &t) in decoder.iter().enumerate() {
            out.extend(self.w.step(&cross, &[t], &mut cache, pos, None)?.0);
        }
        Ok(out)
    }

    /// The arithmetic of one decoder step (`read`: the start token and what is written so far).
    pub fn glance(&self, src: &[u32], read: &[u32], layer: usize, head: usize) -> Result<crate::s2s_run::Glance> {
        self.w.glance(src, read, layer, head)
    }

    /// The output head's weights for one token, and its bias.
    pub fn word(&self, id: u32) -> (Vec<f32>, f32) {
        self.w.word(id as usize)
    }

    /// Teacher-force a finished output (`out`, without the start token) through the decoder and
    /// report each token as the final sequence chose it: probability, top-5 alternatives and the
    /// inside probe. Beam search writes the best beam only at the end; this replays it.
    pub fn replay(&self, src: &[u32], start: u32, out: &[u32]) -> Result<Vec<(Step, Probe)>> {
        let enc = self.w.encode(src, false)?;
        let cross = self.w.cross_cache(&enc);
        let mut cache = vec![crate::s2s_run::KvCache::default()];
        let mut prev = start;
        let mut steps = Vec::with_capacity(out.len());
        for (pos, &t) in out.iter().enumerate() {
            let (logits, probe) = self.w.step(&cross, &[prev], &mut cache, pos, Some(0))?;
            let p = softmax_vec(&logits);
            let mut order: Vec<usize> = (0..p.len()).collect();
            let k = 5.min(order.len());
            if k > 0 {
                order.select_nth_unstable_by(k - 1, |a, b| p[*b].total_cmp(&p[*a]));
            }
            order.truncate(k);
            order.sort_by(|a, b| p[*b].total_cmp(&p[*a]));
            let entropy = -p.iter().filter(|v| **v > 0.0).map(|v| v * v.log2()).sum::<f32>();
            let step = Step { token: t, probability: p.get(t as usize).copied().unwrap_or(0.0), entropy, alternatives: order.iter().map(|&i| (i as u32, p[i])).collect() };
            steps.push((step, probe.unwrap_or_default()));
            prev = t;
        }
        Ok(steps)
    }

    pub fn first_logits(&self, text: &str) -> Result<Vec<f32>> {
        self.first_logits_ids(&self.tokenize(text).1, self.decoder_start)
    }
}

/// Open an encoder–decoder model.
pub fn open(path: &Path) -> Result<Seq2Seq> {
    Seq2Seq::open(path)
}

/// Whether a config names an encoder–decoder family this runner reads.
pub fn supports(config: &Json) -> bool {
    config.get("model_type").and_then(Json::as_str).and_then(Family::from_model_type).is_some()
}
