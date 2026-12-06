//! Measuring an edit: perplexity, KL to the original on unrelated text, a behaviour score from
//! marker words, and greedy generations — each for a model with optional runtime controls (so a
//! candidate edit can be scored before any copy is written) or for two loaded models.

use std::path::Path;

use modeldive_core::{obj, Json, Result};

use crate::inspect::{Flow, Sampling, Session};
use crate::model::{Controls, Model, Record, Trace};
use crate::Tokenizer;

/// A loaded model with its tokenizer (CLI, tests); `lm()` borrows it as an `Lm`.
pub struct Loaded {
    pub model: Model,
    pub tok: Tokenizer,
}

impl Loaded {
    pub fn load(path: &Path) -> Result<Loaded> {
        let source = crate::gguf::open(path)?;
        let tok = crate::gguf::tokenizer(source.as_ref())?;
        let model = Model::load(source.as_ref(), &|_, _| {})?;
        Ok(Loaded { model, tok })
    }
    pub fn lm(&self) -> Lm<'_> {
        Lm { model: &self.model, tok: &self.tok }
    }
}

/// A language model and its tokenizer, borrowed (the app's open model or a `Loaded`).
#[derive(Clone, Copy)]
pub struct Lm<'a> {
    pub model: &'a Model,
    pub tok: &'a Tokenizer,
}

impl Lm<'_> {
    /// Tokens with the model's start token, if it uses one.
    pub fn encode(&self, t: &str) -> Vec<u32> {
        self.tok.with_start(self.tok.encode(t))
    }
    pub fn piece(&self, id: u32) -> String {
        self.tok.decode(&[id], false)
    }
}

/// Logits of every position (`[T·V]`).
pub fn logits(model: &Model, ids: &[u32], controls: &Controls) -> Result<Vec<f32>> {
    let mut cache = model.new_cache();
    let mut trace = Trace::default();
    model.forward(ids, &mut cache, controls, Record::default(), &mut trace)
}

pub fn log_softmax(x: &[f32]) -> Vec<f64> {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let s: f64 = x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln() + m;
    x.iter().map(|&v| v as f64 - s).collect()
}

/// Mean negative log-likelihood (nats) and token count over texts (each cut to `max_len`).
pub fn nll(model: &Model, texts: &[Vec<u32>], controls: &Controls) -> Result<(f64, usize)> {
    let v = model.vocab;
    let (mut sum, mut n) = (0f64, 0usize);
    for ids in texts.iter().filter(|t| t.len() > 1) {
        let l = logits(model, ids, controls)?;
        for i in 0..ids.len() - 1 {
            let lp = log_softmax(&l[i * v..(i + 1) * v]);
            sum -= lp[ids[i + 1] as usize];
            n += 1;
        }
    }
    Ok((sum / n.max(1) as f64, n))
}

pub fn perplexity(model: &Model, texts: &[Vec<u32>], controls: &Controls) -> Result<f64> {
    Ok(nll(model, texts, controls)?.0.exp())
}

/// Mean per-token KL(original ‖ edited) over every position of the texts.
pub fn kl(a: (&Model, &Controls), b: (&Model, &Controls), texts: &[Vec<u32>]) -> Result<f64> {
    let v = a.0.vocab;
    let (mut sum, mut n) = (0f64, 0usize);
    for ids in texts.iter().filter(|t| !t.is_empty()) {
        let la = logits(a.0, ids, a.1)?;
        let lb = logits(b.0, ids, b.1)?;
        for i in 0..ids.len() {
            let p = log_softmax(&la[i * v..(i + 1) * v]);
            let q = log_softmax(&lb[i * v..(i + 1) * v]);
            sum += p.iter().zip(&q).map(|(x, y)| x.exp() * (x - y)).sum::<f64>().max(0.0);
            n += 1;
        }
    }
    Ok(sum / n.max(1) as f64)
}

/// A behaviour measured at the next token: log of the probability mass on the A marker tokens
/// minus that on the B markers. The rate is the share of prompts where A wins.
#[derive(Debug, Clone, Default)]
pub struct Markers {
    pub a: Vec<u32>,
    pub b: Vec<u32>,
}

impl Markers {
    /// First token of each word, with and without a leading space.
    pub fn from_words(tok: &Tokenizer, a: &[String], b: &[String]) -> Markers {
        let ids = |words: &[String]| -> Vec<u32> {
            let mut v: Vec<u32> = Vec::new();
            for w in words {
                for form in [format!(" {}", w.trim()), w.trim().to_string()] {
                    if let Some(&t) = tok.encode(&form).first() {
                        if !v.contains(&t) {
                            v.push(t);
                        }
                    }
                }
            }
            v
        };
        Markers { a: ids(a), b: ids(b) }
    }
    pub fn is_empty(&self) -> bool {
        self.a.is_empty() || self.b.is_empty()
    }
}

/// (rate of prompts leaning to A, mean log-odds A vs B).
pub fn behaviour(model: &Model, prompts: &[Vec<u32>], m: &Markers, controls: &Controls) -> Result<(f64, f64)> {
    let v = model.vocab;
    let (mut wins, mut sum) = (0usize, 0f64);
    for ids in prompts {
        let l = logits(model, ids, controls)?;
        let lp = log_softmax(&l[(ids.len() - 1) * v..ids.len() * v]);
        let mass = |t: &[u32]| t.iter().map(|&i| lp[i as usize].exp()).sum::<f64>().max(1e-30).ln();
        let s = mass(&m.a) - mass(&m.b);
        sum += s;
        if s > 0.0 {
            wins += 1;
        }
    }
    let n = prompts.len().max(1) as f64;
    Ok((wins as f64 / n, sum / n))
}

pub fn generate(lm_model: &Model, tok: &Tokenizer, prompt: &str, controls: &Controls, max: usize) -> Result<String> {
    let ids = tok.with_start(tok.encode(prompt));
    let mut s = Session::new(lm_model);
    s.controls = controls.clone();
    let steps = s.generate(&ids, &Sampling::greedy(), max, &tok.eos, |_| Flow::Continue)?;
    Ok(tok.decode(&steps.iter().map(|s| s.token).collect::<Vec<_>>(), true))
}

/// Split a text into windows of `len` tokens (at most `count`).
pub fn windows(lm: &Lm<'_>, text: &str, len: usize, count: usize) -> Vec<Vec<u32>> {
    let ids = lm.tok.encode(text);
    ids.chunks(len.max(2)).filter(|c| c.len() > 1).take(count).map(|c| lm.tok.with_start(c.to_vec())).collect()
}

/// The text used for perplexity / KL when none is given.
pub fn default_text() -> &'static str {
    include_str!("../weights/calibration.txt")
}

/// Before / after on the same inputs, for the report.
pub fn compare(before: &Lm<'_>, after: &Lm<'_>, text: &[Vec<u32>], prompts: &[String], max_new: usize) -> Result<Json> {
    let none = Controls::default();
    let p0 = perplexity(before.model, text, &none)?;
    let p1 = perplexity(after.model, text, &none)?;
    let k = kl((before.model, &none), (after.model, &none), text)?;
    let mut gens = Vec::new();
    for p in prompts {
        gens.push(obj! { "prompt" => p.as_str(), "before" => generate(before.model, before.tok, p, &none, max_new)?, "after" => generate(after.model, after.tok, p, &none, max_new)? });
    }
    Ok(obj! { "perplexity_before" => p0, "perplexity_after" => p1, "kl" => k, "tokens" => text.iter().map(|t| t.len()).sum::<usize>() as i64, "generations" => Json::Array(gens) })
}
