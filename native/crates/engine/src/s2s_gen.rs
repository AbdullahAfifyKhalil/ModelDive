//! Generation for the encoder–decoder runner, following transformers' `generate` step by step so
//! that greedy and beam outputs match it token for token: the logits processors in its order
//! (repetition penalty, no-repeat n-grams, bad words, minimum length, forced BOS/EOS, suppressed
//! tokens), greedy, sampling (temperature, top-k, top-p) and the vectorised beam search of
//! transformers 4.50+ (top 2·beams candidates, finished hypotheses scored by
//! `sum log p / generated_len^length_penalty`, early stopping true / false / "never").

use std::path::Path;

use modeldive_core::{Json, Result};

use crate::inspect::{argmax, entropy_bits, sample, top_k, Flow, Rng, Sampling, Step};
use crate::model::softmax_vec;
use crate::s2s_arch::Weights;
use crate::s2s_run::{CrossCache, KvCache, Probe};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EarlyStop {
    Yes,
    No,
    Never,
}

#[derive(Debug, Clone)]
pub struct GenConfig {
    pub decoder_start: u32,
    pub eos: Vec<u32>,
    pub pad: u32,
    /// Including the start token (transformers' `max_length`).
    pub max_length: usize,
    pub min_length: usize,
    pub num_beams: usize,
    pub length_penalty: f32,
    pub early_stopping: EarlyStop,
    pub no_repeat_ngram_size: usize,
    pub repetition_penalty: f32,
    pub bad_words: Vec<Vec<u32>>,
    pub forced_bos: Option<u32>,
    pub forced_eos: Option<u32>,
    pub suppress: Vec<u32>,
    pub begin_suppress: Vec<u32>,
    /// `renormalize_logits`: log-softmax again after the processors (Marian sets it).
    pub renormalize: bool,
    pub do_sample: bool,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

fn ids(v: Option<&Json>) -> Vec<u32> {
    match v {
        Some(Json::Array(a)) => a.iter().filter_map(Json::as_i64).map(|i| i as u32).collect(),
        Some(j) => j.as_i64().map(|i| vec![i as u32]).unwrap_or_default(),
        None => Vec::new(),
    }
}

impl GenConfig {
    /// The model's defaults: `generation_config.json`, falling back to `config.json`.
    pub fn from_model(folder: &Path, config: &Json) -> GenConfig {
        let g = std::fs::read_to_string(folder.join("generation_config.json")).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or(Json::Null);
        let get = |k: &str| g.get(k).filter(|v| !matches!(v, Json::Null)).or_else(|| config.get(k).filter(|v| !matches!(v, Json::Null)));
        let num = |k: &str| get(k).and_then(Json::as_f64);
        let int = |k: &str| get(k).and_then(Json::as_i64).map(|v| v.max(0) as u32);
        let pad = int("pad_token_id").unwrap_or(0);
        let eos = ids(get("eos_token_id"));
        let bad: Vec<Vec<u32>> = get("bad_words_ids").and_then(Json::as_array).unwrap_or(&[]).iter().map(|w| ids(Some(w))).filter(|w| !w.is_empty()).collect();
        GenConfig {
            decoder_start: int("decoder_start_token_id").unwrap_or(pad),
            eos: if eos.is_empty() { vec![1] } else { eos },
            pad,
            max_length: int("max_length").map_or(20, |v| v as usize),
            min_length: int("min_length").unwrap_or(0) as usize,
            num_beams: int("num_beams").unwrap_or(1).max(1) as usize,
            length_penalty: num("length_penalty").unwrap_or(1.0) as f32,
            early_stopping: match get("early_stopping") {
                Some(Json::Bool(true)) => EarlyStop::Yes,
                Some(Json::Str(s)) if s == "never" => EarlyStop::Never,
                _ => EarlyStop::No,
            },
            no_repeat_ngram_size: int("no_repeat_ngram_size").unwrap_or(0) as usize,
            repetition_penalty: num("repetition_penalty").unwrap_or(1.0) as f32,
            bad_words: bad,
            forced_bos: int("forced_bos_token_id"),
            forced_eos: int("forced_eos_token_id"),
            suppress: ids(get("suppress_tokens")),
            begin_suppress: ids(get("begin_suppress_tokens")),
            renormalize: get("renormalize_logits").and_then(Json::as_bool).unwrap_or(false),
            do_sample: get("do_sample").and_then(Json::as_bool).unwrap_or(false),
            temperature: num("temperature").unwrap_or(1.0) as f32,
            top_k: int("top_k").unwrap_or(50) as usize,
            top_p: num("top_p").unwrap_or(1.0) as f32,
            seed: 0x5EED,
        }
    }

    /// Greedy, at most `new` written tokens.
    pub fn greedy(mut self, new: usize) -> GenConfig {
        self.num_beams = 1;
        self.do_sample = false;
        self.max_length = new + 1;
        self
    }

    /// transformers' processors, in its order, on one row of scores. `seq` holds the start token
    /// and everything written so far (`cur_len = seq.len()`).
    pub fn process(&self, seq: &[u32], scores: &mut [f32]) {
        let cur = seq.len();
        let ninf = f32::NEG_INFINITY;
        if self.repetition_penalty != 1.0 {
            let mut seen: Vec<u32> = seq.to_vec();
            seen.sort_unstable();
            seen.dedup();
            for t in seen {
                if let Some(s) = scores.get_mut(t as usize) {
                    *s = if *s < 0.0 { *s * self.repetition_penalty } else { *s / self.repetition_penalty };
                }
            }
        }
        let n = self.no_repeat_ngram_size;
        if n > 0 && cur + 1 >= n {
            let tail = &seq[cur + 1 - n..];
            for i in 0..=(cur.saturating_sub(n)) {
                if i + n <= cur && &seq[i..i + n - 1] == tail {
                    if let Some(s) = scores.get_mut(seq[i + n - 1] as usize) {
                        *s = ninf;
                    }
                }
            }
        }
        for w in &self.bad_words {
            if w.len() == 1 && self.eos.contains(&w[0]) {
                continue;
            }
            let (prefix, last) = w.split_at(w.len() - 1);
            if seq.ends_with(prefix) {
                if let Some(s) = scores.get_mut(last[0] as usize) {
                    *s = ninf;
                }
            }
        }
        if cur < self.min_length {
            for &e in &self.eos {
                if let Some(s) = scores.get_mut(e as usize) {
                    *s = ninf;
                }
            }
        }
        let force = |scores: &mut [f32], t: u32| {
            scores.iter_mut().for_each(|s| *s = ninf);
            if let Some(s) = scores.get_mut(t as usize) {
                *s = 0.0;
            }
        };
        if let (Some(b), 1) = (self.forced_bos, cur) {
            force(scores, b);
        }
        if let Some(e) = self.forced_eos {
            if cur + 1 == self.max_length {
                force(scores, e);
            }
        }
        for &t in &self.suppress {
            if let Some(s) = scores.get_mut(t as usize) {
                *s = ninf;
            }
        }
        if cur == 1 {
            for &t in &self.begin_suppress {
                if let Some(s) = scores.get_mut(t as usize) {
                    *s = ninf;
                }
            }
        }
    }
}

/// `cfg` with transformers-style generate options from JSON (`max_new_tokens`, `num_beams`,
/// `length_penalty`, `early_stopping`, `no_repeat_ngram_size`, `repetition_penalty`,
/// `min_length`, `bad_words_ids`, `do_sample`, `temperature`, `top_k`, `top_p`, `seed`).
pub fn with_options(mut g: GenConfig, o: &Json) -> GenConfig {
    let f = |k: &str| o.get(k).and_then(Json::as_f64);
    if let Some(v) = f("max_length") {
        g.max_length = v.max(2.0) as usize;
    }
    if let Some(v) = f("max_new_tokens") {
        g.max_length = 1 + v.max(1.0) as usize;
    }
    if let Some(v) = f("num_beams") {
        g.num_beams = v.max(1.0) as usize;
    }
    if let Some(v) = f("length_penalty") {
        g.length_penalty = v as f32;
    }
    match o.get("early_stopping") {
        Some(Json::Bool(true)) => g.early_stopping = EarlyStop::Yes,
        Some(Json::Bool(false)) => g.early_stopping = EarlyStop::No,
        Some(Json::Str(s)) if s == "never" => g.early_stopping = EarlyStop::Never,
        _ => {}
    }
    if let Some(v) = f("no_repeat_ngram_size") {
        g.no_repeat_ngram_size = v as usize;
    }
    if let Some(v) = f("repetition_penalty") {
        g.repetition_penalty = v as f32;
    }
    if let Some(v) = f("min_length") {
        g.min_length = v as usize;
    }
    if let Some(b) = o.get("bad_words_ids").and_then(Json::as_array) {
        g.bad_words = b.iter().map(|w| ids(Some(w))).filter(|w| !w.is_empty()).collect();
    }
    if let Some(v) = o.get("do_sample").and_then(Json::as_bool) {
        g.do_sample = v;
    }
    if let Some(v) = f("temperature") {
        g.temperature = v as f32;
    }
    if let Some(v) = f("top_k") {
        g.top_k = v as usize;
    }
    if let Some(v) = f("top_p") {
        g.top_p = v as f32;
    }
    if let Some(v) = f("seed") {
        g.seed = v as u64;
    }
    g
}

/// One hypothesis: the written ids (start token left out) and its score.
#[derive(Debug, Clone, Default)]
pub struct Beam {
    pub ids: Vec<u32>,
    /// Running beams: the sum of log-probabilities; finished ones: length-normalised.
    pub score: f32,
}

/// What a step reports.
pub struct StepInfo<'a> {
    /// Target position of the token just read.
    pub position: usize,
    /// The best running sequence's new token, with its probability and alternatives.
    pub step: &'a Step,
    pub probe: Option<&'a Probe>,
    pub running: &'a [Beam],
    pub finished: &'a [Beam],
    pub seconds: f64,
}

pub struct Generated {
    pub ids: Vec<u32>,
    pub score: f32,
    /// Beam search: every finished hypothesis, best first.
    pub beams: Vec<Beam>,
    pub steps: Vec<Step>,
}

fn log_softmax(row: &mut [f32]) {
    let max = row.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v));
    let total: f32 = row.iter().map(|v| (v - max).exp()).sum();
    let l = total.ln();
    row.iter_mut().for_each(|v| *v = *v - max - l);
}

fn describe(raw: &[f32], token: u32) -> Step {
    let probs = softmax_vec(raw);
    Step { token, probability: probs.get(token as usize).copied().unwrap_or(0.0), entropy: entropy_bits(&probs), alternatives: top_k(&probs, 8) }
}

/// Indices of the k best values, best first (ties: lower index first).
fn top_indices(v: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    let k = k.min(v.len());
    let cmp = |a: &usize, b: &usize| v[*b].partial_cmp(&v[*a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(b));
    if k < idx.len() && k > 0 {
        idx.select_nth_unstable_by(k - 1, cmp);
        idx.truncate(k);
    }
    idx.sort_by(cmp);
    idx
}

/// Generate from an encoded source.
pub fn generate(w: &Weights, cross: &CrossCache, g: &GenConfig, mut on_step: impl FnMut(&StepInfo) -> Flow) -> Result<Generated> {
    if g.num_beams > 1 {
        return beam_search(w, cross, g, on_step);
    }
    let mut seq = vec![g.decoder_start];
    let mut cache = vec![KvCache::default()];
    let mut steps = Vec::new();
    let mut rng = Rng::new(g.seed);
    let s = Sampling { temperature: g.temperature, top_k: g.top_k, top_p: g.top_p, min_p: 0.0, ..Sampling::greedy() };
    let mut score = 0f32;
    while seq.len() < g.max_length {
        let started = std::time::Instant::now();
        let pos = seq.len() - 1;
        let (logits, probe) = w.step(cross, &[seq[pos]], &mut cache, pos, Some(0))?;
        let mut scores = logits.clone();
        g.process(&seq, &mut scores);
        let token = if g.do_sample { sample(&scores, &s, &mut rng) } else { argmax(&scores) };
        let mut lp = logits.clone();
        log_softmax(&mut lp);
        score += lp.get(token as usize).copied().unwrap_or(0.0);
        let step = describe(&logits, token);
        seq.push(token);
        let running = [Beam { ids: seq[1..].to_vec(), score }];
        let flow = on_step(&StepInfo { position: pos, step: &step, probe: probe.as_ref(), running: &running, finished: &[], seconds: started.elapsed().as_secs_f64() });
        steps.push(step);
        if g.eos.contains(&token) || matches!(flow, Flow::Stop) {
            break;
        }
    }
    Ok(Generated { ids: seq[1..].to_vec(), score, beams: Vec::new(), steps })
}

fn beam_search(w: &Weights, cross: &CrossCache, g: &GenConfig, mut on_step: impl FnMut(&StepInfo) -> Flow) -> Result<Generated> {
    let nb = g.num_beams;
    let keep = 2usize.max(1 + g.eos.len()) * nb;
    let prompt = 1usize;
    let mut run_seq: Vec<Vec<u32>> = vec![vec![g.decoder_start]; nb];
    let mut run_score: Vec<f32> = (0..nb).map(|i| if i == 0 { 0.0 } else { -1e9 }).collect();
    let mut caches = vec![KvCache::default(); nb];
    let mut fin_seq: Vec<Vec<u32>> = vec![vec![g.decoder_start]; nb];
    let mut fin_score = vec![-1e9f32; nb];
    let mut fin_done = vec![false; nb];
    let mut unsatisfied = true;
    let mut steps = Vec::new();
    let mut cur = 1usize;
    let vocab = w.vocab;
    loop {
        let started = std::time::Instant::now();
        let pos = cur - 1;
        let tokens: Vec<u32> = run_seq.iter().map(|s| s[pos]).collect();
        let (logits, probe) = w.step(cross, &tokens, &mut caches, pos, Some(0))?;
        let mut acc = logits.clone();
        for (b, row) in acc.chunks_mut(vocab).enumerate() {
            log_softmax(row);
            g.process(&run_seq[b], row);
            if g.renormalize {
                log_softmax(row);
            }
            let s = run_score[b];
            row.iter_mut().for_each(|v| *v += s);
        }
        let top = top_indices(&acc, keep);
        let cand: Vec<(usize, u32, f32, bool)> = top
            .iter()
            .map(|&i| {
                let (b, t) = (i / vocab, (i % vocab) as u32);
                let hits = g.eos.contains(&t) || cur + 1 >= g.max_length;
                (b, t, acc[i], hits)
            })
            .collect();
        // Next running beams: the best candidates that did not stop.
        let masked: Vec<f32> = cand.iter().map(|c| c.2 + if c.3 { -1e9 } else { 0.0 }).collect();
        let next = top_indices(&masked, nb);
        // Finished hypotheses: merge the old ones with the stopping candidates among the top beams.
        let full = fin_done.iter().all(|&d| d) && g.early_stopping == EarlyStop::Yes;
        let denom = ((cur + 1 - prompt) as f32).powf(g.length_penalty);
        let mut merged: Vec<(Vec<u32>, f32, bool)> = (0..nb).map(|i| (fin_seq[i].clone(), fin_score[i], fin_done[i])).collect();
        for (r, c) in cand.iter().enumerate() {
            let just = c.3 && r < nb;
            let mut s = c.2 / denom;
            if full {
                s += -1e9;
            }
            if !unsatisfied {
                s += -1e9;
            }
            if !just {
                s += -1e9;
            }
            let mut q = run_seq[c.0].clone();
            q.push(c.1);
            merged.push((q, s, just));
        }
        let scores: Vec<f32> = merged.iter().map(|m| m.1).collect();
        let best = top_indices(&scores, nb);
        let (fs, fsc, fd): (Vec<_>, Vec<_>, Vec<_>) = best.iter().map(|&i| merged[i].clone()).fold((Vec::new(), Vec::new(), Vec::new()), |mut a, m| {
            a.0.push(m.0);
            a.1.push(m.1);
            a.2.push(m.2);
            a
        });
        fin_seq = fs;
        fin_score = fsc;
        fin_done = fd;
        let all_hit = cand.iter().all(|c| c.3);
        let step = describe(&logits[cand[next[0]].0 * vocab..(cand[next[0]].0 + 1) * vocab], cand[next[0]].1);
        // Reorder the caches and sequences.
        let old = caches;
        caches = next.iter().map(|&i| old[cand[i].0].clone()).collect();
        run_seq = next
            .iter()
            .map(|&i| {
                let mut q = run_seq[cand[i].0].clone();
                q.push(cand[i].1);
                q
            })
            .collect();
        run_score = next.iter().map(|&i| masked[i]).collect();
        cur += 1;
        let hyp = if g.early_stopping == EarlyStop::Never && g.length_penalty > 0.0 { g.max_length - prompt } else { cur - prompt };
        let best_running = run_score[0] / (hyp as f32).powf(g.length_penalty);
        let worst = fin_score.iter().fold(f32::INFINITY, |m, v| m.min(*v));
        unsatisfied = unsatisfied && fin_done.iter().any(|&d| best_running > if d { worst } else { -1e9 });
        let running: Vec<Beam> = run_seq.iter().zip(&run_score).map(|(s, &sc)| Beam { ids: s[1..].to_vec(), score: sc }).collect();
        let finished: Vec<Beam> = fin_seq.iter().zip(&fin_score).zip(&fin_done).filter(|(_, &d)| d).map(|((s, &sc), _)| Beam { ids: s[1..].to_vec(), score: sc }).collect();
        let flow = on_step(&StepInfo { position: pos, step: &step, probe: probe.as_ref(), running: &running, finished: &finished, seconds: started.elapsed().as_secs_f64() });
        steps.push(step);
        let open = !(fin_done.iter().all(|&d| d) && g.early_stopping == EarlyStop::Yes);
        if !unsatisfied || !open || all_hit || matches!(flow, Flow::Stop) {
            if matches!(flow, Flow::Stop) && !fin_done[0] {
                // Cancelled before anything finished: hand back the best running beam.
                return Ok(Generated { ids: run_seq[0][1..].to_vec(), score: run_score[0], beams: running, steps });
            }
            break;
        }
    }
    let beams: Vec<Beam> = fin_seq.iter().zip(&fin_score).zip(&fin_done).filter(|(_, &d)| d).map(|((s, &sc), _)| Beam { ids: s[1..].to_vec(), score: sc }).collect();
    Ok(Generated { ids: fin_seq[0][1..].to_vec(), score: fin_score[0], beams, steps })
}
