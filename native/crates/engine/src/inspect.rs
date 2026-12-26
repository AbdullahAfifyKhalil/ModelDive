//! Looking inside a running model: generation with sampling, per-token confidence, the logit lens,
//! attention patterns, expert routing, direct logit attribution, perplexity, activation patching
//! and steering vectors.
//!
//! Everything here is built on `Model::forward` with its `Record` switches and `Controls`, so it
//! works for every architecture the engine runs.

use modeldive_core::Result;

use crate::model::{softmax_vec, Cache, Controls, Model, Record, Trace};

// ---------------------------------------------------------------------------------------------
// Sampling

/// How the next token is chosen. `temperature == 0` is greedy.
#[derive(Debug, Clone)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    /// How many recent tokens the penalties look at (0 = all).
    pub penalty_window: usize,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling { temperature: 0.7, top_k: 40, top_p: 0.95, min_p: 0.05, repetition_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, penalty_window: 64, seed: 0x5EED }
    }
}

impl Sampling {
    pub fn greedy() -> Sampling {
        Sampling { temperature: 0.0, top_k: 1, top_p: 1.0, min_p: 0.0, ..Default::default() }
    }
}

/// A small, fast, reproducible random generator (xorshift64*).
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.max(1))
    }
    pub fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32) / (1u64 << 24) as f32
    }
}

/// Apply the penalties to raw logits, given the tokens so far.
pub fn penalize(logits: &mut [f32], history: &[u32], s: &Sampling) {
    if s.repetition_penalty == 1.0 && s.frequency_penalty == 0.0 && s.presence_penalty == 0.0 {
        return;
    }
    let recent = if s.penalty_window == 0 { history } else { &history[history.len().saturating_sub(s.penalty_window)..] };
    let mut counts: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    for &t in recent {
        *counts.entry(t).or_insert(0) += 1;
    }
    for (&t, &n) in &counts {
        let Some(l) = logits.get_mut(t as usize) else { continue };
        if s.repetition_penalty != 1.0 {
            *l = if *l > 0.0 { *l / s.repetition_penalty } else { *l * s.repetition_penalty };
        }
        *l -= s.frequency_penalty * n as f32 + s.presence_penalty;
    }
}

/// Choose a token from logits (already penalised).
pub fn sample(logits: &[f32], s: &Sampling, rng: &mut Rng) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if s.temperature <= 0.0 || s.top_k == 1 {
        return argmax(logits);
    }
    let mut order: Vec<usize> = (0..logits.len()).filter(|&i| logits[i].is_finite()).collect();
    if order.is_empty() {
        return 0;
    }
    let k = if s.top_k == 0 { order.len() } else { s.top_k.min(order.len()) };
    order.select_nth_unstable_by(k - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
    order.truncate(k);
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let top = logits[order[0]];
    let mut p: Vec<f32> = order.iter().map(|&i| ((logits[i] - top) / s.temperature).exp()).collect();
    let total: f32 = p.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        return order[0] as u32;
    }
    p.iter_mut().for_each(|v| *v /= total);
    // min-p: drop tokens far less likely than the best one.
    let floor = p[0] * s.min_p;
    let mut keep = p.iter().take_while(|&&v| v >= floor).count().max(1);
    // top-p: the smallest set whose probability reaches top_p.
    let mut acc = 0.0;
    for (i, v) in p.iter().enumerate().take(keep) {
        acc += v;
        if acc >= s.top_p {
            keep = i + 1;
            break;
        }
    }
    let total: f32 = p[..keep].iter().sum();
    let mut r = rng.next_f32() * total;
    for i in 0..keep {
        r -= p[i];
        if r <= 0.0 {
            return order[i] as u32;
        }
    }
    order[keep - 1] as u32
}

pub fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .filter(|(_, x)| x.is_finite())
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------------------------
// Per-token confidence

/// What the model thought at one step.
#[derive(Debug, Clone)]
pub struct Step {
    pub token: u32,
    /// Probability of the chosen token (temperature 1).
    pub probability: f32,
    /// Entropy of the next-token distribution, in bits.
    pub entropy: f32,
    /// The most likely alternatives: (token, probability).
    pub alternatives: Vec<(u32, f32)>,
}

pub fn top_k(probs: &[f32], k: usize) -> Vec<(u32, f32)> {
    let k = k.min(probs.len());
    if k == 0 {
        return Vec::new();
    }
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    idx.select_nth_unstable_by(k - 1, |&a, &b| probs[b].total_cmp(&probs[a]));
    idx.truncate(k);
    idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
    idx.into_iter().map(|i| (i as u32, probs[i])).collect()
}

pub fn entropy_bits(probs: &[f32]) -> f32 {
    -probs.iter().filter(|&&p| p > 0.0).map(|&p| p * p.log2()).sum::<f32>()
}

fn step_of(logits: &[f32], token: u32, k: usize) -> Step {
    let probs = softmax_vec(logits);
    Step { token, probability: probs.get(token as usize).copied().unwrap_or(0.0), entropy: entropy_bits(&probs), alternatives: top_k(&probs, k) }
}

// ---------------------------------------------------------------------------------------------
// Generation

/// A conversation with a model: the tokens so far and their cache, so each turn continues cheaply.
pub struct Session<'m> {
    pub model: &'m Model,
    pub cache: Cache,
    pub ids: Vec<u32>,
    pub controls: Controls,
    /// How many of the likeliest tokens each step lists (5; a caller that shows more asks for them).
    pub listed: usize,
    rng: Rng,
}

pub enum Flow {
    Continue,
    Stop,
}

impl<'m> Session<'m> {
    pub fn new(model: &'m Model) -> Session<'m> {
        Session { model, cache: model.new_cache(), ids: Vec::new(), controls: Controls::default(), listed: 5, rng: Rng::new(0x5EED) }
    }

    /// Start again (after the controls change, the cache no longer matches).
    pub fn reset(&mut self) {
        self.cache = self.model.new_cache();
        self.ids.clear();
    }

    /// Feed tokens; returns the logits after the last one (uses `forward_last` to avoid
    /// computing and allocating unused logits for earlier prompt positions).
    pub fn feed(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        if ids.is_empty() {
            return Err(modeldive_core::Error::new("Cannot feed an empty token slice."));
        }
        let mut trace = Trace::default();
        let last = self.model.forward_last(ids, &mut self.cache, &self.controls, Record::default(), &mut trace)?;
        self.ids.extend_from_slice(ids);
        let v = self.model.vocab;
        if v == 0 || last.len() < v {
            return Err(modeldive_core::Error::new("Model produced no logits."));
        }
        Ok(last[last.len() - v..].to_vec())
    }

    /// Feed `prompt`, then write up to `max_tokens`, calling `each` after every token.
    /// Stops at any token in `stop`, or when `each` says so.
    /// Whether the text read so far fills all the positions the model knows.
    pub fn window_full(&self) -> bool {
        self.model.max_positions > 0 && self.ids.len() >= self.model.max_positions
    }

    pub fn generate(&mut self, prompt: &[u32], s: &Sampling, max_tokens: usize, stop: &[u32], mut each: impl FnMut(&Step) -> Flow) -> Result<Vec<Step>> {
        if prompt.is_empty() {
            return Err(modeldive_core::Error::new("Cannot generate from an empty prompt."));
        }
        self.rng = Rng::new(s.seed);
        // Only the part of the prompt the cache has not seen is fed.
        let shared = self.ids.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        if shared < self.ids.len() {
            self.reset();
            return self.generate(prompt, s, max_tokens, stop, each);
        }
        if shared == prompt.len() && !prompt.is_empty() {
            // Everything is cached: the logits after the last token are needed again, so start over.
            self.reset();
            return self.generate(prompt, s, max_tokens, stop, each);
        }
        let mut logits = self.feed(&prompt[shared..])?;
        let mut steps = Vec::new();
        for _ in 0..max_tokens {
            let raw = logits.clone();
            penalize(&mut logits, &self.ids, s);
            let token = sample(&logits, s, &mut self.rng);
            let step = step_of(&raw, token, self.listed);
            let flow = each(&step);
            steps.push(step);
            if stop.contains(&token) || matches!(flow, Flow::Stop) {
                break;
            }
            // The text fills the model's window: it ends here, it is not a failure.
            if self.window_full() {
                break;
            }
            logits = self.feed(&[token])?;
        }
        Ok(steps)
    }
}

/// How likely the model finds a given text: for every token after the first, its log-probability
/// and the `top` likeliest tokens at that place. Read in pieces, so the logits of a long text are
/// never all in memory.
#[allow(clippy::type_complexity)]
pub fn score_text(model: &Model, ids: &[u32], top: usize) -> Result<Vec<(f64, Vec<(u32, f64)>)>> {
    let v = model.vocab.max(1);
    let piece = ((1usize << 24) / v).clamp(1, 512);
    let mut cache = model.new_cache();
    let mut out = Vec::with_capacity(ids.len());
    let last = ids.len().saturating_sub(1);
    let mut at = 0;
    while at < last {
        let end = (at + piece).min(last);
        let logits = model.forward(&ids[at..end], &mut cache, &Controls::default(), Record::default(), &mut Trace::default())?;
        for (row, &next) in logits.chunks_exact(v).zip(&ids[at + 1..end + 1]) {
            // In logs all the way: a very unlikely token keeps its number.
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let total = max + row.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln();
            let of = |t: u32| row.get(t as usize).map_or(f64::NEG_INFINITY, |&x| x as f64 - total);
            out.push((of(next), top_k(row, top).into_iter().map(|(t, _)| (t, of(t))).collect()));
        }
        at = end;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Live: what happened inside while each token was written

/// A view of one generation step from inside the model.
#[derive(Debug, Clone, Default)]
pub struct Live {
    /// Absolute position of the token being read.
    pub position: usize,
    /// Per layer: heads × positions — where the token looked (empty for layers without attention).
    pub attention: Vec<Vec<f32>>,
    /// Per layer (embedding first): the logit lens's top guess and its probability.
    pub lens: Vec<(u32, f32)>,
    /// Per layer: router probabilities over experts (empty when dense).
    pub routing: Vec<Vec<f32>>,
    /// Per layer (embedding first): size of the residual stream.
    pub norms: Vec<f32>,
    /// Seconds the step took inside the model.
    pub seconds: f64,
    /// Recurrent layers (Mamba, RWKV): what each layer's state did at this token.
    pub memory: Vec<LayerMemory>,
    /// Per layer (embedding first): the residual stream itself for this token (hidden values).
    pub residual: Vec<Vec<f32>>,
    /// Per layer: what the feed-forward (MLP) block added for this token (hidden values).
    pub ffn: Vec<Vec<f32>>,
    /// Per layer (embedding first, where the lens ran): the lens's top five (token, probability).
    pub lens_top: Vec<Vec<(u32, f32)>>,
    /// Per attention layer: the size (L2) of each cached key, one per position — the KV cache.
    pub kv: Vec<Vec<f32>>,
    /// Per attention layer: the size (L2) of each head's output for this token, before the
    /// output projection (how much each head wrote).
    pub head_out: Vec<Vec<f32>>,
    /// Per dense layer: this token's strongest MLP intermediate neurons (`Controls::capture_neurons`
    /// > 0), with direct logit attribution to the chosen token once `attribute` ran.
    pub neurons: Vec<LiveNeurons>,
    /// Per attention layer: this token's raw cached key and value (all KV heads), sampled evenly
    /// to at most `KV_SAMPLE` values each. Empty for attention-free layers or without capture.
    pub kv_raw: Vec<(Vec<f32>, Vec<f32>)>,
    /// Per attention layer: each head's direct logit attribution to the chosen token.
    pub head_dla: Vec<Vec<f32>>,
    /// Per attention layer: each head's raw output for this token (heads × head size), kept
    /// until `attribute` reads it, then emptied.
    pub head_vectors: Vec<Vec<f32>>,
    /// What the extra capture cost at this step: seconds outside the forward pass (DLA, copies)
    /// and bytes kept in this `Live` for it.
    pub capture_seconds: f64,
    pub capture_bytes: usize,
    /// On the first step only: the same inside view at the prompt's earlier positions (oldest
    /// first, at most `PREFILL_MAX`, the newest ones), read off the prompt's own pass — attention
    /// rows, stream sizes, residual and MLP vectors, head output sizes. No logit lens (one
    /// unembedding per state and position is too slow), no neurons, no attribution.
    pub prefill: Vec<Live>,
}

/// Prompt positions kept in `Live::prefill` (each holds two hidden vectors per layer).
pub const PREFILL_MAX: usize = 64;

/// Values kept per cached key/value of a token, per layer (a sample when the cache row is wider).
pub const KV_SAMPLE: usize = 512;

/// One dense layer's strongest intermediate neurons for one token.
#[derive(Debug, Clone, Default)]
pub struct LiveNeurons {
    pub layer: usize,
    /// All neurons of the layer.
    pub width: usize,
    pub index: Vec<u32>,
    /// act(gate)·up, the value the down projection reads.
    pub act: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    /// Direct logit attribution of each to the chosen token (empty until `attribute`).
    pub dla: Vec<f32>,
    /// Every neuron of the layer for this token (act(gate)·up, `width` values): the full field
    /// the desktop Scene draws as instanced points.
    pub field: Vec<f32>,
}

/// Evenly sampled `n` values of `v` (all when shorter).
fn sample_even(v: &[f32], n: usize) -> Vec<f32> {
    if v.len() <= n {
        return v.to_vec();
    }
    (0..n).map(|i| v[i * v.len() / n]).collect()
}

/// The residual-stream direction that raises `token`'s logit, through the final norm with its
/// scale held at the value it had for `last` (exact `FrozenRead` Jacobian: avoids `y / x`
/// division-by-zero blowup on LayerNorm models and handles Gemma `1 + w` and `logit_scale`).
pub fn logit_direction(model: &Model, last: &[f32], token: u32) -> Vec<f32> {
    let fr = crate::interp::FrozenRead::new(model, last, token);
    if !fr.centre || fr.u.is_empty() {
        return fr.u;
    }
    // For LayerNorm, Σ (v_i − mean(v)) · u_i = Σ v_i · (u_i − mean(u)).
    let mean_u = fr.u.iter().sum::<f32>() / fr.u.len() as f32;
    fr.u.into_iter().map(|u| u - mean_u).collect()
}

/// Direct logit attribution of every head and of the captured neurons to `token`, from the
/// head outputs and neurons kept in `live` (the final norm's scale held fixed). Reads each
/// layer's output projection once (all columns) and the down projection's captured columns.
pub fn attribute(model: &Model, live: &mut Live, token: u32) {
    let started = std::time::Instant::now();
    let Some(last) = live.residual.last().filter(|v| v.len() == model.hidden) else { return };
    let u = logit_direction(model, last, token);
    let rs = model.residual_scale;
    // Each layer's projection is read on its own, so the layers are shared out over the processor's
    // cores: on one of them this took longer than writing the word.
    let vectors = std::mem::take(&mut live.head_vectors);
    live.head_dla = spread(&vectors, |li, hv| {
        let Some(b) = model.blocks.get(li) else { return Vec::new() };
        let a = &b.attention;
        if hv.is_empty() || b.attention_free() || a.heads == 0 || a.o.cols != hv.len() {
            return Vec::new();
        }
        let w = a.o.transpose_dot(&u, None);
        let hd = hv.len() / a.heads;
        (0..a.heads).map(|h| rs * hv[h * hd..(h + 1) * hd].iter().zip(&w[h * hd..(h + 1) * hd]).map(|(x, y)| x * y).sum::<f32>()).collect()
    });
    let dla = spread(&live.neurons, |_, n| {
        let Some(crate::model::FeedForward::Dense(e)) = model.blocks.get(n.layer).map(|b| &b.feed_forward) else { return None };
        let cols: Vec<usize> = n.index.iter().map(|&i| i as usize).filter(|&i| i < e.down.cols).collect();
        if cols.len() != n.index.len() {
            return None;
        }
        let w = e.down.transpose_dot(&u, Some(&cols));
        Some(n.act.iter().zip(&w).map(|(a, w)| rs * a * w).collect::<Vec<f32>>())
    });
    for (n, d) in live.neurons.iter_mut().zip(dla) {
        if let Some(d) = d {
            n.dla = d;
        }
    }
    live.capture_seconds += started.elapsed().as_secs_f64();
    live.capture_bytes = capture_bytes(live);
}

/// `f` of every item, in order, worked out on up to eight cores.
fn spread<T: Sync, R: Send>(items: &[T], f: impl Fn(usize, &T) -> R + Sync) -> Vec<R> {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8).min(items.len());
    if cores < 2 {
        return items.iter().enumerate().map(|(i, x)| f(i, x)).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut out: Vec<(usize, R)> = std::thread::scope(|s| {
        let work: Vec<_> = (0..cores)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(x) = items.get(i) else { return mine };
                        mine.push((i, f(i, x)));
                    }
                })
            })
            .collect();
        work.into_iter().flat_map(|w| w.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
    });
    out.sort_by_key(|x| x.0);
    out.into_iter().map(|x| x.1).collect()
}

fn capture_bytes(live: &Live) -> usize {
    let n: usize = live.neurons.iter().map(|x| x.index.len() * 4 + x.dla.len()).sum::<usize>() * 4;
    let kv: usize = live.kv_raw.iter().map(|(k, v)| k.len() + v.len()).sum::<usize>() * 4;
    let h: usize = live.head_dla.iter().chain(&live.head_vectors).map(Vec::len).sum::<usize>() * 4;
    n + kv + h
}

/// Simulated 4-bit (Q4_0-style: blocks of 32, scale = absmax / 7, round to −8…7) round-trip
/// error of a matrix, summarised on a `≤ cells × cells` grid: each cell is the RMS error over
/// its blocks divided by the RMS of their weights. Reads every `stride`-th row (bounded time).
/// Returns (rows, cols, grid, overall relative error). For weights that are already quantised
/// this is the error of re-quantising their decoded values, not their own loss.
pub fn quant_error_grid(m: &crate::linear::Linear, cells: usize, stride: usize) -> (usize, usize, Vec<f32>, f32) {
    let (gr, gc) = (m.rows.min(cells).max(1), m.cols.min(cells).max(1));
    let mut err = vec![0f64; gr * gc];
    let mut pow = vec![0f64; gr * gc];
    let mut row = vec![0f32; m.cols];
    let stride = stride.max(1);
    for r in (0..m.rows).step_by(stride) {
        m.row(r, &mut row);
        let gy = r * gr / m.rows;
        for (b, block) in row.chunks(32).enumerate() {
            let amax = block.iter().fold(0f32, |a, v| a.max(v.abs()));
            let scale = amax / 7.0;
            let k = gy * gc + (b * 32) * gc / m.cols;
            for &w in block {
                let q = if scale > 0.0 { (w / scale).round().clamp(-8.0, 7.0) * scale } else { 0.0 };
                err[k] += ((w - q) as f64).powi(2);
                pow[k] += (w as f64).powi(2);
            }
        }
    }
    let grid = err.iter().zip(&pow).map(|(e, p)| if *p > 0.0 { (e / p).sqrt() as f32 } else { 0.0 }).collect();
    let (te, tp) = (err.iter().sum::<f64>(), pow.iter().sum::<f64>());
    (gr, gc, grid, if tp > 0.0 { (te / tp).sqrt() as f32 } else { 0.0 })
}

/// One recurrent layer at one token, summarised for the Live conveyor.
#[derive(Debug, Clone, Default)]
pub struct LayerMemory {
    pub layer: usize,
    /// Median half-life over the channels, in tokens (how long this layer remembers).
    pub half_life: f32,
    /// Mean fraction of the state kept from the previous token.
    pub kept: f32,
    /// Mean input gate (Mamba's Δ, RWKV's receptance).
    pub gate: f32,
    /// Size of the state after the update, in up to 48 channel bins.
    pub lane: Vec<f32>,
}

/// The last token's row of each recurrent layer's record.
pub fn layer_memory(memory: &[crate::recur::Memory], tokens: usize) -> Vec<LayerMemory> {
    memory
        .iter()
        .filter(|m| m.channels > 0 && tokens > 0 && m.decay.len() >= tokens * m.channels)
        .map(|m| {
            let c = m.channels;
            let row = |v: &[f32]| v[(tokens - 1) * c..tokens * c].to_vec();
            let (decay, gate, norm) = (row(&m.decay), row(&m.gate), row(&m.norm));
            let mut lives: Vec<f32> = decay.iter().map(|&d| crate::recur::half_life(d).min(1e6)).collect();
            lives.sort_by(f32::total_cmp);
            let bins = c.min(48);
            let lane = (0..bins).map(|b| { let (lo, hi) = (b * c / bins, ((b + 1) * c / bins).max(b * c / bins + 1)); norm[lo..hi].iter().sum::<f32>() / (hi - lo) as f32 }).collect();
            LayerMemory { layer: m.layer, half_life: lives[lives.len() / 2], kept: decay.iter().sum::<f32>() / c as f32, gate: gate.iter().sum::<f32>() / c as f32, lane }
        })
        .collect()
}

/// Turn the trace of one pass into the view of its last token.
fn live_of(model: &Model, trace: &Trace, tokens: usize, total: usize, lens_every: usize, seconds: f64) -> Live {
    live_at(model, trace, tokens, total, tokens.saturating_sub(1), lens_every, seconds)
}

/// The inside of the pass at one of its positions: `at` counts within this pass's `tokens`
/// (the last one is what generation continues from; the earlier ones are the prompt's own
/// columns, see `Live::prefill`).
fn live_at(model: &Model, trace: &Trace, tokens: usize, total: usize, at: usize, lens_every: usize, seconds: f64) -> Live {
    let d = model.hidden;
    let attention = trace
        .attention
        .iter()
        .map(|a| {
            if a.is_empty() || tokens == 0 {
                return Vec::new();
            }
            // heads × tokens × total → the last query row of each head.
            let heads = a.len() / (tokens * total).max(1);
            // Only the positions this one could see (all of them for the last).
            let seen = (total + at + 1).saturating_sub(tokens).min(total);
            let mut out = Vec::with_capacity(heads * seen);
            for h in 0..heads {
                let row = (h * tokens + at) * total;
                out.extend_from_slice(&a[row..row + seen]);
            }
            out
        })
        .collect();
    let mut lens = Vec::new();
    let mut lens_top = Vec::new();
    let mut norms = Vec::new();
    let mut residual = Vec::new();
    let last_layer = trace.states.len().saturating_sub(1);
    for (i, s) in trace.states.iter().enumerate() {
        let v = &s[at * d..(at + 1) * d];
        norms.push(v.iter().map(|x| x * x).sum::<f32>().sqrt());
        residual.push(v.to_vec());
        if lens_every > 0 && (i % lens_every == 0 || i == last_layer) {
            let probs = softmax_vec(&model.logits(v, 1));
            let best = argmax(&probs);
            lens.push((best, probs[best as usize]));
            let mut top: Vec<(u32, f32)> = Vec::with_capacity(5);
            for (k, &p) in probs.iter().enumerate() {
                if top.len() < 5 || p > top[top.len() - 1].1 {
                    top.push((k as u32, p));
                    top.sort_by(|a, b| b.1.total_cmp(&a.1));
                    top.truncate(5);
                }
            }
            lens_top.push(top);
        } else {
            lens.push((u32::MAX, 0.0));
            lens_top.push(Vec::new());
        }
    }
    let head_out = trace
        .mixed
        .iter()
        .zip(&trace.attention)
        .map(|(m, a)| {
            let heads = if tokens == 0 { 0 } else { a.len() / (tokens * total).max(1) };
            if heads == 0 || m.len() < tokens || m.len() % tokens != 0 {
                return Vec::new();
            }
            let w = m.len() / tokens;
            let row = &m[at * w..(at + 1) * w];
            let hd = w / heads;
            (0..heads).map(|h| row[h * hd..(h + 1) * hd].iter().map(|x| x * x).sum::<f32>().sqrt()).collect()
        })
        .collect();
    let ffn = trace.feed_forward_out.iter().map(|f| if f.len() >= tokens * d { f[at * d..(at + 1) * d].to_vec() } else { Vec::new() }).collect();
    let routing = trace
        .routing
        .iter()
        .map(|r| {
            let e = model.experts.max(1);
            if r.len() >= tokens * e {
                r[at * e..(at + 1) * e].to_vec()
            } else {
                Vec::new()
            }
        })
        .collect();
    let capture = !trace.neurons.is_empty();
    let neurons = trace
        .neurons
        .iter()
        .filter(|n| n.k > 0 && n.index.len() >= tokens * n.k)
        .map(|n| {
            let r = at * n.k..(at + 1) * n.k;
            LiveNeurons { layer: n.layer, width: n.width, index: n.index[r.clone()].to_vec(), act: n.act[r.clone()].to_vec(), gate: n.gate[r.clone()].to_vec(), up: n.up[r].to_vec(), dla: Vec::new(), field: n.field.clone() }
        })
        .collect();
    let head_vectors = if capture {
        trace.mixed.iter().zip(&trace.attention).map(|(m, a)| if a.is_empty() || tokens == 0 || m.len() % tokens != 0 { Vec::new() } else { let w = m.len() / tokens; m[at * w..(at + 1) * w].to_vec() }).collect()
    } else {
        Vec::new()
    };
    Live { position: (total + at + 1).saturating_sub(tokens).max(1) - 1, attention, lens, routing, norms, seconds, memory: if at + 1 == tokens { layer_memory(&trace.memory, tokens) } else { Vec::new() }, residual, ffn, lens_top, kv: Vec::new(), head_out, neurons, kv_raw: Vec::new(), head_dla: Vec::new(), head_vectors, capture_seconds: 0.0, capture_bytes: 0, prefill: Vec::new() }
}

impl<'m> Session<'m> {
    /// Like `generate`, but records the inside of every step: attention, the logit lens every
    /// `lens_every` layers (0 = off), routing and the size of the stream.
    pub fn generate_live(&mut self, prompt: &[u32], s: &Sampling, max_tokens: usize, stop: &[u32], lens_every: usize, mut each: impl FnMut(&Step, &Live) -> Flow) -> Result<Vec<Step>> {
        self.reset();
        self.rng = Rng::new(s.seed);
        let record = Record { states: true, attention: true, routing: true, parts: true, memory: true };
        let pass = |session: &mut Session, ids: &[u32]| -> Result<(Vec<f32>, Live)> {
            let started = std::time::Instant::now();
            let mut trace = Trace::default();
            let all = session.model.forward(ids, &mut session.cache, &session.controls, record, &mut trace)?;
            session.ids.extend_from_slice(ids);
            let v = session.model.vocab;
            let mut live = live_of(session.model, &trace, ids.len(), session.cache.len, lens_every, started.elapsed().as_secs_f64());
            if ids.len() > 1 {
                // The prompt's own columns: every earlier position of this pass.
                let n = ids.len() - 1;
                live.prefill = (n.saturating_sub(PREFILL_MAX)..n)
                    .map(|at| {
                        let mut l = live_at(session.model, &trace, ids.len(), session.cache.len, at, 0, 0.0);
                        l.neurons = Vec::new();
                        l.head_vectors = Vec::new();
                        l
                    })
                    .collect();
            }
            // The KV cache: each cached key's size, per attention layer (supports both FP32 & FP16).
            let n = session.cache.len.max(1);
            live.kv = session
                .model
                .blocks
                .iter()
                .enumerate()
                .map(|(li, b)| {
                    if b.attention_free() {
                        return Vec::new();
                    }
                    if let Some(k) = session.cache.keys.get(li).filter(|k| k.len() >= n) {
                        let w = k.len() / n;
                        return k.chunks(w).take(n).map(|r| r.iter().map(|x| x * x).sum::<f32>().sqrt()).collect();
                    }
                    if let Some(k16) = session.cache.keys_f16.get(li).filter(|k| k.len() >= n) {
                        let w = k16.len() / n;
                        return k16
                            .chunks(w)
                            .take(n)
                            .map(|r| r.iter().map(|&h| { let x = crate::model::f16_to_f32(h); x * x }).sum::<f32>().sqrt())
                            .collect();
                    }
                    Vec::new()
                })
                .collect();
            if session.controls.capture_neurons > 0 {
                // Raw K and V of this token at every attention layer (sampled to KV_SAMPLE).
                let t0 = std::time::Instant::now();
                live.kv_raw = session
                    .model
                    .blocks
                    .iter()
                    .enumerate()
                    .map(|(li, b)| {
                        if b.attention_free() {
                            return (Vec::new(), Vec::new());
                        }
                        if let (Some(k), Some(v)) = (
                            session.cache.keys.get(li).filter(|k| k.len() >= n),
                            session.cache.values.get(li).filter(|v| v.len() >= n),
                        ) {
                            let (kw, vw) = (k.len() / n, v.len() / n);
                            return (sample_even(&k[(n - 1) * kw..n * kw], KV_SAMPLE), sample_even(&v[(n - 1) * vw..n * vw], KV_SAMPLE));
                        }
                        if let (Some(k16), Some(v16)) = (
                            session.cache.keys_f16.get(li).filter(|k| k.len() >= n),
                            session.cache.values_f16.get(li).filter(|v| v.len() >= n),
                        ) {
                            let (kw, vw) = (k16.len() / n, v16.len() / n);
                            let kf: Vec<f32> = k16[(n - 1) * kw..n * kw].iter().map(|&h| crate::model::f16_to_f32(h)).collect();
                            let vf: Vec<f32> = v16[(n - 1) * vw..n * vw].iter().map(|&h| crate::model::f16_to_f32(h)).collect();
                            return (sample_even(&kf, KV_SAMPLE), sample_even(&vf, KV_SAMPLE));
                        }
                        (Vec::new(), Vec::new())
                    })
                    .collect();
                live.capture_seconds += t0.elapsed().as_secs_f64();
            }
            if v == 0 || all.len() < v {
                return Err(modeldive_core::Error::new("Model produced no logits."));
            }
            Ok((all[all.len() - v..].to_vec(), live))
        };
        if prompt.is_empty() {
            return Err(modeldive_core::Error::new("Cannot generate from an empty prompt."));
        }
        let (mut logits, mut live) = pass(self, prompt)?;
        let mut steps = Vec::new();
        for _ in 0..max_tokens {
            let raw = logits.clone();
            penalize(&mut logits, &self.ids, s);
            let token = sample(&logits, s, &mut self.rng);
            let step = step_of(&raw, token, 8);
            if self.controls.capture_neurons > 0 {
                attribute(self.model, &mut live, token);
            }
            let flow = each(&step, &live);
            steps.push(step);
            if stop.contains(&token) || matches!(flow, Flow::Stop) {
                break;
            }
            if self.window_full() {
                break;
            }
            (logits, live) = pass(self, &[token])?;
        }
        Ok(steps)
    }
}

// ---------------------------------------------------------------------------------------------
// One recorded pass

/// Everything recorded from one pass over a prompt.
pub struct Probe {
    pub ids: Vec<u32>,
    pub layers: usize,
    pub hidden: usize,
    /// The residual stream: entry 0 is the embedding, entry l + 1 is after layer l. Each is
    /// positions × hidden.
    pub states: Vec<Vec<f32>>,
    /// Per layer: heads × positions × positions attention weights (empty for layers without attention).
    pub attention: Vec<Vec<f32>>,
    /// Per layer: positions × experts router probabilities (empty for dense layers).
    pub routing: Vec<Vec<f32>>,
    pub attention_out: Vec<Vec<f32>>,
    pub feed_forward_out: Vec<Vec<f32>>,
    /// positions × vocab.
    pub logits: Vec<f32>,
    /// Recurrent layers: decay, gate and state size per channel and position.
    pub memory: Vec<crate::recur::Memory>,
}

pub fn probe(model: &Model, ids: &[u32], controls: &Controls, record: Record) -> Result<Probe> {
    let mut cache = model.new_cache();
    let mut trace = Trace::default();
    let logits = model.forward(ids, &mut cache, controls, record, &mut trace)?;
    Ok(Probe {
        ids: ids.to_vec(),
        layers: model.layers(),
        hidden: model.hidden,
        states: trace.states,
        attention: trace.attention,
        routing: trace.routing,
        attention_out: trace.attention_out,
        feed_forward_out: trace.feed_forward_out,
        logits,
        memory: trace.memory,
    })
}

pub fn record_all() -> Record {
    Record { states: true, attention: true, routing: true, parts: true, memory: false }
}

impl Probe {
    pub fn positions(&self) -> usize {
        self.ids.len()
    }

    /// The residual vector at `position` after `layer` (None = the embedding).
    pub fn state(&self, layer: Option<usize>, position: usize) -> &[f32] {
        let s = &self.states[layer.map_or(0, |l| l + 1)];
        &s[position * self.hidden..(position + 1) * self.hidden]
    }

    /// Attention weights of one head from one query position: a row over key positions.
    pub fn attention_row(&self, layer: usize, head: usize, query: usize) -> Option<&[f32]> {
        let a = self.attention.get(layer)?;
        let n = self.positions();
        if a.len() < (head + 1) * n * n {
            return None;
        }
        Some(&a[(head * n + query) * n..(head * n + query + 1) * n])
    }

    /// Next-token probabilities at a position.
    pub fn probabilities(&self, position: usize, vocab: usize) -> Vec<f32> {
        softmax_vec(&self.logits[position * vocab..(position + 1) * vocab])
    }
}

// ---------------------------------------------------------------------------------------------
// Logit lens
/// The logit lens after the fact: each kept residual state (embedding first) through the final
/// norm and the unembedding, top five (token, probability) per state. One unembedding per state,
/// so callers run it off the window's thread and only for the token being looked at.
pub fn lens_of_states(model: &Model, states: &[Vec<f32>]) -> Vec<Vec<(u32, f32)>> {
    states
        .iter()
        .map(|v| {
            let probs = softmax_vec(&model.logits(v, 1));
            let mut top: Vec<(u32, f32)> = Vec::with_capacity(6);
            for (k, &p) in probs.iter().enumerate() {
                if top.len() < 5 || p > top[top.len() - 1].1 {
                    top.push((k as u32, p));
                    top.sort_by(|a, b| b.1.total_cmp(&a.1));
                    top.truncate(5);
                }
            }
            top
        })
        .collect()
}


/// What each layer would predict if the model stopped there: the final norm and the output head
/// applied to every layer's residual stream. `[layer + 1][position]` -> top tokens (row 0 = embedding).
pub fn logit_lens(model: &Model, p: &Probe, k: usize) -> Vec<Vec<Vec<(u32, f32)>>> {
    let n = p.positions();
    p.states
        .iter()
        .map(|state| {
            let logits = model.logits(state, n);
            (0..n).map(|i| top_k(&softmax_vec(&logits[i * model.vocab..(i + 1) * model.vocab]), k)).collect()
        })
        .collect()
}

/// How the probability of one token rises through the layers, at one position.
pub fn token_through_layers(model: &Model, p: &Probe, position: usize, token: u32) -> Vec<f32> {
    p.states
        .iter()
        .map(|state| {
            let row = &state[position * p.hidden..(position + 1) * p.hidden];
            let logits = model.logits(row, 1);
            softmax_vec(&logits)[token as usize]
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Direct logit attribution

/// How much each layer's attention and feed-forward output pushed `token`'s logit at `position`,
/// reading each part through the output head with the final norm's scale held fixed (exact
/// `FrozenRead` linearisation). Returns (attention, feed_forward) per layer.
pub fn direct_logit_attribution(model: &Model, p: &Probe, position: usize, token: u32) -> Vec<(f32, f32)> {
    let d = p.hidden;
    let last = p.states.last().map(|s| &s[position * d..(position + 1) * d]).unwrap_or(&[]);
    let fr = crate::interp::FrozenRead::new(model, last, token);
    (0..p.layers)
        .map(|l| {
            let a = p.attention_out.get(l).map(|v| fr.read(&v[position * d..(position + 1) * d])).unwrap_or(0.0);
            let f = p.feed_forward_out.get(l).map(|v| fr.read(&v[position * d..(position + 1) * d])).unwrap_or(0.0);
            (a, f)
        })
        .collect()
}

/// The output head's row for a token (the direction in the residual stream that raises its logit).
pub fn unembed_row(model: &Model, token: u32) -> Vec<f32> {
    let mut row = vec![0f32; model.hidden];
    let idx = token as usize;
    match &model.head {
        Some(h) if idx < h.rows => h.row(idx, &mut row),
        None if idx < model.embed.rows => model.embed.row(idx, &mut row),
        _ => {}
    }
    row
}

// ---------------------------------------------------------------------------------------------
// Perplexity

#[derive(Debug, Clone)]
pub struct Perplexity {
    pub perplexity: f64,
    pub tokens: usize,
    /// Negative log-likelihood of each predicted token, in nats.
    pub losses: Vec<f32>,
}

/// The windows read for a text of `n` tokens: (start, end, first position scored). Each begins
/// half a window before the end of the one before, for context, and scores only what no earlier
/// window did, so every token after the first is scored exactly once.
fn windows(n: usize, window: usize) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    let (mut start, mut next) = (0, 1);
    while next < n {
        let end = (start + window).min(n);
        out.push((start, end, next));
        next = end;
        start = end.saturating_sub(window / 2);
    }
    out
}

/// Perplexity over a token sequence, in windows of `window` tokens (llama.cpp style: later windows
/// overlap the one before, so every scored token has context).
pub fn perplexity(model: &Model, ids: &[u32], window: usize) -> Result<Perplexity> {
    let window = window.max(2).min(model.max_positions.max(2));
    let mut losses = Vec::new();
    for (start, end, next) in windows(ids.len(), window) {
        let mut cache = model.new_cache();
        let mut trace = Trace::default();
        let logits = model.forward(&ids[start..end], &mut cache, &Controls::default(), Record::default(), &mut trace)?;
        for target in next..end {
            let i = target - 1 - start;
            let probs = softmax_vec(&logits[i * model.vocab..(i + 1) * model.vocab]);
            losses.push(-(probs[ids[target] as usize].max(1e-30)).ln());
        }
    }
    let mean = losses.iter().map(|&l| l as f64).sum::<f64>() / losses.len().max(1) as f64;
    Ok(Perplexity { perplexity: mean.exp(), tokens: losses.len(), losses })
}

/// Kullback-Leibler divergence KL(p || q) between two next-token distributions given as logits.
pub fn kl_divergence(p_logits: &[f32], q_logits: &[f32]) -> f32 {
    let p = softmax_vec(p_logits);
    let q = softmax_vec(q_logits);
    p.iter().zip(&q).filter(|(a, _)| **a > 0.0).map(|(a, b)| a * (a / b.max(1e-30)).ln()).sum()
}

// ---------------------------------------------------------------------------------------------
// Activation patching

/// For every (layer, position), copy the clean run's residual vector into the corrupted run and
/// measure how much of the clean answer comes back:
/// (patched logit difference - corrupted) / (clean - corrupted), using `answer` vs `wrong`.
/// Both prompts must have the same length. Returns `[layer][position]`.
pub fn patching_map(model: &Model, clean: &[u32], corrupted: &[u32], answer: u32, wrong: u32, progress: &dyn Fn(f64)) -> Result<Vec<Vec<f32>>> {
    if clean.len() != corrupted.len() {
        return Err(modeldive_core::Error::new("Activation patching needs two prompts with the same number of tokens."));
    }
    if clean.is_empty() {
        return Err(modeldive_core::Error::new("Activation patching needs non-empty prompts."));
    }
    let v = model.vocab;
    if (answer as usize) >= v || (wrong as usize) >= v {
        return Err(modeldive_core::Error::new("Target token id is outside the model vocabulary."));
    }
    let n = clean.len();
    let diff = |logits: &[f32]| logits[(n - 1) * v + answer as usize] - logits[(n - 1) * v + wrong as usize];
    let clean_probe = probe(model, clean, &Controls::default(), Record { states: true, ..Default::default() })?;
    let clean_diff = diff(&clean_probe.logits);
    let corrupt_diff = diff(&probe(model, corrupted, &Controls::default(), Record::default())?.logits);
    let span = (clean_diff - corrupt_diff).abs().max(1e-6) * (clean_diff - corrupt_diff).signum();
    let layers = model.layers();
    if layers == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![vec![0f32; n]; layers];
    for l in 0..layers {
        for pos in 0..n {
            let controls = Controls { patches: vec![(l, pos, clean_probe.state(Some(l), pos).to_vec())], ..Default::default() };
            let r = probe(model, corrupted, &controls, Record::default())?;
            out[l][pos] = (diff(&r.logits) - corrupt_diff) / span;
            progress((l * n + pos + 1) as f64 / (layers * n) as f64);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Steering vectors

/// A steering direction at `layer` from contrasting prompts: mean residual at the last token of
/// the `positive` prompts minus that of the `negative` ones (the "activation addition" recipe).
pub fn steering_vector(model: &Model, layer: usize, positive: &[Vec<u32>], negative: &[Vec<u32>]) -> Result<Vec<f32>> {
    if layer >= model.layers() {
        return Err(modeldive_core::Error::new(format!("Layer {layer} is outside the model's {} layers.", model.layers())));
    }
    let mean = |prompts: &[Vec<u32>]| -> Result<Vec<f32>> {
        let mut sum = vec![0f32; model.hidden];
        let mut count = 0usize;
        for ids in prompts {
            if ids.is_empty() {
                continue;
            }
            let p = probe(model, ids, &Controls::default(), Record { states: true, ..Default::default() })?;
            for (s, v) in sum.iter_mut().zip(p.state(Some(layer), ids.len() - 1)) {
                *s += v;
            }
            count += 1;
        }
        if count == 0 {
            return Err(modeldive_core::Error::new("Steering vector needs at least one non-empty prompt per set."));
        }
        sum.iter_mut().for_each(|s| *s /= count as f32);
        Ok(sum)
    };
    let (a, b) = (mean(positive)?, mean(negative)?);
    Ok(a.iter().zip(&b).map(|(x, y)| x - y).collect())
}

/// Read a llama.cpp control vector (a GGUF file with `direction.N` tensors, one per layer).
pub fn read_control_vector(source: &dyn modeldive_core::Source) -> Result<Vec<(usize, Vec<f32>)>> {
    let mut out = Vec::new();
    for t in source.tensors() {
        if let Some(n) = t.name.strip_prefix("direction.").and_then(|n| n.parse::<usize>().ok()) {
            // llama.cpp numbers layers from 1 and adds the direction after that layer.
            out.push((n.saturating_sub(1), source.read_range(&t.name, 0, t.numel())?));
        }
    }
    out.sort_by_key(|(l, _)| *l);
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Residual-stream statistics

/// Per layer: (mean norm of the residual vectors, mean cosine between consecutive layers).
pub fn stream_stats(p: &Probe) -> Vec<(f32, f32)> {
    let d = p.hidden;
    let n = p.positions();
    p.states
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let norm = (0..n).map(|k| s[k * d..(k + 1) * d].iter().map(|v| v * v).sum::<f32>().sqrt()).sum::<f32>() / n as f32;
            let cos = if i == 0 {
                1.0
            } else {
                let prev = &p.states[i - 1];
                (0..n)
                    .map(|k| {
                        let (a, b) = (&s[k * d..(k + 1) * d], &prev[k * d..(k + 1) * d]);
                        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
                        let na = a.iter().map(|v| v * v).sum::<f32>().sqrt();
                        let nb = b.iter().map(|v| v * v).sum::<f32>().sqrt();
                        dot / (na * nb).max(1e-12)
                    })
                    .sum::<f32>()
                    / n as f32
            };
            (norm, cos)
        })
        .collect()
}

#[cfg(test)]
mod spread_tests {
    #[test]
    fn spread_keeps_the_order() {
        let items: Vec<usize> = (0..101).collect();
        assert_eq!(super::spread(&items, |i, x| i * 1000 + x * 2), items.iter().map(|x| x * 1002).collect::<Vec<_>>());
        assert!(super::spread(&Vec::<usize>::new(), |_, x| *x).is_empty());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_token_is_scored_once() {
        for window in [2, 3, 7, 8, 16, 64] {
            for n in 0..90 {
                let mut seen = Vec::new();
                for (start, end, next) in windows(n, window) {
                    assert!(end - start <= window && next > start && end <= n);
                    seen.extend(next..end);
                }
                assert_eq!(seen, (1..n).collect::<Vec<_>>(), "{n} tokens, window {window}");
            }
        }
    }

    #[test]
    fn perplexity_and_score_agree_on_a_model() {
        let folder = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../studio/tests/fixtures/tiny_lm"));
        let source = modeldive_core::open(folder).unwrap();
        let model = Model::load(source.as_ref(), &|_, _| {}).unwrap();
        let ids: Vec<u32> = (0..41).map(|i| (i * 7 % model.vocab.min(50)) as u32).collect();
        for window in [8, 13, 41, 64] {
            let p = perplexity(&model, &ids, window).unwrap();
            assert_eq!((p.losses.len(), p.tokens), (ids.len() - 1, ids.len() - 1));
        }
        let whole = perplexity(&model, &ids, 64).unwrap();
        let scored = score_text(&model, &ids, 3).unwrap();
        assert_eq!(scored.len(), ids.len() - 1);
        for (l, (s, top)) in whole.losses.iter().zip(&scored) {
            assert!((*l as f64 + s).abs() < 1e-3, "{l} {s}");
            assert!(top.len() == 3 && top[0].1 >= top[1].1 && top[0].1 >= *s);
        }
    }
}
