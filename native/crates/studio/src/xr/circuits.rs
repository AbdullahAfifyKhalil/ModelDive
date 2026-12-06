//! Round nine: what a part *is* from its weights, beside what it was seen doing (capability
//! `spaces.circuits`, read-only, answered on a worker).
//!
//! Heads. For every head, from the weights alone, with a fixed sample of word tokens sent down
//! the "direct path" (their embedding through the layer's own input norm — exact for the first
//! layer, an approximation above it, and said so wherever it is shown):
//! * OV → unembedding: what attending to a token writes. `copy` = share of sample tokens whose
//!   own logit lands in the top 5 % of the sample, `suppress` = share in the bottom 5 %
//!   (chance: 0.05 each).
//! * QK over token identity: `same` = how far a token's score with itself stands out from its
//!   scores with other tokens (z-score); `content` = spread of the scores over key tokens, in
//!   attention-logit units.
//! * QK over position (rotary models): the kernel k(Δ) = q̄ᵀ R(Δ) k̄ of the sample's mean query
//!   and mean key turned by the layer's own rotation, Δ = 0 … 32 back; `offset` = where it
//!   peaks, `positional` = its range in logit units; the QK energy per rotary frequency band
//!   (the rings the page draws).
//! * Composition (one head, on demand): Q-, K- and V-composition with every earlier head and
//!   with every later head that reads it, ‖A₂·B₁‖_F / (‖A₂‖_F ‖B₁‖_F) through the low-rank
//!   factors (never a d × d product).
//!
//! MLP. The neurons of one layer clustered by what they write: each neuron's column of W_down
//! against a sample of unembedding rows (its logit sketch), centred, unit length, k-means with a
//! seeded k-means++ start; every cluster named by the tokens its mean direction promotes
//! through the final norm and the whole unembedding.
//!
//! Examples. One pass of a small built-in corpus with every dense layer's neurons captured;
//! the eight strongest activations of every neuron are kept (exact over the corpus), with the
//! words around them.
//!
//! Anatomy. What the architecture is made of, per layer, as plain facts the page draws
//! differently: grouped keys/values, rotary frequencies, where the norms sit, expert routing,
//! recurrent state, sinks, windows.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use modeldive_analysis::linalg::sgemm;
use modeldive_core::{obj, Json};
use modeldive_engine::linear::Linear;
use modeldive_engine::model::{Block, Controls, FeedForward, Model, Record, Trace};

use super::query::readable;
use crate::catalog::spec::ActionSpec;
use crate::lang::{mark, tr};
use crate::Engine;

/// Sample tokens sent down the direct path.
pub const SAMPLE: usize = 192;
/// Offsets of the positional kernel (0 = the query's own position).
pub const OFFSETS: usize = 33;
/// Rotary frequency bands (by wavelength in tokens, log scale).
pub const BANDS: usize = 8;
/// Strongest corpus activations kept per neuron.
pub const KEPT: usize = 8;

/// What the QK circuit of a head matches on, and what its OV circuit writes.
pub const QK_KINDS: [&str; 5] = [mark("by position"), mark("the same token"), mark("avoids the same token"), mark("by content"), mark("weak")];
pub const OV_KINDS: [&str; 3] = [mark("copies"), mark("suppresses"), mark("writes something else")];

pub fn spec() -> ActionSpec {
    ActionSpec::new("spaces.circuits", "Model anatomy: circuits", "What the parts of the open language model are, from its weights. op=anatomy: per layer the mixer (attention with heads / key-value groups / rotary frequencies / window / sinks, or the recurrent kind), where the norms sit, the feed-forward kind (dense, experts, channel mix). op=heads: every head's QK and OV statistics on the direct path (copying, suppression, same-token matching, positional kernel and its peak offset, rotary bands), built once in the background. op=head (layer, head, ids): one head's QK and OV matrices over the given tokens, its positional kernel, the tokens it copies, and its Q/K/V composition with earlier and later heads. op=mlp (layer, k): the layer's MLP neurons clustered by output direction, each cluster with the tokens it promotes. op=examples (layer, unit): the neuron's strongest activations over a small built-in corpus, in context.")
        .choice("op", "What to ask.", &["anatomy", "heads", "head", "mlp", "examples"])
        .req()
        .int("layer", "head / mlp / examples: the layer.")
        .int("head", "head: the head.")
        .int("unit", "examples: the MLP neuron.")
        .int("k", "mlp: how many clusters (default 12, 4 to 16).")
        .list("ids", "head: token ids for the matrices (at most 24; the sample fills the rest).")
        .str("text", "head: a text whose tokens to use for the matrices when no ids are given.")
        .read_only()
        .long()
}

pub fn run(e: &Arc<Engine>, args: &Json) -> Result<Json, String> {
    let n = |k: &str| args.get(k).and_then(Json::as_f64).filter(|v| *v >= 0.0).map(|v| v as usize);
    match args.get("op").and_then(Json::as_str).unwrap_or("") {
        "anatomy" => Ok(anatomy(&e.model)),
        "heads" => Ok(heads_json(e)),
        "head" => head_json(e, n("layer").ok_or("\"layer\" is missing")?, n("head").ok_or("\"head\" is missing")?, args),
        "mlp" => mlp_json(e, n("layer").ok_or("\"layer\" is missing")?, n("k").unwrap_or(12).clamp(4, 16)),
        "examples" => examples_json(e, n("layer").ok_or("\"layer\" is missing")?, n("unit").ok_or("\"unit\" is missing")?),
        other => Err(format!("unknown op \"{other}\"")),
    }
}

// ---------------------------------------------------------------------------------------------
// Anatomy
// ---------------------------------------------------------------------------------------------

fn mixer_kind(b: &Block) -> &'static str {
    if b.mamba.is_some() {
        "mamba"
    } else if b.recur.is_some() {
        "recurrent"
    } else if b.conv.is_some() {
        "convolution"
    } else if b.delta.is_some() {
        "delta"
    } else {
        "attention"
    }
}

/// Wavelength in tokens of every rotary frequency of a layer (2π / frequency; 0 = does not turn).
fn wavelengths(b: &Block) -> Vec<f32> {
    b.attention.rope.as_ref().map(|r| r.inv_freq.iter().map(|f| if *f > 0.0 { (std::f64::consts::TAU / f) as f32 } else { 0.0 }).collect()).unwrap_or_default()
}

pub fn anatomy(m: &Model) -> Json {
    let mut layers = Vec::new();
    for b in &m.blocks {
        let a = &b.attention;
        let kind = mixer_kind(b);
        let mut j = obj! { "mixer" => kind };
        if kind == "attention" {
            let wl = wavelengths(b);
            let (lo, hi) = wl.iter().filter(|w| **w > 0.0).fold((f32::MAX, 0f32), |a, w| (a.0.min(*w), a.1.max(*w)));
            j.insert("heads", a.heads);
            j.insert("kv_heads", a.kv_heads);
            j.insert("head_dim", a.head_dim);
            j.insert("rope", !wl.is_empty());
            if !wl.is_empty() {
                j.insert("rope_pairs", wl.len());
                j.insert("rope_shortest", lo as f64);
                j.insert("rope_longest", hi as f64);
            }
            j.insert("alibi", a.alibi.is_some());
            j.insert("window", a.window.map(|w| w as f64));
            j.insert("sinks", a.sinks.is_some());
            j.insert("qk_norm", a.q_norm.is_some() || a.k_norm.is_some());
            j.insert("latent", a.latent.is_some());
            j.insert("shares_kv_of", a.share_from.map(|s| s as f64));
            j.insert("output_gate", a.output_gate.is_some());
        }
        // Where the norms sit: before the sub-block (pre), after it (post), or both.
        j.insert("norm_before_mixer", b.attn_norm.is_some());
        j.insert("norm_after_mixer", b.post_attn_norm.is_some());
        j.insert("norm_before_ff", b.ff_norm.is_some());
        j.insert("norm_after_ff", b.post_ff_norm.is_some());
        j.insert("parallel", b.parallel);
        match &b.feed_forward {
            FeedForward::Dense(x) => {
                j.insert("ff", if b.gemma_experts.is_some() { "dense+experts" } else { "dense" });
                j.insert("neurons", x.up.rows);
                j.insert("gated", x.gate.is_some());
                if let Some(g) = &b.gemma_experts {
                    j.insert("experts", g.experts.len());
                    j.insert("experts_per_token", g.top_k);
                }
            }
            FeedForward::Moe(x) => {
                j.insert("ff", "experts");
                j.insert("experts", x.experts.len());
                j.insert("experts_per_token", x.top_k);
                j.insert("shared_expert", x.shared.is_some());
                j.insert("neurons", x.experts.first().map_or(0, |e| e.up.rows));
            }
            FeedForward::Nothing => {
                j.insert("ff", "none");
            }
            FeedForward::ChannelMix(_) => {
                j.insert("ff", "channel mix");
            }
        }
        layers.push(j);
    }
    // The first block that mixes by attention (a recurrent model has none: no positions, no bands).
    let first = m.blocks.iter().find(|b| mixer_kind(b) == "attention");
    let attention = m.blocks.iter().filter(|b| mixer_kind(b) == "attention").count();
    let grouped = first.is_some_and(|b| b.attention.kv_heads > 0 && b.attention.kv_heads < b.attention.heads);
    let post = m.blocks.iter().any(|b| b.post_attn_norm.is_some() || b.post_ff_norm.is_some());
    let pre = m.blocks.iter().any(|b| b.attn_norm.is_some() || b.ff_norm.is_some());
    // One line a person can read; the page shows it under the model's name.
    let mut facts: Vec<String> = Vec::new();
    if attention > 0 {
        if let Some(b) = m.blocks.iter().find(|b| mixer_kind(b) == "attention") {
            let a = &b.attention;
            facts.push(if grouped { crate::lang::trf("{} heads share {} key/value groups", &[&a.heads, &a.kv_heads]) } else { crate::lang::trf("{} heads, each with its own keys and values", &[&a.heads]) });
            if a.rope.is_some() {
                facts.push(tr("rotary positions"));
            } else if m.positions.is_some() {
                facts.push(tr("learned positions"));
            } else if a.alibi.is_some() {
                facts.push(tr("distance bias (ALiBi)"));
            }
            if a.sinks.is_some() {
                facts.push(tr("attention sinks"));
            }
        }
    }
    if attention < m.blocks.len() {
        if let Some(b) = m.blocks.iter().find(|b| mixer_kind(b) != "attention") {
            facts.push(tr(match mixer_kind(b) {
                "mamba" => mark("state-space mixer (Mamba)"),
                "recurrent" => mark("recurrent mixer with a state per channel"),
                "convolution" => mark("short convolution mixer"),
                _ => mark("delta-rule mixer"),
            }));
        }
    }
    facts.push(tr(match (pre, post) {
        (true, true) => mark("norms before and after each block"),
        (false, true) => mark("norm after each block (post-norm)"),
        (true, false) => mark("norm before each block (pre-norm)"),
        _ => mark("no block norms"),
    }));
    if m.experts > 0 {
        facts.push(crate::lang::trf("{} experts, {} per token", &[&m.experts, &m.experts_per_token]));
    }
    let rope_bands = first.map(|b| band_edges(&wavelengths(b))).unwrap_or_default();
    obj! {
        "model_type" => m.model_type.clone(),
        "hidden" => m.hidden,
        "vocab" => m.vocab,
        "op" => "anatomy",
        "layers" => Json::Array(layers),
        "positions" => if first.is_some_and(|b| b.attention.rope.is_some()) { "rotary" } else if m.positions.is_some() { "learned" } else if first.is_some_and(|b| b.attention.alibi.is_some()) { "alibi" } else { "none" },
        "grouped" => grouped,
        "tied_unembedding" => m.head.is_none(),
        "final_norm" => m.final_norm.is_some(),
        "experts" => m.experts,
        "band_wavelengths" => Json::Array(rope_bands.iter().map(|w| Json::from((*w as f64 * 10.0).round() / 10.0)).collect()),
        "facts" => Json::Array(facts.into_iter().map(Json::from).collect()),
    }
}

/// The centre wavelength of each of `BANDS` log-spaced bands over the layer's rotary range.
fn band_edges(wl: &[f32]) -> Vec<f32> {
    let live: Vec<f32> = wl.iter().copied().filter(|w| *w > 0.0).collect();
    if live.is_empty() {
        return Vec::new();
    }
    let (lo, hi) = live.iter().fold((f32::MAX, 0f32), |a, w| (a.0.min(*w), a.1.max(*w)));
    (0..BANDS).map(|b| (lo.ln() + (hi.ln() - lo.ln()) * (b as f32 + 0.5) / BANDS as f32).exp()).collect()
}

fn band_of(w: f32, lo: f32, hi: f32) -> usize {
    if hi <= lo {
        return 0;
    }
    (((w.ln() - lo.ln()) / (hi.ln() - lo.ln()) * BANDS as f32) as usize).min(BANDS - 1)
}

// ---------------------------------------------------------------------------------------------
// Heads
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct HeadStat {
    pub copy: f32,
    pub suppress: f32,
    pub same: f32,
    pub content: f32,
    pub positional: f32,
    pub offset: usize,
    pub kernel: Vec<f32>,
    pub bands: Vec<f32>,
    pub qk: u8,
    pub ov: u8,
}

impl HeadStat {
    /// Name the two circuits from the numbers (thresholds: copying / suppression at half the
    /// sample, ten times chance; same-token at three standard deviations; position when the
    /// kernel's range is at least the content spread).
    fn classify(&mut self) {
        self.ov = if self.copy >= 0.5 && self.copy > self.suppress {
            0
        } else if self.suppress >= 0.5 {
            1
        } else {
            2
        };
        self.qk = if self.positional + self.content < 0.05 {
            4
        } else if self.positional >= self.content.max(0.05) && self.positional >= 2.0 * self.same.abs() * self.content {
            0
        } else if self.same >= 3.0 {
            1
        } else if self.same <= -3.0 {
            2
        } else {
            3
        };
    }
}

/// Word-like sample tokens: letters only, at least three, a leading space when the vocabulary
/// marks words that way; evenly over the early (frequent) part of the vocabulary.
pub fn sample_ids(e: &Engine, count: usize) -> Vec<usize> {
    let rows = e.model.embed.rows.min(e.model.vocab.max(1));
    let span = rows.min(40_000);
    let mut out = Vec::with_capacity(count);
    let mut seen = std::collections::HashSet::new();
    for pass in 0..2 {
        let step = (span / (count * 6).max(1)).max(1);
        let mut i = 300.min(span / 2) + pass * (step / 2);
        while i < span && out.len() < count {
            let t = e.tokenizer.decode(&[i as u32], false);
            let w = t.trim_start();
            let ok = w.chars().count() >= 3 && w.chars().all(char::is_alphabetic) && (pass == 1 || t.starts_with(' '));
            if ok && seen.insert(w.to_lowercase()) {
                out.push(i);
            }
            i += step;
        }
    }
    // A vocabulary with no such tokens (bytes, a toy model): any ids.
    let mut i = 0;
    while out.len() < count.min(rows) {
        if !out.contains(&i) {
            out.push(i);
        }
        i += 1;
    }
    out
}

/// Rows `ids` of a matrix, dense.
fn rows_of(l: &Linear, ids: &[usize]) -> Vec<f32> {
    let mut out = vec![0f32; ids.len() * l.cols];
    for (j, i) in ids.iter().enumerate() {
        l.row((*i).min(l.rows.saturating_sub(1)), &mut out[j * l.cols..(j + 1) * l.cols]);
    }
    out
}

fn dense(l: &Linear) -> Vec<f32> {
    let mut out = vec![0f32; l.rows * l.cols];
    for r in 0..l.rows {
        l.row(r, &mut out[r * l.cols..(r + 1) * l.cols]);
    }
    out
}

/// Columns `from..from + n` of a row-major `rows × cols` matrix, as `rows × n`.
fn columns(m: &[f32], rows: usize, cols: usize, from: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows * n];
    for r in 0..rows {
        out[r * n..(r + 1) * n].copy_from_slice(&m[r * cols + from..r * cols + from + n]);
    }
    out
}

/// The unembedding rows of the sample (the output head's, or the tied embedding's).
fn unembed_rows(m: &Model, ids: &[usize]) -> Vec<f32> {
    rows_of(m.head.as_ref().unwrap_or(&m.embed), ids)
}

/// The sample as the layer's mixer sees it on the direct path.
fn direct_input(m: &Model, b: &Block, ids: &[usize]) -> Vec<f32> {
    let mut x = rows_of(&m.embed, ids);
    if m.embed_scale != 1.0 {
        x.iter_mut().for_each(|v| *v *= m.embed_scale);
    }
    if let Some(n) = &b.attn_norm {
        n.apply(&mut x, m.hidden);
    }
    x
}

fn mean_std(v: impl Iterator<Item = f32>) -> (f32, f32) {
    let (mut n, mut s, mut q) = (0f64, 0f64, 0f64);
    for x in v {
        n += 1.0;
        s += x as f64;
        q += (x as f64) * (x as f64);
    }
    if n == 0.0 {
        return (0.0, 0.0);
    }
    let mean = s / n;
    (mean as f32, (q / n - mean * mean).max(0.0).sqrt() as f32)
}

/// Which key/value group a head reads (grouped-query attention: consecutive heads share one).
pub fn group_of(heads: usize, kv_heads: usize, h: usize) -> usize {
    if kv_heads == 0 || kv_heads >= heads {
        h
    } else {
        h * kv_heads / heads
    }
}

/// One layer's projections of the sample: Q (S × H·dh), K (S × G·dh), V (S × G·dv), dense W_O.
struct Proj {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    heads: usize,
    groups: usize,
    dh: usize,
    dv: usize,
}

fn project_layer(m: &Model, b: &Block, ids: &[usize]) -> Option<Proj> {
    let a = &b.attention;
    if mixer_kind(b) != "attention" || a.latent.is_some() || a.heads == 0 || a.q.rows != a.heads * a.head_dim || a.q.cols != m.hidden || a.o.rows != m.hidden {
        return None;
    }
    let groups = if a.kv_heads == 0 { a.heads } else { a.kv_heads };
    let dv = if a.v_dim == 0 { a.head_dim } else { a.v_dim };
    if a.k.rows != groups * a.head_dim || a.v.rows != groups * dv || a.o.cols != a.heads * dv {
        return None;
    }
    let x = direct_input(m, b, ids);
    let s = ids.len();
    Some(Proj { q: a.q.forward(&x, s), k: a.k.forward(&x, s), v: a.v.forward(&x, s), o: dense(&a.o), heads: a.heads, groups, dh: a.head_dim, dv })
}

/// OV of head `h` through the final norm onto the sample's unembedding rows: `S × S`, row = the
/// token attended to, column = the token whose logit is read.
fn ov_matrix(m: &Model, p: &Proj, h: usize, u: &[f32], s: usize) -> Vec<f32> {
    let d = m.hidden;
    let g = group_of(p.heads, p.groups, h);
    let vg = columns(&p.v, s, p.groups * p.dv, g * p.dv, p.dv);
    let oh = columns(&p.o, d, p.heads * p.dv, h * p.dv, p.dv);
    let mut out = vec![0f32; s * d];
    sgemm(false, true, s, d, p.dv, 1.0, &vg, &oh, 0.0, &mut out);
    let out = m.final_norm(&out);
    let mut logits = vec![0f32; s * s];
    sgemm(false, true, s, s, d, 1.0, &out, u, 0.0, &mut logits);
    logits
}

/// QK of head `h` over the sample: `S × S`, row = query token, column = key token, in attention
/// logits (the layer's own scale; no rotation: both at the same position).
fn qk_matrix(p: &Proj, h: usize, scale: f32, s: usize) -> Vec<f32> {
    let g = group_of(p.heads, p.groups, h);
    let qh = columns(&p.q, s, p.heads * p.dh, h * p.dh, p.dh);
    let kg = columns(&p.k, s, p.groups * p.dh, g * p.dh, p.dh);
    let mut out = vec![0f32; s * s];
    sgemm(false, true, s, s, p.dh, scale, &qh, &kg, 0.0, &mut out);
    out
}

fn attention_scale(b: &Block) -> f32 {
    if b.attention.scale > 0.0 {
        b.attention.scale
    } else {
        1.0 / (b.attention.head_dim.max(1) as f32).sqrt()
    }
}

fn head_stat(m: &Model, b: &Block, p: &Proj, h: usize, u: &[f32], s: usize) -> HeadStat {
    let scale = attention_scale(b);
    let mut st = HeadStat::default();
    // OV: where each token's own logit ranks among the sample when the head attends to it.
    let ov = ov_matrix(m, p, h, u, s);
    let edge = (s / 20).max(1);
    let (mut top, mut bottom) = (0usize, 0usize);
    for j in 0..s {
        let row = &ov[j * s..(j + 1) * s];
        let above = row.iter().filter(|x| **x > row[j]).count();
        top += usize::from(above < edge);
        bottom += usize::from(above >= s - edge);
    }
    st.copy = top as f32 / s as f32;
    st.suppress = bottom as f32 / s as f32;
    // QK over identity.
    let qk = qk_matrix(p, h, scale, s);
    let (off_mean, off_std) = mean_std((0..s * s).filter(|i| i / s != i % s).map(|i| qk[i]));
    let diag = (0..s).map(|i| qk[i * s + i]).sum::<f32>() / s as f32;
    st.same = if off_std > 1e-9 { (diag - off_mean) / off_std } else { 0.0 };
    st.content = off_std;
    // QK over position: mean query against mean key, the query turned Δ positions on.
    let g = group_of(p.heads, p.groups, h);
    let mean_of = |x: &[f32], width: usize, at: usize| -> Vec<f32> { (0..p.dh).map(|c| (0..s).map(|r| x[r * width + at + c]).sum::<f32>() / s as f32).collect() };
    let qm = mean_of(&p.q, p.heads * p.dh, h * p.dh);
    let km = mean_of(&p.k, p.groups * p.dh, g * p.dh);
    if let Some(r) = &b.attention.rope {
        st.kernel = (0..OFFSETS)
            .map(|delta| {
                let mut q = qm.clone();
                r.apply(&mut q, 1, p.dh, delta, OFFSETS);
                q.iter().zip(&km).map(|(a, b)| a * b).sum::<f32>() * scale
            })
            .collect();
        let (lo, hi, at) = st.kernel.iter().enumerate().fold((f32::MAX, f32::MIN, 0), |a, (i, x)| (a.0.min(*x), a.1.max(*x), if *x > a.1 { i } else { a.2 }));
        st.positional = hi - lo;
        st.offset = at;
        // Energy per rotary band: RMS size of the query pair times the key pair, over the sample.
        let wl: Vec<f32> = r.inv_freq.iter().map(|f| if *f > 0.0 { (std::f64::consts::TAU / f) as f32 } else { 0.0 }).collect();
        let (wlo, whi) = wl.iter().filter(|w| **w > 0.0).fold((f32::MAX, 0f32), |a, w| (a.0.min(*w), a.1.max(*w)));
        let half = r.dims / 2;
        let mut bands = vec![0f32; BANDS];
        for (i, w) in wl.iter().enumerate().take(half) {
            if *w <= 0.0 {
                continue;
            }
            let (ia, ib) = match r.style {
                modeldive_engine::ops::RopeStyle::Half => (i, i + half),
                modeldive_engine::ops::RopeStyle::Interleaved => (2 * i, 2 * i + 1),
            };
            let rms = |x: &[f32], width: usize, at: usize| ((0..s).map(|r| x[r * width + at + ia].powi(2) + x[r * width + at + ib].powi(2)).sum::<f32>() / s as f32).sqrt();
            bands[band_of(*w, wlo, whi)] += rms(&p.q, p.heads * p.dh, h * p.dh) * rms(&p.k, p.groups * p.dh, g * p.dh) * scale;
        }
        st.bands = bands;
    }
    st.classify();
    st
}

#[derive(Default)]
pub struct Heads {
    /// Per layer (empty for layers without plain attention), per head.
    pub layers: Vec<Vec<HeadStat>>,
    pub sample: Vec<usize>,
    pub seconds: f32,
}

pub fn build_heads(e: &Engine) -> Heads {
    let t0 = std::time::Instant::now();
    let m = &e.model;
    let ids = sample_ids(e, SAMPLE);
    let u = unembed_rows(m, &ids);
    let s = ids.len();
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<Vec<HeadStat>>> = Mutex::new(vec![Vec::new(); m.blocks.len()]);
    std::thread::scope(|sc| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 6) {
            sc.spawn(|| loop {
                let l = next.fetch_add(1, Ordering::Relaxed);
                let Some(b) = m.blocks.get(l) else { break };
                let Some(p) = project_layer(m, b, &ids) else { continue };
                let stats: Vec<HeadStat> = (0..p.heads).map(|h| head_stat(m, b, &p, h, &u, s)).collect();
                if let Ok(mut o) = out.lock() {
                    o[l] = stats;
                }
            });
        }
    });
    let layers = out.into_inner().unwrap_or_default();
    Heads { layers, sample: ids, seconds: t0.elapsed().as_secs_f32() }
}

enum Slot<T> {
    Building(Arc<AtomicUsize>),
    Ready(Arc<T>),
}

type Slots<T> = Mutex<HashMap<usize, Slot<T>>>;

/// A per-engine result built once on its own thread: `None` (and the progress so far, 0–1000)
/// while it is being built.
fn once<T: Send + Sync + 'static>(slots: &'static Slots<T>, e: &Arc<Engine>, name: &str, build: impl FnOnce(&Engine, &AtomicUsize) -> T + Send + 'static) -> Result<Arc<T>, usize> {
    let key = Arc::as_ptr(e) as usize;
    let Ok(mut m) = slots.lock() else { return Err(0) };
    match m.get(&key) {
        Some(Slot::Ready(x)) => return Ok(x.clone()),
        Some(Slot::Building(p)) => return Err(p.load(Ordering::Relaxed)),
        None => {}
    }
    // Results of models no longer open are let go (the key is the engine's address).
    if m.len() >= 3 {
        m.retain(|_, s| matches!(s, Slot::Building(_)));
    }
    let progress = Arc::new(AtomicUsize::new(0));
    m.insert(key, Slot::Building(progress.clone()));
    let e = e.clone();
    let _ = std::thread::Builder::new().name(name.into()).spawn(move || {
        let x = Arc::new(build(&e, &progress));
        if let Ok(mut m) = slots.lock() {
            m.insert(key, Slot::Ready(x));
        }
    });
    Err(0)
}

fn head_slots() -> &'static Slots<Heads> {
    static S: OnceLock<Slots<Heads>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn heads(e: &Arc<Engine>) -> Option<Arc<Heads>> {
    once(head_slots(), e, "modeldive-xr-heads", |e, _| build_heads(e)).ok()
}

fn r3(x: f32) -> Json {
    Json::from((x as f64 * 1e3).round() / 1e3)
}

fn stat_json(st: &HeadStat) -> Json {
    obj! {
        "copy" => r3(st.copy), "suppress" => r3(st.suppress), "same" => r3(st.same), "content" => r3(st.content),
        "positional" => r3(st.positional), "offset" => st.offset,
        "qk" => st.qk as usize, "ov" => st.ov as usize,
        "qk_name" => tr(QK_KINDS[st.qk as usize % 5]), "ov_name" => tr(OV_KINDS[st.ov as usize % 3]),
        "bands" => Json::Array(st.bands.iter().map(|x| r3(*x)).collect()),
    }
}

fn heads_json(e: &Arc<Engine>) -> Json {
    let Some(h) = heads(e) else { return obj! { "op" => "heads", "status" => "building" } };
    obj! {
        "op" => "heads", "status" => "ready", "seconds" => h.seconds as f64, "sample" => h.sample.len(),
        "note" => tr("Direct path: token embeddings through the layer's own norm (exact for the first layer, an approximation above it)."),
        "layers" => Json::Array(h.layers.iter().map(|l| Json::Array(l.iter().map(stat_json).collect())).collect()),
    }
}

/// `tr(XᵀG X H)` for X `r × c`, G `r × r`, H `c × c` (the squared Frobenius norm of A·X·B with
/// G = AᵀA and H = B·Bᵀ).
fn sandwich(x: &[f32], g: &[f32], h: &[f32], r: usize, c: usize) -> f32 {
    let mut gx = vec![0f32; r * c];
    sgemm(false, false, r, c, r, 1.0, g, x, 0.0, &mut gx);
    let mut xh = vec![0f32; r * c];
    sgemm(false, false, r, c, c, 1.0, x, h, 0.0, &mut xh);
    gx.iter().zip(&xh).map(|(a, b)| a * b).sum::<f32>().max(0.0)
}

/// A·Aᵀ for A `r × c` → `r × r`.
fn gram_rows(a: &[f32], r: usize, c: usize) -> Vec<f32> {
    let mut g = vec![0f32; r * r];
    sgemm(false, true, r, r, c, 1.0, a, a, 0.0, &mut g);
    g
}

/// AᵀA for A `r × c` → `c × c`.
fn gram_cols(a: &[f32], r: usize, c: usize) -> Vec<f32> {
    let mut g = vec![0f32; c * c];
    sgemm(true, false, c, c, r, 1.0, a, a, 0.0, &mut g);
    g
}

fn trace_of(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>().max(0.0)
}

/// A layer's attention factors, dense: Q (H·dh × d), K (G·dh × d), V (G·dv × d), O (d × H·dv).
struct Factors {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    heads: usize,
    groups: usize,
    dh: usize,
    dv: usize,
}

fn factors(m: &Model, b: &Block) -> Option<Factors> {
    let a = &b.attention;
    if mixer_kind(b) != "attention" || a.latent.is_some() || a.heads == 0 || a.q.cols != m.hidden || a.o.rows != m.hidden || a.q.rows != a.heads * a.head_dim {
        return None;
    }
    let groups = if a.kv_heads == 0 { a.heads } else { a.kv_heads };
    let dv = if a.v_dim == 0 { a.head_dim } else { a.v_dim };
    if a.k.rows != groups * a.head_dim || a.v.rows != groups * dv || a.o.cols != a.heads * dv {
        return None;
    }
    Some(Factors { q: dense(&a.q), k: dense(&a.k), v: dense(&a.v), o: dense(&a.o), heads: a.heads, groups, dh: a.head_dim, dv })
}

impl Factors {
    fn rows<'a>(&self, m: &'a [f32], d: usize, at: usize, n: usize) -> &'a [f32] {
        &m[at * d..(at + n) * d]
    }
}

/// Composition of head (l2, h2) with every head of an earlier layer `f1`: for each earlier head
/// its (Q, K, V) scores. `q2`, `k2`, `v2` are the later head's factor rows (dh|dv × d), `o2` its
/// output columns (d × dv).
#[allow(clippy::too_many_arguments)]
fn compose(d: usize, f1: &Factors, q2: &[f32], k2: &[f32], v2: &[f32], o2: &[f32], dh2: usize, dv2: usize) -> Vec<[f32; 3]> {
    let (gq, gk, go2) = (gram_rows(q2, dh2, d), gram_rows(k2, dh2, d), gram_cols(o2, d, dv2));
    let gv2 = gram_rows(v2, dv2, d);
    let qk_norm = trace_of(&gq, &gk).sqrt().max(1e-12);
    let ov2_norm = trace_of(&go2, &gv2).sqrt().max(1e-12);
    // The later head's readers against every earlier head's output columns at once.
    let w = f1.heads * f1.dv;
    let through = |rows: &[f32], r: usize| {
        let mut x = vec![0f32; r * w];
        sgemm(false, false, r, w, d, 1.0, rows, &f1.o, 0.0, &mut x);
        x
    };
    let (xq, xk, xv) = (through(q2, dh2), through(k2, dh2), through(v2, dv2));
    let mut out = Vec::with_capacity(f1.heads);
    for h1 in 0..f1.heads {
        let g1 = group_of(f1.heads, f1.groups, h1);
        let v1 = f1.rows(&f1.v, d, g1 * f1.dv, f1.dv);
        let gv1 = gram_rows(v1, f1.dv, d);
        let o1 = columns(&f1.o, d, w, h1 * f1.dv, f1.dv);
        let ov1_norm = trace_of(&gram_cols(&o1, d, f1.dv), &gv1).sqrt().max(1e-12);
        let part = |x: &[f32], r: usize| columns(x, r, w, h1 * f1.dv, f1.dv);
        // Q-composition: QK₂ᵀ·OV₁ = K₂ᵀ(Q₂O₁)V₁; K-composition: QK₂·OV₁ = Q₂ᵀ(K₂O₁)V₁; V: O₂(V₂O₁)V₁.
        let qc = sandwich(&part(&xq, dh2), &gk, &gv1, dh2, f1.dv).sqrt() / (qk_norm * ov1_norm);
        let kc = sandwich(&part(&xk, dh2), &gq, &gv1, dh2, f1.dv).sqrt() / (qk_norm * ov1_norm);
        let vc = sandwich(&part(&xv, dv2), &go2, &gv1, dv2, f1.dv).sqrt() / (ov2_norm * ov1_norm);
        out.push([qc, kc, vc]);
    }
    out
}

fn head_json(e: &Arc<Engine>, layer: usize, head: usize, args: &Json) -> Result<Json, String> {
    let m = &e.model;
    let b = m.blocks.get(layer).ok_or("no such layer")?;
    let d = m.hidden;
    // The tokens of the matrices: the caller's (the prompt's), then the sample.
    let sample = sample_ids(e, SAMPLE);
    let mut shown: Vec<usize> = Vec::new();
    for i in args.get("ids").and_then(Json::as_array).map(|a| a.iter().filter_map(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok()))).map(|v| v as usize).collect::<Vec<_>>()).unwrap_or_default() {
        if i < m.embed.rows && !shown.contains(&i) && shown.len() < 24 {
            shown.push(i);
        }
    }
    // No ids given: the prompt's own tokens (the page sends the text when it has not tokenized it).
    if shown.is_empty() {
        if let Some(text) = args.get("text").and_then(Json::as_str).filter(|t| !t.is_empty()) {
            for i in e.tokenizer.encode_bare(text) {
                let i = i as usize;
                if i < m.embed.rows && !shown.contains(&i) && shown.len() < 24 {
                    shown.push(i);
                }
            }
        }
    }
    let asked = shown.len();
    for i in &sample {
        if shown.len() >= 24.min(asked.max(12)) {
            break;
        }
        if !shown.contains(i) {
            shown.push(*i);
        }
    }
    // Statistics over the sample, matrices over the shown tokens (shown first, the sample after).
    let mut ids = shown.clone();
    ids.extend(sample.iter().filter(|i| !shown.contains(i)));
    let s = ids.len();
    let p = project_layer(m, b, &ids).ok_or("this layer has no plain attention heads")?;
    if head >= p.heads {
        return Err(format!("layer {layer} has {} heads", p.heads));
    }
    let u = unembed_rows(m, &ids);
    let st = head_stat(m, b, &p, head, &u, s);
    let (ov, qk) = (ov_matrix(m, &p, head, &u, s), qk_matrix(&p, head, attention_scale(b), s));
    let t = shown.len();
    let grid = |x: &[f32]| Json::Array((0..t * t).map(|i| r3(x[(i / t) * s + i % t])).collect());
    // The tokens this head copies hardest and suppresses hardest (own logit against the row).
    let mut own: Vec<(usize, f32)> = (0..s)
        .map(|j| {
            let row = &ov[j * s..(j + 1) * s];
            let (mean, std) = mean_std(row.iter().copied());
            (j, if std > 1e-9 { (row[j] - mean) / std } else { 0.0 })
        })
        .collect();
    own.sort_by(|a, b| b.1.total_cmp(&a.1));
    let name = |j: usize| readable(&e.tokenizer, ids[j] as u32);
    let pick = |it: &mut dyn Iterator<Item = &(usize, f32)>| Json::Array(it.take(6).map(|(j, z)| obj! { "id" => ids[*j], "text" => name(*j), "z" => r3(*z) }).collect());
    let copied = pick(&mut own.iter());
    let suppressed = pick(&mut own.iter().rev());
    // Composition with the rest of the model.
    let t0 = std::time::Instant::now();
    let f2 = factors(m, b).ok_or("this layer has no plain attention heads")?;
    let g2 = group_of(f2.heads, f2.groups, head);
    let (q2, k2, v2) = (f2.rows(&f2.q, d, head * f2.dh, f2.dh).to_vec(), f2.rows(&f2.k, d, g2 * f2.dh, f2.dh).to_vec(), f2.rows(&f2.v, d, g2 * f2.dv, f2.dv).to_vec());
    let o2 = columns(&f2.o, d, f2.heads * f2.dv, head * f2.dv, f2.dv);
    // (layer, head, [q, k, v]) for every earlier head (this head reads them) and every later
    // head (they read this one).
    let other: Vec<usize> = (0..m.blocks.len()).filter(|l| *l != layer).collect();
    let found: Mutex<Vec<(usize, usize, [f32; 3])>> = Mutex::new(Vec::new());
    let next = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 6) {
            sc.spawn(|| {
                while let Some(&l) = other.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let Some(f) = factors(m, &m.blocks[l]) else { continue };
                    let rows: Vec<(usize, [f32; 3])> = if l < layer {
                        compose(d, &f, &q2, &k2, &v2, &o2, f2.dh, f2.dv).into_iter().enumerate().collect()
                    } else {
                        // The later layer's heads read this head: one earlier "layer" of a single head.
                        let me = Factors { q: Vec::new(), k: Vec::new(), v: v2.clone(), o: o2.clone(), heads: 1, groups: 1, dh: f2.dh, dv: f2.dv };
                        (0..f.heads)
                            .map(|h| {
                                let g = group_of(f.heads, f.groups, h);
                                let o = columns(&f.o, d, f.heads * f.dv, h * f.dv, f.dv);
                                (h, compose(d, &me, f.rows(&f.q, d, h * f.dh, f.dh), f.rows(&f.k, d, g * f.dh, f.dh), f.rows(&f.v, d, g * f.dv, f.dv), &o, f.dh, f.dv)[0])
                            })
                            .collect()
                    };
                    if let Ok(mut o) = found.lock() {
                        o.extend(rows.into_iter().map(|(h, c)| (l, h, c)));
                    }
                }
            });
        }
    });
    let found = found.into_inner().unwrap_or_default();
    let typical = |way: usize| {
        let mut v: Vec<f32> = found.iter().map(|x| x.2[way]).collect();
        v.sort_by(f32::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(0.0)
    };
    let typ = [typical(0), typical(1), typical(2)];
    let best = |earlier: bool, way: usize| {
        let mut v: Vec<&(usize, usize, [f32; 3])> = found.iter().filter(|x| (x.0 < layer) == earlier).collect();
        v.sort_by(|a, b| b.2[way].total_cmp(&a.2[way]));
        Json::Array(v.iter().take(5).map(|x| obj! { "layer" => x.0, "head" => x.1, "score" => r3(x.2[way]), "times_typical" => r3(if typ[way] > 1e-9 { x.2[way] / typ[way] } else { 0.0 }) }).collect())
    };
    Ok(obj! {
        "op" => "head", "layer" => layer, "head" => head, "group" => g2, "heads" => p.heads, "groups" => p.groups, "head_dim" => p.dh,
        "shares_with" => Json::Array((0..p.heads).filter(|h| *h != head && group_of(p.heads, p.groups, *h) == g2).map(Json::from).collect()),
        "stat" => stat_json(&st),
        "kernel" => Json::Array(st.kernel.iter().map(|x| r3(*x)).collect()),
        "tokens" => Json::Array((0..t).map(|j| obj! { "id" => ids[j], "text" => name(j), "asked" => j < asked }).collect()),
        "qk" => grid(&qk), "ov" => grid(&ov),
        "copied" => copied, "suppressed" => suppressed,
        "reads" => obj! { "q" => best(true, 0), "k" => best(true, 1), "v" => best(true, 2) },
        "read_by" => obj! { "q" => best(false, 0), "k" => best(false, 1), "v" => best(false, 2) },
        "typical" => Json::Array(typ.iter().map(|x| r3(*x)).collect()),
        "compared" => found.len(),
        "seconds" => t0.elapsed().as_secs_f64(),
        "note" => tr("Direct path: token embeddings through the layer's own norm (exact for the first layer, an approximation above it)."),
    })
}

// ---------------------------------------------------------------------------------------------
// MLP districts
// ---------------------------------------------------------------------------------------------

/// Seeded generator (xorshift): the clustering is the same on every run.
struct Rand(u64);

impl Rand {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// k-means on unit rows by cosine (`x`: n × d): the cluster of every row and its cosine to the
/// centre, and the centres. k-means++ start, at most `iters` rounds, empty clusters re-seeded
/// from the row furthest from its centre.
pub fn kmeans(x: &[f32], n: usize, d: usize, k: usize, iters: usize, seed: u64) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let k = k.clamp(1, n.max(1)).min(255);
    let mut rng = Rand(seed.max(1));
    let mut centres = vec![0f32; k * d];
    let first = ((rng.next() * n as f32) as usize).min(n - 1);
    centres[..d].copy_from_slice(&x[first * d..(first + 1) * d]);
    let mut far = vec![2f32; n];
    let mut sims = vec![0f32; n * k];
    for c in 1..k {
        // Distance to the nearest chosen centre so far (1 − cosine), then one draw ∝ distance².
        let mut s = vec![0f32; n];
        sgemm(false, true, n, 1, d, 1.0, x, &centres[(c - 1) * d..c * d], 0.0, &mut s);
        let mut total = 0f64;
        for i in 0..n {
            far[i] = far[i].min(1.0 - s[i]).max(0.0);
            total += (far[i] * far[i]) as f64;
        }
        let mut at = rng.next() as f64 * total;
        let mut pick = n - 1;
        for (i, f) in far.iter().enumerate() {
            at -= (*f * *f) as f64;
            if at <= 0.0 {
                pick = i;
                break;
            }
        }
        centres[c * d..(c + 1) * d].copy_from_slice(&x[pick * d..(pick + 1) * d]);
    }
    let mut assign = vec![0u8; n];
    let mut near = vec![0f32; n];
    for round in 0..iters.max(1) {
        sgemm(false, true, n, k, d, 1.0, x, &centres, 0.0, &mut sims);
        let mut moved = 0;
        for i in 0..n {
            let row = &sims[i * k..(i + 1) * k];
            let (best, s) = row.iter().enumerate().fold((0, f32::MIN), |a, (c, v)| if *v > a.1 { (c, *v) } else { a });
            moved += usize::from(assign[i] != best as u8);
            assign[i] = best as u8;
            near[i] = s;
        }
        if round > 0 && moved == 0 {
            break;
        }
        let mut sum = vec![0f32; k * d];
        let mut count = vec![0usize; k];
        for i in 0..n {
            let c = assign[i] as usize;
            count[c] += 1;
            sum[c * d..(c + 1) * d].iter_mut().zip(&x[i * d..(i + 1) * d]).for_each(|(a, b)| *a += b);
        }
        for c in 0..k {
            if count[c] == 0 {
                let worst = (0..n).fold(0, |a, i| if near[i] < near[a] { i } else { a });
                sum[c * d..(c + 1) * d].copy_from_slice(&x[worst * d..(worst + 1) * d]);
                near[worst] = 1.0;
            }
            let len = sum[c * d..(c + 1) * d].iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            centres[c * d..(c + 1) * d].iter_mut().zip(&sum[c * d..(c + 1) * d]).for_each(|(a, b)| *a = b / len);
        }
    }
    (assign, near, centres)
}

/// Neighbouring order of the clusters: start at the largest, always step to the most similar
/// centre not yet placed (so districts that write alike lie side by side).
fn chain(centres: &[f32], k: usize, d: usize, sizes: &[usize]) -> Vec<usize> {
    let mut left: Vec<usize> = (0..k).collect();
    let start = (0..k).fold(0, |a, c| if sizes[c] > sizes[a] { c } else { a });
    let mut order = vec![start];
    left.retain(|c| *c != start);
    while !left.is_empty() {
        let last = *order.last().unwrap_or(&0);
        let cos = |c: usize| centres[c * d..(c + 1) * d].iter().zip(&centres[last * d..(last + 1) * d]).map(|(a, b)| a * b).sum::<f32>();
        let next = left.iter().copied().fold(left[0], |a, c| if cos(c) > cos(a) { c } else { a });
        order.push(next);
        left.retain(|c| *c != next);
    }
    order
}

pub struct Districts {
    pub k: usize,
    pub neurons: usize,
    pub assign: Vec<u8>,
    pub near: Vec<f32>,
    pub order: Vec<usize>,
    /// Per cluster: size, mean cosine to its centre, promoted tokens, suppressed tokens.
    pub clusters: Vec<(usize, f32, Vec<(usize, f32)>, Vec<(usize, f32)>)>,
    pub seconds: f32,
}

pub fn build_districts(e: &Engine, layer: usize, k: usize) -> Result<Districts, String> {
    let t0 = std::time::Instant::now();
    let m = &e.model;
    let b = m.blocks.get(layer).ok_or("no such layer")?;
    let FeedForward::Dense(x) = &b.feed_forward else { return Err("this layer has no dense MLP".into()) };
    let (d, n) = (x.down.rows, x.down.cols);
    if d != m.hidden || n < k {
        return Err("this layer has no dense MLP".into());
    }
    let down = dense(&x.down);
    // Logit sketch: every neuron's write direction against a sample of unembedding rows.
    let ids = sample_ids(e, 256);
    let u = unembed_rows(m, &ids);
    let t = ids.len();
    let mut sk = vec![0f32; n * t];
    // (d × n)ᵀ · (t × d)ᵀ → n × t
    sgemm(true, true, n, t, d, 1.0, &down, &u, 0.0, &mut sk);
    for row in sk.chunks_mut(t) {
        let mean = row.iter().sum::<f32>() / t as f32;
        row.iter_mut().for_each(|v| *v -= mean);
        let len = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        row.iter_mut().for_each(|v| *v /= len);
    }
    let (assign, near, centres) = kmeans(&sk, n, t, k, 12, 0x9E37_79B9 + layer as u64);
    let k = centres.len() / t;
    // Each cluster's mean write direction in the stream, read by the whole unembedding.
    let mut dirs = vec![0f32; k * d];
    let mut sizes = vec![0usize; k];
    let mut cos = vec![0f32; k];
    let norms: Vec<f32> = (0..n).map(|c| (0..d).map(|r| down[r * n + c].powi(2)).sum::<f32>().sqrt().max(1e-12)).collect();
    for c in 0..n {
        let g = assign[c] as usize;
        sizes[g] += 1;
        cos[g] += near[c];
        for r in 0..d {
            dirs[g * d + r] += down[r * n + c] / norms[c];
        }
    }
    let label_ids: Vec<usize> = (0..m.embed.rows.min(m.vocab).min(60_000))
        .filter(|i| {
            let t = e.tokenizer.decode(&[*i as u32], false);
            let w = t.trim();
            !w.is_empty() && w.chars().count() <= 14 && !t.contains('\u{fffd}') && w.chars().all(|c| !c.is_control() && (c.is_alphanumeric() || c.is_ascii_punctuation()))
        })
        .collect();
    let mut clusters = Vec::with_capacity(k);
    for g in 0..k {
        let dir = &mut dirs[g * d..(g + 1) * d];
        // At the size of a typical stream (the final norm is not scale-free for every model).
        let len = dir.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        dir.iter_mut().for_each(|v| *v *= (d as f32).sqrt() / len);
        let logits = m.logits(dir, 1);
        // Named by tokens a person can read: the frequent part of the vocabulary, whole
        // printable pieces (the far tail of a vocabulary is byte fragments and markup).
        let order: Vec<usize> = label_ids.iter().copied().filter(|i| *i < logits.len()).collect();
        let keep = 8.min(order.len());
        let mut by = order.clone();
        by.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
        let up: Vec<(usize, f32)> = by[..keep].iter().map(|i| (*i, logits[*i])).collect();
        let dn: Vec<(usize, f32)> = by.iter().rev().take(keep).map(|i| (*i, logits[*i])).collect();
        clusters.push((sizes[g], cos[g] / sizes[g].max(1) as f32, up, dn));
    }
    let order = chain(&centres, k, t, &sizes);
    Ok(Districts { k, neurons: n, assign, near, order, clusters, seconds: t0.elapsed().as_secs_f32() })
}

type DistrictCache = Mutex<HashMap<(usize, usize, usize), Arc<Districts>>>;

fn district_cache() -> &'static DistrictCache {
    static S: OnceLock<DistrictCache> = OnceLock::new();
    S.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn districts(e: &Arc<Engine>, layer: usize, k: usize) -> Result<Arc<Districts>, String> {
    let key = (Arc::as_ptr(e) as usize, layer, k);
    if let Some(d) = district_cache().lock().ok().and_then(|m| m.get(&key).cloned()) {
        return Ok(d);
    }
    let d = Arc::new(build_districts(e, layer, k)?);
    if let Ok(mut m) = district_cache().lock() {
        if m.len() >= 96 {
            m.clear();
        }
        m.insert(key, d.clone());
    }
    Ok(d)
}

fn mlp_json(e: &Arc<Engine>, layer: usize, k: usize) -> Result<Json, String> {
    let d = districts(e, layer, k)?;
    let toks = |v: &[(usize, f32)]| Json::Array(v.iter().map(|(i, x)| obj! { "id" => *i, "text" => readable(&e.tokenizer, *i as u32), "logit" => r3(*x) }).collect());
    // Per neuron one character for its cluster (0-9a-f…) and one for how typical it is of it (0-9).
    let digit = |v: usize| char::from_digit(v.min(35) as u32, 36).unwrap_or('z');
    Ok(obj! {
        "op" => "mlp", "layer" => layer, "k" => d.k, "neurons" => d.neurons, "seconds" => d.seconds as f64,
        "order" => Json::Array(d.order.iter().map(|c| Json::from(*c)).collect()),
        "clusters" => Json::Array(d.clusters.iter().map(|(size, cos, up, dn)| obj! { "size" => *size, "tightness" => r3(*cos), "promotes" => toks(up), "suppresses" => toks(dn) }).collect()),
        "assign" => d.assign.iter().map(|c| digit(*c as usize)).collect::<String>(),
        "typical" => d.near.iter().map(|c| digit((c.clamp(0.0, 0.999) * 10.0) as usize)).collect::<String>(),
        "note" => tr("Clusters of what the neurons write: W_down columns against a sample of unembedding rows, k-means by cosine."),
    })
}

// ---------------------------------------------------------------------------------------------
// Examples
// ---------------------------------------------------------------------------------------------

/// A small corpus the neurons are read on: plain facts, a story, dialogue, numbers, code,
/// lists, and a few other languages — kinds of text, not a benchmark.
pub const CORPUS: [&str; 48] = [
    "The capital of France is Paris, and the capital of Italy is Rome.",
    "Berlin is the capital of Germany, while Madrid is the capital of Spain.",
    "Water boils at 100 degrees Celsius and freezes at 0 degrees.",
    "She opened the door, looked outside, and saw that it was raining again.",
    "The old man walked slowly to the river and sat down under a tree.",
    "\"Where are you going?\" he asked. \"To the market,\" she said quietly.",
    "I think we should leave now, because the last train departs at midnight.",
    "The opposite of hot is cold, and the opposite of big is small.",
    "Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday.",
    "January, February, March, April, May, June, July, August.",
    "One, two, three, four, five, six, seven, eight, nine, ten.",
    "2 + 2 = 4, 3 + 5 = 8, 10 - 7 = 3, 6 * 7 = 42.",
    "In 1969, Neil Armstrong became the first person to walk on the Moon.",
    "The company reported revenue of $4.2 billion in 2021, up 12% from 2020.",
    "def add(a, b):\n    return a + b\n\nprint(add(2, 3))",
    "for (int i = 0; i < n; i++) { sum += values[i]; }",
    "SELECT name, age FROM users WHERE age > 30 ORDER BY name;",
    "<html><body><h1>Hello</h1><p>This is a page.</p></body></html>",
    "import numpy as np\nx = np.zeros((3, 3))\nprint(x.shape)",
    "{\"name\": \"Alice\", \"age\": 30, \"city\": \"London\"}",
    "The cat sat on the mat. The dog sat on the rug. The bird sat on the branch.",
    "Mary gave the book to John, and then John gave the book to Sarah.",
    "When Alice and Bob went to the shop, Alice gave a drink to Bob.",
    "Doctors treat patients in hospitals, and teachers teach students in schools.",
    "The quick brown fox jumps over the lazy dog.",
    "Photosynthesis converts sunlight, water and carbon dioxide into sugar and oxygen.",
    "The heart pumps blood through arteries and veins to every part of the body.",
    "Electrons orbit the nucleus, which contains protons and neutrons.",
    "He was happy, cheerful and excited; she was sad, tired and angry.",
    "Red, orange, yellow, green, blue, indigo and violet are the colours of the rainbow.",
    "Translate to French: good morning. Bonjour. Translate to Spanish: thank you. Gracias.",
    "Question: What is the largest planet? Answer: Jupiter is the largest planet.",
    "Dear Sir or Madam, I am writing to apply for the position advertised on your website.",
    "Once upon a time, in a small village by the sea, there lived a young fisherman.",
    "Breaking news: the government announced new measures to reduce inflation today.",
    "To make the sauce, chop two onions, add garlic, and simmer for twenty minutes.",
    "Apple, Google, Microsoft and Amazon are among the largest technology companies.",
    "The match ended 3-1 after the striker scored twice in the second half.",
    "If it rains tomorrow, we will stay home; otherwise, we will go to the beach.",
    "He did not like the film, but she loved it and wanted to watch it again.",
    "La capitale de la France est Paris et la tour Eiffel est très haute.",
    "Der Hund läuft schnell durch den Garten und die Katze schläft im Haus.",
    "El niño come una manzana roja y bebe un vaso de agua fría.",
    "عاصمة مصر هي القاهرة، ونهر النيل أطول نهر في العالم.",
    "ذهب الولد إلى المدرسة في الصباح وقرأ كتابا جديدا.",
    "北京是中国的首都，上海是最大的城市。",
    "東京は日本の首都で、富士山は一番高い山です。",
    "Москва является столицей России, а Волга — самая длинная река Европы.",
];

pub struct Examples {
    /// Every corpus token: (sentence, id).
    pub tokens: Vec<(u16, u32)>,
    /// Per dense layer (by block index; empty when not dense): per neuron its `KEPT` strongest
    /// (activation, corpus token index), strongest first, padded with (0, u32::MAX).
    pub top: Vec<Vec<(f32, u32)>>,
    pub seconds: f32,
}

pub fn build_examples(e: &Engine, corpus: &[&str], progress: &AtomicUsize) -> Examples {
    let t0 = std::time::Instant::now();
    let m = &e.model;
    let widths: Vec<usize> = m.blocks.iter().map(|b| match &b.feed_forward { FeedForward::Dense(x) if b.gemma_experts.is_none() => x.up.rows, _ => 0 }).collect();
    let mut top: Vec<Vec<(f32, u32)>> = widths.iter().map(|w| vec![(0.0, u32::MAX); w * KEPT]).collect();
    let mut tokens: Vec<(u16, u32)> = Vec::new();
    let widest = widths.iter().copied().max().unwrap_or(0);
    for (si, text) in corpus.iter().enumerate() {
        let ids = e.tokenizer.with_start(e.tokenizer.encode(text));
        let ids = &ids[..ids.len().min(96)];
        if ids.is_empty() || widest == 0 {
            continue;
        }
        let base = tokens.len() as u32;
        tokens.extend(ids.iter().map(|i| (si as u16, *i)));
        let controls = Controls { capture_neurons: widest, ..Default::default() };
        let mut trace = Trace::default();
        if m.forward(ids, &mut m.new_cache(), &controls, Record::default(), &mut trace).is_err() {
            continue;
        }
        for nt in &trace.neurons {
            let Some(best) = top.get_mut(nt.layer) else { continue };
            if nt.k == 0 || best.len() != nt.width * KEPT {
                continue;
            }
            for (j, (unit, act)) in nt.index.iter().zip(&nt.act).enumerate() {
                let at = base + (j / nt.k) as u32;
                let slot = &mut best[*unit as usize * KEPT..(*unit as usize + 1) * KEPT];
                // Positive firing only (what "activates" means for a gated unit); kept sorted.
                if *act > slot[KEPT - 1].0 {
                    let mut i = KEPT - 1;
                    while i > 0 && slot[i - 1].0 < *act {
                        slot[i] = slot[i - 1];
                        i -= 1;
                    }
                    slot[i] = (*act, at);
                }
            }
        }
        progress.store((si + 1) * 1000 / corpus.len(), Ordering::Relaxed);
    }
    Examples { tokens, top, seconds: t0.elapsed().as_secs_f32() }
}

fn example_slots() -> &'static Slots<Examples> {
    static S: OnceLock<Slots<Examples>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(HashMap::new()))
}

fn examples_json(e: &Arc<Engine>, layer: usize, unit: usize) -> Result<Json, String> {
    let x = match once(example_slots(), e, "modeldive-xr-examples", |e, p| build_examples(e, &CORPUS, p)) {
        Ok(x) => x,
        Err(p) => return Ok(obj! { "op" => "examples", "status" => "building", "progress" => p as f64 / 1000.0, "sentences" => CORPUS.len() }),
    };
    let best = x.top.get(layer).filter(|b| !b.is_empty()).ok_or("this layer has no dense MLP")?;
    let slot = best.get(unit * KEPT..(unit + 1) * KEPT).ok_or_else(|| format!("layer {layer} has {} neurons", best.len() / KEPT))?;
    let tok = &e.tokenizer;
    let mut out = Vec::new();
    for (act, at) in slot.iter().filter(|s| s.1 != u32::MAX && s.0 > 0.0) {
        let at = *at as usize;
        let sentence = x.tokens[at].0;
        let (mut a, mut b) = (at, at + 1);
        while a > 0 && x.tokens[a - 1].0 == sentence && at - a < 8 {
            a -= 1;
        }
        while b < x.tokens.len() && x.tokens[b].0 == sentence && b - at < 5 {
            b += 1;
        }
        let text = |r: std::ops::Range<usize>| tok.decode(&x.tokens[r].iter().map(|t| t.1).collect::<Vec<_>>(), true);
        out.push(obj! { "act" => r3(*act), "before" => text(a..at), "token" => readable(tok, x.tokens[at].1), "after" => text(at + 1..b), "sentence" => sentence as usize });
    }
    Ok(obj! {
        "op" => "examples", "status" => "ready", "layer" => layer, "unit" => unit, "examples" => Json::Array(out),
        "corpus_tokens" => x.tokens.len(), "sentences" => CORPUS.len(), "seconds" => x.seconds as f64,
        "note" => tr("Strongest activations over a small built-in corpus (48 sentences); not the neuron's whole behaviour."),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_follow_the_head_order() {
        // 12 heads over 2 key/value groups: the first six read group 0.
        assert_eq!((0..12).map(|h| group_of(12, 2, h)).collect::<Vec<_>>(), vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]);
        assert_eq!(group_of(8, 8, 5), 5);
        assert_eq!(group_of(8, 0, 5), 5);
    }

    #[test]
    fn kmeans_separates_three_directions() {
        // Three bundles of unit rows around three axes of a 6-d space.
        let (n, d) = (90, 6);
        let mut rng = Rand(7);
        let mut x = vec![0f32; n * d];
        for i in 0..n {
            let row = &mut x[i * d..(i + 1) * d];
            row.iter_mut().for_each(|v| *v = 0.15 * (rng.next() - 0.5));
            row[(i % 3) * 2] += 1.0;
            let len = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            row.iter_mut().for_each(|v| *v /= len);
        }
        let (assign, near, centres) = kmeans(&x, n, d, 3, 10, 1);
        assert_eq!(centres.len(), 3 * d);
        for i in 3..n {
            assert_eq!(assign[i], assign[i % 3], "row {i}");
        }
        assert!(assign[0] != assign[1] && assign[1] != assign[2] && assign[0] != assign[2]);
        assert!(near.iter().all(|c| *c > 0.9));
        let sizes = [30usize, 30, 30];
        let order = chain(&centres, 3, d, &sizes);
        let mut sorted = order.clone();
        sorted.sort();
        assert_eq!(sorted, vec![0, 1, 2]);
    }

    #[test]
    fn sandwich_is_the_norm_of_the_product() {
        // ‖A·X·B‖² with A 4×2, X 2×3, B 3×5 against tr(Xᵀ(AᵀA)X(BBᵀ)).
        let mut rng = Rand(11);
        let mut m = |n: usize| (0..n).map(|_| rng.next() - 0.5).collect::<Vec<f32>>();
        let (a, x, b) = (m(8), m(6), m(15));
        let mut ax = vec![0f32; 4 * 3];
        sgemm(false, false, 4, 3, 2, 1.0, &a, &x, 0.0, &mut ax);
        let mut axb = vec![0f32; 4 * 5];
        sgemm(false, false, 4, 5, 3, 1.0, &ax, &b, 0.0, &mut axb);
        let direct: f32 = axb.iter().map(|v| v * v).sum();
        let via = sandwich(&x, &gram_cols(&a, 4, 2), &gram_rows(&b, 3, 5), 2, 3);
        assert!((direct - via).abs() < 1e-4 * direct.max(1.0), "{direct} {via}");
    }

    #[test]
    fn band_centres_span_the_rotary_range() {
        let wl: Vec<f32> = (0..32).map(|i| std::f32::consts::TAU * 10000f32.powf(i as f32 / 32.0)).collect();
        let c = band_edges(&wl);
        assert_eq!(c.len(), BANDS);
        assert!(c[0] > wl[0] && c[BANDS - 1] < wl[31] && c.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(band_of(wl[0], wl[0], wl[31]), 0);
        assert_eq!(band_of(wl[31], wl[0], wl[31]), BANDS - 1);
    }
}
