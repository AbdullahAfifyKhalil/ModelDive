//! Real numbers for the Tutorial's scenes, measured by running the open model in the background.
//!
//! A language model reads the sample sentence once (tokens, one head's attention pattern, the
//! next-token probabilities, the size of the residual stream after every layer, a vector before
//! and after the final normalisation), and its embedding table gives a 2-D map (principal
//! components, computed here) and a weight histogram. A general network runs on a generated test
//! picture or the sample sentence: its first convolution's kernels and feature maps, the first
//! pooled map, a softmax attention pattern, a normalisation's input and output, a weight
//! histogram with its quantisation levels. Results are kept per model for the session.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use modeldive_engine::graph::{input::Wants, Network, Tensor};
use modeldive_engine::inspect::{self, Flow};
use modeldive_engine::model::{Controls, Record};

use crate::jobs::Progress;
use crate::util;
use crate::Engine;

/// The sample sentence the language-model scenes are measured on.
pub const SAMPLE: &str = "The model reads one token at a time";

/// A small 2-D map of values (a kernel, a feature map).
#[derive(Debug, Clone, Default)]
pub struct Map2 {
    pub w: usize,
    pub h: usize,
    pub v: Vec<f32>,
    /// The values as pixels: orange above zero, blue below, black at zero (filled by `paint`).
    pub px: Vec<u32>,
}

impl Map2 {
    pub fn new(w: usize, h: usize, v: Vec<f32>) -> Map2 {
        let mut m = Map2 { w, h, v, px: Vec::new() };
        m.paint();
        m
    }
    pub fn paint(&mut self) {
        let m = self.v.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-9);
        self.px = self
            .v
            .iter()
            .map(|&x| {
                let k = (x / m).clamp(-1.0, 1.0);
                let (r, g, b) = if k >= 0.0 { (255.0 * k, 138.0 * k, 61.0 * k) } else { (76.0 * -k, 141.0 * -k, 255.0 * -k) };
                let base = 12.0;
                0xFF00_0000 | ((r + base).min(255.0) as u32) << 16 | ((g + base).min(255.0) as u32) << 8 | (b + base).min(255.0) as u32
            })
            .collect();
    }
    pub fn range(&self) -> (f32, f32) {
        let lo = self.v.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = self.v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if lo.is_finite() && hi.is_finite() {
            (lo, hi)
        } else {
            (0.0, 1.0)
        }
    }
}

/// A histogram of a real weight tensor and the values its quantisation can hold.
#[derive(Debug, Clone, Default)]
pub struct Hist {
    pub tensor: String,
    pub count: usize,
    pub lo: f32,
    pub hi: f32,
    pub bins: Vec<u32>,
    /// The representable values (for one block, or the whole tensor when it has one scale).
    pub levels: Vec<f32>,
    /// One block of real weights (with its levels), when the format works in blocks.
    pub block: Vec<f32>,
    pub bits: f64,
}

#[derive(Debug, Clone, Default)]
pub struct Measured {
    /// GANs and normalising flows: the measured samples the lessons draw.
    pub generative: Option<std::sync::Arc<super::tutorial_gen::GenData>>,
    /// Graph neural networks: the measured run the lessons draw.
    pub gnn: Option<std::sync::Arc<super::tutorial_gnn::GnnData>>,
    /// MusicGen / SpeechT5: the measured runs the sound lessons draw.
    pub sound: Option<std::sync::Arc<super::tutorial_sound::SoundData>>,
    /// Recommenders: the measured query the lessons draw.
    pub rec: Option<std::sync::Arc<super::tutorial_rec::RecLesson>>,
    /// Time-series forecasters: the example forecast the lessons draw.
    pub ts: Option<std::sync::Arc<super::tutorial_ts::TsData>>,
    /// The sample as the model's tokenizer cut it: (text, id).
    pub tokens: Vec<(String, u32)>,
    /// One head's attention pattern over those tokens, rows = queries (n × n).
    pub attention: Vec<f32>,
    pub layer: usize,
    pub head: usize,
    /// The next token after the sample: (text, logit, probability), best first.
    pub top: Vec<(String, f32, f32)>,
    /// Root-mean-square size of the last position's vector after the embedding and each layer.
    pub stream: Vec<f32>,
    /// A vector before and after a normalisation (first dimensions), and which one.
    pub norm_before: Vec<f32>,
    pub norm_after: Vec<f32>,
    pub norm_name: String,
    /// Token embeddings projected on their first two principal components.
    pub points: Vec<(String, f32, f32)>,
    /// Encoders: whole sentences pooled into vectors, projected the same way.
    pub sentences: Vec<(String, f32, f32)>,
    pub hist: Option<Hist>,
    /// The test picture (opaque pixels), its size.
    pub picture: Option<(usize, usize, Vec<u32>)>,
    pub kernels: Vec<Map2>,
    pub maps: Vec<Map2>,
    pub pooled: Vec<Map2>,
    pub pool_name: String,
    /// The network's answer for the test input: (label, probability).
    pub answer: Vec<(String, f32)>,
    /// What only translation, speech and vision models have.
    pub seq: Option<super::tutorial_seq::SeqData>,
    /// What only diffusion pipelines have.
    pub sd: Option<std::sync::Arc<super::tutorial_sd::SdData>>,
    /// What only vision-language models have: one measured question about the test picture.
    pub vlm: Option<std::sync::Arc<super::live_vlm::VlmRun>>,
    /// Recurrent models: each layer's median half-life over the sample (tokens), and one layer's
    /// fraction kept per token (tokens × `kept_bins` channel groups, longest memory first).
    pub lives: Vec<f32>,
    pub kept: Vec<f32>,
    pub kept_bins: usize,
    pub kept_layer: usize,
    pub state_bytes: f64,
    pub seconds: f64,
}

impl Measured {
    pub fn has_attention(&self) -> bool {
        let n = self.tokens.len();
        n > 1 && self.attention.len() == n * n
    }
}

static CACHE: Mutex<Option<HashMap<String, Arc<Measured>>>> = Mutex::new(None);

pub fn cached(key: &str) -> Option<Arc<Measured>> {
    CACHE.lock().ok()?.as_ref()?.get(key).cloned()
}

pub fn store(key: &str, m: Arc<Measured>) {
    if let Ok(mut g) = CACHE.lock() {
        g.get_or_insert_with(HashMap::new).insert(key.to_string(), m);
    }
}

fn rms(v: &[f32]) -> f32 {
    (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt()
}

pub(crate) fn histogram(values: &[f32], bins: usize) -> (f32, f32, Vec<u32>) {
    let lo = values.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let (lo, hi) = if lo.is_finite() && hi > lo { (lo, hi) } else { (-1.0, 1.0) };
    let mut out = vec![0u32; bins];
    for &v in values {
        let k = (((v - lo) / (hi - lo)) * bins as f32) as usize;
        out[k.min(bins - 1)] += 1;
    }
    (lo, hi, out)
}

/// Symmetric levels of a `bits`-bit integer grid with one scale for `values`.
fn levels(values: &[f32], bits: f64) -> Vec<f32> {
    let b = bits.round().clamp(2.0, 8.0) as i32;
    let q = (1i32 << (b - 1)) - 1;
    let m = values.iter().fold(0f32, |a, v| a.max(v.abs()));
    if m == 0.0 {
        return Vec::new();
    }
    let scale = m / q as f32;
    (-q - 1..=q).map(|k| k as f32 * scale).collect()
}

/// The first two principal components of the rows of `x` (n × d), by power iteration.
pub fn pca2(x: &[f32], n: usize, d: usize) -> Vec<(f32, f32)> {
    if n == 0 || d == 0 {
        return Vec::new();
    }
    let mut c = x.to_vec();
    for j in 0..d {
        let mean = (0..n).map(|i| c[i * d + j]).sum::<f32>() / n as f32;
        for i in 0..n {
            c[i * d + j] -= mean;
        }
    }
    let mut comps: Vec<Vec<f32>> = Vec::new();
    for k in 0..2 {
        let mut v: Vec<f32> = (0..d).map(|j| ((j * 7 + k * 13) % 11) as f32 - 5.0 + 0.1).collect();
        for _ in 0..40 {
            // v <- Cᵀ C v, kept orthogonal to the components found already.
            let cv: Vec<f32> = (0..n).map(|i| (0..d).map(|j| c[i * d + j] * v[j]).sum()).collect();
            let mut nv = vec![0f32; d];
            for i in 0..n {
                for j in 0..d {
                    nv[j] += c[i * d + j] * cv[i];
                }
            }
            for p in &comps {
                let dot: f32 = nv.iter().zip(p).map(|(a, b)| a * b).sum();
                nv.iter_mut().zip(p).for_each(|(a, b)| *a -= dot * b);
            }
            let len = nv.iter().map(|a| a * a).sum::<f32>().sqrt().max(1e-12);
            v = nv.into_iter().map(|a| a / len).collect();
        }
        comps.push(v);
    }
    (0..n).map(|i| {
        let row = &c[i * d..(i + 1) * d];
        (row.iter().zip(&comps[0]).map(|(a, b)| a * b).sum(), row.iter().zip(&comps[1]).map(|(a, b)| a * b).sum())
    }).collect()
}

/// Measure a language model on the sample sentence.
pub fn measure_lm(e: &Engine, quant_bits: Option<f64>, words: &[(usize, String)], p: &Progress) -> Result<Measured, String> {
    let started = std::time::Instant::now();
    let model = &e.model;
    let mut m = Measured::default();
    p.set(0.1, crate::lang::tr("Reading the sample sentence"));
    let ids = e.tokenizer.with_start(e.tokenizer.encode(SAMPLE));
    if ids.is_empty() {
        return Err("empty sample".into());
    }
    m.tokens = ids.iter().map(|&i| (util::visible(&e.tokenizer.decode(&[i], false)), i)).collect();
    let probe = inspect::probe(model, &ids, &Controls::default(), Record { states: true, attention: true, memory: true, ..Default::default() }).map_err(|x| x.to_string())?;
    let n = ids.len();
    recurrent_memory(&mut m, model, &probe.memory, n);
    let layers = model.layers();
    m.layer = layers / 2;
    // The head whose pattern is least like "look at the first token": the most telling one.
    let heads = model.heads().max(1);
    let mut best = (0usize, f32::NEG_INFINITY);
    for h in 0..heads {
        let spread: f32 = (1..n).filter_map(|q| probe.attention_row(m.layer, h, q)).map(|row| 1.0 - row.first().copied().unwrap_or(1.0)).sum();
        if spread > best.1 {
            best = (h, spread);
        }
    }
    m.head = best.0;
    for q in 0..n {
        match probe.attention_row(m.layer, m.head, q) {
            Some(row) => m.attention.extend_from_slice(&row[..n.min(row.len())]),
            None => {
                m.attention.clear();
                break;
            }
        }
    }
    let v = model.vocab;
    let last = n - 1;
    let logits = &probe.logits[last * v..(last + 1) * v];
    let probs = probe.probabilities(last, v);
    m.top = inspect::top_k(&probs, 8).into_iter().map(|(i, q)| (util::visible(&e.tokenizer.decode(&[i], false)), logits[i as usize], q)).collect();
    m.stream = (0..=layers).map(|l| rms(probe.state(if l == 0 { None } else { Some(l - 1) }, last))).collect();
    let final_state = probe.state(Some(layers - 1), last).to_vec();
    let normed = model.final_norm(&final_state);
    let k = 48.min(final_state.len());
    m.norm_before = final_state[..k].to_vec();
    m.norm_after = normed[..k].to_vec();
    m.norm_name = "final norm".into();
    p.set(0.6, crate::lang::tr("Projecting the embeddings"));
    // The embedding map: ordinary words from the vocabulary, projected to 2-D.
    let d = model.hidden;
    let chosen: Vec<&(usize, String)> = words.iter().filter(|(i, _)| *i < model.embed.rows).take(90).collect();
    let mut x = vec![0f32; chosen.len() * d];
    for (r, (i, _)) in chosen.iter().enumerate() {
        model.embed.row(*i, &mut x[r * d..(r + 1) * d]);
    }
    let pts = pca2(&x, chosen.len(), d);
    m.points = chosen.iter().zip(pts).map(|((_, w), (a, b))| (w.clone(), a, b)).collect();
    // A weight histogram from the embedding table (as the engine holds it, dequantised).
    let rows = model.embed.rows.min(400);
    let mut all = Vec::with_capacity(rows * d);
    let mut row = vec![0f32; d];
    for r in 0..rows {
        model.embed.row((r * 97) % model.embed.rows, &mut row);
        all.extend_from_slice(&row);
    }
    let (lo, hi, bins) = histogram(&all, 64);
    let bits = quant_bits.unwrap_or(4.0);
    let block: Vec<f32> = all.iter().take(32).copied().collect();
    m.hist = Some(Hist { tensor: "token embedding".into(), count: all.len(), lo, hi, bins, levels: levels(&block, bits), block, bits });
    m.seconds = started.elapsed().as_secs_f64();
    Ok(m)
}

/// A generated test picture: a few bold shapes with edges in every direction, 0..255 RGB.
pub fn test_picture(w: usize, h: usize) -> Vec<f32> {
    let mut rgb = vec![0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let (u, v) = (x as f32 / w as f32, y as f32 / h as f32);
            let mut c = [235.0 - 40.0 * v, 232.0 - 30.0 * v, 220.0];
            let ring = ((u - 0.32).powi(2) + (v - 0.38).powi(2)).sqrt();
            if (0.13..0.21).contains(&ring) {
                c = [220.0, 70.0, 50.0];
            }
            if (0.58..0.86).contains(&u) && (0.18..0.5).contains(&v) {
                c = [40.0, 90.0, 200.0];
            }
            if v > 0.62 && v < 0.62 + 0.3 * (1.0 - (u - 0.6).abs() * 2.5).max(0.0) {
                c = [40.0, 160.0, 90.0];
            }
            if ((u * 10.0) as i32 + (v * 10.0) as i32) % 2 == 0 && v > 0.88 {
                c = [30.0, 30.0, 30.0];
            }
            rgb[(y * w + x) * 3..][..3].copy_from_slice(&c);
        }
    }
    rgb
}

fn to_pixels(rgb: &[f32], w: usize, h: usize) -> Vec<u32> {
    (0..w * h).map(|i| 0xFF00_0000 | (rgb[i * 3] as u32).min(255) << 16 | (rgb[i * 3 + 1] as u32).min(255) << 8 | (rgb[i * 3 + 2] as u32).min(255)).collect()
}

/// Channel `c` of a [1, C, H, W] (or [C, H, W]) tensor.
fn plane(t: &Tensor, c: usize) -> Option<Map2> {
    let s = &t.shape;
    let (ch, h, w) = match s.as_slice() {
        [1, ch, h, w] | [ch, h, w] => (*ch, *h, *w),
        // A clip: the first frame of channel `c`.
        [1, ch, fr, h, w] => {
            return (c < *ch).then(|| Map2::new(*w, *h, t_first(t_data(t), c, *ch, *fr, *h, *w)));
        }
        _ => return None,
    };
    (c < ch).then(|| Map2::new(w, h, t.data[c * h * w..(c + 1) * h * w].to_vec()))
}

fn t_data(t: &Tensor) -> &[f32] {
    &t.data
}

fn t_first(d: &[f32], c: usize, _ch: usize, frames: usize, h: usize, w: usize) -> Vec<f32> {
    let at = c * frames * h * w;
    d[at..at + h * w].to_vec()
}

fn softmax_top(net: &Network, out: &Tensor, k: usize) -> Vec<(String, f32)> {
    let v = &out.data;
    if v.len() < 2 || v.len() > 100_000 {
        return Vec::new();
    }
    let sums_to_one = (v.iter().sum::<f32>() - 1.0).abs() < 1e-3 && v.iter().all(|x| *x >= 0.0);
    let p = if sums_to_one { v.clone() } else { modeldive_engine::model::softmax_vec(v) };
    inspect::top_k(&p, k).into_iter().map(|(i, q)| (net.labels.get(i as usize).cloned().unwrap_or_else(|| format!("#{i}")), q)).collect()
}

/// Token inputs of a fixed length the graph does not declare: cut or pad the sentence until the
/// network accepts it.
fn fit_length(net: &Network, feeds: Vec<(String, Tensor)>) -> Vec<(String, Tensor)> {
    if net.run(feeds.clone(), &mut |_| Flow::Continue).is_ok() {
        return feeds;
    }
    let (name, t) = feeds[0].clone();
    let pad = t.data.last().copied().unwrap_or(0.0);
    for len in [32usize, 25, 16, 64, 128, 20, 10, 50, 100, 8, 256] {
        let mut d = t.data.clone();
        d.resize(len, pad);
        let mut shape = t.shape.clone();
        if let Some(l) = shape.last_mut() {
            *l = len;
        }
        let f = vec![(name.clone(), Tensor::new(shape, d))];
        if net.run(f.clone(), &mut |_| Flow::Continue).is_ok() {
            return f;
        }
    }
    feeds
}

/// Measure a general network: a test input through its first layers, its weights.
pub fn measure_net(net: &Network, p: &Progress) -> Result<Measured, String> {
    let started = std::time::Instant::now();
    let mut m = Measured::default();
    p.set(0.1, crate::lang::tr("Preparing the input"));
    // The weight histogram: a quantised tensor when there is one, else the largest.
    let quant_node = net.nodes.iter().find(|n| matches!(n.op.as_str(), "DequantizeLinear" | "QLinearConv" | "QLinearMatMul" | "MatMulInteger" | "ConvInteger"));
    // (tensor, values (at most 200,000 of them), bits, the tensor's size)
    let mut hist_src: Option<(String, Vec<f32>, f64, usize)> = None;
    if let Some(q) = quant_node {
        // DequantizeLinear(x_int, scale, zero): the stored integers and their scale.
        if q.op == "DequantizeLinear" {
            let qn = net.nodes.iter().filter(|n| n.op == "DequantizeLinear").filter_map(|n| Some((n, net.weights.get(n.inputs.first()?)?, net.weights.get(n.inputs.get(1)?)?))).max_by_key(|(_, t, _)| t.numel());
            if let Some((n, ints, scale)) = qn {
                let s = scale.data.first().copied().unwrap_or(1.0);
                let vals: Vec<f32> = ints.data.iter().take(200_000).map(|x| x * s).collect();
                hist_src = Some((n.inputs[0].clone(), vals, 8.0, ints.numel()));
            }
        }
    }
    if hist_src.is_none() {
        if let Some((name, t)) = net.weights.iter().filter(|(_, t)| t.shape.len() >= 2).max_by_key(|(k, t)| (t.numel(), std::cmp::Reverse((*k).clone()))) {
            hist_src = Some((name.clone(), t.data.iter().take(200_000).copied().collect(), 8.0, t.numel()));
        }
    }
    if let Some((name, vals, bits, size)) = hist_src {
        let (lo, hi, bins) = histogram(&vals, 64);
        m.hist = Some(Hist { tensor: name, count: size, lo, hi, bins, levels: levels(&vals, bits), block: Vec::new(), bits });
    }
    // The first convolution's kernels (averaged over input channels).
    if let Some(conv) = net.nodes.iter().find(|n| n.op == "Conv") {
        if let Some(wt) = conv.inputs.get(1).and_then(|w| net.weights.get(w)) {
            // [O, C, kh, kw], or [O, C, kt, kh, kw] for 3-D (time folded in like a channel).
            let dims = match wt.shape.as_slice() {
                [o, ci, kh, kw] => Some((*o, *ci, *kh, *kw)),
                [o, ci, kt, kh, kw] => Some((*o, ci * kt, *kh, *kw)),
                _ => None,
            };
            if let Some((o, ci, kh, kw)) = dims {
                let (o, ci, kh, kw) = (&o, &ci, &kh, &kw);
                for k in 0..(*o).min(8) {
                    let mut v = vec![0f32; kh * kw];
                    for c in 0..*ci {
                        for i in 0..kh * kw {
                            v[i] += wt.data[((k * ci + c) * kh * kw) + i] / *ci as f32;
                        }
                    }
                    m.kernels.push(Map2::new(*kw, *kh, v));
                }
            }
        }
    }
    // Run a test input as far as the first pooling (pictures) or the whole way (small nets).
    let feeds = match net.wants() {
        Wants::Picture { width, height, .. } => {
            let (w, h) = (width.clamp(16, 256), height.clamp(16, 256));
            let rgb = test_picture(w, h);
            m.picture = Some((w, h, to_pixels(&rgb, w, h)));
            let img = modeldive_engine::image::Image { width: w, height: h, rgb };
            net.picture_tensor(&img).map(|t| vec![(net.inputs[0].name.clone(), t)]).map_err(|e| e.to_string())
        }
        Wants::Clip { width, height, .. } => {
            let rgb = test_picture(width, height);
            m.picture = Some((width, height, to_pixels(&rgb, width, height)));
            let img = modeldive_engine::image::Image { width, height, rgb };
            net.clip_tensor(&img).map(|t| vec![(net.inputs[0].name.clone(), t)]).map_err(|e| e.to_string())
        }
        Wants::Tokens => net.feed_text("the model reads one token at a time").map_err(|e| e.to_string()).map(|f| fit_length(net, f)),
        _ => Err("no sample input".to_string()),
    };
    if let Ok(feeds) = feeds {
        p.set(0.4, crate::lang::tr("Running the network"));
        let picture = m.picture.is_some();
        let tokens: Vec<String> = match net.wants() {
            Wants::Tokens => feeds[0].1.data.iter().map(|&i| net.token(i as usize)).collect(),
            _ => Vec::new(),
        };
        let mut captured: HashMap<String, Arc<Tensor>> = HashMap::new();
        let mut first_conv = None;
        let mut first_pool = None;
        let mut first_softmax = None;
        let mut norm = None;
        let mut last = None;
        let inputs0 = feeds.clone();
        for (k, t) in &inputs0 {
            captured.insert(k.clone(), Arc::new(t.clone()));
        }
        let _ = net.run(feeds, &mut |s| {
            let out = s.output;
            if out.numel() <= 4_000_000 {
                captured.insert(s.node.outputs[0].clone(), Arc::new(out.clone()));
            }
            match s.node.op.as_str() {
                "Conv" if first_conv.is_none() => first_conv = Some(out.clone()),
                "MaxPool" | "AveragePool" if first_pool.is_none() => first_pool = Some((s.node.op.clone(), out.clone())),
                "Softmax" if first_softmax.is_none() && out.shape.len() >= 2 && out.shape[out.shape.len() - 1] == out.shape[out.shape.len() - 2] && out.shape[out.shape.len() - 1] > 1 => first_softmax = Some(out.clone()),
                "LayerNormalization" | "BatchNormalization" | "InstanceNormalization" | "GroupNormalization" | "SimplifiedLayerNormalization" if norm.is_none() => {
                    if let Some(i) = s.node.inputs.first().and_then(|i| captured.get(i)) {
                        norm = Some((s.node.op.clone(), i.data.clone(), out.data.clone()));
                    }
                }
                _ => {}
            }
            last = Some(out.clone());
            if picture && first_pool.is_some() && first_conv.is_some() && norm.is_some() {
                return Flow::Stop;
            }
            Flow::Continue
        });
        if let Some(c) = first_conv {
            m.maps = (0..m.kernels.len().clamp(1, 8)).filter_map(|k| plane(&c, k)).collect();
        }
        if let Some((op, pl)) = first_pool {
            m.pool_name = op;
            m.pooled = (0..4).filter_map(|k| plane(&pl, k)).collect();
        }
        if let Some(sm) = first_softmax {
            let n = sm.shape[sm.shape.len() - 1];
            m.attention = sm.data[..n * n].to_vec();
            m.tokens = if tokens.len() == n { tokens.into_iter().map(|t| (t, 0)).collect() } else { (0..n).map(|i| (format!("{i}"), 0)).collect() };
        }
        if let Some((op, before, after)) = norm {
            let k = 48.min(before.len()).min(after.len());
            m.norm_name = op;
            m.norm_before = before[..k].to_vec();
            m.norm_after = after[..k].to_vec();
        }
        if !picture {
            if let Some(l) = last {
                m.answer = softmax_top(net, &l, 5);
            }
        }
    }
    m.seconds = started.elapsed().as_secs_f64();
    Ok(m)
}

/// The convolution scenes' sketch, for when no network has been run: textbook kernels (edges,
/// a blur) applied for real to the generated test picture, then 2×2 max pooling.
pub fn sketch_conv() -> Arc<Measured> {
    static S: std::sync::OnceLock<Arc<Measured>> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        let (w, h) = (64usize, 64usize);
        let rgb = test_picture(w, h);
        let grey: Vec<f32> = rgb.chunks(3).map(|p| (p[0] + p[1] + p[2]) / (3.0 * 255.0)).collect();
        let ks: [[f32; 9]; 6] = [
            [-1.0, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0],
            [-1.0, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0],
            [0.0, 1.0, 0.0, 1.0, -4.0, 1.0, 0.0, 1.0, 0.0],
            [1.0 / 9.0; 9],
            [2.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, -1.0, -2.0],
            [0.0, -1.0, 0.0, -1.0, 5.0, -1.0, 0.0, -1.0, 0.0],
        ];
        let mut m = Measured { picture: Some((w, h, to_pixels(&rgb, w, h))), pool_name: "MaxPool".into(), ..Default::default() };
        for k in &ks {
            m.kernels.push(Map2::new(3, 3, k.to_vec()));
            let mut out = vec![0f32; w * h];
            for y in 0..h {
                for x in 0..w {
                    let mut acc = 0.0;
                    for j in 0..3 {
                        for i in 0..3 {
                            let (sx, sy) = ((x + i).saturating_sub(1).min(w - 1), (y + j).saturating_sub(1).min(h - 1));
                            acc += k[j * 3 + i] * grey[sy * w + sx];
                        }
                    }
                    out[y * w + x] = acc;
                }
            }
            m.maps.push(Map2::new(w, h, out));
        }
        for map in m.maps.iter().take(4) {
            let (pw, ph) = (w / 2, h / 2);
            let v = (0..pw * ph).map(|i| {
                let (x, y) = (i % pw * 2, i / pw * 2);
                [map.v[y * w + x], map.v[y * w + x + 1], map.v[(y + 1) * w + x], map.v[(y + 1) * w + x + 1]].into_iter().fold(f32::NEG_INFINITY, f32::max)
            }).collect();
            m.pooled.push(Map2::new(pw, ph, v));
        }
        Arc::new(m)
    })
    .clone()
}

/// The generated test picture as pixels, for scenes that show one without a run.
pub fn picture_px(size: usize) -> (usize, usize, Vec<u32>) {
    let rgb = test_picture(size, size);
    (size, size, to_pixels(&rgb, size, size))
}

/// Half-lives and the forgetting map of a recurrent model, from the sample's memory record.
fn recurrent_memory(m: &mut Measured, model: &modeldive_engine::model::Model, memory: &[modeldive_engine::recur::Memory], n: usize) {
    use modeldive_engine::recur::half_life;
    if memory.is_empty() || n == 0 {
        return;
    }
    let lives_of = |mem: &modeldive_engine::recur::Memory| -> Vec<f32> {
        let c = mem.channels;
        (0..c).map(|ch| (0..n).map(|t| half_life(mem.decay[t * c + ch]).min(1e4)).sum::<f32>() / n as f32).collect()
    };
    for mem in memory {
        let mut l = lives_of(mem);
        l.sort_by(f32::total_cmp);
        m.lives.push(l.get(l.len() / 2).copied().unwrap_or(0.0));
    }
    let pick = &memory[memory.len() / 2];
    let c = pick.channels;
    let life = lives_of(pick);
    let mut order: Vec<usize> = (0..c).collect();
    order.sort_by(|a, b| life[*b].total_cmp(&life[*a]));
    let bins = c.min(24);
    m.kept_bins = bins;
    m.kept_layer = pick.layer;
    for t in 0..n {
        for b in 0..bins {
            let chans = &order[b * c / bins..((b + 1) * c / bins).max(b * c / bins + 1)];
            m.kept.push(chans.iter().map(|&ch| pick.decay[t * c + ch]).sum::<f32>() / chans.len() as f32);
        }
    }
    m.state_bytes = model.blocks.iter().map(|b| b.state_floats()).sum::<usize>() as f64 * 4.0;
}

/// An RL policy: its largest weight matrix, the hidden layers' sizes on a reset observation
/// (`stream` = RMS per layer), and its action distribution there (`answer`).
pub fn measure_policy(p: &modeldive_engine::rl_policy::Policy) -> Result<Measured, String> {
    let started = std::time::Instant::now();
    let mut m = Measured::default();
    if let Some(l) = p.actor.layers.iter().max_by_key(|l| l.w.len()) {
        let (lo, hi, bins) = histogram(&l.w, 64);
        m.hist = Some(Hist { tensor: "actor".into(), count: l.w.len(), lo, hi, bins, levels: levels(&l.w, 8.0), block: Vec::new(), bits: 8.0 });
    }
    let env = p.env.unwrap_or(modeldive_engine::rl_env::EnvKind::CartPole);
    let obs = modeldive_engine::rl_env::Env::new(env, 0).obs();
    if obs.len() == p.obs_dim {
        let d = p.act(&obs).map_err(|e| e.to_string())?;
        m.stream = d.hidden.iter().map(|h| (h.iter().map(|v| v * v).sum::<f32>() / h.len().max(1) as f32).sqrt()).collect();
        let names = env.action_names();
        m.answer = if !d.probs.is_empty() {
            d.probs.iter().enumerate().map(|(i, v)| (names.get(i).unwrap_or(&"?").to_string(), *v)).collect()
        } else if !d.q.is_empty() {
            let pr = modeldive_engine::rl_policy::softmax(&d.q);
            pr.iter().enumerate().map(|(i, v)| (names.get(i).unwrap_or(&"?").to_string(), *v)).collect()
        } else {
            vec![(format!("{} {:.3}", names[0], d.action.first().copied().unwrap_or(0.0)), 1.0)]
        };
    }
    m.top = m.answer.iter().map(|(l, p)| (l.clone(), p.max(1e-9).ln(), *p)).collect();
    m.seconds = started.elapsed().as_secs_f64();
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pca_finds_the_main_direction() {
        // Points along (1, 1, 0) with a little spread along (0, 0, 1).
        let mut x = Vec::new();
        for i in 0..20 {
            let t = i as f32 - 10.0;
            x.extend_from_slice(&[t, t, 0.1 * (i % 3) as f32]);
        }
        let p = pca2(&x, 20, 3);
        let spread0: f32 = p.iter().map(|v| v.0 * v.0).sum();
        let spread1: f32 = p.iter().map(|v| v.1 * v.1).sum();
        assert!(spread0 > 100.0 * spread1);
    }

    #[test]
    fn levels_cover_the_range() {
        let l = levels(&[-1.0, 0.5, 2.0], 4.0);
        assert_eq!(l.len(), 16);
        assert!((l.last().unwrap() - 2.0).abs() < 1e-5);
    }

    fn model(name: &str) -> Option<Network> {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../research/test-models").join(name);
        p.is_file().then(|| Network::open(&p).ok()).flatten()
    }

    #[test]
    fn measures_a_cnn_and_a_transformer() {
        if let Some(net) = model("cnn_digits.onnx") {
            let m = measure_net(&net, &Progress::default()).unwrap();
            assert!(!m.kernels.is_empty() && !m.maps.is_empty(), "kernels {} maps {}", m.kernels.len(), m.maps.len());
            assert!(m.hist.is_some());
        }
        if let Some(net) = model("tiny_transformer.onnx") {
            let m = measure_net(&net, &Progress::default()).unwrap();
            assert!(m.has_attention(), "{:?}", m.tokens);
            let n = m.tokens.len();
            for q in 0..n {
                let s: f32 = m.attention[q * n..(q + 1) * n].iter().sum();
                assert!((s - 1.0).abs() < 1e-3);
            }
        }
    }
}

