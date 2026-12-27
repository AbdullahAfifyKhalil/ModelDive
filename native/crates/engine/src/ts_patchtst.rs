//! PatchTST (`PatchTSTForPrediction` in transformers): scale each channel (std, mean or none),
//! cut the context into overlapping patches, embed each patch, add the position table, run a
//! channel-independent Transformer encoder (batch or layer norm, pre- or post-norm, optional
//! attention across channels), then a linear head over the flattened (or pooled) patches gives
//! the whole horizon at once — point values, or the parameters of a Student-t / normal /
//! negative-binomial distribution per step.

use modeldive_core::{bail, Json, Result, Source};

use crate::inspect::Flow;
use crate::linear::{vector, Linear};
use crate::ops::{Activation, Norm, NormKind};
use crate::ts::{mha, BatchNorm, DistKind, Forecast, Input, Options, Progress, Rng, Scaling, Span, StepDist};

pub enum PNorm {
    Batch(BatchNorm),
    Layer(Norm),
}

impl PNorm {
    fn apply(&self, x: &mut [f32], d: usize) {
        match self {
            PNorm::Batch(b) => b.apply(x),
            PNorm::Layer(n) => n.apply(x, d),
        }
    }
}

pub struct PLayer {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    norm1: PNorm,
    norm2: Option<PNorm>,
    ff1: Linear,
    ff2: Linear,
    norm3: PNorm,
}

pub struct PatchTst {
    pub channels: usize,
    pub context: usize,
    pub prediction: usize,
    pub patch_len: usize,
    pub stride: usize,
    pub num_patches: usize,
    pub start: usize,
    pub d: usize,
    pub heads: usize,
    pub layers: Vec<PLayer>,
    pub pre_norm: bool,
    pub channel_attention: bool,
    embed: Vec<Linear>,
    pos: Vec<f32>,
    cls: Option<Vec<f32>>,
    pooling: Option<String>,
    head: Vec<Linear>,
    pub dist: Option<DistKind>,
    scaling: Scaling,
    minimum_scale: Option<f32>,
    act: Activation,
}

fn int(c: &Json, k: &str, d: usize) -> usize {
    c.get(k).and_then(Json::as_f64).map(|v| v as usize).unwrap_or(d)
}

fn flag(c: &Json, k: &str, d: bool) -> bool {
    c.get(k).and_then(Json::as_bool).unwrap_or(d)
}

impl PatchTst {
    pub fn load(s: &dyn Source, c: &Json) -> Result<PatchTst> {
        let has = |n: &str| s.info(n).is_ok();
        let p = if has("model.encoder.positional_encoder.position_enc") { "model." } else { "" };
        let channels = int(c, "num_input_channels", 1);
        let context = int(c, "context_length", 32);
        let patch_len = int(c, "patch_length", 1);
        let stride = int(c, "patch_stride", 1);
        if context <= patch_len {
            bail!("context_length must be longer than patch_length");
        }
        let num_patches = (context.max(patch_len) - patch_len) / stride + 1;
        let start = context - (patch_len + stride * (num_patches - 1));
        let d = int(c, "d_model", 128);
        let heads = int(c, "num_attention_heads", 4);
        let eps = c.get("norm_eps").and_then(Json::as_f64).unwrap_or(1e-5) as f32;
        let batch = c.get("norm_type").and_then(Json::as_str).unwrap_or("batchnorm") == "batchnorm";
        let channel_attention = flag(c, "channel_attention", false);
        let norm = |name: &str| -> Result<PNorm> {
            Ok(if batch { PNorm::Batch(BatchNorm::load(s, &format!("{name}.batchnorm"), eps)?) } else { PNorm::Layer(Norm { kind: NormKind::Layer, weight: Some(vector(s, &format!("{name}.weight"))?), bias: Some(vector(s, &format!("{name}.bias"))?), offset: false, eps }) })
        };
        let mut layers = Vec::new();
        for l in 0..int(c, "num_hidden_layers", 3) {
            let b = format!("{p}encoder.layers.{l}");
            let lin = |n: &str| Linear::load(s, &format!("{b}.{n}.weight"), Some(&format!("{b}.{n}.bias")));
            layers.push(PLayer {
                q: lin("self_attn.q_proj")?,
                k: lin("self_attn.k_proj")?,
                v: lin("self_attn.v_proj")?,
                o: lin("self_attn.out_proj")?,
                norm1: norm(&format!("{b}.norm_sublayer1"))?,
                norm2: if channel_attention { Some(norm(&format!("{b}.norm_sublayer2"))?) } else { None },
                ff1: lin("ff.0")?,
                ff2: lin("ff.3")?,
                norm3: norm(&format!("{b}.norm_sublayer3"))?,
            });
        }
        let e = format!("{p}encoder.embedder.input_embedding");
        let embed = if has(&format!("{e}.weight")) {
            vec![Linear::load(s, &format!("{e}.weight"), Some(&format!("{e}.bias")))?]
        } else {
            (0..channels).map(|i| Linear::load(s, &format!("{e}.{i}.weight"), Some(&format!("{e}.{i}.bias")))).collect::<Result<_>>()?
        };
        let pos = vector(s, &format!("{p}encoder.positional_encoder.position_enc"))?;
        let cls = if flag(c, "use_cls_token", false) { Some(vector(s, &format!("{p}encoder.positional_encoder.cls_token"))?) } else { None };
        let dist = if c.get("loss").and_then(Json::as_str).unwrap_or("mse") == "mse" { None } else { Some(c.get("distribution_output").and_then(Json::as_str).and_then(DistKind::parse).unwrap_or(DistKind::StudentT)) };
        let pooling = c.get("pooling_type").and_then(Json::as_str).map(str::to_string);
        let share = flag(c, "share_projection", true);
        if !share && channels > 1 {
            // transformers' own loop overwrites the pooled embedding after channel 0, so this
            // layout fails there too; we refuse rather than guess.
            bail!("PatchTST with share_projection = false and several channels does not run in transformers either");
        }
        let hp = if share { "head.projection".to_string() } else { "head.projections.0".to_string() };
        let head = match dist {
            None => vec![Linear::load(s, &format!("{hp}.weight"), Some(&format!("{hp}.bias")))?],
            Some(k) => (0..k.args()).map(|i| Linear::load(s, &format!("{hp}.proj.{i}.weight"), Some(&format!("{hp}.proj.{i}.bias")))).collect::<Result<_>>()?,
        };
        Ok(PatchTst {
            channels,
            context,
            prediction: int(c, "prediction_length", 24),
            patch_len,
            stride,
            num_patches,
            start,
            d,
            heads,
            layers,
            pre_norm: flag(c, "pre_norm", true),
            channel_attention,
            embed,
            pos,
            cls,
            pooling,
            head,
            dist,
            scaling: Scaling::from_config(c, Scaling::Std),
            minimum_scale: c.get("minimum_scale").and_then(Json::as_f64).map(|v| v as f32),
            act: Activation::from_name(c.get("activation_function").and_then(Json::as_str).unwrap_or("gelu")),
        })
    }

    fn sublayer(&self, h: &mut [f32], norm: &PNorm, mut f: impl FnMut(&[f32]) -> Vec<f32>) {
        let d = self.d;
        if self.pre_norm {
            let mut x = h.to_vec();
            norm.apply(&mut x, d);
            let y = f(&x);
            h.iter_mut().zip(y).for_each(|(a, b)| *a += b);
        } else {
            let y = f(h);
            h.iter_mut().zip(y).for_each(|(a, b)| *a += b);
            norm.apply(h, d);
        }
    }

    /// The raw head output for scaled, patched input: returns (head outputs per channel
    /// [args][prediction], last hidden per channel (tokens × d), last-layer attention per channel
    /// (heads × tokens × tokens)).
    #[allow(clippy::type_complexity)]
    pub fn run(&self, scaled: &[Vec<f32>]) -> Result<(Vec<Vec<Vec<f32>>>, Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let d = self.d;
        let np = self.num_patches;
        let tokens = np + self.cls.is_some() as usize;
        // Embed each channel's patches.
        let mut hs: Vec<Vec<f32>> = Vec::with_capacity(self.channels);
        for (ci, x) in scaled.iter().enumerate() {
            let mut patches = Vec::with_capacity(np * self.patch_len);
            for p in 0..np {
                let a = self.start + p * self.stride;
                patches.extend_from_slice(&x[a..a + self.patch_len]);
            }
            let emb = self.embed[if self.embed.len() == 1 { 0 } else { ci }].forward(&patches, np);
            let mut h = Vec::with_capacity(tokens * d);
            let off = self.cls.is_some() as usize;
            if let Some(cls) = &self.cls {
                h.extend(cls.iter().zip(&self.pos[..d]).map(|(a, b)| a + b));
            }
            for p in 0..np {
                h.extend(emb[p * d..(p + 1) * d].iter().zip(&self.pos[(p + off) * d..(p + off + 1) * d]).map(|(a, b)| a + b));
            }
            hs.push(h);
        }
        let mut attn_last = vec![Vec::new(); self.channels];
        for (li, l) in self.layers.iter().enumerate() {
            crate::stop::check()?;
            if crate::rely::skipped(li) {
                // Nothing was attended to: every patch counts the same.
                if li + 1 == self.layers.len() {
                    attn_last.fill(vec![1.0 / tokens as f32; self.heads * tokens * tokens]);
                }
                continue;
            }
            let last = li + 1 == self.layers.len();
            for (ci, h) in hs.iter_mut().enumerate() {
                let mut probs = Vec::new();
                self.sublayer(h, &l.norm1, |x| {
                    let (q, k, v) = (l.q.forward(x, tokens), l.k.forward(x, tokens), l.v.forward(x, tokens));
                    let (m, p) = mha(&q, tokens, &k, &v, tokens, self.heads, None, last);
                    probs = p;
                    l.o.forward(&m, tokens)
                });
                if last {
                    attn_last[ci] = probs;
                }
            }
            if let Some(n2) = &l.norm2 {
                // Attention across channels at each patch position.
                for t in 0..tokens {
                    let mut x: Vec<f32> = hs.iter().flat_map(|h| h[t * d..(t + 1) * d].to_vec()).collect();
                    let nc = self.channels;
                    self.sublayer(&mut x, n2, |y| {
                        let (q, k, v) = (l.q.forward(y, nc), l.k.forward(y, nc), l.v.forward(y, nc));
                        let (m, _) = mha(&q, nc, &k, &v, nc, self.heads, None, false);
                        l.o.forward(&m, nc)
                    });
                    for (ci, h) in hs.iter_mut().enumerate() {
                        h[t * d..(t + 1) * d].copy_from_slice(&x[ci * d..(ci + 1) * d]);
                    }
                }
            }
            for h in hs.iter_mut() {
                self.sublayer(h, &l.norm3, |x| {
                    let mut m = l.ff1.forward(x, tokens);
                    m.iter_mut().for_each(|v| *v = self.act.apply(*v));
                    l.ff2.forward(&m, tokens)
                });
                crate::inner::layer(li, h, d);
            }
        }
        let mut outs = Vec::with_capacity(self.channels);
        for h in &hs {
            let pooled: Vec<f32> = if self.cls.is_some() {
                h[..d].to_vec()
            } else {
                match self.pooling.as_deref() {
                    Some("mean") => (0..d).map(|j| (0..tokens).map(|t| h[t * d + j]).sum::<f32>() / tokens as f32).collect(),
                    Some("max") => (0..d).map(|j| (0..tokens).map(|t| h[t * d + j]).fold(f32::NEG_INFINITY, f32::max)).collect(),
                    _ => h.clone(),
                }
            };
            outs.push(self.head.iter().map(|lin| lin.forward(&pooled, 1)).collect());
        }
        Ok((outs, hs, attn_last))
    }

    pub fn forecast(&self, input: &Input, opts: &Options, on: &mut dyn FnMut(&Progress) -> Flow) -> Result<Forecast> {
        let n = input.len();
        if n < self.context {
            bail!("PatchTST needs {} past steps; the series has {n}", self.context);
        }
        if input.channels.len() != self.channels {
            bail!("This PatchTST reads {} channels; {} were given", self.channels, input.channels.len());
        }
        let cs = n - self.context;
        let mut scaled = Vec::new();
        let mut locs = Vec::new();
        for ch in &input.channels {
            let ctx = &ch[cs..];
            let observed: Vec<bool> = ctx.iter().map(|v| v.is_finite()).collect();
            let vals: Vec<f32> = ctx.iter().map(|v| if v.is_finite() { *v } else { 0.0 }).collect();
            let (loc, scale) = self.scaling.fit(&vals, &observed, self.minimum_scale);
            scaled.push(vals.iter().map(|v| (v - loc) / scale).collect::<Vec<f32>>());
            locs.push((loc, scale));
        }
        let (outs, hs, attn) = self.run(&scaled)?;
        let ci = opts.channel.min(self.channels - 1);
        let (loc, scale) = locs[ci];
        let horizon = opts.horizon.min(self.prediction);
        let mut f = Forecast { context_start: cs, horizon, loc, scale, ..Default::default() };
        match self.dist {
            None => {
                f.point = true;
                f.samples = vec![outs[ci][0][..horizon].iter().map(|v| v * scale + loc).collect()];
            }
            Some(kind) => {
                f.dists = (0..horizon).map(|t| StepDist::from_raw(kind, &outs[ci].iter().map(|a| a[t]).collect::<Vec<_>>(), loc, scale)).collect();
                let mut rng = Rng::new(opts.seed);
                f.samples = (0..opts.samples).map(|_| f.dists.iter().map(|d| d.sample(&mut rng)).collect()).collect();
            }
        }
        // Look inside: patches, the head's contribution of each patch to each step, attention.
        let off = self.cls.is_some() as usize;
        f.spans = (0..self.num_patches).map(|p| Span { start: cs + self.start + p * self.stride, end: cs + self.start + p * self.stride + self.patch_len }).collect();
        let d = self.d;
        let tokens = self.num_patches + off;
        if self.pooling.is_none() && self.cls.is_none() {
            let head = &self.head[if self.dist == Some(DistKind::StudentT) { 1 } else { 0 }];
            let mut row = vec![0f32; tokens * d];
            for t in 0..horizon {
                head.row(t, &mut row);
                let mut w: Vec<f32> = (0..self.num_patches).map(|p| (0..d).map(|j| row[p * d + j] * hs[ci][p * d + j]).sum::<f32>().abs()).collect();
                crate::ts::normalise(&mut w);
                f.step_attention.push(w);
            }
            f.attention_note = "how much each patch moved this step through the linear head (|weight · state|)".into();
        } else {
            // A pooled head reads every patch equally: show what the pooled token attended to.
            let a = &attn[ci];
            let mut w = vec![0f32; self.num_patches];
            let queries: Vec<usize> = if off == 1 { vec![0] } else { (0..tokens).collect() };
            for h in 0..self.heads {
                for &q in &queries {
                    for (p, x) in w.iter_mut().enumerate() {
                        *x += a[(h * tokens + q) * tokens + p + off];
                    }
                }
            }
            crate::ts::normalise(&mut w);
            f.step_attention = vec![w; horizon];
            f.attention_note = if off == 1 { "where the summary token looked in the last layer (the head reads only that token)".into() } else { "last-layer attention received by each patch (the head pools all patches)".into() };
        }
        let a = &attn[ci];
        let np = self.num_patches;
        f.encoder_attention = vec![0f32; np * np];
        for h in 0..self.heads {
            for q in 0..np {
                for k in 0..np {
                    f.encoder_attention[q * np + k] += a[(h * tokens + q + off) * tokens + k + off] / self.heads as f32;
                }
            }
        }
        for t in 0..horizon {
            let partial: Vec<Vec<f32>> = f.samples.iter().map(|s| s[..=t].to_vec()).collect();
            if matches!(on(&Progress { step: t, horizon, partial: &partial }), Flow::Stop) {
                break;
            }
        }
        Ok(f)
    }
}
