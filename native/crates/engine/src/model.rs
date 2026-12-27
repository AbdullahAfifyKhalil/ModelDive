//! A transformer language model, run step by step with everything inside it in view.
//!
//! One block design covers the decoder families in use: the loader reads the configuration and
//! the tensor names to decide, per model and per layer, which variation applies (norm type, fused
//! or separate projections, rotary style, ALiBi or learned positions, parallel or serial blocks,
//! dense or mixture-of-experts feed-forward, sliding windows, soft caps, attention sinks...).

use std::collections::{BTreeMap, HashSet};

use modeldive_core::{bail, obj, Error, Json, Result, Source};

use crate::linear::{vector, Linear};
use crate::ops::{alibi_slopes, mpt_alibi_slopes, softmax, Activation, Norm, NormKind, Rope, RopeStyle};

pub struct Attention {
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub o: Linear,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub q_norm: Option<Norm>,
    pub k_norm: Option<Norm>,
    pub qk_norm_per_head: bool,
    pub rope: Option<Rope>,
    pub alibi: Option<Vec<f32>>,
    pub window: Option<usize>,
    pub softcap: Option<f32>,
    pub scale: f32,
    /// One extra logit per head that takes a share of the attention (gpt-oss).
    pub sinks: Option<Vec<f32>>,
    /// Queries, keys and values are clipped to ±this (OLMo, MPT).
    pub clip: Option<f32>,
    /// Width of each head's value (equal to head_dim except in latent attention).
    pub v_dim: usize,
    /// Gemma 4: values pass through a weightless RMS norm; some layers reuse their keys as values;
    /// the last layers reuse the keys and values of an earlier layer instead of making their own.
    pub v_norm: Option<f32>,
    pub v_is_k: bool,
    pub share_from: Option<usize>,
    /// Qwen3-Next and 3.5: the query projection also gives a gate; the output is multiplied by sigmoid(gate).
    pub output_gate: Option<Linear>,
    /// DeepSeek's multi-head latent attention, which builds keys and values from a small latent.
    pub latent: Option<Latent>,
}

pub struct Latent {
    /// Queries: straight from the input, or through a low-rank bottleneck with a norm.
    pub q: Option<Linear>,
    pub q_a: Option<(Linear, Norm, Linear)>,
    pub kv_a: Linear,
    pub kv_norm: Norm,
    pub kv_b: Linear,
    pub rank: usize,
    pub nope: usize,
    pub rope_dims: usize,
}

/// LFM2's gated short convolution, used in place of attention in some layers.
pub struct ShortConv {
    pub in_proj: Linear,
    pub out_proj: Linear,
    /// Per channel, `kernel` taps (oldest first).
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    pub kernel: usize,
}

impl ShortConv {
    /// The output for `tokens` new tokens; `history` keeps only the last `kernel - 1` B·x rows
    /// (bounded O(`kernel * width`) ring buffer instead of unbounded context growth).
    fn forward(&self, x: &[f32], tokens: usize, width: usize, history: &mut Vec<f32>) -> Vec<f32> {
        if tokens == 0 || width == 0 || self.kernel == 0 {
            return vec![0f32; tokens * width];
        }
        let bcx = self.in_proj.forward(x, tokens);
        let mut gated = vec![0f32; tokens * width];
        let keep = self.kernel.saturating_sub(1) * width;
        if history.len() != keep {
            *history = vec![0f32; keep];
        }
        for t in 0..tokens {
            let row = &bcx[t * 3 * width..(t + 1) * 3 * width];
            for c in 0..width {
                history.push(row[c] * row[2 * width + c]);
            }
        }
        for t in 0..tokens {
            let row = &bcx[t * 3 * width..(t + 1) * 3 * width];
            for c in 0..width {
                let mut acc = self.bias.as_ref().map_or(0.0, |b| b[c]);
                for k in 0..self.kernel {
                    acc += self.weight[c * self.kernel + k] * history[(t + k) * width + c];
                }
                gated[t * width + c] = row[width + c] * acc;
            }
        }
        history.drain(..tokens * width);
        self.out_proj.forward(&gated, tokens)
    }
}

/// Gated DeltaNet (Qwen3-Next, Qwen 3.5): linear attention with a matrix-valued state per head,
/// updated by the delta rule with a learned decay.
pub struct DeltaNet {
    /// Qwen3-Next packs q, k, v, z per key head in one projection, and b, a in another.
    pub qkvz: Option<Linear>,
    pub ba: Option<Linear>,
    /// Qwen 3.5 keeps them apart.
    pub qkv: Option<Linear>,
    pub z: Option<Linear>,
    pub b: Option<Linear>,
    pub a: Option<Linear>,
    pub conv: Vec<f32>,
    pub kernel: usize,
    pub dt_bias: Vec<f32>,
    pub a_log: Vec<f32>,
    pub norm: Vec<f32>,
    pub eps: f32,
    pub out_proj: Linear,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
}

impl DeltaNet {
    /// `history` keeps the pre-convolution rows; `state` the per-head matrices (value_heads × key_dim × value_dim).
    fn forward(&self, x: &[f32], tokens: usize, history: &mut Vec<f32>, state: &mut Vec<f32>) -> Vec<f32> {
        let (nk, nv, dk, dv) = (self.key_heads, self.value_heads, self.key_dim, self.value_dim);
        if tokens == 0 || nk == 0 || nv == 0 || dk == 0 || dv == 0 || self.kernel == 0 || nv < nk || !nv.is_multiple_of(nk) {
            return vec![0f32; tokens * self.out_proj.rows];
        }
        let ratio = nv / nk;
        let (kd, vd) = (nk * dk, nv * dv);
        let conv_dim = 2 * kd + vd;
        // Per token: q, k, v (to be convolved), z, b, a in plain head order.
        let mut mixed = vec![0f32; tokens * conv_dim];
        let mut z = vec![0f32; tokens * vd];
        let mut b = vec![0f32; tokens * nv];
        let mut a = vec![0f32; tokens * nv];
        if let (Some(qkvz), Some(ba)) = (&self.qkvz, &self.ba) {
            let p = qkvz.forward(x, tokens);
            let pb = ba.forward(x, tokens);
            let group = 2 * dk + 2 * ratio * dv;
            for t in 0..tokens {
                let row = &p[t * nk * group..(t + 1) * nk * group];
                let m = &mut mixed[t * conv_dim..(t + 1) * conv_dim];
                for g in 0..nk {
                    let src = &row[g * group..(g + 1) * group];
                    m[g * dk..(g + 1) * dk].copy_from_slice(&src[..dk]);
                    m[kd + g * dk..kd + (g + 1) * dk].copy_from_slice(&src[dk..2 * dk]);
                    m[2 * kd + g * ratio * dv..2 * kd + (g + 1) * ratio * dv].copy_from_slice(&src[2 * dk..2 * dk + ratio * dv]);
                    z[t * vd + g * ratio * dv..t * vd + (g + 1) * ratio * dv].copy_from_slice(&src[2 * dk + ratio * dv..]);
                    let brow = &pb[t * 2 * nv + g * 2 * ratio..t * 2 * nv + (g + 1) * 2 * ratio];
                    b[t * nv + g * ratio..t * nv + (g + 1) * ratio].copy_from_slice(&brow[..ratio]);
                    a[t * nv + g * ratio..t * nv + (g + 1) * ratio].copy_from_slice(&brow[ratio..]);
                }
            }
        } else {
            mixed = self.qkv.as_ref().unwrap().forward(x, tokens);
            z = self.z.as_ref().unwrap().forward(x, tokens);
            b = self.b.as_ref().unwrap().forward(x, tokens);
            a = self.a.as_ref().unwrap().forward(x, tokens);
        }
        let keep = self.kernel.saturating_sub(1) * conv_dim;
        if history.len() != keep {
            *history = vec![0f32; keep];
        }
        history.extend_from_slice(&mixed);
        if state.is_empty() {
            *state = vec![0f32; nv * dk * dv];
        }
        let mut out = vec![0f32; tokens * vd];
        let l2 = |v: &mut [f32]| {
            let inv = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
            v.iter_mut().for_each(|x| *x *= inv);
        };
        let mut c = vec![0f32; conv_dim];
        let mut memory = vec![0f32; dv];
        let mut delta = vec![0f32; dv];
        for t in 0..tokens {
            // Causal depthwise convolution over the bounded `kernel - 1` window, then SiLU.
            for (ch, v) in c.iter_mut().enumerate() {
                let mut acc = 0f32;
                for k in 0..self.kernel {
                    acc += self.conv[ch * self.kernel + k] * history[(t + k) * conv_dim + ch];
                }
                *v = acc / (1.0 + (-acc).exp());
            }
            let (q_all, rest) = c.split_at_mut(kd);
            let (k_all, v_all) = rest.split_at_mut(kd);
            for g in 0..nk {
                l2(&mut q_all[g * dk..(g + 1) * dk]);
                l2(&mut k_all[g * dk..(g + 1) * dk]);
            }
            let qscale = 1.0 / (dk as f32).sqrt();
            for h in 0..nv {
                let g = h / ratio.max(1);
                let q = &q_all[g * dk..(g + 1) * dk];
                let k = &k_all[g * dk..(g + 1) * dk];
                let v = &v_all[h * dv..(h + 1) * dv];
                let beta = 1.0 / (1.0 + (-b[t * nv + h]).exp());
                let x = a[t * nv + h] + self.dt_bias[h];
                let softplus = if x > 20.0 { x } else { x.exp().ln_1p() };
                let decay = (-self.a_log[h].exp() * softplus).exp();
                let st = &mut state[h * dk * dv..(h + 1) * dk * dv];
                st.iter_mut().for_each(|s| *s *= decay);
                memory.fill(0.0);
                for i in 0..dk {
                    for j in 0..dv {
                        memory[j] += st[i * dv + j] * k[i];
                    }
                }
                for j in 0..dv {
                    delta[j] = (v[j] - memory[j]) * beta;
                }
                for i in 0..dk {
                    for j in 0..dv {
                        st[i * dv + j] += k[i] * delta[j];
                    }
                }
                let o = &mut out[t * vd + h * dv..t * vd + (h + 1) * dv];
                for i in 0..dk {
                    for j in 0..dv {
                        o[j] += st[i * dv + j] * q[i] * qscale;
                    }
                }
                // Gated RMS norm: normalise, scale, then multiply by SiLU of the gate.
                let ms = o.iter().map(|v| v * v).sum::<f32>() / dv as f32;
                let inv = 1.0 / (ms + self.eps).sqrt();
                for j in 0..dv {
                    let gate = z[t * vd + h * dv + j];
                    o[j] = o[j] * inv * self.norm[j] * (gate / (1.0 + (-gate).exp()));
                }
            }
        }
        history.drain(..tokens * conv_dim);
        self.out_proj.forward(&out, tokens)
    }
}

/// Mamba's selective state-space layer: a learned, input-dependent recurrence per channel.
pub struct Mamba {
    pub in_proj: Linear,
    pub conv: Vec<f32>,
    pub conv_bias: Option<Vec<f32>>,
    pub kernel: usize,
    pub x_proj: Linear,
    pub dt_proj: Linear,
    /// −exp(A_log), inner × state.
    pub a: Vec<f32>,
    pub d: Vec<f32>,
    pub out_proj: Linear,
    pub inner: usize,
    pub state: usize,
    pub dt_rank: usize,
}

impl Mamba {
    /// Floats of recurrent state per layer: the convolution window and the SSM state.
    pub fn state_floats(&self) -> usize {
        self.kernel.saturating_sub(1) * self.inner + self.inner * self.state
    }

    fn forward(&self, x: &[f32], tokens: usize, history: &mut Vec<f32>, ssm: &mut Vec<f32>, record: bool) -> (Vec<f32>, Option<crate::recur::Memory>) {
        let (e, n, r) = (self.inner, self.state, self.dt_rank);
        if tokens == 0 || e == 0 || n == 0 || self.kernel == 0 {
            return (vec![0f32; tokens * self.out_proj.rows], None);
        }
        let xz = self.in_proj.forward(x, tokens);
        // The window holds the last kernel − 1 inputs (zeros before the first token).
        let keep = self.kernel.saturating_sub(1) * e;
        if history.len() != keep {
            *history = vec![0f32; keep];
        }
        for t in 0..tokens {
            history.extend_from_slice(&xz[t * 2 * e..t * 2 * e + e]);
        }
        if ssm.len() != e * n {
            *ssm = vec![0f32; e * n];
        }
        // The convolved, activated inputs for every new token.
        let mut u = vec![0f32; tokens * e];
        for t in 0..tokens {
            for c in 0..e {
                let mut acc = self.conv_bias.as_ref().map_or(0.0, |b| b[c]);
                for k in 0..self.kernel {
                    acc += self.conv[c * self.kernel + k] * history[(t + k) * e + c];
                }
                u[t * e + c] = acc / (1.0 + (-acc).exp());
            }
        }
        history.drain(..tokens * e);
        let mut mem = record.then(|| crate::recur::Memory { layer: 0, channels: e, decay: vec![0.0; tokens * e], gate: vec![0.0; tokens * e], norm: vec![0.0; tokens * e] });
        let projected = self.x_proj.forward(&u, tokens);
        let width = r + 2 * n;
        let dt_in: Vec<f32> = (0..tokens).flat_map(|t| projected[t * width..t * width + r].to_vec()).collect();
        let dt = self.dt_proj.forward(&dt_in, tokens);
        let mut y = vec![0f32; tokens * e];
        for t in 0..tokens {
            let bc = &projected[t * width + r..(t + 1) * width];
            let (b, c) = bc.split_at(n);
            for ch in 0..e {
                let v = dt[t * e + ch];
                let delta = if v > 20.0 { v } else { v.exp().ln_1p() };
                let input = u[t * e + ch];
                let h = &mut ssm[ch * n..(ch + 1) * n];
                let mut out = 0f32;
                let (mut kept, mut size) = (0f32, 0f32);
                for s in 0..n {
                    let da = (delta * self.a[ch * n + s]).exp();
                    h[s] = da * h[s] + delta * b[s] * input;
                    out += h[s] * c[s];
                    kept += da;
                    size += h[s] * h[s];
                }
                if let Some(m) = mem.as_mut() {
                    m.decay[t * e + ch] = kept / n as f32;
                    m.gate[t * e + ch] = delta;
                    m.norm[t * e + ch] = size.sqrt();
                }
                let z = xz[t * 2 * e + e + ch];
                y[t * e + ch] = (out + self.d[ch] * input) * (z / (1.0 + (-z).exp()));
            }
        }
        (self.out_proj.forward(&y, tokens), mem)
    }
}

pub struct Expert {
    pub gate: Option<Linear>,
    pub up: Linear,
    pub down: Linear,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Routing {
    /// Softmax over every expert, keep the top k (optionally rescaled to sum to one).
    SoftmaxTopK { renormalize: bool },
    /// DeepSeek V2 group-limited-greedy softmax routing: keep top `groups_kept` of `groups` by max score.
    GroupSoftmax { renormalize: bool, scale: f32, groups: usize, groups_kept: usize },
    /// Keep the top k logits, then softmax over those.
    TopKSoftmax,
    /// Sigmoid scores; experts chosen by score plus a learned bias, in groups (DeepSeek V3, LFM2-MoE).
    Sigmoid { renormalize: bool, scale: f32, groups: usize, groups_kept: usize },
}

pub struct Moe {
    pub router: Linear,
    pub experts: Vec<Expert>,
    pub top_k: usize,
    pub routing: Routing,
    /// Added to the scores when choosing experts, not when weighting them.
    pub selection_bias: Option<Vec<f32>>,
    pub shared: Option<Expert>,
    pub shared_gate: Option<Linear>,
    /// gpt-oss's clamped GLU: (alpha, limit).
    pub clamped_glu: Option<(f32, f32)>,
}

pub enum FeedForward {
    Dense(Expert),
    Moe(Moe),
    /// Layers with no feed-forward block (Mamba).
    Nothing,
    /// RWKV's channel mix: a token-shifted, squared-ReLU feed-forward with its own small state.
    ChannelMix(crate::recur::ChannelMix),
}

/// Gemma 4's per-layer input: a small vector per token and layer, mixed in after the feed-forward.
pub struct PerLayerInput {
    pub gate: Linear,
    pub projection: Linear,
    pub norm: Norm,
}

/// Gemma 4's mixture-of-experts block, which runs beside the dense feed-forward and is added to it.
pub struct GemmaExperts {
    pub router: Linear,
    pub router_scale: Vec<f32>,
    pub expert_scale: Vec<f32>,
    pub experts: Vec<Expert>,
    pub top_k: usize,
    pub pre_norm: Norm,
    pub post_dense: Norm,
    pub post_experts: Norm,
}

pub struct Block {
    pub per_layer: Option<PerLayerInput>,
    pub gemma_experts: Option<GemmaExperts>,
    /// The whole residual stream is multiplied by this at the end of the layer.
    pub layer_scalar: f32,
    pub attn_norm: Option<Norm>,
    pub attention: Attention,
    /// When set, this layer mixes tokens with a convolution instead of attention.
    pub conv: Option<ShortConv>,
    pub delta: Option<DeltaNet>,
    pub mamba: Option<Mamba>,
    /// Mamba-2 and RWKV: a recurrent token mixer in place of attention.
    pub recur: Option<crate::recur::Mixer>,
    pub post_attn_norm: Option<Norm>,
    pub ff_norm: Option<Norm>,
    pub feed_forward: FeedForward,
    pub post_ff_norm: Option<Norm>,
    pub parallel: bool,
}

/// Where Gemma 4's per-layer inputs come from.
pub struct PerLayerTables {
    pub embed: Linear,
    pub projection: Linear,
    pub norm: Norm,
    pub width: usize,
}

pub struct Model {
    pub per_layer: Option<PerLayerTables>,
    pub model_type: String,
    pub hidden: usize,
    pub vocab: usize,
    pub embed: Linear,
    pub embed_scale: f32,
    pub embed_norm: Option<Norm>,
    pub positions: Option<(Linear, usize)>,
    pub blocks: Vec<Block>,
    pub final_norm: Option<Norm>,
    pub head: Option<Linear>,
    pub activation: Activation,
    pub residual_scale: f32,
    pub logit_scale: f32,
    pub final_softcap: Option<f32>,
    pub max_positions: usize,
    pub bytes: usize,
    pub experts: usize,
    pub experts_per_token: usize,
}

#[derive(Debug, Clone, Default)]
pub struct Controls {
    pub silenced_heads: Vec<(usize, usize)>,
    pub silenced_attention: Vec<usize>,
    pub silenced_feed_forward: Vec<usize>,
    pub forbidden_experts: Vec<(usize, usize)>,
    pub steer: Option<(usize, Vec<f32>)>,
    pub usual_attention: Option<Vec<Vec<f32>>>,
    pub usual_feed_forward: Option<Vec<Vec<f32>>>,
    pub usual_heads: Option<Vec<Vec<f32>>>,
    /// Activation patching: after `layer`, the residual vector at absolute `position` is replaced.
    pub patches: Vec<(usize, usize, Vec<f32>)>,
    /// Extra steering directions: (layer, direction, strength), added at every position.
    pub steering: Vec<(usize, Vec<f32>, f32)>,
    /// Multimodal prefix: (absolute position, embedding row) that replaces the token's embedding
    /// before any embedding scale. Image features from a vision connector enter the LLM this way;
    /// the KV cache, probes and generation are unchanged.
    pub inputs: Vec<(usize, Vec<f32>)>,
    /// M-RoPE (Qwen2-VL): (absolute position, [temporal, height, width]) rotary positions for
    /// these tokens; every other token uses its index plus `position_shift` on all three axes.
    /// Empty with a zero shift is the ordinary path.
    pub positions_3d: Vec<(usize, [usize; 3])>,
    pub position_shift: i64,
    /// Tokens before this absolute position attend to each other in both directions (a
    /// prefix-LM such as PaliGemma: image + prompt); later tokens stay causal. 0 = all causal.
    pub bidirectional: usize,
    /// Directional edits applied to what each layer writes into the residual stream (the
    /// runtime twin of orthogonalising the residual-writing weights, `edit::direction`).
    pub projections: Vec<Projection>,
    /// Per-head output scale: (layer, head, scale) multiplies what the head writes (before the
    /// output projection); 0 silences it, 2 doubles it.
    pub head_scales: Vec<(usize, usize, f32)>,
    /// Added to one MLP intermediate neuron (after act(gate)·up, before the down projection):
    /// (layer, neuron, amount), at every position. Dense feed-forward layers only.
    pub neuron_add: Vec<(usize, usize, f32)>,
    /// Not an intervention: keep the `capture_neurons` strongest MLP intermediate neurons per
    /// token and dense layer in `Trace::neurons` (0 = off). Bounded: k × tokens × layers.
    pub capture_neurons: usize,
}

/// Rescale the component along the unit `dir` of every residual write: `w ← w + (scale − 1)(r·w) r`
/// (scale 0 = project it out, 2 = double it). Applied to the attention and feed-forward outputs
/// of `layers`, and to the token embeddings when `embed` is set.
#[derive(Debug, Clone, Default)]
pub struct Projection {
    pub dir: Vec<f32>,
    pub scale: f32,
    pub layers: Vec<usize>,
    pub embed: bool,
    /// Leave one half of the layer as it is.
    pub skip_attention: bool,
    pub skip_feed_forward: bool,
}

impl Projection {
    pub fn apply(&self, x: &mut [f32]) {
        let d = self.dir.len();
        if d == 0 || self.scale == 1.0 {
            return;
        }
        for row in x.chunks_mut(d) {
            let c: f32 = row.iter().zip(&self.dir).map(|(a, b)| a * b).sum::<f32>() * (self.scale - 1.0);
            row.iter_mut().zip(&self.dir).for_each(|(a, b)| *a += c * b);
        }
    }
}

impl Controls {
    pub fn active(&self) -> bool {
        !self.projections.is_empty() || !self.silenced_heads.is_empty() || !self.silenced_attention.is_empty() || !self.silenced_feed_forward.is_empty() || !self.forbidden_experts.is_empty() || self.steer.is_some() || !self.patches.is_empty() || !self.steering.is_empty() || !self.head_scales.is_empty() || !self.neuron_add.is_empty()
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Record {
    pub states: bool,
    pub attention: bool,
    pub routing: bool,
    pub parts: bool,
    /// Recurrent layers: decay, gate and state size per channel and token (`Trace::memory`).
    pub memory: bool,
}

#[derive(Debug, Default)]
pub struct Trace {
    pub states: Vec<Vec<f32>>,
    pub attention: Vec<Vec<f32>>,
    pub routing: Vec<Vec<f32>>,
    pub attention_out: Vec<Vec<f32>>,
    pub feed_forward_out: Vec<Vec<f32>>,
    pub mixed: Vec<Vec<f32>>,
    pub positions: usize,
    pub memory: Vec<crate::recur::Memory>,
    /// MLP intermediate neurons kept per dense layer (`Controls::capture_neurons`).
    pub neurons: Vec<NeuronTop>,
    /// Where the time of the last `forward` call went (always measured: a few clock reads per
    /// layer). Replaced by every call; the layer profiler reads it after each one.
    pub times: Times,
}

/// Seconds spent in one `forward` call: before the layers, each layer split into its token mixer
/// (norm + attention / recurrence + output projection), its feed-forward (norm + MLP / experts)
/// and the rest (residual adds, post-norms, steering), and the final norm + output head.
#[derive(Debug, Clone, Default)]
pub struct Times {
    pub tokens: usize,
    pub embed: f64,
    /// Per layer: [mixer, feed-forward, rest].
    pub layers: Vec<[f64; 3]>,
    pub head: f64,
    pub total: f64,
}

/// The strongest MLP intermediate neurons of one dense layer, per token: `k` entries per token
/// (largest |act(gate)·up| first), with the gate and up values that made them.
#[derive(Debug, Clone, Default)]
pub struct NeuronTop {
    pub layer: usize,
    /// Intermediate width (all neurons).
    pub width: usize,
    pub k: usize,
    pub index: Vec<u32>,
    pub act: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    /// Every neuron's act(gate)·up for the last token (the full field, `width` values).
    pub field: Vec<f32>,
}

#[derive(Default, Clone)]
pub struct Cache {
    pub keys: Vec<Vec<f32>>,
    pub values: Vec<Vec<f32>>,
    /// Optional FP16 (`u16` IEEE-754 half) KV cache storage (50% less RAM on long contexts).
    /// Activated when `use_f16` is true or `MODELDIVE_KV_F16=1`.
    pub keys_f16: Vec<Vec<u16>>,
    pub values_f16: Vec<Vec<u16>>,
    pub use_f16: bool,
    pub len: usize,
    /// RWKV's channel-mix shift, one per layer.
    pub extra: Vec<Vec<f32>>,
    /// Absolute starting token position currently retained in `keys[l]`/`values[l]` (non-zero when
    /// sliding-window KV eviction has dropped tokens older than `window`).
    pub kv_start: Vec<usize>,
    /// Sequence length used for the last RoPE rotation stored in each layer's KV cache (so LongRoPE
    /// and Dynamic NTK re-rotate cached keys cleanly if scaling changes across `original`).
    pub rope_len: Vec<usize>,
}

impl Cache {
    /// Create a KV cache that stores attention keys and values in IEEE-754 FP16 (2× less RAM).
    pub fn new_f16() -> Self {
        Self { use_f16: true, ..Self::default() }
    }

    /// Whether attention layers should store KV entries in FP16 rather than FP32.
    pub fn is_f16(&self) -> bool {
        self.use_f16
    }

    /// Live byte footprint of cached keys and values across both FP32 and FP16 buffers.
    pub fn kv_bytes(&self) -> usize {
        let f32_elems: usize = self.keys.iter().map(Vec::len).sum::<usize>() + self.values.iter().map(Vec::len).sum::<usize>();
        let f16_elems: usize = self.keys_f16.iter().map(Vec::len).sum::<usize>() + self.values_f16.iter().map(Vec::len).sum::<usize>();
        f32_elems * 4 + f16_elems * 2
    }
}

#[inline]
pub(crate) fn f32_to_f16(x: f32) -> u16 {
    crate::weights::f16::f16_bits(x)
}

#[inline]
pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

#[inline]
fn dot_f32_f16(q: &[f32], k: &[u16]) -> f32 {
    let mut acc = 0.0f32;
    for (&a, &b) in q.iter().zip(k.iter()) {
        acc += a * f16_to_f32(b);
    }
    acc
}

impl Block {
    /// A block whose token mixer is recurrent (RWKV, Mamba-2); norms are set by the caller.
    pub fn recurrent(mixer: crate::recur::Mixer, feed_forward: FeedForward) -> Block {
        let empty = || Linear::from_f32(0, 0, Vec::new());
        let attention = Attention {
            q: empty(), k: empty(), v: empty(), o: empty(), heads: 0, kv_heads: 0, head_dim: 0, q_norm: None, k_norm: None,
            qk_norm_per_head: true, rope: None, alibi: None, window: None, softcap: None, scale: 1.0, sinks: None, clip: None, v_dim: 0, latent: None, v_norm: None, v_is_k: false, share_from: None, output_gate: None,
        };
        Block { per_layer: None, gemma_experts: None, layer_scalar: 1.0, attn_norm: None, attention, conv: None, delta: None, mamba: None, recur: Some(mixer), post_attn_norm: None, ff_norm: None, feed_forward, post_ff_norm: None, parallel: false }
    }

    /// Whether this block mixes tokens without attention (and so has no attention pattern).
    pub fn attention_free(&self) -> bool {
        self.recur.is_some() || self.mamba.is_some() || self.conv.is_some() || self.delta.is_some()
    }

    /// Floats of recurrent state this block keeps whatever the context length.
    pub fn state_floats(&self) -> usize {
        let ff = match &self.feed_forward {
            FeedForward::ChannelMix(c) => c.mix_k.len(),
            _ => 0,
        };
        self.recur.as_ref().map_or(0, |r| r.state_floats()) + self.mamba.as_ref().map_or(0, Mamba::state_floats) + ff
    }
}

fn int(c: &Json, keys: &[&str]) -> Option<usize> {
    keys.iter().find_map(|k| c.get(k).and_then(Json::as_i64).filter(|&v| v >= 0)).map(|v| v as usize)
}

fn float(c: &Json, keys: &[&str]) -> Option<f64> {
    keys.iter().find_map(|k| c.get(k).and_then(Json::as_f64))
}

fn flag(c: &Json, key: &str) -> Option<bool> {
    c.get(key).and_then(Json::as_bool)
}

const EMBEDDINGS: [&str; 9] =
    ["embed_tokens.weight", "wte.weight", "word_embeddings.weight", "embed_in.weight", "tok_embeddings.weight", "token_embd.weight", "embeddings.weight", "embedding.weight", "emb.weight"];
/// Far above any model (the largest have a few hundred heads of at most a few thousand values).
const MAX_HEADS: usize = 1 << 16;
const MAX_HEAD_DIM: usize = 1 << 20;
const LAYER_WORDS: [&str; 5] = ["layers", "h", "blocks", "layer", "block"];

struct Names<'a> {
    present: &'a HashSet<String>,
    /// Every dotted prefix of every name: "model", "model.layers", "model.layers.0", ...
    groups: HashSet<String>,
}

impl Names<'_> {
    /// The first candidate that is a group of tensors (a module) under `base`.
    fn module(&self, base: &str, candidates: &[&str]) -> Option<String> {
        candidates.iter().map(|c| format!("{base}{c}")).find(|n| self.groups.contains(n))
    }
    fn find(&self, base: &str, candidates: &[&str]) -> Option<String> {
        candidates.iter().map(|c| format!("{base}{c}")).find(|n| self.present.contains(&format!("{n}.weight")) || self.present.contains(n))
    }
    fn has(&self, name: &str) -> bool {
        self.present.contains(name)
    }
}

struct Settings {
    model_type: String,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f32,
    norm_kind: NormKind,
    gemma: bool,
    activation: Activation,
    config: Json,
}

fn norm(source: &dyn Source, names: &Names, base: Option<String>, s: &Settings, kind: NormKind) -> Result<Option<Norm>> {
    let Some(base) = base else { return Ok(None) };
    let w = format!("{base}.weight");
    let b = format!("{base}.bias");
    let weight = if names.has(&w) { Some(vector(source, &w)?) } else if names.has(&base) { Some(vector(source, &base)?) } else { None };
    let bias = if names.has(&b) { Some(vector(source, &b)?) } else { None };
    let kind = if bias.is_some() { NormKind::Layer } else { kind };
    Ok(Some(Norm { kind, weight, bias, offset: (s.gemma && !s.model_type.starts_with("gemma4")) || s.model_type.starts_with("qwen3_next") || s.model_type.starts_with("qwen3_5"), eps: s.eps }))
}

fn bare_norm(s: &Settings) -> Norm {
    Norm { kind: NormKind::Layer, weight: None, bias: None, offset: false, eps: s.eps }
}

pub(crate) fn linear(source: &dyn Source, base: &str) -> Result<Linear> {
    let weight = format!("{base}.weight");
    let name = if source.info(&weight).is_ok() { weight } else { base.to_string() };
    let bias = format!("{base}.bias");
    let has_bias = source.info(&bias).is_ok();
    bias_fits(source, Linear::load(source, &name, has_bias.then_some(bias.as_str()))?, &bias)
}

fn transposed(source: &dyn Source, base: &str) -> Result<Linear> {
    let lin = Linear::load_part(source, &format!("{base}.weight"), None, true)?;
    let bias = format!("{base}.bias");
    let b = if source.info(&bias).is_ok() { Some(vector(source, &bias)?) } else { None };
    bias_fits(source, lin.with_bias(b), &bias)
}

/// A bias has one value for every row of its matrix.
fn bias_fits(source: &dyn Source, l: Linear, bias: &str) -> Result<Linear> {
    match source.info(bias) {
        Ok(info) if l.bias.is_some() && info.numel() != l.rows as u64 => bail!("{bias} has {} values for {} outputs.", info.numel(), l.rows),
        _ => Ok(l),
    }
}

impl Model {
    /// Swap in new values for named matrices (by the tensor each was loaded from) and for the
    /// layer norms `model.layers.N.input_layernorm` / `post_attention_layernorm` weights.
    /// Returns how many tensors were replaced.
    pub fn replace_weights(&mut self, get: &dyn Fn(&str) -> Option<Vec<f32>>) -> usize {
        let mut n = 0;
        let mut put = |l: &mut Linear| {
            if let Some(tag) = l.tag.clone() {
                if let Some(v) = get(&tag) {
                    if v.len() == l.rows * l.cols {
                        l.set_f32(v);
                        n += 1;
                    }
                }
            }
        };
        for b in self.blocks.iter_mut() {
            let a = &mut b.attention;
            for l in [&mut a.q, &mut a.k, &mut a.v, &mut a.o] {
                put(l);
            }
            if let FeedForward::Dense(e) = &mut b.feed_forward {
                if let Some(g) = e.gate.as_mut() {
                    put(g);
                }
                put(&mut e.up);
                put(&mut e.down);
            }
        }
        let gemma = self.model_type.starts_with("gemma");
        for (i, b) in self.blocks.iter_mut().enumerate() {
            for (suffix, norm) in [("input_layernorm", b.attn_norm.as_mut()), ("post_attention_layernorm", if gemma { None } else { b.ff_norm.as_mut() })] {
                if let (Some(nm), Some(v)) = (norm, get(&format!("model.layers.{i}.{suffix}.weight"))) {
                    if nm.weight.as_ref().is_some_and(|w| w.len() == v.len()) && !nm.offset {
                        nm.weight = Some(v);
                        n += 1;
                    }
                }
            }
        }
        n
    }

    pub fn load(source: &dyn Source, progress: &dyn Fn(f64, &str)) -> Result<Model> {
        let root = source.config();
        let c = match root.get("text_config") {
            Some(t @ Json::Object(_)) => t.clone(),
            _ => root.clone(),
        };
        if crate::recur_load::is_rwkv(source) {
            return crate::recur_load::load_rwkv(source, progress);
        }
        let arch = source.metadata().get("general.architecture").and_then(Json::as_str).unwrap_or("").to_string();
        if matches!(arch.as_str(), "rwkv6" | "rwkv6qwen2" | "rwkv7" | "arwkv7" | "mamba2") {
            bail!("This GGUF file holds a {arch} model. llama.cpp rearranges these weights (fused and renamed mixers), and ModelDive reads them only from safetensors or the original .pth files; GGUF Mamba (v1) files are supported.");
        }
        let mut model_type = c.get("model_type").or_else(|| root.get("model_type")).and_then(Json::as_str).unwrap_or("").to_string();
        // The original state-spaces checkpoints have no model_type, only d_model / n_layer / ssm_cfg.
        if model_type.is_empty() && c.get("ssm_cfg").is_some() {
            model_type = if c.at(&["ssm_cfg", "layer"]).and_then(Json::as_str) == Some("Mamba2") { "mamba2".into() } else { "mamba".into() };
        }
        let unsupported = ["jamba", "falcon_mamba", "recurrent_gemma", "xlstm", "bamba", "zamba", "zamba2", "nemotron_h"];
        if unsupported.contains(&model_type.as_str()) {
            bail!("{model_type} models are state-space or recurrent networks, not transformers; ModelDive's engine does not run them yet.");
        }
        let present: HashSet<String> = source.tensors().iter().map(|t| t.name.clone()).collect();
        let mut groups = HashSet::new();
        for name in &present {
            let mut at = 0;
            while let Some(i) = name[at..].find('.') {
                groups.insert(name[..at + i].to_string());
                at += i + 1;
            }
        }
        let names = Names { present: &present, groups };
        let embed_name = EMBEDDINGS
            .iter()
            .find_map(|suffix| source.tensors().iter().find(|t| t.name.ends_with(suffix) && !t.name.contains("per_layer") && !t.name.contains("position")).map(|t| t.name.clone()))
            .ok_or_else(|| Error::new("No token embedding table was found, so this is not a language model the engine can run."))?;
        let prefix = embed_name[..embed_name.rfind('.').unwrap()].rsplit_once('.').map_or(String::new(), |(p, _)| format!("{p}."));

        let mut found: BTreeMap<String, usize> = BTreeMap::new();
        for name in &present {
            for word in LAYER_WORDS {
                for base in [prefix.clone(), String::new()] {
                    let lead = format!("{base}{word}.");
                    if let Some(rest) = name.strip_prefix(&lead) {
                        if let Some(n) = rest.split('.').next().and_then(|d| d.parse::<usize>().ok()).filter(|&n| n < usize::MAX) {
                            let e = found.entry(lead).or_insert(0);
                            *e = (*e).max(n + 1);
                        }
                    }
                }
            }
        }
        let (layer_lead, count) = found.iter().max_by_key(|(_, n)| **n).map(|(l, n)| (l.clone(), *n)).ok_or_else(|| Error::new("No numbered layers were found in this model."))?;
        if count > present.len() {
            bail!("The model numbers a layer {} but has only {} tensors; its layers cannot be complete.", count - 1, present.len());
        }
        // Layer types other than attention and convolution are not run yet.
        if let Some(types) = c.get("layer_types").and_then(Json::as_array) {
            if let Some(other) = types.iter().filter_map(Json::as_str).find(|t| !t.ends_with("attention") && *t != "attention" && *t != "conv" && *t != "linear_attention") {
                bail!("This {model_type} model has {other} layers, which ModelDive's engine does not run yet.");
            }
        }

        let hidden = int(&c, &["hidden_size", "n_embd", "d_model", "dim"])
            .unwrap_or_else(|| source.info(&embed_name).ok().and_then(|i| i.shape.get(1).copied()).unwrap_or(0) as usize);
        let heads = int(&c, &["num_attention_heads", "n_head", "n_heads", "num_heads"]).or_else(|| c.get("attn_config").and_then(|a| int(a, &["n_heads"]))).unwrap_or(1);
        let kv_heads = if model_type == "falcon" && flag(&c, "new_decoder_architecture") != Some(true) {
            if flag(&c, "multi_query").unwrap_or(true) { 1 } else { heads }
        } else {
            int(&c, &["num_key_value_heads", "num_kv_heads", "n_head_kv", "multi_query_group_num"]).unwrap_or(heads)
        };
        if hidden == 0 {
            bail!("Model config has hidden_size = 0");
        }
        // The config is only numbers; the embedding table is there. Everything below allocates by `hidden`.
        let embed_width = source.info(&embed_name)?.matrix_shape().1;
        if embed_width != hidden as u64 {
            bail!("The config says hidden_size = {hidden}, but {embed_name} has rows of {embed_width} values.");
        }
        if heads > MAX_HEADS {
            bail!("Model config has {heads} attention heads (at most {MAX_HEADS} are supported)");
        }
        if heads == 0 || kv_heads == 0 || heads < kv_heads || !heads.is_multiple_of(kv_heads) {
            bail!("Invalid attention head configuration: num_attention_heads={heads}, num_key_value_heads={kv_heads}");
        }
        let head_dim = int(&c, &["head_dim"]).unwrap_or(hidden / heads);
        if head_dim == 0 {
            bail!("Model config has head_dim = 0 (hidden_size={hidden}, heads={heads})");
        }
        if head_dim > MAX_HEAD_DIM {
            bail!("Model config has head_dim = {head_dim} (at most {MAX_HEAD_DIM} is supported)");
        }
        // A multimodal checkpoint's text_config may leave transformers' defaults out (llava-hf
        // configs saved by transformers 4.4x): these families are RMSNorm with eps 1e-6 by default.
        let rms_default = matches!(model_type.as_str(), "llama" | "mistral" | "mixtral" | "qwen2" | "qwen2_moe" | "qwen3" | "qwen3_moe" | "gemma" | "gemma2" | "gemma3_text");
        let rms = c.get("rms_norm_eps").is_some() || rms_default || matches!(model_type.as_str(), "lfm2" | "lfm2_moe" | "mamba" | "mamba2" | "falcon_mamba");
        let eps = float(&c, &["rms_norm_eps", "layer_norm_eps", "layer_norm_epsilon", "norm_epsilon", "norm_eps"]).unwrap_or(if rms_default { 1e-6 } else { 1e-5 }) as f32;
        let gemma = model_type.starts_with("gemma");
        let default_act = match model_type.as_str() {
            "gpt2" | "gptj" | "phi" => "gelu_new",
            "bloom" => "gelu_tanh",
            "falcon" | "gpt_neox" | "mpt" => "gelu",
            "opt" => "relu",
            _ => "silu",
        };
        let act_name = c
            .get("hidden_activation")
            .or_else(|| c.get("hidden_act"))
            .or_else(|| c.get("activation_function"))
            .or_else(|| c.get("activation"))
            .and_then(Json::as_str)
            .or_else(|| c.at(&["ffn_config", "ffn_act_fn", "name"]).and_then(Json::as_str))
            .unwrap_or(default_act);
        let s = Settings {
            model_type: model_type.clone(),
            hidden,
            heads,
            kv_heads,
            head_dim,
            eps,
            norm_kind: if rms { NormKind::Rms } else { NormKind::Layer },
            gemma,
            activation: Activation::from_name(act_name),
            config: c.clone(),
        };

        let embed = Linear::load(source, &embed_name, None)?;
        let mut bytes = embed.bytes();
        let positions = match names.find(&prefix, &["wpe", "embed_positions"]) {
            Some(p) => Some((Linear::load(source, &format!("{p}.weight"), None)?, if model_type == "opt" { 2 } else { 0 })),
            None => None,
        };
        // LFM2's "embedding_norm" is in fact its final norm.
        let lfm = model_type.starts_with("lfm2");
        let embed_norm = if lfm { None } else { norm(source, &names, names.find(&prefix, &["word_embeddings_layernorm", "embedding_norm", "emb_ln"]), &s, s.norm_kind)? };

        let alibi_on = model_type == "bloom" || c.at(&["attn_config", "alibi"]).and_then(Json::as_bool) == Some(true) || (model_type == "falcon" && flag(&c, "alibi") == Some(true));
        let rotary = !alibi_on && positions.is_none() && model_type != "mpt";
        let style = if matches!(model_type.as_str(), "gptj" | "cohere" | "glm" | "glm4" | "chatglm") || flag(&c, "modeldive_interleaved_rope") == Some(true) { RopeStyle::Interleaved } else { RopeStyle::Half };
        let partial = float(&c, &["partial_rotary_factor", "rotary_pct"])
            .or_else(|| int(&c, &["rotary_dim"]).map(|d| d as f64 / head_dim as f64))
            .or_else(|| c.at(&["rope_parameters", "partial_rotary_factor"]).and_then(Json::as_f64))
            .unwrap_or(if matches!(model_type.as_str(), "glm" | "chatglm") { 0.5 } else { 1.0 })
            .min(1.0);
        let parameters = c.get("rope_parameters").filter(|p| !p.is_null()).cloned();
        let global_parameters = parameters.as_ref().map(|p| p.get("full_attention").cloned().unwrap_or_else(|| p.clone()));
        let local_parameters = parameters.as_ref().and_then(|p| p.get("sliding_attention").cloned());
        let scaling = c.get("rope_scaling").filter(|v| !v.is_null()).cloned().or_else(|| global_parameters.clone());
        let theta = float(&c, &["rope_theta", "rotary_emb_base", "rope_base"]).or_else(|| global_parameters.as_ref().and_then(|p| float(p, &["rope_theta"]))).unwrap_or(10000.0);
        let max_positions = int(&c, &["max_position_embeddings", "n_positions", "max_seq_len", "seq_length"]).unwrap_or(4096);
        let rope_error = |e: String| Error::new(format!("This model uses {e}, which the engine does not support yet."));
        let mut global_rope = if rotary { Some(Rope::new(head_dim, partial, theta, scaling.as_ref(), max_positions, style).map_err(rope_error)?) } else { None };
        let local_theta = float(&c, &["rope_local_base_freq"]).or_else(|| local_parameters.as_ref().and_then(|p| float(p, &["rope_theta"])));
        let mut local_rope = match (rotary, local_theta) {
            (true, Some(t)) => Some(Rope::new(head_dim, partial, t, local_parameters.as_ref(), max_positions, style).map_err(rope_error)?),
            _ => global_rope.clone(),
        };
        // Llama 3 GGUF stores per-frequency RoPE scaling factors in `rope_freqs.weight`.
        if let Some(rf_name) = [format!("{prefix}rope_freqs.weight"), "model.rope_freqs.weight".to_string(), "rope_freqs.weight".to_string()]
            .into_iter()
            .find(|n| names.has(n))
        {
            if let Ok(freqs) = vector(source, &rf_name) {
                for rp in [global_rope.as_mut(), local_rope.as_mut()].into_iter().flatten() {
                    for (inv, &f) in rp.inv_freq.iter_mut().zip(&freqs) {
                        if f.is_finite() && f != 0.0 {
                            *inv /= f as f64;
                        }
                    }
                }
            }
        }
        let layer_kv_heads: Vec<Option<usize>> = match c.get("modeldive_layer_kv_heads").and_then(Json::as_array) {
            Some(arr) => arr.iter().map(|v| v.as_i64().filter(|&n| n > 0).map(|n| n as usize)).collect(),
            None => Vec::new(),
        };

        let window_size = int(&c, &["sliding_window", "attention_window_size"]);
        let window: Vec<Option<usize>> = if let Some(types) = c.get("layer_types").and_then(Json::as_array) {
            types.iter().map(|t| if t.as_str() == Some("sliding_attention") { window_size } else { None }).collect()
        } else if model_type == "gemma2" {
            (0..count).map(|i| if i % 2 == 0 { window_size } else { None }).collect()
        } else if let (Some(pattern), true) = (int(&c, &["sliding_window_pattern"]).filter(|&p| p > 0), model_type.starts_with("gemma3")) {
            (0..count).map(|i| if (i + 1) % pattern != 0 { window_size } else { None }).collect()
        } else if flag(&c, "use_sliding_window") == Some(false) || (matches!(model_type.as_str(), "qwen2" | "qwen2_moe" | "qwen3" | "qwen3_moe") && flag(&c, "use_sliding_window") != Some(true)) {
            vec![None; count]
        } else {
            vec![window_size; count]
        };
        let no_rope: Vec<bool> = match c.get("no_rope_layers").and_then(Json::as_array) {
            Some(list) => list.iter().map(|v| v.as_i64() == Some(0)).collect(),
            None => vec![false; count],
        };
        let parallel = match model_type.as_str() {
            "phi" | "gptj" | "cohere" => true,
            "falcon" => flag(&c, "parallel_attn").unwrap_or(true) || flag(&c, "new_decoder_architecture") == Some(true),
            "gpt_neox" => flag(&c, "use_parallel_residual").unwrap_or(true),
            "stablelm" => flag(&c, "use_parallel_residual").unwrap_or(false),
            _ => false,
        };
        let scale = if let Some(m) = float(&c, &["attention_multiplier"]) {
            m as f32
        } else if let Some(q) = float(&c, &["query_pre_attn_scalar"]) {
            1.0 / (q as f32).sqrt()
        } else if let Some(sc) = c.at(&["attn_config", "softmax_scale"]).and_then(Json::as_f64) {
            sc as f32
        } else {
            1.0 / (head_dim as f32).sqrt()
        };
        let clip = float(&c, &["clip_qkv"]).or_else(|| c.at(&["attn_config", "clip_qkv"]).and_then(Json::as_f64)).map(|v| v as f32).filter(|v| *v >= 0.0);
        let alibi = alibi_on.then(|| {
            if model_type == "mpt" {
                mpt_alibi_slopes(heads, c.at(&["attn_config", "alibi_bias_max"]).and_then(Json::as_f64).unwrap_or(8.0))
            } else {
                alibi_slopes(heads)
            }
        });

        let mut blocks = Vec::with_capacity(count);
        for i in 0..count {
            // Loading stops at the next layer once its job is cancelled.
            crate::stop::check()?;
            let base = format!("{layer_lead}{i}.");
            // The layer's stored bytes ride on the message (`layer=… mb=…`), so the app can
            // record memory per layer forming while the model loads.
            let layer_bytes: u64 = source.tensors().iter().filter(|t| t.name.starts_with(&base)).map(|t| t.nbytes).sum();
            progress(i as f64 / count as f64, &format!("Reading layer {} of {count} · layer={i} · mb={:.3}", i + 1, layer_bytes as f64 / 1_048_576.0));
            let conv = match names.module(&base, &["conv"]) {
                Some(cb) if names.has(&format!("{cb}.in_proj.weight")) => {
                    let w = format!("{cb}.conv.weight");
                    let kernel = source.info(&w)?.shape.last().copied().unwrap_or(3) as usize;
                    let b = format!("{cb}.conv.bias");
                    Some(ShortConv {
                        in_proj: linear(source, &format!("{cb}.in_proj"))?,
                        out_proj: linear(source, &format!("{cb}.out_proj"))?,
                        weight: vector(source, &w)?,
                        bias: if names.has(&b) { Some(vector(source, &b)?) } else { None },
                        kernel,
                    })
                }
                _ => None,
            };
            let mamba_base = names.module(&base, &["mixer"]);
            let mamba = match &mamba_base {
                Some(mb) if (names.has(&format!("{mb}.A_log")) || names.has(&format!("{mb}.A"))) && names.has(&format!("{mb}.x_proj.weight")) => Some(crate::recur_mamba::load_v1(source, mb, names.has(&format!("{mb}.conv1d.bias")))?),
                _ => None,
            };
            let recur = match &mamba_base {
                Some(mb) if mamba.is_none() && names.has(&format!("{mb}.dt_bias")) && names.has(&format!("{mb}.A_log")) => Some(crate::recur::Mixer::Mamba2(crate::recur_mamba::load_v2(source, mb, &c, eps)?)),
                _ => None,
            };
            let delta = match names.module(&base, &["linear_attn"]) {
                Some(lb) => {
                    let opt = |n: &str| -> Result<Option<Linear>> { if names.has(&format!("{lb}.{n}.weight")) { linear(source, &format!("{lb}.{n}")).map(Some) } else { Ok(None) } };
                    let conv_w = format!("{lb}.conv1d.weight");
                    let kernel = source.info(&conv_w)?.shape.last().copied().unwrap_or(4) as usize;
                    let key_heads = int(&c, &["linear_num_key_heads"]).unwrap_or(16);
                    let value_heads = int(&c, &["linear_num_value_heads"]).unwrap_or(32);
                    let key_dim = int(&c, &["linear_key_head_dim"]).unwrap_or(128);
                    let value_dim = int(&c, &["linear_value_head_dim"]).unwrap_or(128);
                    if key_heads.max(value_heads) > MAX_HEADS || key_dim.max(value_dim) > MAX_HEAD_DIM || kernel == 0 || key_heads == 0 || value_heads == 0 || key_dim == 0 || value_dim == 0 || value_heads < key_heads || !value_heads.is_multiple_of(key_heads) {
                        bail!("Invalid DeltaNet dimensions in {lb}: kernel={kernel}, key_heads={key_heads}, value_heads={value_heads}, key_dim={key_dim}, value_dim={value_dim}");
                    }
                    let qkvz = opt("in_proj_qkvz")?;
                    let ba = opt("in_proj_ba")?;
                    let qkv = opt("in_proj_qkv")?;
                    let z = opt("in_proj_z")?;
                    let b = opt("in_proj_b")?;
                    let a = opt("in_proj_a")?;
                    if !(qkvz.is_some() && ba.is_some()) && !(qkv.is_some() && z.is_some() && b.is_some() && a.is_some()) {
                        bail!("DeltaNet layer {lb} is missing required projection weights");
                    }
                    Some(DeltaNet {
                        qkvz,
                        ba,
                        qkv,
                        z,
                        b,
                        a,
                        kernel,
                        conv: vector(source, &conv_w)?,
                        dt_bias: vector(source, &format!("{lb}.dt_bias"))?,
                        a_log: vector(source, &format!("{lb}.A_log"))?,
                        norm: vector(source, &format!("{lb}.norm.weight"))?,
                        eps,
                        out_proj: linear(source, &format!("{lb}.out_proj"))?,
                        key_heads,
                        value_heads,
                        key_dim,
                        value_dim,
                    })
                }
                None => None,
            };
            let attention_base = names.module(&base, &["self_attn", "attn", "attention", "self_attention"]).map(|b| format!("{b}.")).unwrap_or_else(|| base.clone());
            let mut layer_s = Settings {
                model_type: s.model_type.clone(),
                hidden: s.hidden,
                heads: s.heads,
                kv_heads: layer_kv_heads.get(i).copied().flatten().unwrap_or(s.kv_heads),
                head_dim: s.head_dim,
                eps: s.eps,
                norm_kind: s.norm_kind,
                gemma: s.gemma,
                activation: s.activation,
                config: s.config.clone(),
            };
            let mut attention = if conv.is_some() || delta.is_some() || mamba.is_some() || recur.is_some() {
                placeholder_attention(&layer_s)
            } else {
                let mut att = load_attention(source, &names, &attention_base, &layer_s)?;
                if att.latent.is_none() && att.k.rows > 0 && att.head_dim > 0 && att.k.rows.is_multiple_of(att.head_dim) {
                    let inferred_kv = att.k.rows / att.head_dim;
                    if inferred_kv > 0 && att.heads.is_multiple_of(inferred_kv) {
                        att.kv_heads = inferred_kv;
                        layer_s.kv_heads = inferred_kv;
                    }
                }
                att
            };
            attention.rope = if no_rope.get(i).copied().unwrap_or(false) {
                None
            } else if window.get(i).copied().flatten().is_some() {
                local_rope.clone()
            } else {
                global_rope.clone()
            };
            attention.alibi = alibi.clone();
            attention.window = window.get(i).copied().flatten();
            attention.softcap = float(&c, &["attn_logit_softcapping"]).map(|v| v as f32).filter(|&v| v.is_finite() && v > 0.0);
            attention.scale = scale;
            attention.clip = clip;
            if model_type.starts_with("gemma4") {
                // Head size and key/value heads differ between local and global layers: read them off the weights.
                let hd = attention.q.rows / heads.max(1);
                if hd == 0 {
                    bail!("Gemma 4 layer {i} has head_dim = 0 (q rows = {}, heads = {heads})", attention.q.rows);
                }
                attention.head_dim = hd;
                attention.v_dim = hd;
                attention.scale = 1.0;
                attention.v_norm = Some(eps);
                attention.qk_norm_per_head = true;
                // The last num_kv_shared_layers layers reuse earlier keys and values. Their own key and
                // value weights, if the file has them, are not used (transformers ignores them too).
                let shared_from = count.saturating_sub(int(&c, &["num_kv_shared_layers"]).unwrap_or(0));
                if attention.k.rows == 0 || (i >= shared_from && shared_from > 0) {
                    // Shared: the last earlier layer of the same type that made its own keys and values.
                    let kind = window.get(i).copied().flatten().is_some();
                    attention.share_from = (0..i).rev().find(|&j| window.get(j).copied().flatten().is_some() == kind && blocks.get(j).is_some_and(|b: &Block| b.attention.share_from.is_none()));
                    let src = attention.share_from.and_then(|j| blocks.get(j)).map(|b: &Block| b.attention.kv_heads).unwrap_or(1);
                    attention.kv_heads = src;
                } else {
                    attention.kv_heads = (attention.k.rows / hd).max(1);
                    attention.v_is_k = attention.v.rows == 0;
                }
                if attention.kv_heads == 0 || attention.heads < attention.kv_heads || !attention.heads.is_multiple_of(attention.kv_heads) {
                    bail!("Gemma 4 layer {i} has invalid attention heads ({}, kv_heads={})", attention.heads, attention.kv_heads);
                }
                let parameters_for = |sliding: bool| if sliding { local_parameters.clone() } else { global_parameters.clone() };
                let sliding = window.get(i).copied().flatten().is_some();
                let rp = parameters_for(sliding);
                let t = rp.as_ref().and_then(|p| float(p, &["rope_theta"])).unwrap_or(if sliding { 10000.0 } else { 1_000_000.0 });
                attention.rope = Some(Rope::new(hd, 1.0, t, rp.as_ref(), max_positions, RopeStyle::Half).map_err(rope_error)?);
            }
            if let Some(l) = &attention.latent {
                // The rotary part of latent attention has its own width, and rotates interleaved pairs.
                let style = if flag(&c, "rope_interleave") == Some(false) { RopeStyle::Half } else { RopeStyle::Interleaved };
                attention.rope = Some(Rope::new(l.rope_dims, 1.0, theta, scaling.as_ref(), max_positions, style).map_err(rope_error)?);
                let mut sc = 1.0 / ((l.nope + l.rope_dims) as f32).sqrt();
                if let Some(rs) = &scaling {
                    let kind = rs.get("rope_type").or_else(|| rs.get("type")).and_then(Json::as_str).unwrap_or("default");
                    let all = rs.get("mscale_all_dim").and_then(Json::as_f64).unwrap_or(0.0);
                    let factor = rs.get("factor").and_then(Json::as_f64).unwrap_or(1.0);
                    if kind != "default" && all != 0.0 && factor > 1.0 {
                        let m = (0.1 * all * factor.ln() + 1.0) as f32;
                        sc *= m * m;
                    }
                }
                attention.scale = sc;
            }

            let input = names.find(&base, &["input_layernorm", "ln_1", "attention_norm", "norm_1", "ln_attn", "self_attn_layer_norm", "operator_norm", "norm1", "attn_norm", "norm"]);
            let pre_ff = names.find(&base, &["pre_feedforward_layernorm"]);
            let post_ff = names.find(&base, &["post_feedforward_layernorm"]);
            let post_attn = names.find(&base, &["post_attention_layernorm"]);
            let second = names.find(&base, &["ln_2", "ffn_norm", "norm_2", "ln_mlp", "final_layer_norm", "norm2"]);
            let sandwich = pre_ff.is_some() || (input.is_none() && post_ff.is_some());
            let (attn_norm, post_attn_norm, ff_norm) = if sandwich {
                (norm(source, &names, input, &s, s.norm_kind)?, norm(source, &names, post_attn, &s, s.norm_kind)?, norm(source, &names, pre_ff, &s, s.norm_kind)?)
            } else {
                (norm(source, &names, input, &s, s.norm_kind)?, None, norm(source, &names, second.or(post_attn), &s, s.norm_kind)?)
            };
            let bare = attn_norm.is_none() && ff_norm.is_none() && post_attn_norm.is_none() && post_ff.is_none() && mamba.is_none() && recur.is_none();
            let (attn_norm, ff_norm) = if bare { (Some(bare_norm(&s)), Some(bare_norm(&s))) } else { (attn_norm, ff_norm) };
            let post_ff_norm = norm(source, &names, post_ff, &s, s.norm_kind)?;
            let feed_forward = if mamba.is_some() || recur.is_some() { FeedForward::Nothing } else { load_feed_forward(source, &names, &base, &s)? };
            let rms_plain = |name: String, with_weight: bool| -> Result<Norm> {
                Ok(Norm { kind: NormKind::Rms, weight: if with_weight { Some(vector(source, &format!("{name}.weight"))?) } else { None }, bias: None, offset: false, eps })
            };
            let per_layer = if names.has(&format!("{base}per_layer_input_gate.weight")) {
                Some(PerLayerInput {
                    gate: linear(source, &format!("{base}per_layer_input_gate"))?,
                    projection: linear(source, &format!("{base}per_layer_projection"))?,
                    norm: rms_plain(format!("{base}post_per_layer_input_norm"), true)?,
                })
            } else {
                None
            };
            let gemma_experts = if names.has(&format!("{base}router.proj.weight")) {
                let gate_up = format!("{base}experts.gate_up_proj");
                let count = source.info(&gate_up)?.shape.first().copied().unwrap_or(0) as usize;
                let mut list = Vec::with_capacity(count);
                for e in 0..count {
                    let all = Linear::load_part(source, &gate_up, Some(e as u64), false)?;
                    let rows = all.rows;
                    let down = Linear::load_part(source, &format!("{base}experts.down_proj"), Some(e as u64), false)?;
                    list.push(Expert { gate: Some(all.select_rows(&[(0, rows / 2)])), up: all.select_rows(&[(rows / 2, rows / 2)]), down });
                }
                Some(GemmaExperts {
                    router: linear(source, &format!("{base}router.proj"))?,
                    router_scale: vector(source, &format!("{base}router.scale"))?,
                    expert_scale: vector(source, &format!("{base}router.per_expert_scale"))?,
                    experts: list,
                    top_k: int(&c, &["top_k_experts"]).unwrap_or(2),
                    pre_norm: rms_plain(format!("{base}pre_feedforward_layernorm_2"), true)?,
                    post_dense: rms_plain(format!("{base}post_feedforward_layernorm_1"), true)?,
                    post_experts: rms_plain(format!("{base}post_feedforward_layernorm_2"), true)?,
                })
            } else {
                None
            };
            let scalar_name = format!("{base}layer_scalar");
            let layer_scalar = if names.has(&scalar_name) { vector(source, &scalar_name)?.first().copied().unwrap_or(1.0) } else { 1.0 };
            bytes += attention_bytes(&attention) + feed_forward_bytes(&feed_forward);
            bytes += conv.as_ref().map_or(0, |c| c.in_proj.bytes() + c.out_proj.bytes());
            if let Some(dn) = &delta {
                bytes += dn.out_proj.bytes() + [&dn.qkvz, &dn.ba, &dn.qkv, &dn.z, &dn.b, &dn.a].iter().map(|l| l.as_ref().map_or(0, Linear::bytes)).sum::<usize>();
            }
            // A query projection twice the usual size carries an output gate per head.
            if attention.heads > 0 && attention.q.rows == 2 * attention.heads * attention.head_dim && attention.latent.is_none() && conv.is_none() && delta.is_none() && mamba.is_none() && recur.is_none() {
                let (hd, nh) = (attention.head_dim, attention.heads);
                let q_rows: Vec<(usize, usize)> = (0..nh).map(|h| (h * 2 * hd, hd)).collect();
                let g_rows: Vec<(usize, usize)> = (0..nh).map(|h| (h * 2 * hd + hd, hd)).collect();
                attention.output_gate = Some(attention.q.select_rows(&g_rows));
                attention.q = attention.q.select_rows(&q_rows);
            }
            if let Some(m) = &mamba {
                bytes += m.in_proj.bytes() + m.x_proj.bytes() + m.dt_proj.bytes() + m.out_proj.bytes();
            }
            if let Some(crate::recur::Mixer::Mamba2(m)) = &recur {
                bytes += m.in_proj.bytes() + m.out_proj.bytes();
            }
            blocks.push(Block { per_layer, gemma_experts, layer_scalar, attn_norm, attention, conv, delta, mamba, recur, post_attn_norm, ff_norm, feed_forward, post_ff_norm, parallel });
        }

        let final_name = names.find(&prefix, &["norm", "ln_f", "final_layer_norm", "final_layernorm", "norm_f", "output_norm", "final_norm", "embedding_norm"]);
        let final_norm = match norm(source, &names, final_name, &s, s.norm_kind)? {
            Some(n) => Some(n),
            None if model_type == "olmo" => Some(bare_norm(&s)),
            None => None,
        };
        let per_layer = match names.find(&prefix, &["embed_tokens_per_layer"]) {
            Some(e) => {
                let width = int(&c, &["hidden_size_per_layer_input"]).unwrap_or(256);
                Some(PerLayerTables {
                    embed: Linear::load(source, &format!("{e}.weight"), None)?,
                    projection: linear(source, &format!("{prefix}per_layer_model_projection"))?,
                    norm: Norm { kind: NormKind::Rms, weight: Some(vector(source, &format!("{prefix}per_layer_projection_norm.weight"))?), bias: None, offset: false, eps },
                    width,
                })
            }
            None => None,
        };
        if let Some(p) = &per_layer {
            bytes += p.embed.bytes() + p.projection.bytes();
        }
        let tie = flag(&c, "tie_word_embeddings").or_else(|| flag(&root, "tie_word_embeddings")).unwrap_or(true);
        let prefixed_head = format!("{prefix}lm_head");
        // transformers 4 multimodal checkpoints: language_model.model.* with language_model.lm_head.
        let parent_head = format!("{}lm_head", prefix.strip_suffix("model.").unwrap_or(&prefix));
        let head_base = ["lm_head", "embed_out", "output", prefixed_head.as_str(), parent_head.as_str()].into_iter().find(|h| names.has(&format!("{h}.weight")));
        let head = match head_base {
            Some(h) if !tie || !gemma => Some(linear(source, h)?),
            _ => None,
        };
        if let Some(h) = &head {
            bytes += h.bytes();
        }
        let embed_scale = if gemma { (hidden as f32).sqrt() } else { float(&c, &["embedding_multiplier", "scale_emb"]).unwrap_or(1.0) as f32 };
        let logit_scale = match (float(&c, &["logit_scale"]), float(&c, &["logits_scaling"])) {
            (Some(m), _) => m as f32,
            (None, Some(d)) => 1.0 / d as f32,
            _ => 1.0,
        };
        let experts = blocks.iter().find_map(|b| match &b.feed_forward {
            FeedForward::Moe(m) => Some((m.experts.len(), m.top_k)),
            _ => None,
        });
        let model = Model {
            per_layer,
            model_type,
            hidden,
            vocab: embed.rows,
            embed,
            embed_scale,
            embed_norm,
            positions,
            blocks,
            final_norm,
            head,
            activation: s.activation,
            residual_scale: float(&c, &["residual_multiplier"]).unwrap_or(1.0) as f32,
            logit_scale,
            final_softcap: float(&c, &["final_logit_softcapping"]).map(|v| v as f32).filter(|&v| v.is_finite() && v > 0.0),
            max_positions,
            bytes,
            experts: experts.map_or(0, |e| e.0),
            experts_per_token: experts.map_or(0, |e| e.1),
        };
        check_shapes(&model)?;
        Ok(model)
    }
}

/// That every matrix fits the ones around it. The sizes come from the config and the weights from
/// the file, and nothing makes them agree; running the model relies on it.
fn check_shapes(m: &Model) -> Result<()> {
    let d = m.hidden;
    let fits = |what: &str, l: &Linear, rows: usize, cols: usize| -> Result<()> {
        if (l.rows, l.cols) != (rows, cols) {
            bail!("{what} is {} × {}, but the model's sizes need {rows} × {cols}; the config and the weights do not belong together.", l.rows, l.cols);
        }
        Ok(())
    };
    let long = |what: &str, have: usize, need: usize| -> Result<()> {
        if have < need {
            bail!("{what} has {have} values, but the model's sizes need {need}; the config and the weights do not belong together.");
        }
        Ok(())
    };
    let expert = |what: &str, e: &Expert| -> Result<()> {
        fits(&format!("{what} up projection"), &e.up, e.up.rows, d)?;
        if let Some(g) = &e.gate {
            fits(&format!("{what} gate projection"), g, e.up.rows, d)?;
        }
        fits(&format!("{what} down projection"), &e.down, d, e.up.rows)
    };
    fits("The embedding table", &m.embed, m.embed.rows, d)?;
    if let Some((p, _)) = &m.positions {
        fits("The position table", p, p.rows, d)?;
    }
    if let Some(h) = &m.head {
        fits("The output head", h, h.rows, d)?;
    }
    let per_layer_width = m.per_layer.as_ref().map(|p| p.width);
    if let Some(p) = &m.per_layer {
        let all = p.width.checked_mul(m.blocks.len()).ok_or_else(|| Error::new("Impossible hidden_size_per_layer_input"))?;
        fits("The per-layer projection", &p.projection, all, d)?;
        fits("The per-layer embedding table", &p.embed, p.embed.rows, all)?;
    }
    for (i, b) in m.blocks.iter().enumerate() {
        let name = |part: &str| format!("Layer {i}: the {part}");
        if let Some(c) = &b.conv {
            fits(&name("convolution input projection"), &c.in_proj, 3 * d, d)?;
            fits(&name("convolution output projection"), &c.out_proj, d, d)?;
            long(&name("convolution kernel"), c.weight.len(), d.saturating_mul(c.kernel))?;
            if let Some(bias) = &c.bias {
                long(&name("convolution bias"), bias.len(), d)?;
            }
        } else if let Some(n) = &b.delta {
            let (kd, vd) = (n.key_heads * n.key_dim, n.value_heads * n.value_dim);
            let mixed = 2 * kd + vd;
            for (part, l, rows) in [("q/k/v/z projection", &n.qkvz, mixed + vd), ("b/a projection", &n.ba, 2 * n.value_heads), ("q/k/v projection", &n.qkv, mixed), ("z projection", &n.z, vd), ("b projection", &n.b, n.value_heads), ("a projection", &n.a, n.value_heads)] {
                if let Some(l) = l {
                    fits(&name(part), l, rows, d)?;
                }
            }
            fits(&name("linear attention output"), &n.out_proj, d, vd)?;
            long(&name("linear attention convolution"), n.conv.len(), mixed.saturating_mul(n.kernel))?;
            long(&name("linear attention dt_bias"), n.dt_bias.len(), n.value_heads)?;
            long(&name("linear attention A_log"), n.a_log.len(), n.value_heads)?;
            long(&name("linear attention norm"), n.norm.len(), n.value_dim)?;
        } else if let Some(x) = &b.mamba {
            // How its parts fit each other was checked when they were read.
            fits(&name("Mamba input projection"), &x.in_proj, x.in_proj.rows, d)?;
            fits(&name("Mamba output projection"), &x.out_proj, d, x.out_proj.cols)?;
        } else if let Some(mixer) = &b.recur {
            if let crate::recur::Mixer::Mamba2(x) = mixer {
                fits(&name("Mamba input projection"), &x.in_proj, x.in_proj.rows, d)?;
                fits(&name("Mamba output projection"), &x.out_proj, d, x.out_proj.cols)?;
            }
        } else {
            let a = &b.attention;
            let (q, k, v) = (a.heads.saturating_mul(a.head_dim), a.kv_heads.saturating_mul(a.head_dim), a.kv_heads.saturating_mul(a.v_dim));
            if a.kv_heads == 0 || !a.heads.is_multiple_of(a.kv_heads) {
                bail!("Layer {i} has {} attention heads and {} key/value heads.", a.heads, a.kv_heads);
            }
            if let Some(l) = &a.latent {
                match (&l.q, &l.q_a) {
                    (Some(p), _) => fits(&name("query projection"), p, q, d)?,
                    (_, Some((down, _, up))) => {
                        fits(&name("query compression"), down, down.rows, d)?;
                        fits(&name("query projection"), up, q, down.rows)?;
                    }
                    _ => bail!("Layer {i} has no query projection."),
                }
                fits(&name("key/value compression"), &l.kv_a, l.rank + l.rope_dims, d)?;
                fits(&name("key/value projection"), &l.kv_b, a.heads.saturating_mul(l.nope + a.v_dim), l.rank)?;
            } else {
                fits(&name("query projection"), &a.q, q, d)?;
                if let Some(g) = &a.output_gate {
                    fits(&name("output gate"), g, q, d)?;
                }
                match a.share_from.map(|j| m.blocks.get(j).map(|b| &b.attention)) {
                    Some(Some(from)) if (from.head_dim, from.v_dim, from.kv_heads) == (a.head_dim, a.v_dim, a.kv_heads) => {}
                    Some(_) => bail!("Layer {i} reuses the keys and values of a layer with other sizes."),
                    None => {
                        fits(&name("key projection"), &a.k, k, d)?;
                        if !a.v_is_k {
                            fits(&name("value projection"), &a.v, v, d)?;
                        }
                    }
                }
            }
            fits(&name("attention output projection"), &a.o, d, a.heads.saturating_mul(a.v_dim))?;
        }
        match &b.feed_forward {
            FeedForward::Dense(e) => expert(&name("feed-forward"), e)?,
            FeedForward::Moe(moe) => {
                fits(&name("expert router"), &moe.router, moe.experts.len(), d)?;
                for (e, x) in moe.experts.iter().enumerate() {
                    expert(&name(&format!("expert {e}")), x)?;
                }
                if let Some(x) = &moe.shared {
                    expert(&name("shared expert"), x)?;
                }
                if let Some(g) = &moe.shared_gate {
                    fits(&name("shared expert gate"), g, 1, d)?;
                }
                if let Some(bias) = &moe.selection_bias {
                    long(&name("expert selection bias"), bias.len(), moe.experts.len())?;
                }
            }
            FeedForward::Nothing | FeedForward::ChannelMix(_) => {}
        }
        if let Some(g) = &b.gemma_experts {
            fits(&name("expert router"), &g.router, g.experts.len(), d)?;
            long(&name("expert scale"), g.expert_scale.len(), g.experts.len())?;
            for (e, x) in g.experts.iter().enumerate() {
                expert(&name(&format!("expert {e}")), x)?;
            }
        }
        if let (Some(p), Some(w)) = (&b.per_layer, per_layer_width) {
            fits(&name("per-layer gate"), &p.gate, w, d)?;
            fits(&name("per-layer projection"), &p.projection, d, w)?;
        }
    }
    Ok(())
}

fn attention_bytes(a: &Attention) -> usize {
    a.q.bytes() + a.k.bytes() + a.v.bytes() + a.o.bytes()
}

fn expert_bytes(e: &Expert) -> usize {
    e.gate.as_ref().map_or(0, Linear::bytes) + e.up.bytes() + e.down.bytes()
}

fn feed_forward_bytes(f: &FeedForward) -> usize {
    match f {
        FeedForward::Nothing => 0,
        FeedForward::ChannelMix(c) => c.key.bytes() + c.value.bytes() + c.receptance.as_ref().map_or(0, Linear::bytes),
        FeedForward::Dense(e) => expert_bytes(e),
        FeedForward::Moe(m) => m.router.bytes() + m.experts.iter().map(expert_bytes).sum::<usize>() + m.shared.as_ref().map_or(0, expert_bytes),
    }
}

/// An empty attention for layers that mix tokens another way.
fn placeholder_attention(s: &Settings) -> Attention {
    let empty = || Linear::from_f32(0, 0, Vec::new());
    Attention {
        q: empty(), k: empty(), v: empty(), o: empty(), heads: 0, kv_heads: 0, head_dim: s.head_dim, q_norm: None, k_norm: None,
        qk_norm_per_head: true, rope: None, alibi: None, window: None, softcap: None, scale: 1.0, sinks: None, clip: None, v_dim: s.head_dim, latent: None, v_norm: None, v_is_k: false, share_from: None, output_gate: None,
    }
}

fn load_latent(source: &dyn Source, names: &Names, base: &str, s: &Settings) -> Result<Attention> {
    let c = &s.config;
    let rank = int(c, &["kv_lora_rank"]).unwrap_or(512);
    let nope = int(c, &["qk_nope_head_dim"]).unwrap_or(128);
    let rope_dims = int(c, &["qk_rope_head_dim"]).unwrap_or(64);
    let v_dim = int(c, &["v_head_dim"]).unwrap_or(128);
    if [rank, nope, rope_dims, v_dim].iter().any(|&d| d > MAX_HEAD_DIM) || nope + rope_dims == 0 || v_dim == 0 {
        bail!("{base}: impossible latent attention sizes (rank {rank}, {nope} + {rope_dims} per query head, {v_dim} per value head)");
    }
    let rms = |name: String| -> Result<Norm> { Ok(Norm { kind: NormKind::Rms, weight: Some(vector(source, &format!("{name}.weight"))?), bias: None, offset: false, eps: s.eps }) };
    let q_a = match names.find(base, &["q_a_proj"]) {
        Some(qa) => Some((linear(source, &qa)?, rms(format!("{base}q_a_layernorm"))?, linear(source, &format!("{base}q_b_proj"))?)),
        None => None,
    };
    let q = if q_a.is_none() { Some(linear(source, &format!("{base}q_proj"))?) } else { None };
    let latent = Latent {
        q,
        q_a,
        kv_a: linear(source, &format!("{base}kv_a_proj_with_mqa"))?,
        kv_norm: rms(format!("{base}kv_a_layernorm"))?,
        kv_b: linear(source, &format!("{base}kv_b_proj"))?,
        rank,
        nope,
        rope_dims,
    };
    let empty = || Linear::from_f32(0, 0, Vec::new());
    Ok(Attention {
        q: empty(), k: empty(), v: empty(), o: linear(source, &format!("{base}o_proj"))?, heads: s.heads, kv_heads: s.heads, head_dim: nope + rope_dims,
        q_norm: None, k_norm: None, qk_norm_per_head: true, rope: None, alibi: None, window: None, softcap: None, scale: 1.0, sinks: None, clip: None,
        v_dim, latent: Some(latent), v_norm: None, v_is_k: false, share_from: None, output_gate: None,
    })
}

fn load_attention(source: &dyn Source, names: &Names, base: &str, s: &Settings) -> Result<Attention> {
    if names.has(&format!("{base}kv_a_proj_with_mqa.weight")) {
        return load_latent(source, names, base, s);
    }
    let (h, kv, hd) = (s.heads, s.kv_heads, s.head_dim);
    let empty = || Linear::from_f32(0, 0, Vec::new());
    let (q, k, v) = if let (Some(qn), true) = (names.find(base, &["q_proj"]), s.model_type.starts_with("gemma4")) {
        // Gemma 4: keys and values may be absent (shared from an earlier layer, or keys used as values).
        let k = names.find(base, &["k_proj"]).map(|n| linear(source, &n)).transpose()?.unwrap_or_else(empty);
        let v = names.find(base, &["v_proj"]).map(|n| linear(source, &n)).transpose()?.unwrap_or_else(empty);
        (linear(source, &qn)?, k, v)
    } else if let Some(qn) = names.find(base, &["q_proj", "wq", "q", "query"]) {
        let k = names.find(base, &["k_proj", "wk", "k", "key"]).ok_or_else(|| Error::new(format!("{base}: no key projection")))?;
        let vn = names.find(base, &["v_proj", "wv", "v", "value"]).ok_or_else(|| Error::new(format!("{base}: no value projection")))?;
        (linear(source, &qn)?, linear(source, &k)?, linear(source, &vn)?)
    } else if let Some(fused) = names.find(base, &["qkv_proj", "c_attn", "query_key_value", "Wqkv", "wqkv", "qkv"]) {
        let all = if fused.ends_with("c_attn") { transposed(source, &fused)? } else { linear(source, &fused)? };
        split_qkv(&all, s, h, kv, hd)?
    } else {
        bail!("Layer {base} has no attention projections the engine recognises; it may be a kind of layer the engine does not run yet.");
    };
    let o_name = names.find(base, &["o_proj", "c_proj", "dense", "out_proj", "wo", "o", "output"]).ok_or_else(|| Error::new(format!("{base}: no attention output projection")))?;
    let o = if s.model_type == "gpt2" { transposed(source, &o_name)? } else { linear(source, &o_name)? };
    let q_norm = norm(source, names, names.find(base, &["q_norm", "q_layernorm", "query_layernorm"]), s, s.norm_kind)?;
    let k_norm = norm(source, names, names.find(base, &["k_norm", "k_layernorm", "key_layernorm"]), s, s.norm_kind)?;
    let qk_norm_per_head = q_norm.as_ref().and_then(Norm::width).is_none_or(|w| w == hd);
    let sinks_name = format!("{base}sinks");
    let sinks = if names.has(&sinks_name) { Some(vector(source, &sinks_name)?) } else { None };
    Ok(Attention { q, k, v, o, heads: h, kv_heads: kv, head_dim: hd, q_norm, k_norm, qk_norm_per_head, rope: None, alibi: None, window: None, softcap: None, scale: 1.0, sinks, clip: None, v_dim: hd, latent: None, v_norm: None, v_is_k: false, share_from: None, output_gate: None })
}

fn split_qkv(all: &Linear, s: &Settings, h: usize, kv: usize, hd: usize) -> Result<(Linear, Linear, Linear)> {
    // Every layout below holds the queries, then (or interleaved) the keys and values: h + 2 kv heads.
    let three = matches!(s.model_type.as_str(), "gpt_neox" | "bloom" | "persimmon");
    let need = if three { 3 * h * hd } else { (h + 2 * kv.min(h)) * hd };
    if kv == 0 || kv > h || all.rows < need {
        bail!("The fused query/key/value matrix has {} rows; {h} heads and {kv} key/value heads of {hd} need {need}.", all.rows);
    }
    let per_head = |part: usize| -> Vec<(usize, usize)> { (0..h).map(|i| (i * 3 * hd + part * hd, hd)).collect() };
    Ok(match s.model_type.as_str() {
        "gpt_neox" | "bloom" | "persimmon" => (all.select_rows(&per_head(0)), all.select_rows(&per_head(1)), all.select_rows(&per_head(2))),
        "falcon" if flag(&s.config, "new_decoder_architecture") == Some(true) => {
            let per_group = h / kv + 2;
            let q: Vec<(usize, usize)> = (0..kv).map(|g| (g * per_group * hd, (per_group - 2) * hd)).collect();
            let k: Vec<(usize, usize)> = (0..kv).map(|g| (g * per_group * hd + (per_group - 2) * hd, hd)).collect();
            let v: Vec<(usize, usize)> = (0..kv).map(|g| (g * per_group * hd + (per_group - 1) * hd, hd)).collect();
            (all.select_rows(&q), all.select_rows(&k), all.select_rows(&v))
        }
        "falcon" if kv == h => (all.select_rows(&per_head(0)), all.select_rows(&per_head(1)), all.select_rows(&per_head(2))),
        _ => {
            let (qs, ks) = (h * hd, kv * hd);
            (all.select_rows(&[(0, qs)]), all.select_rows(&[(qs, ks)]), all.select_rows(&[(qs + ks, ks)]))
        }
    })
}

fn load_dense(source: &dyn Source, names: &Names, base: &str, s: &Settings) -> Result<Option<Expert>> {
    if let Some(fused) = names.find(base, &["gate_up_proj", "w13"]) {
        let all = linear(source, &fused)?;
        let half = all.rows / 2;
        let down = names.find(base, &["down_proj", "w2"]).ok_or_else(|| Error::new(format!("{base}: no down projection")))?;
        return Ok(Some(Expert { gate: Some(all.select_rows(&[(0, half)])), up: all.select_rows(&[(half, half)]), down: linear(source, &down)? }));
    }
    let gate = names.find(base, &["gate_proj", "w1", "ffn_gate"]);
    let up = names.find(base, &["up_proj", "w3", "c_fc", "dense_h_to_4h", "fc1", "fc_in", "ffn_up"]);
    let down = names.find(base, &["down_proj", "w2", "c_proj", "dense_4h_to_h", "fc2", "fc_out", "ffn_down"]);
    let (Some(up_name), Some(down_name)) = (up.clone().or(gate.clone()), down) else { return Ok(None) };
    let (gate, up_name) = match (&gate, &up) {
        (Some(g), Some(u)) if g != u => (Some(linear(source, g)?), u.clone()),
        _ => (None, up_name),
    };
    let gpt2 = s.model_type == "gpt2";
    let up = if gpt2 { transposed(source, &up_name)? } else { linear(source, &up_name)? };
    let down = if gpt2 { transposed(source, &down_name)? } else { linear(source, &down_name)? };
    Ok(Some(Expert { gate, up, down }))
}

fn load_feed_forward(source: &dyn Source, names: &Names, base: &str, s: &Settings) -> Result<FeedForward> {
    let c = &s.config;
    let ff = names.module(base, &["mlp", "feed_forward", "block_sparse_moe", "ffn", "moe"]).map(|b| format!("{b}.")).unwrap_or_else(|| base.to_string());
    let router_name = names
        .find(&ff, &["gate", "router", "router.layer", "gating"])
        .filter(|r| source.info(&format!("{r}.weight")).is_ok_and(|i| i.shape.len() == 2 && (i.shape[0] as usize) < s.hidden));
    let Some(router_name) = router_name else {
        let dense = load_dense(source, names, &ff, s)?.ok_or_else(|| Error::new(format!("Layer {base} has no feed-forward block the engine recognises.")))?;
        return Ok(FeedForward::Dense(dense));
    };
    let router = linear(source, &router_name)?;
    let count = router.rows;
    let top_k = int(c, &["num_experts_per_tok", "num_experts_per_token", "moe_topk", "top_k", "experts_per_token"]).unwrap_or(2);
    let mut experts = Vec::with_capacity(count);
    let mut clamped_glu = None;
    let stacked = format!("{ff}experts.gate_up_proj");
    if names.has(&stacked) {
        let gpt_oss = s.model_type == "gpt_oss";
        let shape = source.info(&stacked)?.shape.clone();
        if shape.len() != 3 {
            bail!("{stacked}: expected 3-D stacked experts tensor, got shape {shape:?}");
        }
        let turned = shape[1] as usize == s.hidden && shape[2] as usize != s.hidden;
        let down_name = format!("{ff}experts.down_proj");
        let down_shape = source.info(&down_name)?.shape.clone();
        if down_shape.len() != 3 {
            bail!("{down_name}: expected 3-D stacked experts tensor, got shape {down_shape:?}");
        }
        // Never mis-transpose square `[E, H, H]` down_proj tensors: mirror `turned` when square.
        let down_turned = if down_shape[1] == down_shape[2] {
            turned
        } else {
            down_shape[2] as usize == s.hidden
        };
        let bias = |name: &str, e: usize, width: usize| -> Result<Option<Vec<f32>>> {
            if names.has(name) {
                Ok(Some(source.read_range(name, (e * width) as u64, width as u64)?))
            } else {
                Ok(None)
            }
        };
        let width = if turned { shape[2] as usize } else { shape[1] as usize };
        for e in 0..count {
            let all = Linear::load_part(source, &stacked, Some(e as u64), turned)?.with_bias(bias(&format!("{stacked}_bias"), e, width)?);
            let rows = all.rows;
            let (gate, up) = if gpt_oss {
                (all.select_rows(&(0..rows / 2).map(|r| (2 * r, 1)).collect::<Vec<_>>()), all.select_rows(&(0..rows / 2).map(|r| (2 * r + 1, 1)).collect::<Vec<_>>()))
            } else {
                (all.select_rows(&[(0, rows / 2)]), all.select_rows(&[(rows / 2, rows / 2)]))
            };
            let down = Linear::load_part(source, &down_name, Some(e as u64), down_turned)?.with_bias(bias(&format!("{down_name}_bias"), e, s.hidden)?);
            experts.push(Expert { gate: Some(gate), up, down });
        }
        if gpt_oss {
            clamped_glu = Some((1.702, float(c, &["swiglu_limit"]).unwrap_or(7.0) as f32));
        }
    } else if names.has(&format!("{ff}input_linear.weight")) {
        for e in 0..count {
            let all = Linear::load_part(source, &format!("{ff}input_linear.weight"), Some(e as u64), false)?;
            let rows = all.rows;
            let down = Linear::load_part(source, &format!("{ff}output_linear.weight"), Some(e as u64), false)?;
            experts.push(Expert { gate: Some(all.select_rows(&[(0, rows / 2)])), up: all.select_rows(&[(rows / 2, rows / 2)]), down });
        }
    } else {
        for e in 0..count {
            experts.push(load_dense(source, names, &format!("{ff}experts.{e}."), s)?.ok_or_else(|| Error::new(format!("{ff}: expert {e} not found")))?);
        }
    }
    let shared = match names.module(&ff, &["shared_expert", "shared_experts", "shared_mlp"]) {
        Some(sh) => load_dense(source, names, &format!("{sh}."), s)?,
        None => None,
    };
    let shared_gate = match names.find(&ff, &["shared_expert_gate"]) {
        Some(g) => Some(linear(source, &g)?),
        None => None,
    };
    let sigmoid = matches!(s.model_type.as_str(), "deepseek_v3" | "lfm2_moe" | "glm4_moe" | "kimi_k2" | "dots1") || c.get("scoring_func").and_then(Json::as_str) == Some("sigmoid");
    let n_group = int(c, &["n_group"]).unwrap_or(1).max(1);
    let topk_group = int(c, &["topk_group"]).unwrap_or(1).max(1);
    let routed_scale = float(c, &["routed_scaling_factor"]).unwrap_or(1.0) as f32;
    let routing = if sigmoid {
        Routing::Sigmoid {
            renormalize: flag(c, "norm_topk_prob").unwrap_or(true),
            scale: routed_scale,
            groups: n_group,
            groups_kept: topk_group,
        }
    } else if n_group > 1 || (s.model_type == "deepseek_v2" && routed_scale != 1.0) {
        Routing::GroupSoftmax {
            renormalize: flag(c, "norm_topk_prob").unwrap_or(false),
            scale: routed_scale,
            groups: n_group,
            groups_kept: topk_group,
        }
    } else {
        match s.model_type.as_str() {
            "gpt_oss" | "granitemoe" | "granitemoeshared" => Routing::TopKSoftmax,
            "mixtral" | "phimoe" => Routing::SoftmaxTopK { renormalize: true },
            // Qwen 3.5 always rescales the chosen experts' weights to sum to one.
            t if t.starts_with("qwen3_5") => Routing::SoftmaxTopK { renormalize: true },
            _ => Routing::SoftmaxTopK { renormalize: flag(c, "norm_topk_prob").unwrap_or(false) },
        }
    };
    let bias_name = [format!("{ff}expert_bias"), format!("{router_name}.e_score_correction_bias"), format!("{ff}gate.e_score_correction_bias")].into_iter().find(|n| names.has(n));
    let selection_bias = match bias_name {
        Some(n) => Some(vector(source, &n)?),
        None => None,
    };
    Ok(FeedForward::Moe(Moe { router, experts, top_k, routing, selection_bias, shared, shared_gate, clamped_glu }))
}

fn add_scaled(h: &mut [f32], x: &[f32], scale: f32) {
    for (a, b) in h.iter_mut().zip(x) {
        *a += b * scale;
    }
}

impl Expert {
    fn forward(&self, x: &[f32], tokens: usize, act: Activation, clamped: Option<(f32, f32)>) -> Vec<f32> {
        let up = self.up.forward(x, tokens);
        let inner: Vec<f32> = match (&self.gate, clamped) {
            (Some(gate), Some((alpha, limit))) => {
                let g = gate.forward(x, tokens);
                g.iter()
                    .zip(&up)
                    .map(|(&g, &u)| {
                        let g = g.min(limit);
                        let u = u.clamp(-limit, limit);
                        (u + 1.0) * (g / (1.0 + (-g * alpha).exp()))
                    })
                    .collect()
            }
            (Some(gate), None) => {
                let g = gate.forward(x, tokens);
                g.iter().zip(&up).map(|(&g, &u)| act.apply(g) * u).collect()
            }
            (None, _) => up.iter().map(|&u| act.apply(u)).collect(),
        };
        self.down.forward(&inner, tokens)
    }

    /// The same as `forward` (no clamping), adding `add` (neuron, amount) to the intermediate
    /// neurons and keeping the `k` strongest per token.
    fn forward_capture(&self, x: &[f32], tokens: usize, act: Activation, add: &[(usize, f32)], k: usize, layer: usize) -> (Vec<f32>, Option<NeuronTop>) {
        let up = self.up.forward(x, tokens);
        let gate = self.gate.as_ref().map(|g| g.forward(x, tokens));
        let mut inner: Vec<f32> = match &gate {
            Some(g) => g.iter().zip(&up).map(|(&g, &u)| act.apply(g) * u).collect(),
            None => up.iter().map(|&u| act.apply(u)).collect(),
        };
        let w = self.up.rows;
        for &(n, v) in add {
            if n < w {
                for t in 0..tokens {
                    inner[t * w + n] += v;
                }
            }
        }
        let top = (k > 0 && w > 0).then(|| {
            let k = k.min(w);
            let mut nt = NeuronTop { layer, width: w, k, ..Default::default() };
            let mut order: Vec<u32> = Vec::with_capacity(w);
            for t in 0..tokens {
                let row = &inner[t * w..(t + 1) * w];
                order.clear();
                order.extend(0..w as u32);
                order.select_nth_unstable_by(k - 1, |a, b| row[*b as usize].abs().total_cmp(&row[*a as usize].abs()));
                let best = &mut order[..k];
                best.sort_by(|a, b| row[*b as usize].abs().total_cmp(&row[*a as usize].abs()));
                for &i in best.iter() {
                    let i = i as usize;
                    nt.index.push(i as u32);
                    nt.act.push(row[i]);
                    nt.up.push(up[t * w + i]);
                    nt.gate.push(gate.as_ref().map_or(0.0, |g| g[t * w + i]));
                }
            }
            if tokens > 0 {
                nt.field = inner[(tokens - 1) * w..tokens * w].to_vec();
            }
            nt
        });
        (self.down.forward(&inner, tokens), top)
    }
}

impl Moe {
    fn forward(&self, x: &[f32], tokens: usize, width: usize, act: Activation, forbidden: &[usize]) -> (Vec<f32>, Vec<f32>) {
        let n = self.experts.len();
        let logits = self.router.forward(x, tokens);
        let mut out = vec![0f32; tokens * width];
        let mut probabilities = vec![0f32; tokens * n];
        let mut assigned: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
        for t in 0..tokens {
            let mut l: Vec<f32> = logits[t * n..(t + 1) * n].to_vec();
            for &f in forbidden {
                if f < n {
                    l[f] = f32::NEG_INFINITY;
                }
            }
            let mut all = l.clone();
            let mut choice = l.clone();
            if let Routing::Sigmoid { groups, groups_kept, .. } = self.routing {
                all = l.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
                choice = all.iter().enumerate().map(|(e, &v)| v + self.selection_bias.as_ref().map_or(0.0, |b| b[e])).collect();
                for &f in forbidden {
                    if f < n {
                        all[f] = 0.0;
                        choice[f] = f32::NEG_INFINITY;
                    }
                }
                if groups > 1 && n >= groups {
                    // DeepSeek V3: keep the groups whose two best experts score highest.
                    let size = n / groups;
                    let mut group_scores: Vec<(usize, f32)> = (0..groups)
                        .map(|g| {
                            let mut v: Vec<f32> = choice[g * size..(g + 1) * size].to_vec();
                            v.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                            (g, v.iter().take(2).sum())
                        })
                        .collect();
                    group_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    for &(g, _) in group_scores.iter().skip(groups_kept) {
                        choice[g * size..(g + 1) * size].fill(f32::NEG_INFINITY);
                    }
                }
            } else if let Routing::GroupSoftmax { groups, groups_kept, .. } = self.routing {
                // DeepSeek V2 group-limited-greedy: softmax over experts, score each group by max prob.
                softmax(&mut all);
                choice = all.clone();
                for &f in forbidden {
                    if f < n {
                        all[f] = 0.0;
                        choice[f] = f32::NEG_INFINITY;
                    }
                }
                if groups > 1 && n >= groups {
                    let size = n / groups;
                    let mut group_scores: Vec<(usize, f32)> = (0..groups)
                        .map(|g| {
                            let best = choice[g * size..(g + 1) * size].iter().copied().fold(f32::NEG_INFINITY, f32::max);
                            (g, best)
                        })
                        .collect();
                    group_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    for &(g, _) in group_scores.iter().skip(groups_kept) {
                        choice[g * size..(g + 1) * size].fill(f32::NEG_INFINITY);
                    }
                }
            } else {
                softmax(&mut all);
            }
            probabilities[t * n..(t + 1) * n].copy_from_slice(&all);
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| choice[b].partial_cmp(&choice[a]).unwrap_or(std::cmp::Ordering::Equal));
            let chosen = &order[..self.top_k.min(n)];
            let weights: Vec<f32> = match self.routing {
                Routing::Sigmoid { renormalize, scale, .. } | Routing::GroupSoftmax { renormalize, scale, .. } => {
                    let w: Vec<f32> = chosen.iter().map(|&e| all[e]).collect();
                    let sum: f32 = w.iter().sum::<f32>() + 1e-20;
                    w.iter().map(|v| if renormalize { v / sum } else { *v } * scale).collect()
                }
                Routing::SoftmaxTopK { renormalize } => {
                    let w: Vec<f32> = chosen.iter().map(|&e| all[e]).collect();
                    let sum: f32 = w.iter().sum();
                    if renormalize && sum > 0.0 {
                        w.iter().map(|v| v / sum).collect()
                    } else {
                        w
                    }
                }
                Routing::TopKSoftmax => {
                    let mut w: Vec<f32> = chosen.iter().map(|&e| l[e]).collect();
                    softmax(&mut w);
                    w
                }
            };
            for (&e, &w) in chosen.iter().zip(&weights) {
                if w > 0.0 {
                    assigned[e].push((t, w));
                }
            }
        }
        for (e, list) in assigned.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let gathered: Vec<f32> = list.iter().flat_map(|&(t, _)| x[t * width..(t + 1) * width].iter().copied()).collect();
            let y = self.experts[e].forward(&gathered, list.len(), act, self.clamped_glu);
            for (k, &(t, w)) in list.iter().enumerate() {
                add_scaled(&mut out[t * width..(t + 1) * width], &y[k * width..(k + 1) * width], w);
            }
        }
        if let Some(shared) = &self.shared {
            let y = shared.forward(x, tokens, act, None);
            let gate = self.shared_gate.as_ref().map(|g| g.forward(x, tokens));
            for t in 0..tokens {
                let w = gate.as_ref().map_or(1.0, |g| 1.0 / (1.0 + (-g[t]).exp()));
                add_scaled(&mut out[t * width..(t + 1) * width], &y[t * width..(t + 1) * width], w);
            }
        }
        (out, probabilities)
    }
}

impl GemmaExperts {
    /// The dense output (already computed) plus the experts' output, each with its own norm.
    /// The router reads the block's input (the residual stream before the feed-forward norm).
    fn forward(&self, dense: &[f32], residual: &[f32], tokens: usize, width: usize, act: Activation, forbidden: &[usize]) -> (Vec<f32>, Vec<f32>) {
        let n = self.experts.len();
        let mut out = dense.to_vec();
        self.post_dense.apply(&mut out, width);
        let plain = Norm { kind: NormKind::Rms, weight: None, bias: None, offset: false, eps: self.pre_norm.eps };
        let mut routed = residual.to_vec();
        plain.apply(&mut routed, width);
        let root = 1.0 / (width as f32).sqrt();
        for row in routed.chunks_mut(width) {
            for (v, s) in row.iter_mut().zip(&self.router_scale) {
                *v *= s * root;
            }
        }
        let logits = self.router.forward(&routed, tokens);
        let mut inputs = residual.to_vec();
        self.pre_norm.apply(&mut inputs, width);
        let mut probabilities = vec![0f32; tokens * n];
        let mut assigned: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
        for t in 0..tokens {
            let mut p: Vec<f32> = logits[t * n..(t + 1) * n].to_vec();
            for &f in forbidden {
                if f < n {
                    p[f] = f32::NEG_INFINITY;
                }
            }
            softmax(&mut p);
            probabilities[t * n..(t + 1) * n].copy_from_slice(&p);
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap_or(std::cmp::Ordering::Equal));
            let chosen = &order[..self.top_k.min(n)];
            let sum: f32 = chosen.iter().map(|&e| p[e]).sum();
            let inv_sum = if sum > 0.0 && sum.is_finite() { 1.0 / sum } else { 0.0 };
            for &e in chosen {
                assigned[e].push((t, p[e] * inv_sum * self.expert_scale[e]));
            }
        }
        let mut experts = vec![0f32; tokens * width];
        for (e, list) in assigned.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let gathered: Vec<f32> = list.iter().flat_map(|&(t, _)| inputs[t * width..(t + 1) * width].iter().copied()).collect();
            let y = self.experts[e].forward(&gathered, list.len(), act, None);
            for (k, &(t, w)) in list.iter().enumerate() {
                add_scaled(&mut experts[t * width..(t + 1) * width], &y[k * width..(k + 1) * width], w);
            }
        }
        self.post_experts.apply(&mut experts, width);
        add_scaled(&mut out, &experts, 1.0);
        (out, probabilities)
    }
}

struct SharedOut(*mut f32);
unsafe impl Sync for SharedOut {}

thread_local! {
    static ATTN_SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

impl Attention {
    /// Queries, keys and values of latent attention, with the rotary part already applied.
    fn latent_projection(&self, l: &Latent, x: &[f32], tokens: usize, start: usize, total: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (nh, qk, vd, r) = (self.heads, l.nope + l.rope_dims, self.v_dim, l.rope_dims);
        let mut q = match (&l.q, &l.q_a) {
            (Some(q), _) => q.forward(x, tokens),
            (None, Some((a, n, b))) => {
                let mut mid = a.forward(x, tokens);
                n.apply(&mut mid, a.rows);
                b.forward(&mid, tokens)
            }
            _ => unreachable!(),
        };
        let compressed = l.kv_a.forward(x, tokens);
        let width = l.rank + r;
        let mut latent = Vec::with_capacity(tokens * l.rank);
        let mut k_rot = Vec::with_capacity(tokens * r);
        for t in 0..tokens {
            latent.extend_from_slice(&compressed[t * width..t * width + l.rank]);
            k_rot.extend_from_slice(&compressed[t * width + l.rank..(t + 1) * width]);
        }
        l.kv_norm.apply(&mut latent, l.rank);
        let kv = l.kv_b.forward(&latent, tokens);
        let rope = self.rope.as_ref().expect("latent attention has rotary positions");
        let mut k = vec![0f32; tokens * nh * qk];
        let mut v = vec![0f32; tokens * nh * vd];
        for t in 0..tokens {
            let rot = &mut k_rot[t * r..(t + 1) * r];
            rope.apply(rot, 1, r, start + t, total);
            for h in 0..nh {
                let qs = &mut q[(t * nh + h) * qk..(t * nh + h + 1) * qk];
                rope.apply(&mut qs[l.nope..], 1, r, start + t, total);
                let src = &kv[(t * nh + h) * (l.nope + vd)..(t * nh + h + 1) * (l.nope + vd)];
                let kd = &mut k[(t * nh + h) * qk..(t * nh + h + 1) * qk];
                kd[..l.nope].copy_from_slice(&src[..l.nope]);
                kd[l.nope..].copy_from_slice(rot);
                v[(t * nh + h) * vd..(t * nh + h + 1) * vd].copy_from_slice(&src[l.nope..]);
            }
        }
        (q, k, v)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &[f32],
        tokens: usize,
        start: usize,
        keys: &mut Vec<f32>,
        values: &mut Vec<f32>,
        mut kv_f16: Option<(&mut Vec<u16>, &mut Vec<u16>)>,
        kv_start: &mut usize,
        rope_len: &mut usize,
        can_evict: bool,
        record: bool,
        total_hint: usize,
        mpos: &[[usize; 3]],
        prefix: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let (nh, nk, hd, vd) = (self.heads, self.kv_heads, self.head_dim, self.v_dim);
        if tokens == 0 || nh == 0 || nk == 0 || hd == 0 || vd == 0 || nh < nk || !nh.is_multiple_of(nk) {
            return (vec![0f32; tokens * nh * vd], Vec::new());
        }
        // Keep KV-cache RoPE phase consistent when LongRoPE or Dynamic NTK transitions across `original`.
        if self.share_from.is_none() && self.latent.is_none() && start > 0 {
            if let Some(rope) = &self.rope {
                if (rope.long_inv_freq.is_some() || rope.dynamic.is_some()) && *rope_len > 0 && *rope_len != total_hint {
                    let old_inv = rope.inv_freq_for(*rope_len);
                    let new_inv = rope.inv_freq_for(total_hint);
                    if *old_inv != *new_inv {
                        if let Some((ref mut kf16, _)) = kv_f16 {
                            let mut tmp: Vec<f32> = kf16.iter().map(|&h| f16_to_f32(h)).collect();
                            rope.rerotate_cache(&mut tmp, nk, hd, *kv_start, &old_inv, &new_inv);
                            for (dst, &src) in kf16.iter_mut().zip(&tmp) {
                                *dst = f32_to_f16(src);
                            }
                        } else {
                            rope.rerotate_cache(keys, nk, hd, *kv_start, &old_inv, &new_inv);
                        }
                    }
                }
            }
        }
        let (mut q, mut k, mut v) = match &self.latent {
            Some(l) => self.latent_projection(l, x, tokens, start, total_hint),
            None if self.share_from.is_some() => (self.q.forward(x, tokens), Vec::new(), Vec::new()),
            None => {
                let k = self.k.forward(x, tokens);
                let v = if self.v_is_k { k.clone() } else { self.v.forward(x, tokens) };
                (self.q.forward(x, tokens), k, v)
            }
        };
        if let Some(e) = self.v_norm {
            if !v.is_empty() {
                let plain = Norm { kind: crate::ops::NormKind::Rms, weight: None, bias: None, offset: false, eps: e };
                plain.apply(&mut v, vd);
            }
        }
        if let Some(c) = self.clip {
            for t in [&mut q, &mut k, &mut v] {
                t.iter_mut().for_each(|x| *x = x.clamp(-c, c));
            }
        }
        if let Some(qn) = &self.q_norm {
            qn.apply(&mut q, if self.qk_norm_per_head { hd } else { nh * hd });
        }
        if let Some(kn) = &self.k_norm {
            if !k.is_empty() {
                kn.apply(&mut k, if self.qk_norm_per_head { hd } else { nk * hd });
            }
        }
        if let (Some(rope), None, true) = (&self.rope, &self.latent, mpos.len() == tokens) {
            for i in 0..tokens {
                rope.apply_3d(&mut q[i * nh * hd..(i + 1) * nh * hd], nh, hd, mpos[i]);
                if !k.is_empty() {
                    rope.apply_3d(&mut k[i * nk * hd..(i + 1) * nk * hd], nk, hd, mpos[i]);
                }
            }
        } else if let (Some(rope), None) = (&self.rope, &self.latent) {
            for i in 0..tokens {
                rope.apply(&mut q[i * nh * hd..(i + 1) * nh * hd], nh, hd, start + i, total_hint);
                if !k.is_empty() {
                    rope.apply(&mut k[i * nk * hd..(i + 1) * nk * hd], nk, hd, start + i, total_hint);
                }
            }
        }
        if self.share_from.is_none() {
            if let Some((ref mut kf16, ref mut vf16)) = kv_f16 {
                kf16.extend(k.iter().map(|&x| f32_to_f16(x)));
                vf16.extend(v.iter().map(|&x| f32_to_f16(x)));
            } else {
                keys.extend_from_slice(&k);
                values.extend_from_slice(&v);
            }
            *rope_len = total_hint;
        }
        let kv_base = *kv_start;
        let total = start + tokens;
        let group = nh / nk;
        let mut out = vec![0f32; tokens * nh * vd];
        // Cap recorded attention probabilities at 256 MiB (64M f32s) to prevent OOM on long contexts.
        let probs_len = if record {
            nh.checked_mul(tokens).and_then(|v| v.checked_mul(total)).filter(|&n| n <= 64 * 1024 * 1024).unwrap_or(0)
        } else {
            0
        };
        let record = record && probs_len > 0;
        let mut probs = if record { vec![0f32; probs_len] } else { Vec::new() };
        let (out_ptr, probs_ptr) = (SharedOut(out.as_mut_ptr()), SharedOut(probs.as_mut_ptr()));
        {
            let (keys_ref, values_ref, q_ref) = (&*keys, &*values, &q);
            let kv16_ref = kv_f16.as_ref().map(|(k16, v16)| (k16.as_slice(), v16.as_slice()));
            crate::pool::run(nh * tokens, |task| {
                let (out_ptr, probs_ptr) = (&out_ptr, &probs_ptr);
                let (head, i) = (task / tokens, task % tokens);
                let kv = head / group;
                let pos = start + i;
                let qv = &q_ref[(i * nh + head) * hd..(i * nh + head + 1) * hd];
                let first = self.window.map_or(kv_base, |w| (pos + 1).saturating_sub(w).max(kv_base));
                // Prefix-LM: a prefix token also sees the later prefix tokens.
                let seen = if pos < prefix { prefix.min(total) } else { pos + 1 };
                ATTN_SCRATCH.with(|cell| {
                    let mut guard = cell.borrow_mut();
                    let (scores, o) = &mut *guard;
                    let span = seen.saturating_sub(first);
                    scores.clear();
                    scores.resize(span, f32::NEG_INFINITY);
                    for off in 0..span {
                        let j = first + off;
                        let lj = j - kv_base;
                        let raw_dot = match kv16_ref {
                            Some((k16, _)) => dot_f32_f16(qv, &k16[(lj * nk + kv) * hd..(lj * nk + kv + 1) * hd]),
                            None => crate::linear::dot_f32(qv, &keys_ref[(lj * nk + kv) * hd..(lj * nk + kv + 1) * hd]),
                        };
                        let mut dot: f32 = raw_dot * self.scale;
                        if let Some(cap) = self.softcap.filter(|&c| c.is_finite() && c > 0.0) {
                            dot = (dot / cap).tanh() * cap;
                        }
                        if let Some(slopes) = &self.alibi {
                            if let Some(&slope) = slopes.get(head) {
                                dot += alibi_bias(slope, pos, j);
                            }
                        }
                        scores[off] = dot;
                    }
                    match self.sinks.as_deref().and_then(|s| s.get(head).copied()) {
                        Some(sink) => {
                            let max = scores.iter().copied().filter(|v| v.is_finite()).fold(if sink.is_finite() { sink } else { f32::NEG_INFINITY }, f32::max);
                            if max.is_finite() {
                                let mut sum = if sink.is_finite() { (sink - max).exp() } else { 0.0 };
                                for s in scores.iter_mut() {
                                    *s = if s.is_finite() { (*s - max).exp() } else { 0.0 };
                                    sum += *s;
                                }
                                if sum > 0.0 && sum.is_finite() {
                                    scores.iter_mut().for_each(|s| *s /= sum);
                                } else {
                                    scores.fill(0.0);
                                }
                            } else {
                                scores.fill(0.0);
                            }
                        }
                        None => softmax(scores),
                    }
                    o.clear();
                    o.resize(vd, 0.0);
                    for (off, &p) in scores.iter().enumerate() {
                        if p == 0.0 {
                            continue;
                        }
                        let lj = (first + off) - kv_base;
                        match kv16_ref {
                            Some((_, v16)) => {
                                let vvec = &v16[(lj * nk + kv) * vd..(lj * nk + kv + 1) * vd];
                                for (a, &b) in o.iter_mut().zip(vvec) {
                                    *a += p * f16_to_f32(b);
                                }
                            }
                            None => {
                                let vvec = &values_ref[(lj * nk + kv) * vd..(lj * nk + kv + 1) * vd];
                                for (a, b) in o.iter_mut().zip(vvec) {
                                    *a += p * b;
                                }
                            }
                        }
                    }
                    // Every task writes its own head and token: no two tasks touch the same place.
                    unsafe {
                        std::ptr::copy_nonoverlapping(o.as_ptr(), out_ptr.0.add((i * nh + head) * vd), vd);
                        if record {
                            std::ptr::copy_nonoverlapping(scores.as_ptr(), probs_ptr.0.add(head * tokens * total + i * total + first), span);
                        }
                    }
                    if scores.capacity() > 65_536 {
                        scores.clear();
                        scores.shrink_to_fit();
                    }
                });
            });
        }
        // Sliding-window KV eviction is deferred until after the layer loop commits in `Model::run`
        // so that mid-pass cancellation (`CacheGuard::drop`) can never leave `kv_start` rolled back
        // while `keys`/`values` were already drained.
        let _ = can_evict;
        (out, probs)
    }
}

impl Model {
    pub fn layers(&self) -> usize {
        self.blocks.len()
    }

    pub fn new_cache(&self) -> Cache {
        let use_f16 = std::env::var("MODELDIVE_KV_F16")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"));
        self.new_cache_with_f16(use_f16)
    }

    /// Create an explicit FP32 KV cache (ignoring `MODELDIVE_KV_F16`, used by strict precision checks).
    pub fn new_cache_f32(&self) -> Cache {
        self.new_cache_with_f16(false)
    }

    fn new_cache_with_f16(&self, use_f16: bool) -> Cache {
        let n = self.blocks.len();
        Cache {
            keys: vec![Vec::new(); n],
            values: vec![Vec::new(); n],
            keys_f16: if use_f16 { vec![Vec::new(); n] } else { Vec::new() },
            values_f16: if use_f16 { vec![Vec::new(); n] } else { Vec::new() },
            use_f16,
            len: 0,
            extra: vec![Vec::new(); n],
            kv_start: vec![0; n],
            rope_len: vec![0; n],
        }
    }

    /// Run `ids` through the model and compute logits for EVERY token (`[ids.len(), vocab]`).
    pub fn forward(&self, ids: &[u32], cache: &mut Cache, controls: &Controls, record: Record, trace: &mut Trace) -> Result<Vec<f32>> {
        self.forward_inner(ids, cache, controls, record, trace, false)
    }

    /// Run `ids` through the model and compute logits ONLY for the last token (`[1, vocab]`).
    /// Eliminates O(T × vocab) `lm_head` matmul and GB-scale logit buffers during prompt prefill.
    pub fn forward_last(&self, ids: &[u32], cache: &mut Cache, controls: &Controls, record: Record, trace: &mut Trace) -> Result<Vec<f32>> {
        self.forward_inner(ids, cache, controls, record, trace, true)
    }

    fn forward_inner(&self, ids: &[u32], cache: &mut Cache, controls: &Controls, record: Record, trace: &mut Trace, last_only: bool) -> Result<Vec<f32>> {
        let (t, d) = (ids.len(), self.hidden);
        if t == 0 {
            return Ok(Vec::new());
        }
        let clock = std::time::Instant::now();
        trace.times = Times { tokens: t, layers: Vec::with_capacity(self.blocks.len()), ..Default::default() };
        let start = cache.len;
        let total_hint = start.checked_add(t).ok_or_else(|| Error::new("Sequence length overflow"))?;
        if self.max_positions > 0 && total_hint > self.max_positions {
            return Err(Error::new(format!("Sequence length {total_hint} exceeds the model's context window of {}", self.max_positions)));
        }
        let mut h = vec![0f32; t * d];
        for (i, &id) in ids.iter().enumerate() {
            if id as usize >= self.embed.rows {
                return Err(Error::new(format!("Token {id} is outside the embedding table")));
            }
            self.embed.row(id as usize, &mut h[i * d..(i + 1) * d]);
        }
        for p in controls.projections.iter().filter(|p| p.embed && p.dir.len() == d) {
            p.apply(&mut h);
        }
        for (pos, row) in &controls.inputs {
            if *pos >= start && *pos < start + t && row.len() == d {
                h[(pos - start) * d..(pos - start + 1) * d].copy_from_slice(row);
            }
        }
        if self.embed_scale != 1.0 {
            h.iter_mut().for_each(|v| *v *= self.embed_scale);
        }
        if let Some((table, offset)) = &self.positions {
            if table.rows > 0 {
                let mut row = vec![0f32; d];
                for i in 0..t {
                    table.row((start + i + offset).min(table.rows - 1), &mut row);
                    add_scaled(&mut h[i * d..(i + 1) * d], &row, 1.0);
                }
            }
        }
        if let Some(n) = &self.embed_norm {
            n.apply(&mut h, d);
        }
        // Gemma 4: a small input per token for every layer, from its own table and from the embedding.
        let layer_inputs: Option<Vec<f32>> = self.per_layer.as_ref().map(|p| {
            let (layers, w) = (self.blocks.len(), p.width);
            let mut context = p.projection.forward(&h, t);
            let scale = 1.0 / (d as f32).sqrt();
            context.iter_mut().for_each(|v| *v *= scale);
            p.norm.apply(&mut context, w);
            let mut identity = vec![0f32; layers * w];
            let id_scale = (w as f32).sqrt();
            for (i, &id) in ids.iter().enumerate() {
                if p.embed.rows > 0 {
                    p.embed.row((id as usize).min(p.embed.rows - 1), &mut identity);
                }
                for k in 0..layers * w {
                    context[i * layers * w + k] = (context[i * layers * w + k] + identity[k] * id_scale) * std::f32::consts::FRAC_1_SQRT_2;
                }
            }
            context
        });
        if record.states {
            trace.states.push(h.clone());
        }
        // M-RoPE positions for this call (empty: the ordinary rotary path).
        let mpos: Vec<[usize; 3]> = if controls.positions_3d.is_empty() && controls.position_shift == 0 {
            Vec::new()
        } else {
            (start..start + t)
                .map(|p| match controls.positions_3d.iter().find(|(at, _)| *at == p) {
                    Some((_, v)) => *v,
                    None => [(p as i64 + controls.position_shift).max(0) as usize; 3],
                })
                .collect()
        };
        let layers = self.blocks.len();
        let use_f16 = cache.is_f16();
        for v in [&mut cache.keys, &mut cache.values, &mut cache.extra] {
            if v.len() < layers {
                v.resize(layers, Vec::new());
            }
        }
        if use_f16 {
            for v in [&mut cache.keys_f16, &mut cache.values_f16] {
                if v.len() < layers {
                    v.resize(layers, Vec::new());
                }
            }
        }
        if cache.kv_start.len() < layers {
            cache.kv_start.resize(layers, 0);
        }
        if cache.rope_len.len() < layers {
            cache.rope_len.resize(layers, 0);
        }
        // Layers whose KV cache is shared by a later layer must not evict before the sharer reads.
        let mut shared_sources = vec![false; layers];
        for b in &self.blocks {
            if let Some(src) = b.attention.share_from {
                if src < layers {
                    shared_sources[src] = true;
                }
            }
        }
        let tracing = record.states || record.attention || record.routing || record.parts || record.memory;
        // Roll back KV-cache / recurrent state on early cancellation (`stop::check()?`), error, or panic.
        struct CacheGuard<'a> {
            cache: &'a mut Cache,
            key_lens: Vec<usize>,
            val_lens: Vec<usize>,
            key16_lens: Vec<usize>,
            val16_lens: Vec<usize>,
            kv_starts: Vec<usize>,
            rope_lens: Vec<usize>,
            saved_recur: Vec<(usize, Vec<f32>, Vec<f32>, Vec<f32>)>,
            recur_indices: Vec<usize>,
            committed: bool,
        }
        impl Drop for CacheGuard<'_> {
            fn drop(&mut self) {
                if !self.committed {
                    for (i, (&kl, &vl)) in self.key_lens.iter().zip(&self.val_lens).enumerate() {
                        if let Some(k) = self.cache.keys.get_mut(i) {
                            k.truncate(kl);
                        }
                        if let Some(v) = self.cache.values.get_mut(i) {
                            v.truncate(vl);
                        }
                    }
                    for (i, (&kl, &vl)) in self.key16_lens.iter().zip(&self.val16_lens).enumerate() {
                        if let Some(k) = self.cache.keys_f16.get_mut(i) {
                            k.truncate(kl);
                        }
                        if let Some(v) = self.cache.values_f16.get_mut(i) {
                            v.truncate(vl);
                        }
                    }
                    self.cache.kv_start = self.kv_starts.clone();
                    self.cache.rope_len = self.rope_lens.clone();
                    if !self.saved_recur.is_empty() {
                        for (i, k, v, e) in self.saved_recur.drain(..) {
                            if let Some(slot) = self.cache.keys.get_mut(i) {
                                *slot = k;
                            }
                            if let Some(slot) = self.cache.values.get_mut(i) {
                                *slot = v;
                            }
                            if let Some(slot) = self.cache.extra.get_mut(i) {
                                *slot = e;
                            }
                        }
                    } else if !self.recur_indices.is_empty() {
                        // Mid-pass cancel without a recurrent snapshot leaves layers out of sync;
                        // reset the cache cleanly rather than silently corrupting future tokens.
                        for &i in &self.recur_indices {
                            if let Some(slot) = self.cache.keys.get_mut(i) {
                                slot.clear();
                            }
                            if let Some(slot) = self.cache.values.get_mut(i) {
                                slot.clear();
                            }
                            if let Some(slot) = self.cache.extra.get_mut(i) {
                                slot.clear();
                            }
                        }
                        self.cache.len = 0;
                    }
                }
            }
        }
        let key_lens: Vec<usize> = cache.keys.iter().map(Vec::len).collect();
        let val_lens: Vec<usize> = cache.values.iter().map(Vec::len).collect();
        let key16_lens: Vec<usize> = cache.keys_f16.iter().map(Vec::len).collect();
        let val16_lens: Vec<usize> = cache.values_f16.iter().map(Vec::len).collect();
        let kv_starts = cache.kv_start.clone();
        let rope_lens = cache.rope_len.clone();
        let recur_indices: Vec<usize> = self
            .blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| b.mamba.is_some() || b.recur.is_some() || b.delta.is_some() || b.conv.is_some() || matches!(b.feed_forward, FeedForward::ChannelMix(_)))
            .map(|(i, _)| i)
            .collect();
        // Skip expensive per-token deep clones of multi-MB recurrent states when tracing is off.
        let saved_recur: Vec<(usize, Vec<f32>, Vec<f32>, Vec<f32>)> = if tracing {
            recur_indices.iter().map(|&i| (i, cache.keys[i].clone(), cache.values[i].clone(), cache.extra[i].clone())).collect()
        } else {
            Vec::new()
        };
        let mut guard = CacheGuard { cache, key_lens, val_lens, key16_lens, val16_lens, kv_starts, rope_lens, saved_recur, recur_indices, committed: false };
        // RWKV 7: the first layer's values, mixed into every later layer's.
        let mut v_first: Vec<f32> = Vec::new();
        trace.times.embed = clock.elapsed().as_secs_f64();
        for (li, block) in self.blocks.iter().enumerate() {
            crate::stop::check()?;
            let layer_start = std::time::Instant::now();
            let a = &block.attention;
            let mut x = h.clone();
            if let Some(n) = &block.attn_norm {
                n.apply(&mut x, d);
            }
            let source_layer = a.share_from.unwrap_or(li);
            let (mut mixed, probs) = match (&block.conv, &block.delta) {
                _ if block.mamba.is_some() || block.recur.is_some() => {
                    let (keys, values) = (&mut guard.cache.keys[li], &mut guard.cache.values[li]);
                    let (out, memory) = match (&block.mamba, &block.recur) {
                        (Some(m), _) => m.forward(&x, t, keys, values, record.memory),
                        (None, Some(r)) => r.forward(&x, t, keys, values, &mut v_first, record.memory),
                        _ => (vec![0f32; t * d], None),
                    };
                    if let Some(mut m) = memory {
                        m.layer = li;
                        trace.memory.push(m);
                    }
                    (out, Vec::new())
                }
                (Some(conv), _) => (conv.forward(&x, t, d, &mut guard.cache.keys[li]), Vec::new()),
                (None, Some(dn)) => {
                    let (keys, values) = (&mut guard.cache.keys[li], &mut guard.cache.values[li]);
                    (dn.forward(&x, t, keys, values), Vec::new())
                }
                (None, None) => {
                    let can_evict = !tracing && !shared_sources[source_layer];
                    let (keys, values) = (&mut guard.cache.keys[source_layer], &mut guard.cache.values[source_layer]);
                    let kv_f16 = if use_f16 {
                        Some((&mut guard.cache.keys_f16[source_layer], &mut guard.cache.values_f16[source_layer]))
                    } else {
                        None
                    };
                    let kv_start = &mut guard.cache.kv_start[source_layer];
                    let rope_len = &mut guard.cache.rope_len[source_layer];
                    a.forward(&x, t, start, keys, values, kv_f16, kv_start, rope_len, can_evict, record.attention, total_hint, &mpos, controls.bidirectional)
                }
            };
            if record.attention {
                trace.attention.push(probs);
            }
            let hd = a.v_dim;
            for &(layer, head) in &controls.silenced_heads {
                if layer != li || head >= a.heads {
                    continue;
                }
                let usual = controls.usual_heads.as_ref().and_then(|u| u.get(li));
                for i in 0..t {
                    let slot = &mut mixed[(i * a.heads + head) * hd..(i * a.heads + head + 1) * hd];
                    match usual {
                        Some(u) if u.len() >= (head + 1) * hd => slot.copy_from_slice(&u[head * hd..(head + 1) * hd]),
                        _ => slot.fill(0.0),
                    }
                }
            }
            for &(layer, head, scale) in &controls.head_scales {
                if layer != li || head >= a.heads {
                    continue;
                }
                for i in 0..t {
                    mixed[(i * a.heads + head) * hd..(i * a.heads + head + 1) * hd].iter_mut().for_each(|v| *v *= scale);
                }
            }
            if record.parts {
                trace.mixed.push(mixed.clone());
            }
            if let Some(gate) = &a.output_gate {
                let g = gate.forward(&x, t);
                for (m, gv) in mixed.iter_mut().zip(&g) {
                    *m *= 1.0 / (1.0 + (-gv).exp());
                }
            }
            let mut attn = if block.attention_free() { std::mem::take(&mut mixed) } else { a.o.forward(&mixed, t) };
            if controls.silenced_attention.contains(&li) {
                fill_usual(&mut attn, controls.usual_attention.as_ref().and_then(|u| u.get(li)), d);
            }
            for p in controls.projections.iter().filter(|p| !p.skip_attention && p.layers.contains(&li) && p.dir.len() == d) {
                p.apply(&mut attn);
            }
            if let Some(n) = &block.post_attn_norm {
                n.apply(&mut attn, d);
            }
            if record.parts {
                let recorded = if self.residual_scale == 1.0 { attn.clone() } else { attn.iter().map(|v| v * self.residual_scale).collect() };
                trace.attention_out.push(recorded);
            }
            let mixer_s = layer_start.elapsed().as_secs_f64();
            let mut y = if block.parallel {
                match &block.ff_norm {
                    Some(n) => {
                        let mut y = h.clone();
                        n.apply(&mut y, d);
                        y
                    }
                    None => x.clone(),
                }
            } else {
                add_scaled(&mut h, &attn, self.residual_scale);
                let mut y = h.clone();
                if let Some(n) = &block.ff_norm {
                    n.apply(&mut y, d);
                }
                y
            };
            let forbidden: Vec<usize> = controls.forbidden_experts.iter().filter(|(l, _)| *l == li).map(|(_, e)| *e).collect();
            let mut ff = match &block.feed_forward {
                FeedForward::Dense(e) if block.gemma_experts.is_none() && (controls.capture_neurons > 0 || controls.neuron_add.iter().any(|x| x.0 == li)) => {
                    let add: Vec<(usize, f32)> = controls.neuron_add.iter().filter(|x| x.0 == li).map(|x| (x.1, x.2)).collect();
                    let (out, top) = e.forward_capture(&y, t, self.activation, &add, controls.capture_neurons, li);
                    if let Some(top) = top {
                        trace.neurons.push(top);
                    }
                    if record.routing {
                        trace.routing.push(Vec::new());
                    }
                    out
                }
                FeedForward::Dense(e) => {
                    let dense = e.forward(&y, t, self.activation, None);
                    match &block.gemma_experts {
                        None => {
                            if record.routing {
                                trace.routing.push(Vec::new());
                            }
                            dense
                        }
                        Some(g) => {
                            let (out, p) = g.forward(&dense, &h, t, d, self.activation, &forbidden);
                            if record.routing {
                                trace.routing.push(p);
                            }
                            out
                        }
                    }
                }
                FeedForward::ChannelMix(cm) => {
                    if record.routing {
                        trace.routing.push(Vec::new());
                    }
                    cm.forward(&y, t, &mut guard.cache.extra[li])
                }
                FeedForward::Nothing => {
                    if record.routing {
                        trace.routing.push(Vec::new());
                    }
                    vec![0f32; t * d]
                }
                FeedForward::Moe(m) => {
                    let (out, p) = m.forward(&y, t, d, self.activation, &forbidden);
                    if record.routing {
                        trace.routing.push(p);
                    }
                    out
                }
            };
            y.clear();
            let ff_s = layer_start.elapsed().as_secs_f64() - mixer_s;
            if controls.silenced_feed_forward.contains(&li) {
                fill_usual(&mut ff, controls.usual_feed_forward.as_ref().and_then(|u| u.get(li)), d);
            }
            for p in controls.projections.iter().filter(|p| !p.skip_feed_forward && p.layers.contains(&li) && p.dir.len() == d) {
                p.apply(&mut ff);
            }
            if let Some(n) = &block.post_ff_norm {
                n.apply(&mut ff, d);
            }
            if record.parts {
                let recorded = if self.residual_scale == 1.0 { ff.clone() } else { ff.iter().map(|v| v * self.residual_scale).collect() };
                trace.feed_forward_out.push(recorded);
            }
            if block.parallel {
                add_scaled(&mut h, &attn, self.residual_scale);
            }
            add_scaled(&mut h, &ff, self.residual_scale);
            if let (Some(pl), Some(inputs)) = (&block.per_layer, &layer_inputs) {
                let w = pl.gate.rows;
                let layers = self.blocks.len();
                let mut g = pl.gate.forward(&h, t);
                for i in 0..t {
                    for k in 0..w {
                        g[i * w + k] = self.activation.apply(g[i * w + k]) * inputs[(i * layers + li) * w + k];
                    }
                }
                let mut back = pl.projection.forward(&g, t);
                pl.norm.apply(&mut back, d);
                add_scaled(&mut h, &back, 1.0);
            }
            if block.layer_scalar != 1.0 {
                h.iter_mut().for_each(|v| *v *= block.layer_scalar);
                if record.parts {
                    if let Some(last_a) = trace.attention_out.last_mut() {
                        last_a.iter_mut().for_each(|v| *v *= block.layer_scalar);
                    }
                    if let Some(last_f) = trace.feed_forward_out.last_mut() {
                        last_f.iter_mut().for_each(|v| *v *= block.layer_scalar);
                    }
                }
            }
            if let Some((at, direction)) = &controls.steer {
                if *at == li && direction.len() == d {
                    for row in h.chunks_mut(d) {
                        add_scaled(row, direction, 1.0);
                    }
                }
            }
            for (at, direction, strength) in &controls.steering {
                if *at == li && direction.len() == d {
                    for row in h.chunks_mut(d) {
                        add_scaled(row, direction, *strength);
                    }
                }
            }
            for (at, position, vector) in &controls.patches {
                if *at == li && *position >= start && *position < start + t && vector.len() == d {
                    let i = position - start;
                    h[i * d..(i + 1) * d].copy_from_slice(vector);
                }
            }
            if record.states {
                trace.states.push(h.clone());
            }
            let all = layer_start.elapsed().as_secs_f64();
            trace.times.layers.push([mixer_s, ff_s, (all - mixer_s - ff_s).max(0.0)]);
        }
        guard.cache.len += t;
        guard.committed = true;
        let final_len = guard.cache.len;
        // Now that the pass is committed, evict sliding-window KV entries older than `window`.
        if !tracing && controls.bidirectional == 0 {
            for (li, block) in self.blocks.iter().enumerate() {
                let a = &block.attention;
                if block.mamba.is_none() && block.recur.is_none() && block.conv.is_none() && block.delta.is_none() && a.share_from.is_none() && !shared_sources[li] {
                    if let Some(w) = a.window {
                        let keep_from = final_len.saturating_sub(w);
                        if keep_from > guard.cache.kv_start[li] {
                            let drop_n = keep_from - guard.cache.kv_start[li];
                            if use_f16 {
                                let k_drop = (drop_n * a.kv_heads * a.head_dim).min(guard.cache.keys_f16[li].len());
                                let v_drop = (drop_n * a.kv_heads * a.v_dim).min(guard.cache.values_f16[li].len());
                                guard.cache.keys_f16[li].drain(..k_drop);
                                guard.cache.values_f16[li].drain(..v_drop);
                            } else {
                                let k_drop = (drop_n * a.kv_heads * a.head_dim).min(guard.cache.keys[li].len());
                                let v_drop = (drop_n * a.kv_heads * a.v_dim).min(guard.cache.values[li].len());
                                guard.cache.keys[li].drain(..k_drop);
                                guard.cache.values[li].drain(..v_drop);
                            }
                            guard.cache.kv_start[li] = keep_from;
                        }
                    }
                }
            }
        }
        drop(guard);
        trace.positions = final_len;
        let head_start = std::time::Instant::now();
        let logits = if last_only {
            self.logits(&h[(t - 1) * d..t * d], 1)
        } else {
            self.logits(&h, t)
        };
        trace.times.head = head_start.elapsed().as_secs_f64();
        trace.times.total = clock.elapsed().as_secs_f64();
        Ok(logits)
    }

    pub fn final_norm(&self, h: &[f32]) -> Vec<f32> {
        let mut x = h.to_vec();
        if let Some(n) = &self.final_norm {
            n.apply(&mut x, self.hidden);
        }
        x
    }

    pub fn logits(&self, h: &[f32], tokens: usize) -> Vec<f32> {
        self.unembed(&self.final_norm(h), tokens)
    }

    pub fn unembed(&self, x: &[f32], tokens: usize) -> Vec<f32> {
        let mut logits = match &self.head {
            Some(head) => head.forward(x, tokens),
            None => self.embed.forward(x, tokens),
        };
        if self.logit_scale != 1.0 {
            logits.iter_mut().for_each(|v| *v *= self.logit_scale);
        }
        if let Some(cap) = self.final_softcap.filter(|&c| c.is_finite() && c > 0.0) {
            logits.iter_mut().for_each(|v| *v = (*v / cap).tanh() * cap);
        }
        logits
    }

    pub fn heads(&self) -> usize {
        self.blocks.first().map_or(0, |b| b.attention.heads)
    }

    pub fn describe(&self) -> Json {
        obj! {
            "model_type" => self.model_type.clone(), "layers" => self.blocks.len(), "hidden" => self.hidden, "heads" => self.heads(),
            "vocab" => self.vocab, "bytes_in_memory" => self.bytes, "experts" => self.experts, "experts_per_token" => self.experts_per_token,
        }
    }
}

fn fill_usual(x: &mut [f32], usual: Option<&Vec<f32>>, width: usize) {
    match usual {
        Some(u) if width > 0 && u.len() == width => {
            for row in x.chunks_exact_mut(width) {
                row.copy_from_slice(u);
            }
        }
        _ => x.fill(0.0),
    }
}

pub fn softmax_vec(logits: &[f32]) -> Vec<f32> {
    let mut p = logits.to_vec();
    softmax(&mut p);
    p
}

/// ALiBi's bias for query position `pos` and key `j`: −m·(pos − j), the paper's form and
/// llama.cpp's (its mask holds −|p₀ − p₁| and soft_max_ext scales it by the slope). HF Bloom adds
/// m·j instead, which differs only by −m·pos per row and so is equal after a plain softmax, but
/// not when a learned sink logit joins the normalisation: there the row shift changes how much
/// mass the sink takes. Using the distance keeps both cases right (and the bias small).
pub fn alibi_bias(slope: f32, pos: usize, j: usize) -> f32 {
    -slope * (pos as f32 - j as f32)
}

#[cfg(test)]
mod kv_f16_tests {
    use super::*;

    #[test]
    fn f16_round_trip_and_attention_parity() {
        for &x in &[0.0f32, -0.0, 1.0, -1.0, 0.5, std::f32::consts::PI, -42.25, 1e-4, 65504.0] {
            let y = f16_to_f32(f32_to_f16(x));
            let tol = x.abs() * 1e-3 + 1e-4;
            assert!((x - y).abs() <= tol, "f16 round-trip {x} -> {y}");
        }
        let d = 8;
        let eye = |n: usize| -> Linear {
            let mut w = vec![0.0f32; n * n];
            for i in 0..n {
                w[i * n + i] = 1.0;
            }
            Linear::from_f32(n, n, w)
        };
        let attn = Attention {
            q: eye(d), k: eye(d), v: eye(d), o: eye(d),
            heads: 2, kv_heads: 2, head_dim: 4, v_dim: 4,
            q_norm: None, k_norm: None, qk_norm_per_head: true,
            rope: None, alibi: None, window: None, softcap: None,
            scale: 0.5, sinks: None, clip: None, latent: None,
            v_norm: None, v_is_k: false, share_from: None, output_gate: None,
        };
        let x: Vec<f32> = (0..4 * d).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let (mut k32, mut v32) = (Vec::new(), Vec::new());
        let (mut ks32, mut rl32) = (0, 0);
        let (o32, _) = attn.forward(&x, 4, 0, &mut k32, &mut v32, None, &mut ks32, &mut rl32, false, false, 4, &[], 0);

        let (mut k_empty, mut v_empty) = (Vec::new(), Vec::new());
        let (mut k16, mut v16) = (Vec::new(), Vec::new());
        let (mut ks16, mut rl16) = (0, 0);
        let (o16, _) = attn.forward(&x, 4, 0, &mut k_empty, &mut v_empty, Some((&mut k16, &mut v16)), &mut ks16, &mut rl16, false, false, 4, &[], 0);

        assert!(k_empty.is_empty() && v_empty.is_empty());
        assert_eq!(k16.len() * 2, k32.len() * 2); // half the bytes of f32
        let max_err = o32.iter().zip(&o16).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err <= 2e-3, "FP16 KV attention max err {max_err}");
    }

    #[test]
    fn small_values_keep_their_size_in_half_precision() {
        // Below 2^-14 a half has no exponent bits left: 5e-5 is 839 steps of 2^-24.
        assert_eq!(f32_to_f16(5e-5), 839);
        assert_eq!(f32_to_f16(-5e-5), 0x8000 | 839);
        assert_eq!(f32_to_f16(2f32.powi(-24)), 1);
        assert_eq!(f32_to_f16(2f32.powi(-14)), 0x0400);
        // Every finite half comes back as itself.
        for h in (0..=u16::MAX).filter(|h| h & 0x7c00 != 0x7c00) {
            assert_eq!(f32_to_f16(crate::weights::f16::f16_value(h)), h, "{h:#06x}");
        }
    }
}
