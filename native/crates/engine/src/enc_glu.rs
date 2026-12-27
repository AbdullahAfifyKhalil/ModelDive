//! Post-norm encoders with a gated feed-forward: NomicBERT (`nomic_bert`: fused QKV, rotary
//! positions over a share of each head, SwiGLU `fc2(fc11(x) · silu(fc12(x)))`) and JinaBERT v2
//! (`bert` with `position_embedding_type: "alibi"`: separate Q/K/V, symmetric ALiBi, GeGLU /
//! ReGLU `wo(act(first half) · second half)` with its own LayerNorm). Both are
//! `h = LN₁(h + attn(h)); h = LN₂(h + mlp(h))`, as in the published modelling code.

use modeldive_core::{bail, Json, Result, Source};

use crate::enc_attn::{alibi_bias, attend};
use crate::linear::Linear;
use crate::nn;
use crate::ops::{Activation, Norm, Rope, RopeStyle};

#[derive(Clone, Copy)]
enum Gate {
    Act(Activation),
    /// NomicBERT `activation_function: "glu"` (F.glu: sigmoid on the gate).
    Sigmoid,
}

impl Gate {
    fn apply(self, x: f32) -> f32 {
        match self {
            Gate::Act(a) => a.apply(x),
            Gate::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        }
    }
}

enum Attn {
    Fused(Linear),
    Split(Linear, Linear, Linear),
}

struct Layer {
    attn: Attn,
    o: Linear,
    norm1: Norm,
    /// Multiplied by the activated gate.
    up: Linear,
    gate: Linear,
    down: Linear,
    norm2: Norm,
}

pub struct GluBody {
    layers: Vec<Layer>,
    gate: Gate,
    rope: Option<Rope>,
    alibi: Option<Vec<f32>>,
    heads: usize,
    head_dim: usize,
    pub nomic: bool,
}

fn has(s: &dyn Source, name: &str) -> bool {
    s.info(name).is_ok()
}

fn lin(s: &dyn Source, base: &str) -> Result<Linear> {
    let bias = format!("{base}.bias");
    Linear::load(s, &format!("{base}.weight"), has(s, &bias).then_some(bias.as_str()))
}

fn norm(s: &dyn Source, base: &str, eps: f32) -> Result<Norm> {
    nn::layer_norm(s, &format!("{base}.weight"), &format!("{base}.bias"), eps)
}

/// Split a `rows × cols` linear into its first `at` rows and the rest.
fn halves(l: Linear, at: usize) -> (Linear, Linear) {
    let rest = l.rows - at;
    (l.select_rows(&[(0, at)]), l.select_rows(&[(at, rest)]))
}

impl GluBody {
    pub fn nomic(s: &dyn Source, c: &Json, prefix: &str, hidden: usize, heads: usize, n_layers: usize, eps: f32) -> Result<GluBody> {
        if c.get("prenorm").and_then(Json::as_bool) == Some(true) || c.get("parallel_block").and_then(Json::as_bool) == Some(true) {
            bail!("Pre-norm or parallel-block NomicBERT is not supported (the published encoders are post-norm)");
        }
        if c.get("moe_every_n_layers").and_then(Json::as_i64).unwrap_or(0) > 0 || c.get("num_experts").and_then(Json::as_i64).unwrap_or(0) > 1 {
            bail!("NomicBERT mixture-of-experts layers are not supported");
        }
        let head_dim = hidden / heads.max(1);
        let fraction = c.get("rotary_emb_fraction").and_then(Json::as_f64).unwrap_or(0.0);
        if fraction <= 0.0 {
            bail!("NomicBERT without rotary positions is not supported");
        }
        let base = c.get("rotary_emb_base").and_then(Json::as_f64).unwrap_or(10000.0);
        let style = if c.get("rotary_emb_interleaved").and_then(Json::as_bool) == Some(true) { RopeStyle::Interleaved } else { RopeStyle::Half };
        let rope = Rope::new(head_dim, fraction, base, None, 8192, style).map_err(modeldive_core::Error::new)?;
        let gate = match c.get("activation_function").and_then(Json::as_str).unwrap_or("swiglu") {
            "swiglu" => Gate::Act(Activation::Silu),
            "geglu" => Gate::Act(Activation::Gelu),
            "glu" => Gate::Sigmoid,
            other => bail!("NomicBERT with a {other:?} feed-forward is not supported (SwiGLU, GeGLU and GLU are)"),
        };
        let mut layers = Vec::new();
        for l in 0..n_layers {
            let b = format!("{prefix}encoder.layers.{l}");
            layers.push(Layer {
                attn: Attn::Fused(lin(s, &format!("{b}.attn.Wqkv"))?),
                o: lin(s, &format!("{b}.attn.out_proj"))?,
                norm1: norm(s, &format!("{b}.norm1"), eps)?,
                up: lin(s, &format!("{b}.mlp.fc11"))?,
                gate: lin(s, &format!("{b}.mlp.fc12"))?,
                down: lin(s, &format!("{b}.mlp.fc2"))?,
                norm2: norm(s, &format!("{b}.norm2"), eps)?,
            });
        }
        Self::checked(GluBody { layers, gate, rope: Some(rope), alibi: None, heads, head_dim, nomic: true }, hidden)
    }

    pub fn jina(s: &dyn Source, c: &Json, prefix: &str, hidden: usize, heads: usize, n_layers: usize, eps: f32) -> Result<GluBody> {
        let gate = match c.get("feed_forward_type").and_then(Json::as_str).unwrap_or("geglu") {
            "geglu" => Gate::Act(Activation::Gelu),
            "reglu" => Gate::Act(Activation::Relu),
            other => bail!("JinaBERT with a {other:?} feed-forward is not supported (GeGLU and ReGLU are)"),
        };
        let inter = c.get("intermediate_size").and_then(Json::as_i64).unwrap_or(4 * hidden as i64) as usize;
        let mut layers = Vec::new();
        for l in 0..n_layers {
            let b = format!("{prefix}encoder.layer.{l}");
            if has(s, &format!("{b}.attention.self.layer_norm_q.weight")) {
                bail!("JinaBERT with query/key layer norms is not supported");
            }
            // One `gated_layers` matrix (first half gated), or llama.cpp's two halves.
            let (gate_l, up) = if has(s, &format!("{b}.mlp.gated_layers.weight")) {
                halves(lin(s, &format!("{b}.mlp.gated_layers"))?, inter)
            } else {
                (lin(s, &format!("{b}.mlp.gated_layers_w"))?, lin(s, &format!("{b}.mlp.gated_layers_v"))?)
            };
            layers.push(Layer {
                attn: Attn::Split(lin(s, &format!("{b}.attention.self.query"))?, lin(s, &format!("{b}.attention.self.key"))?, lin(s, &format!("{b}.attention.self.value"))?),
                o: lin(s, &format!("{b}.attention.output.dense"))?,
                norm1: norm(s, &format!("{b}.attention.output.LayerNorm"), eps)?,
                up,
                gate: gate_l,
                down: lin(s, &format!("{b}.mlp.wo"))?,
                norm2: norm(s, &format!("{b}.mlp.layernorm"), eps)?,
            });
        }
        let slopes = crate::ops::alibi_slopes(heads);
        Self::checked(GluBody { layers, gate, rope: None, alibi: Some(slopes), heads, head_dim: hidden / heads.max(1), nomic: false }, hidden)
    }

    fn checked(b: GluBody, hidden: usize) -> Result<GluBody> {
        for l in &b.layers {
            let qkv_ok = match &l.attn {
                Attn::Fused(w) => w.rows == 3 * hidden && w.cols == hidden,
                Attn::Split(q, k, v) => q.rows == hidden && k.rows == hidden && v.rows == hidden,
            };
            if !qkv_ok || l.up.rows != l.gate.rows || l.down.cols != l.up.rows {
                bail!("The attention or gated feed-forward weights do not match the hidden size {hidden}");
            }
        }
        Ok(b)
    }

    pub fn weight_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| {
                let a = match &l.attn {
                    Attn::Fused(w) => w.bytes(),
                    Attn::Split(q, k, v) => q.bytes() + k.bytes() + v.bytes(),
                };
                a + l.o.bytes() + l.up.bytes() + l.gate.bytes() + l.down.bytes()
            })
            .sum()
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub fn run(&self, mut h: Vec<f32>, n: usize, keep: bool, states: &mut Vec<Vec<f32>>, attention: &mut Vec<Vec<f32>>) -> Result<Vec<f32>> {
        let d = self.heads * self.head_dim;
        let bias = self.alibi.as_ref().map(|s| alibi_bias(s, n));
        for (at, l) in self.layers.iter().enumerate() {
            crate::stop::check()?;
            if crate::rely::skipped(at) {
                continue;
            }
            let (mut q, mut k, v) = match &l.attn {
                Attn::Split(q, k, v) => (q.forward(&h, n), k.forward(&h, n), v.forward(&h, n)),
                Attn::Fused(w) => {
                    let qkv = w.forward(&h, n);
                    let (mut q, mut k, mut v) = (vec![0f32; n * d], vec![0f32; n * d], vec![0f32; n * d]);
                    for t in 0..n {
                        let row = &qkv[t * 3 * d..(t + 1) * 3 * d];
                        q[t * d..(t + 1) * d].copy_from_slice(&row[..d]);
                        k[t * d..(t + 1) * d].copy_from_slice(&row[d..2 * d]);
                        v[t * d..(t + 1) * d].copy_from_slice(&row[2 * d..]);
                    }
                    (q, k, v)
                }
            };
            if let Some(rope) = &self.rope {
                for t in 0..n {
                    rope.apply(&mut q[t * d..(t + 1) * d], self.heads, self.head_dim, t, n);
                    rope.apply(&mut k[t * d..(t + 1) * d], self.heads, self.head_dim, t, n);
                }
            }
            let (mixed, probs) = attend(&q, &k, &v, n, self.heads, self.head_dim, (self.head_dim as f32).powf(-0.5), bias.as_deref(), None, keep);
            nn::add(&mut h, &l.o.forward(&mixed, n));
            l.norm1.apply(&mut h, d);
            let mut up = l.up.forward(&h, n);
            let gate = l.gate.forward(&h, n);
            up.iter_mut().zip(&gate).for_each(|(u, g)| *u *= self.gate.apply(*g));
            nn::add(&mut h, &l.down.forward(&up, n));
            l.norm2.apply(&mut h, d);
            crate::inner::layer(at, &mut h, d);
            if keep {
                states.push(h.clone());
                attention.push(probs);
            }
        }
        Ok(h)
    }
}

/// NomicBERT's task prefixes (the model card's), shown in Encode; empty for other encoders.
pub const NOMIC_PREFIXES: &[&str] = &["search_query: ", "search_document: ", "classification: ", "clustering: "];
