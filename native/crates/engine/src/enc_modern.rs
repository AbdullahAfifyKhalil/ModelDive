//! ModernBERT: pre-norm layers with rotary positions, fused QKV, a gated GELU feed-forward
//! (GeGLU), and attention that alternates between global layers and local ones that only see a
//! window of neighbours (each kind with its own RoPE base).

use modeldive_core::{bail, Json, Result, Source};

use crate::enc_attn::attend;
use crate::linear::Linear;
use crate::nn;
use crate::ops::{Activation, Norm, Rope, RopeStyle};

struct Layer {
    attn_norm: Option<Norm>,
    qkv: Linear,
    o: Linear,
    mlp_norm: Norm,
    wi: Linear,
    wo: Linear,
    /// Keys further than this from the query are not seen (local layers).
    window: Option<usize>,
    global: bool,
}

pub struct Modern {
    layers: Vec<Layer>,
    final_norm: Norm,
    global_rope: Rope,
    local_rope: Rope,
    act: Activation,
    heads: usize,
    head_dim: usize,
}

fn has(s: &dyn Source, name: &str) -> bool {
    s.info(name).is_ok()
}

fn norm(s: &dyn Source, base: &str, eps: f32) -> Result<Norm> {
    nn::layer_norm(s, &format!("{base}.weight"), &format!("{base}.bias"), eps)
}

fn lin(s: &dyn Source, base: &str) -> Result<Linear> {
    let bias = format!("{base}.bias");
    Linear::load(s, &format!("{base}.weight"), has(s, &bias).then_some(bias.as_str()))
}

/// The RoPE base of one kind of layer (`rope_parameters` per layer type, or the older keys).
fn theta(c: &Json, kind: &str, old: &str, default: f64) -> f64 {
    c.get("rope_parameters").and_then(|r| r.get(kind)).and_then(|r| r.get("rope_theta")).and_then(Json::as_f64).or_else(|| c.get(old).and_then(Json::as_f64)).unwrap_or(default)
}

impl Modern {
    pub fn load(s: &dyn Source, c: &Json, prefix: &str, hidden: usize, heads: usize, n_layers: usize, eps: f32) -> Result<Modern> {
        let p = |n: &str| format!("{prefix}{n}");
        let every = c.get("global_attn_every_n_layers").and_then(Json::as_i64).unwrap_or(3).max(1) as usize;
        let local = c.get("local_attention").and_then(Json::as_i64).unwrap_or(128).max(0) as usize;
        let half = c.get("sliding_window").and_then(Json::as_i64).map_or(local / 2, |v| v.max(0) as usize);
        let types: Vec<bool> = match c.get("layer_types").and_then(Json::as_array) {
            Some(t) => t.iter().map(|x| x.as_str() != Some("sliding_attention")).collect(),
            None => (0..n_layers).map(|l| l % every == 0).collect(),
        };
        let head_dim = hidden / heads.max(1);
        let max = c.get("max_position_embeddings").and_then(Json::as_i64).unwrap_or(8192) as usize;
        let rope = |t: f64| Rope::new(head_dim, 1.0, t, None, max, RopeStyle::Half).map_err(modeldive_core::Error::new);
        let mut layers = Vec::new();
        for l in 0..n_layers {
            let b = p(&format!("layers.{l}"));
            let global = types.get(l).copied().unwrap_or(l % every == 0);
            let attn_norm = if has(s, &format!("{b}.attn_norm.weight")) { Some(norm(s, &format!("{b}.attn_norm"), eps)?) } else { None };
            layers.push(Layer {
                attn_norm,
                qkv: lin(s, &format!("{b}.attn.Wqkv"))?,
                o: lin(s, &format!("{b}.attn.Wo"))?,
                mlp_norm: norm(s, &format!("{b}.mlp_norm"), eps)?,
                wi: lin(s, &format!("{b}.mlp.Wi"))?,
                wo: lin(s, &format!("{b}.mlp.Wo"))?,
                window: (!global).then_some(half),
                global,
            });
        }
        if layers.iter().any(|l| l.qkv.rows != 3 * hidden || l.wi.rows != 2 * l.wo.cols) {
            bail!("ModernBERT's fused attention or feed-forward weights do not match the hidden size");
        }
        Ok(Modern {
            layers,
            final_norm: norm(s, &p("final_norm"), eps)?,
            global_rope: rope(theta(c, "full_attention", "global_rope_theta", 160000.0))?,
            local_rope: rope(theta(c, "sliding_attention", "local_rope_theta", 10000.0))?,
            act: Activation::from_name(c.get("hidden_activation").and_then(Json::as_str).unwrap_or("gelu")),
            heads,
            head_dim,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.qkv.bytes() + l.o.bytes() + l.wi.bytes() + l.wo.bytes()).sum()
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub fn run(&self, mut h: Vec<f32>, n: usize, keep: bool, states: &mut Vec<Vec<f32>>, attention: &mut Vec<Vec<f32>>) -> Result<Vec<f32>> {
        let d = self.heads * self.head_dim;
        for (at, l) in self.layers.iter().enumerate() {
            crate::stop::check()?;
            if crate::rely::skipped(at) {
                continue;
            }
            let mut x = h.clone();
            if let Some(nm) = &l.attn_norm {
                nm.apply(&mut x, d);
            }
            let qkv = l.qkv.forward(&x, n);
            let (mut q, mut k, mut v) = (vec![0f32; n * d], vec![0f32; n * d], vec![0f32; n * d]);
            let rope = if l.global { &self.global_rope } else { &self.local_rope };
            for t in 0..n {
                let row = &qkv[t * 3 * d..(t + 1) * 3 * d];
                q[t * d..(t + 1) * d].copy_from_slice(&row[..d]);
                k[t * d..(t + 1) * d].copy_from_slice(&row[d..2 * d]);
                v[t * d..(t + 1) * d].copy_from_slice(&row[2 * d..]);
                rope.apply(&mut q[t * d..(t + 1) * d], self.heads, self.head_dim, t, n);
                rope.apply(&mut k[t * d..(t + 1) * d], self.heads, self.head_dim, t, n);
            }
            let (mixed, probs) = attend(&q, &k, &v, n, self.heads, self.head_dim, (self.head_dim as f32).powf(-0.5), None, l.window, keep);
            nn::add(&mut h, &l.o.forward(&mixed, n));
            let mut m = h.clone();
            l.mlp_norm.apply(&mut m, d);
            let wi = l.wi.forward(&m, n);
            let inter = l.wi.rows / 2;
            let mut gated = vec![0f32; n * inter];
            for t in 0..n {
                let row = &wi[t * 2 * inter..(t + 1) * 2 * inter];
                for i in 0..inter {
                    gated[t * inter + i] = self.act.apply(row[i]) * row[inter + i];
                }
            }
            nn::add(&mut h, &l.wo.forward(&gated, n));
            crate::inner::layer(at, &mut h, d);
            if keep {
                states.push(h.clone());
                attention.push(probs);
            }
        }
        self.final_norm.apply(&mut h, d);
        if keep {
            if let Some(last) = states.last_mut() {
                last.clone_from(&h);
            }
        }
        Ok(h)
    }
}
