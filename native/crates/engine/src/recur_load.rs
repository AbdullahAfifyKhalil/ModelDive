//! Loading RWKV checkpoints (v4, v5.2, v6, v7) into the engine's `Model`, from the original
//! BlinkDL `.pth` layout or from transformers' `RwkvForCausalLM` (v4) layout. Everything is read
//! from tensor names and shapes; the configuration is not needed. Mamba and Mamba-2 load through
//! the general loader in `model.rs` (their blocks look like any other pre-norm block).

use std::collections::HashMap;

use modeldive_core::{bail, Error, Result, Source};

use crate::linear::{vector, Linear};
use crate::model::{Block, FeedForward, Model};
use crate::ops::{Activation, Norm, NormKind};
use crate::recur::{ChannelMix, Dense, Mixer, Rwkv4, Rwkv6, Rwkv7};

/// Whether a checkpoint is an RWKV model (either layout).
pub fn is_rwkv(source: &dyn Source) -> bool {
    source.tensors().iter().any(|t| {
        let n = t.name.as_str();
        (n.contains("blocks.0.att.") && (n.contains("time_") || n.ends_with("att.r_k") || n.ends_with("att.x_r"))) || n.starts_with("rwkv.blocks.0.attention.time_")
    })
}

/// transformers' v4 names → BlinkDL's.
fn canonical(name: &str) -> String {
    let n = name.strip_prefix("rwkv.").unwrap_or(name);
    let n = n.replace("embeddings.weight", "emb.weight");
    let swaps = [
        ("attention.time_mix_key", "att.time_mix_k"),
        ("attention.time_mix_value", "att.time_mix_v"),
        ("attention.time_mix_receptance", "att.time_mix_r"),
        ("feed_forward.time_mix_key", "ffn.time_mix_k"),
        ("feed_forward.time_mix_receptance", "ffn.time_mix_r"),
        ("attention.", "att."),
        ("feed_forward.", "ffn."),
        ("pre_ln", "ln0"),
    ];
    for (a, b) in swaps {
        if n.contains(a) {
            return n.replacen(a, b, 1);
        }
    }
    n
}

struct Names<'a> {
    source: &'a dyn Source,
    map: HashMap<String, String>,
}

impl Names<'_> {
    fn has(&self, n: &str) -> bool {
        self.map.contains_key(n)
    }

    fn real(&self, n: &str) -> Result<&str> {
        self.map.get(n).map(String::as_str).ok_or_else(|| Error::new(format!("This RWKV checkpoint has no tensor {n}.")))
    }

    fn vec(&self, n: &str, len: usize) -> Result<Vec<f32>> {
        let v = vector(self.source, self.real(n)?)?;
        if v.len() != len {
            bail!("{n} has {} values where {len} were expected.", v.len());
        }
        Ok(v)
    }

    fn shape(&self, n: &str) -> Result<Vec<usize>> {
        Ok(self.source.info(self.real(n)?)?.shape.iter().map(|&d| d as usize).filter(|&d| d != 1).collect())
    }

    /// A matrix stored `out × in`, checked against the expected sizes.
    fn linear(&self, n: &str, rows: usize, cols: usize) -> Result<Linear> {
        let l = Linear::load(self.source, self.real(n)?, None)?;
        if l.rows != rows || l.cols != cols {
            bail!("{n} is {} × {} where {rows} × {cols} was expected.", l.rows, l.cols);
        }
        Ok(l)
    }

    /// A small matrix stored `in × out`, split into `parts` along the first axis when stacked.
    fn dense(&self, n: &str, rows: usize) -> Result<Dense> {
        let w = vector(self.source, self.real(n)?)?;
        if rows == 0 || w.len() % rows != 0 {
            bail!("{n} does not have {rows} rows.");
        }
        Ok(Dense { rows, cols: w.len() / rows, w })
    }

    fn norm(&self, base: &str, width: usize) -> Result<Norm> {
        Ok(Norm { kind: NormKind::Layer, weight: Some(self.vec(&format!("{base}.weight"), width)?), bias: Some(self.vec(&format!("{base}.bias"), width)?), offset: false, eps: 1e-5 })
    }
}

/// The version from the tensors present: 4, 5 (5.2), 6 or 7.
fn version(names: &Names) -> Result<u32> {
    if names.has("blocks.0.att.r_k") {
        return Ok(7);
    }
    if names.has("blocks.0.att.time_maa_x") {
        return Ok(6);
    }
    if names.has("blocks.0.att.ln_x.weight") {
        if !names.has("blocks.0.att.time_faaaa") {
            bail!("This is an RWKV 5.0 or 5.1 checkpoint; ModelDive runs RWKV 4, 5.2, 6 and 7.");
        }
        return Ok(5);
    }
    Ok(4)
}

/// `1 − m`: v4 and v5 mix as x·m + shift·(1 − m), the engine as x + (shift − x)·m′.
fn flip(m: Vec<f32>) -> Vec<f32> {
    m.into_iter().map(|v| 1.0 - v).collect()
}

pub fn load_rwkv(source: &dyn Source, progress: &dyn Fn(f64, &str)) -> Result<Model> {
    let map: HashMap<String, String> = source.tensors().iter().map(|t| (canonical(&t.name), t.name.clone())).collect();
    let names = Names { source, map };
    let v = version(&names)?;
    let emb = Linear::load(source, names.real("emb.weight")?, None)?;
    let (vocab, c) = (emb.rows, emb.cols);
    if c == 0 || vocab == 0 {
        bail!("The embedding table is empty.");
    }
    let mut layers = 0;
    while names.has(&format!("blocks.{layers}.ln1.weight")) {
        layers += 1;
    }
    if layers == 0 {
        bail!("No RWKV blocks were found.");
    }
    let mut bytes = emb.bytes();
    let mut blocks = Vec::with_capacity(layers);
    for i in 0..layers {
        progress(i as f64 / layers as f64, &format!("Layer {} of {layers}", i + 1));
        let a = |n: &str| format!("blocks.{i}.att.{n}");
        let f = |n: &str| format!("blocks.{i}.ffn.{n}");
        let att_rows = names.shape(&a("key.weight"))?.first().copied().unwrap_or(c);
        let mixer = match v {
            4 => Mixer::Rwkv4(Rwkv4 {
                mix_k: flip(names.vec(&a("time_mix_k"), c)?),
                mix_v: flip(names.vec(&a("time_mix_v"), c)?),
                mix_r: flip(names.vec(&a("time_mix_r"), c)?),
                decay: names.vec(&a("time_decay"), att_rows)?.into_iter().map(|d| -d.exp()).collect(),
                first: names.vec(&a("time_first"), att_rows)?,
                key: names.linear(&a("key.weight"), att_rows, c)?,
                value: names.linear(&a("value.weight"), att_rows, c)?,
                receptance: names.linear(&a("receptance.weight"), att_rows, c)?,
                output: names.linear(&a("output.weight"), c, att_rows)?,
            }),
            5 | 6 => {
                let heads = names.shape(&a("time_faaaa"))?.first().copied().unwrap_or(0);
                if heads == 0 || c % heads != 0 {
                    bail!("RWKV {v}: time_faaaa does not give a head count that divides {c}.");
                }
                let (mix, maa, decay_mix, decay) = if v == 5 {
                    let mix = ["time_mix_k", "time_mix_v", "time_mix_r", "time_mix_g"].iter().map(|n| names.vec(&a(n), c).map(flip)).collect::<Result<Vec<_>>>()?;
                    let decay = names.vec(&a("time_decay"), c)?.into_iter().map(|d| (-d.exp()).exp()).collect();
                    (mix, None, None, decay)
                } else {
                    let mix = ["time_maa_x", "time_maa_w", "time_maa_k", "time_maa_v", "time_maa_r", "time_maa_g"].iter().map(|n| names.vec(&a(n), c)).collect::<Result<Vec<_>>>()?;
                    let w1 = names.dense(&a("time_maa_w1"), c)?;
                    if w1.cols % 5 != 0 {
                        bail!("RWKV 6: time_maa_w1 is not five mixers wide.");
                    }
                    let dm = w1.cols / 5;
                    let w2all = names.dense(&a("time_maa_w2"), 5 * dm)?;
                    if w2all.cols != c {
                        bail!("RWKV 6: time_maa_w2 does not end in the model width.");
                    }
                    let w2 = (0..5).map(|k| Dense { rows: dm, cols: c, w: w2all.w[k * dm * c..(k + 1) * dm * c].to_vec() }).collect();
                    let d1 = names.dense(&a("time_decay_w1"), c)?;
                    let d2 = names.dense(&a("time_decay_w2"), d1.cols)?;
                    if d2.cols != c {
                        bail!("RWKV 6: time_decay_w2 does not end in the model width.");
                    }
                    (mix, Some((w1, w2)), Some((d1, d2)), names.vec(&a("time_decay"), c)?)
                };
                Mixer::Rwkv6(Rwkv6 {
                    heads,
                    mix,
                    maa,
                    decay_mix,
                    decay,
                    first: names.vec(&a("time_faaaa"), c)?,
                    key: names.linear(&a("key.weight"), c, c)?,
                    value: names.linear(&a("value.weight"), c, c)?,
                    receptance: names.linear(&a("receptance.weight"), c, c)?,
                    gate: names.linear(&a("gate.weight"), c, c)?,
                    output: names.linear(&a("output.weight"), c, c)?,
                    ln_w: names.vec(&a("ln_x.weight"), c)?,
                    ln_b: names.vec(&a("ln_x.bias"), c)?,
                    eps: 64e-5,
                })
            }
            _ => {
                let heads = names.shape(&a("r_k"))?.first().copied().unwrap_or(0);
                if heads == 0 || c % heads != 0 {
                    bail!("RWKV 7: r_k does not give a head count that divides {c}.");
                }
                let pair = |x: &str, y: &str| -> Result<(Dense, Dense)> {
                    let d1 = names.dense(&a(x), c)?;
                    let d2 = names.dense(&a(y), d1.cols)?;
                    if d2.cols != c {
                        bail!("RWKV 7: {y} does not end in the model width.");
                    }
                    Ok((d1, d2))
                };
                let (w1, w2) = pair("w1", "w2")?;
                let (a1, a2) = pair("a1", "a2")?;
                let (g1, g2) = pair("g1", "g2")?;
                let v1 = if i > 0 { Some(pair("v1", "v2")?) } else { None };
                Mixer::Rwkv7(Rwkv7 {
                    heads,
                    layer: i,
                    mix: ["x_r", "x_w", "x_k", "x_v", "x_a", "x_g"].iter().map(|n| names.vec(&a(n), c)).collect::<Result<Vec<_>>>()?,
                    w0: names.vec(&a("w0"), c)?,
                    w1,
                    w2,
                    a0: names.vec(&a("a0"), c)?,
                    a1,
                    a2,
                    v0: if i > 0 { names.vec(&a("v0"), c)? } else { vec![0.0; c] },
                    v1,
                    g1,
                    g2,
                    k_k: names.vec(&a("k_k"), c)?,
                    k_a: names.vec(&a("k_a"), c)?,
                    r_k: names.vec(&a("r_k"), c)?,
                    key: names.linear(&a("key.weight"), c, c)?,
                    value: names.linear(&a("value.weight"), c, c)?,
                    receptance: names.linear(&a("receptance.weight"), c, c)?,
                    output: names.linear(&a("output.weight"), c, c)?,
                    ln_w: names.vec(&a("ln_x.weight"), c)?,
                    ln_b: names.vec(&a("ln_x.bias"), c)?,
                    eps: 64e-5,
                })
            }
        };
        let hidden_ff = names.shape(&f("key.weight"))?.first().copied().unwrap_or(0);
        let (mix_k, mix_r) = match v {
            4 | 5 => (flip(names.vec(&f("time_mix_k"), c)?), Some(flip(names.vec(&f("time_mix_r"), c)?))),
            6 => (names.vec(&f("time_maa_k"), c)?, Some(names.vec(&f("time_maa_r"), c)?)),
            _ => (names.vec(&f("x_k"), c)?, None),
        };
        let ffn = ChannelMix {
            mix_k,
            receptance: if mix_r.is_some() { Some(names.linear(&f("receptance.weight"), c, c)?) } else { None },
            mix_r,
            key: names.linear(&f("key.weight"), hidden_ff, c)?,
            value: names.linear(&f("value.weight"), c, hidden_ff)?,
        };
        bytes += [&ffn.key, &ffn.value].iter().map(|l| l.bytes()).sum::<usize>() + ffn.receptance.as_ref().map_or(0, Linear::bytes);
        bytes += match &mixer {
            Mixer::Rwkv4(m) => m.key.bytes() * 4,
            Mixer::Rwkv6(m) => m.key.bytes() * 5,
            Mixer::Rwkv7(m) => m.key.bytes() * 4,
            Mixer::Mamba2(m) => m.in_proj.bytes() + m.out_proj.bytes(),
        };
        let mut block = Block::recurrent(mixer, FeedForward::ChannelMix(ffn));
        block.attn_norm = Some(names.norm(&format!("blocks.{i}.ln1"), c)?);
        block.ff_norm = Some(names.norm(&format!("blocks.{i}.ln2"), c)?);
        blocks.push(block);
    }
    let head = Linear::load(source, names.real("head.weight")?, None)?;
    if head.cols != c {
        bail!("The output head does not match the model width.");
    }
    bytes += head.bytes();
    let model_type = match v {
        4 => "rwkv",
        5 => "rwkv5",
        6 => "rwkv6",
        _ => "rwkv7",
    };
    Ok(Model {
        per_layer: None,
        model_type: model_type.to_string(),
        hidden: c,
        vocab: head.rows,
        embed: emb,
        embed_scale: 1.0,
        embed_norm: Some(names.norm("blocks.0.ln0", c)?),
        positions: None,
        blocks,
        final_norm: Some(names.norm("ln_out", c)?),
        head: Some(head),
        activation: Activation::from_name("relu"),
        residual_scale: 1.0,
        logit_scale: 1.0,
        final_softcap: None,
        max_positions: 1 << 30,
        bytes,
        experts: 0,
        experts_per_token: 0,
    })
}
