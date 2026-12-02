//! Exact gradients through a loaded language model (`model::Model`), with its weights borrowed
//! as frozen matrices on the tape. Used by interpretability (gradient × input, integrated
//! gradients) in place of finite differences. Covers the attention + dense feed-forward family
//! (Llama, Qwen2, Mistral, Gemma-style norms, GPT-style learned positions); other layer kinds
//! return `None` so callers fall back to finite differences.

use modeldive_core::Result;

use super::tape::{Act, Id, Tape};
use crate::model::{Block, FeedForward, Model};
use crate::ops::{Activation, Norm, NormKind};

/// Whether this model's forward pass is covered here.
pub fn supported(model: &Model) -> bool {
    model.per_layer.is_none()
        && model.blocks.iter().all(block_supported)
}

fn block_supported(b: &Block) -> bool {
    let a = &b.attention;
    b.per_layer.is_none()
        && b.gemma_experts.is_none()
        && b.conv.is_none()
        && b.delta.is_none()
        && b.mamba.is_none()
        && b.recur.is_none()
        && matches!(b.feed_forward, FeedForward::Dense(_))
        && a.latent.is_none()
        && a.alibi.is_none()
        && a.softcap.is_none()
        && a.sinks.is_none()
        && a.clip.is_none()
        && a.v_norm.is_none()
        && !a.v_is_k
        && a.share_from.is_none()
        && a.output_gate.is_none()
        && a.v_dim == a.head_dim
        && a.rope.as_ref().is_none_or(|r| r.sections.is_empty())
}

pub(crate) fn act_of(a: Activation) -> Option<Act> {
    Some(match a {
        Activation::Silu => Act::Silu,
        Activation::Gelu => Act::Gelu,
        Activation::GeluTanh => Act::GeluTanh,
        Activation::Relu => Act::Relu,
        Activation::Tanh => Act::Tanh,
        _ => return None,
    })
}

pub(crate) fn norm_on<'a>(tape: &mut Tape<'a>, x: Id, n: &Norm, width: usize) -> Id {
    let s = tape.shape(x).to_vec();
    let total = *s.last().unwrap();
    let xr = if width != total { tape.reshape(x, &[s[..s.len() - 1].iter().product::<usize>() * (total / width), width]) } else { x };
    let w = n.weight.as_ref().map(|w| tape.input(w.clone(), &[w.len()]));
    let b = n.bias.as_ref().map(|b| tape.input(b.clone(), &[b.len()]));
    let y = match n.kind {
        NormKind::Rms => {
            let y = tape.rms_norm(xr, w, n.eps, n.offset);
            match b {
                Some(b) => tape.add(y, b),
                None => y,
            }
        }
        NormKind::Layer => {
            if n.offset {
                let y = tape.layer_norm(xr, None, None, n.eps);
                let w1 = w.map(|w| tape.add_scalar(w, 1.0));
                let y = match w1 {
                    Some(w) => tape.mul(y, w),
                    None => y,
                };
                match b {
                    Some(b) => tape.add(y, b),
                    None => y,
                }
            } else {
                tape.layer_norm(xr, w, b, n.eps)
            }
        }
    };
    if width != total {
        tape.reshape(y, &s)
    } else {
        y
    }
}

/// Builds the forward pass on `tape` from input embedding rows (`[T, D]`, before any embedding
/// scale) and returns the logits of the last position (`[1, V]`).
pub fn forward_last<'a>(tape: &mut Tape<'a>, model: &'a Model, rows: Id, t: usize) -> Option<Id> {
    if !supported(model) {
        return None;
    }
    let mut h = super::llm::prelude(tape, model, rows, t);
    for l in 0..model.blocks.len() {
        h = super::llm::block(tape, model, l, h, t, &mut super::llm::plain)?;
    }
    let last = tape.slice(h, 0, t - 1, 1);
    Some(super::llm::tail(tape, model, last))
}

/// Gradient of `logit(a) − logit(b)` at the last position with respect to each input row,
/// at inputs `rows × alpha`; returns (metric, gradient rows `[T·D]`). None when unsupported.
pub fn contrast_grad(model: &Model, rows: &[f32], t: usize, a: u32, b: u32, alpha: f32) -> Result<Option<(f32, Vec<f32>)>> {
    let d = model.hidden;
    let mut tape = Tape::new();
    let x = tape.var(rows.iter().map(|v| v * alpha).collect(), &[t, d]);
    let Some(logits) = forward_last(&mut tape, model, x, t) else { return Ok(None) };
    let lv = tape.value(logits);
    let metric = lv[a as usize] - lv[b as usize];
    let mut seed = vec![0f32; lv.len()];
    seed[a as usize] += 1.0;
    seed[b as usize] -= 1.0;
    let mut g = tape.backward_with(logits, seed);
    Ok(Some((metric, g.take(x).unwrap_or_else(|| vec![0.0; t * d]))))
}

/// One backward pass for the logit of `token` at the last position: its value and its gradient
/// with respect to the residual stream after the embedding and after each layer
/// (`[layers + 1]` × `[T·D]`). Each state passes through a zero leaf so its gradient survives
/// the walk back (the tape keeps leaf gradients only). None when the model is not covered.
pub fn residual_grads(model: &Model, ids: &[u32], token: u32) -> Result<Option<(f32, Vec<Vec<f32>>)>> {
    let (t, d) = (ids.len(), model.hidden);
    if t == 0 || !supported(model) || token as usize >= model.vocab {
        return Ok(None);
    }
    let mut tape = Tape::new();
    let x = tape.input(super::llm::embed_rows(model, ids), &[t, d]);
    let mut taps = Vec::with_capacity(model.blocks.len() + 1);
    let mut h = super::llm::prelude(&mut tape, model, x, t);
    let zero = tape.var(vec![0f32; t * d], &[t, d]);
    h = tape.add(h, zero);
    taps.push(zero);
    for l in 0..model.blocks.len() {
        crate::stop::check()?;
        let Some(next) = super::llm::block(&mut tape, model, l, h, t, &mut super::llm::plain) else { return Ok(None) };
        let zero = tape.var(vec![0f32; t * d], &[t, d]);
        h = tape.add(next, zero);
        taps.push(zero);
    }
    let last = tape.slice(h, 0, t - 1, 1);
    let logits = super::llm::tail(&mut tape, model, last);
    let lv = tape.value(logits);
    let value = lv[token as usize];
    let mut seed = vec![0f32; lv.len()];
    seed[token as usize] = 1.0;
    let mut g = tape.backward_with(logits, seed);
    Ok(Some((value, taps.into_iter().map(|z| g.take(z).unwrap_or_else(|| vec![0.0; t * d])).collect())))
}
