//! A loaded language model (`model::Model`) on the training tape, split into pieces so callers
//! can (a) put a hook on every projection (LoRA adapters) and (b) run one block at a time
//! (activation checkpointing). Covers the attention + dense feed-forward family (`supported`).

use super::engine_grad::{act_of, norm_on, supported};
use super::tape::{Id, Tape};
use crate::linear::Linear;
use crate::model::{FeedForward, Model};

/// A projection inside a block, named as Hugging Face names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Role {
    Q,
    K,
    V,
    O,
    Gate,
    Up,
    Down,
}

pub const ROLES: [Role; 7] = [Role::Q, Role::K, Role::V, Role::O, Role::Gate, Role::Up, Role::Down];

impl Role {
    /// Module name inside a block (`self_attn.q_proj`, `mlp.down_proj`).
    pub fn module(self) -> &'static str {
        match self {
            Role::Q => "self_attn.q_proj",
            Role::K => "self_attn.k_proj",
            Role::V => "self_attn.v_proj",
            Role::O => "self_attn.o_proj",
            Role::Gate => "mlp.gate_proj",
            Role::Up => "mlp.up_proj",
            Role::Down => "mlp.down_proj",
        }
    }
    pub fn short(self) -> &'static str {
        &self.module()[self.module().find('.').unwrap() + 1..]
    }
    pub fn from_module(s: &str) -> Option<Role> {
        ROLES.into_iter().find(|r| r.module() == s || r.short() == s)
    }
}

/// The matrix for `role` in block `layer` (None when the block has no such projection).
pub fn linear_of(model: &Model, layer: usize, role: Role) -> Option<&Linear> {
    let b = model.blocks.get(layer)?;
    let a = &b.attention;
    let FeedForward::Dense(e) = &b.feed_forward else {
        return match role {
            Role::Q => Some(&a.q),
            Role::K => Some(&a.k),
            Role::V => Some(&a.v),
            Role::O => Some(&a.o),
            _ => None,
        };
    };
    Some(match role {
        Role::Q => &a.q,
        Role::K => &a.k,
        Role::V => &a.v,
        Role::O => &a.o,
        Role::Gate => e.gate.as_ref()?,
        Role::Up => &e.up,
        Role::Down => &e.down,
    })
}

/// A hook on every projection: (tape, layer, role, input, frozen matrix) → output.
pub type Hook<'h, 'a> = dyn FnMut(&mut Tape<'a>, usize, Role, Id, &'a Linear) -> Id + 'h;

/// The plain projection (no adapter).
pub fn plain<'a>(tape: &mut Tape<'a>, _: usize, _: Role, x: Id, w: &'a Linear) -> Id {
    tape.frozen(x, w)
}

/// Embedding rows of `ids` (`[T·D]`, before any embedding scale).
pub fn embed_rows(model: &Model, ids: &[u32]) -> Vec<f32> {
    let d = model.hidden;
    let mut rows = vec![0f32; ids.len() * d];
    for (i, &id) in ids.iter().enumerate() {
        model.embed.row(id as usize, &mut rows[i * d..(i + 1) * d]);
    }
    rows
}

/// Embedding scale, learned positions and embedding norm on `[T, D]` rows.
pub fn prelude<'a>(tape: &mut Tape<'a>, model: &'a Model, rows: Id, t: usize) -> Id {
    prelude_packed(tape, model, rows, t, None)
}

/// Embedding scale, learned positions (with optional per-document resets) and embedding norm.
pub fn prelude_packed<'a>(tape: &mut Tape<'a>, model: &'a Model, rows: Id, t: usize, positions: Option<&[usize]>) -> Id {
    let d = model.hidden;
    let mut h = if model.embed_scale != 1.0 { tape.scale(rows, model.embed_scale) } else { rows };
    if let Some((table, offset)) = &model.positions {
        let mut pos = vec![0f32; t * d];
        for i in 0..t {
            let p = positions.map_or(i, |ps| ps[i]);
            table.row((p + offset).min(table.rows - 1), &mut pos[i * d..(i + 1) * d]);
        }
        let p = tape.input(pos, &[t, d]);
        h = tape.add(h, p);
    }
    if let Some(n) = &model.embed_norm {
        h = norm_on(tape, h, n, d);
    }
    h
}

/// Block `layer` on the residual stream `h` (`[T, D]`). None when unsupported (sliding window
/// shorter than the sequence, a layer kind outside the family).
pub fn block<'a>(tape: &mut Tape<'a>, model: &'a Model, layer: usize, h: Id, t: usize, hook: &mut Hook<'_, 'a>) -> Option<Id> {
    block_packed(tape, model, layer, h, t, None, None, hook)
}

/// Block `layer` with optional packed-sequence `positions` (RoPE reset per document) and
/// `doc_ids` (block-diagonal causal attention mask).
#[allow(clippy::too_many_arguments)]
pub fn block_packed<'a>(
    tape: &mut Tape<'a>,
    model: &'a Model,
    layer: usize,
    h: Id,
    t: usize,
    positions: Option<&[usize]>,
    doc_ids: Option<&[u32]>,
    hook: &mut Hook<'_, 'a>,
) -> Option<Id> {
    let d = model.hidden;
    let act = act_of(model.activation)?;
    let block = &model.blocks[layer];
    let a = &block.attention;
    let mut h = h;
    let x = match &block.attn_norm {
        Some(n) => norm_on(tape, h, n, d),
        None => h,
    };
    let (nh, nk, hd) = (a.heads, a.kv_heads, a.head_dim);
    let mut q = hook(tape, layer, Role::Q, x, &a.q);
    let mut k = hook(tape, layer, Role::K, x, &a.k);
    let v = hook(tape, layer, Role::V, x, &a.v);
    if let Some(qn) = &a.q_norm {
        q = norm_on(tape, q, qn, if a.qk_norm_per_head { hd } else { nh * hd });
    }
    if let Some(kn) = &a.k_norm {
        k = norm_on(tape, k, kn, if a.qk_norm_per_head { hd } else { nk * hd });
    }
    let q3 = tape.reshape(q, &[1, t, nh * hd]);
    let k3 = tape.reshape(k, &[1, t, nk * hd]);
    let v3 = tape.reshape(v, &[1, t, nk * hd]);
    let max_span = positions.and_then(|ps| ps.iter().copied().max().map(|m| m + 1)).unwrap_or(t);
    let (q3, k3) = match &a.rope {
        Some(r) => {
            let inv = r.inv_freq_for(max_span);
            match positions {
                Some(ps) => (tape.rope_positions(q3, nh, r.dims, &inv, r.scaling, ps, r.style), tape.rope_positions(k3, nk, r.dims, &inv, r.scaling, ps, r.style)),
                None => (tape.rope(q3, nh, r.dims, &inv, r.scaling, 0, r.style), tape.rope(k3, nk, r.dims, &inv, r.scaling, 0, r.style)),
            }
        }
        None => (q3, k3),
    };
    if a.window.is_some_and(|w| w < max_span) {
        return None;
    }
    let mixed = tape.attention_packed(q3, k3, v3, nh, nk, true, Some(a.scale), doc_ids);
    let mixed = tape.reshape(mixed, &[t, nh * hd]);
    let mut attn = hook(tape, layer, Role::O, mixed, &a.o);
    if let Some(n) = &block.post_attn_norm {
        attn = norm_on(tape, attn, n, d);
    }
    let attn = if model.residual_scale != 1.0 { tape.scale(attn, model.residual_scale) } else { attn };
    let y = if block.parallel {
        match &block.ff_norm {
            Some(n) => norm_on(tape, h, n, d),
            None => x,
        }
    } else {
        h = tape.add(h, attn);
        match &block.ff_norm {
            Some(n) => norm_on(tape, h, n, d),
            None => h,
        }
    };
    let FeedForward::Dense(e) = &block.feed_forward else { return None };
    let up = hook(tape, layer, Role::Up, y, &e.up);
    let inner = match &e.gate {
        Some(g) => {
            let gv = hook(tape, layer, Role::Gate, y, g);
            let ga = tape.act(gv, act);
            tape.mul(ga, up)
        }
        None => tape.act(up, act),
    };
    let mut ff = hook(tape, layer, Role::Down, inner, &e.down);
    if let Some(n) = &block.post_ff_norm {
        ff = norm_on(tape, ff, n, d);
    }
    if block.parallel {
        h = tape.add(h, attn);
    }
    let ff = if model.residual_scale != 1.0 { tape.scale(ff, model.residual_scale) } else { ff };
    h = tape.add(h, ff);
    if block.layer_scalar != 1.0 {
        h = tape.scale(h, block.layer_scalar);
    }
    Some(h)
}

/// Final norm, head, logit scale and soft cap on `[T, D]` → logits `[T, V]`.
pub fn tail<'a>(tape: &mut Tape<'a>, model: &'a Model, h: Id) -> Id {
    let x = match &model.final_norm {
        Some(n) => norm_on(tape, h, n, model.hidden),
        None => h,
    };
    let mut logits = tape.frozen(x, model.head.as_ref().unwrap_or(&model.embed));
    if model.logit_scale != 1.0 {
        logits = tape.scale(logits, model.logit_scale);
    }
    if let Some(cap) = model.final_softcap {
        let s = tape.scale(logits, 1.0 / cap);
        let th = tape.tanh(s);
        logits = tape.scale(th, cap);
    }
    logits
}

/// Whole-sequence forward with a hook: logits `[T, V]`. None when unsupported.
pub fn forward_all<'a>(tape: &mut Tape<'a>, model: &'a Model, rows: Id, t: usize, hook: &mut Hook<'_, 'a>) -> Option<Id> {
    if !supported(model) {
        return None;
    }
    let mut h = prelude(tape, model, rows, t);
    for l in 0..model.blocks.len() {
        h = block(tape, model, l, h, t, hook)?;
    }
    Some(tail(tape, model, h))
}
