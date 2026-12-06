//! Live's conveyor style, for recurrent language models (Mamba, RWKV).
//!
//! A transformer looks back at every earlier token; these models cannot. Each token rides in on
//! the belt at the bottom and updates one persistent state lane per layer, on the right. Behind
//! each lane the tokens already read fade as that layer forgets them: a cell's brightness is
//! ½^(age / half-life), the layer's median half-life at the current token. No look-back arcs.

use modeldive_engine::inspect::LayerMemory;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{Font, Ui};

use crate::lang::tr;

const INK: u32 = 0xe9e7e0;
const MUTED: u32 = 0x7b7a74;
const ACCENTS: [u32; 6] = [0xf08a4b, 0x2fd0b0, 0x5aa0ff, 0xe0558a, 0xf2d14b, 0x9b7cf0];

fn c(v: u32) -> Color {
    modeldive_ui::scene::hex(v)
}

/// One token on the belt.
pub struct Item<'a> {
    pub text: &'a str,
    pub prompt: bool,
}

fn life_text(h: f32) -> String {
    if h >= 1e4 {
        "∞".into()
    } else if h >= 100.0 {
        format!("{h:.0}")
    } else {
        format!("{h:.1}")
    }
}

/// `head`: the token on stage; `memory`: its layers' state; `arrival`: 0 → 1 as it settles in.
pub fn draw(ui: &mut Ui, r: Rect, items: &[Item], head: usize, memory: &[LayerMemory], arrival: f32) {
    let r = r.pad(16.0, 88.0, 16.0, 12.0);
    if memory.is_empty() || items.is_empty() {
        ui.label_center(r, &tr("Waiting for the first token to pass through the layers"), 14.0, Font::Regular, c(MUTED));
        return;
    }
    let belt_h = 54.0;
    let (belt, lanes_r) = r.take_bottom(belt_h);
    let lanes_r = lanes_r.pad(0.0, 0.0, 0.0, 10.0);
    // Up to 28 lanes; deep models show every k-th layer.
    let step = memory.len().div_ceil(28).max(1);
    let shown: Vec<&LayerMemory> = memory.iter().step_by(step).collect();
    let rows = shown.len();
    let lane_h = (lanes_r.h / rows as f32).min(34.0);
    let label_w = 70.0;
    let state_w = (lanes_r.w * 0.30).clamp(160.0, 360.0);
    let info_w = 92.0;
    let hist = Rect::new(lanes_r.x + label_w, lanes_r.y, lanes_r.w - label_w - state_w - info_w - 16.0, rows as f32 * lane_h);
    let cols = ((hist.w / 26.0) as usize).clamp(4, 40).min(head + 1);
    let col_w = hist.w / cols as f32;
    let first = head + 1 - cols;
    // The belt: the last tokens, the newest sliding in under the intake.
    ui.canvas.fill_round_rect(belt, 8.0, modeldive_ui::scene::glow(0.04));
    let slide = (1.0 - arrival) * col_w;
    for (k, i) in (first..=head).enumerate() {
        let x = hist.x + k as f32 * col_w + slide;
        let cell = Rect::new(x + 2.0, belt.y + 10.0, col_w - 4.0, belt.h - 20.0);
        let it = &items[i];
        let now = i == head;
        let tint = if now { c(ACCENTS[4]) } else if it.prompt { c(MUTED) } else { c(INK) };
        ui.canvas.fill_round_rect(cell, 5.0, tint.with_alpha(if now { 0.28 } else { 0.08 }));
        ui.label_center(cell.pad(2.0, 0.0, 2.0, 0.0), it.text, 11.0, Font::Mono, tint.with_alpha(if now { 1.0 } else { 0.75 }));
    }
    ui.label(Rect::new(belt.x + 6.0, belt.y + 4.0, label_w - 8.0, 16.0), &tr("tokens"), 10.5, Font::Mono, c(MUTED));
    // Lanes: memory of past tokens (fading), then the state itself.
    let state_x = hist.right() + 16.0;
    ui.label(Rect::new(hist.x, lanes_r.y - 20.0, hist.w, 16.0), &tr("what each layer still holds of earlier tokens"), 10.5, Font::Mono, c(MUTED));
    ui.label(Rect::new(state_x, lanes_r.y - 20.0, state_w, 16.0), &tr("state now (fixed size)"), 10.5, Font::Mono, c(MUTED));
    ui.label(Rect::new(state_x + state_w + 8.0, lanes_r.y - 20.0, info_w, 16.0), &tr("half-life"), 10.5, Font::Mono, c(MUTED));
    for (row, m) in shown.iter().enumerate() {
        let y = lanes_r.y + row as f32 * lane_h;
        let col = c(ACCENTS[m.layer % ACCENTS.len()]);
        ui.label(Rect::new(lanes_r.x, y, label_w - 8.0, lane_h), &format!("L{}", m.layer), 11.0, Font::Mono, c(INK).with_alpha(0.8));
        ui.canvas.fill_rect(Rect::new(hist.x, y + lane_h - 1.0, hist.w + state_w + 16.0, 1.0), modeldive_ui::scene::glow(0.05));
        let hl = m.half_life.max(1e-3);
        for (k, i) in (first..=head).enumerate() {
            let age = (head - i) as f32 + (1.0 - arrival);
            let keep = 0.5f32.powf(age / hl);
            let x = hist.x + k as f32 * col_w + slide;
            ui.canvas.fill_round_rect(Rect::new(x + 3.0, y + 3.0, col_w - 6.0, lane_h - 7.0), 3.0, col.with_alpha(0.08 + 0.8 * keep));
        }
        // The state lane: its channels' sizes, flashing as the token is written in.
        let bins = m.lane.len().max(1);
        let top = m.lane.iter().fold(1e-9f32, |a, v| a.max(*v));
        let bw = state_w / bins as f32;
        for (b, v) in m.lane.iter().enumerate() {
            let k = (v / top).sqrt();
            let flash = (1.0 - arrival) * 0.5;
            ui.canvas.fill_rect(Rect::new(state_x + b as f32 * bw, y + 3.0, (bw - 0.5).max(0.5), lane_h - 7.0), col.with_alpha((0.1 + 0.85 * k + flash).min(1.0)));
        }
        ui.label(Rect::new(state_x + state_w + 8.0, y, info_w, lane_h), &format!("{} tok", life_text(m.half_life)), 11.0, Font::Mono, c(INK));
    }
    // The intake: where the new token enters every lane.
    let ix = hist.x + (cols - 1) as f32 * col_w + col_w / 2.0 + slide;
    ui.canvas.line(ix, belt.y + 4.0, ix, lanes_r.y, 1.5, c(ACCENTS[4]).with_alpha(0.25 + 0.5 * (1.0 - arrival)));
}
