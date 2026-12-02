//! The measured pictures of the translation, speech and vision scenes (numbers from
//! `tutorial_seq`). Each draws into the stage rectangle at scene time `t`.

use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::motion::{looped, phase, Ease};
use modeldive_ui::{Font, Ui};

use super::tutorial_data::{Map2, Measured};
use super::tutorial_seq::{SeqData, SeqKind};
use crate::glossary::{c, white, BLUE, GOLD, INK, MUTED, ORANGE, TEAL};
use crate::lang::{tr, trf};

fn note(ui: &mut Ui, r: Rect, s: &str, size: f32, color: Color) {
    ui.text.draw_in(ui.canvas, &super::tutorial::numeric(s), r, size, Font::Mono, color, 0.5);
}

/// A translated caption: the interface font (joined scripts such as Arabic break apart in the
/// monospaced one), centred.
fn say(ui: &mut Ui, r: Rect, s: &str, size: f32, color: Color) {
    ui.text.draw_in(ui.canvas, s, r, size, Font::Regular, color, 0.5);
}

fn pct(p: f32) -> String {
    if p >= 0.995 {
        "100%".into()
    } else if p >= 0.01 {
        format!("{:.0}%", p * 100.0)
    } else {
        format!("{:.1}%", p * 100.0)
    }
}

fn label(s: &str) -> String {
    let t = s.trim();
    if t.is_empty() {
        "␣".into()
    } else if t.chars().count() > 14 {
        t.chars().take(13).collect::<String>() + "…"
    } else {
        t.to_string()
    }
}

/// A map drawn into `r`, revealed left to right by `k`, with a thin frame.
fn map_in(ui: &mut Ui, map: &Map2, r: Rect, k: f32) {
    if map.w == 0 || map.h == 0 {
        return;
    }
    let cols = ((map.w as f32 * k.clamp(0.0, 1.0)).ceil() as usize).clamp(1, map.w);
    if cols == map.w {
        ui.canvas.draw_image(&map.px, map.w, map.h, r, false);
    } else {
        let part: Vec<u32> = (0..map.h).flat_map(|y| map.px[y * map.w..y * map.w + cols].to_vec()).collect();
        ui.canvas.draw_image(&part, cols, map.h, Rect::new(r.x, r.y, r.w * cols as f32 / map.w as f32, r.h), false);
    }
    ui.canvas.stroke_round_rect(r, 2.0, 1.0, white(0.18));
}

/// A row of chips centred in `r` at height `y`; returns each chip's centre x.
/// Whether text is mostly in a right-to-left script.
fn rtl(s: &str) -> bool {
    let (mut r, mut l) = (0, 0);
    for ch in s.chars().filter(|c| c.is_alphabetic()) {
        if ('\u{0590}'..='\u{08FF}').contains(&ch) || ('\u{FB1D}'..='\u{FEFC}').contains(&ch) {
            r += 1;
        } else {
            l += 1;
        }
    }
    r > l
}

/// A row of chips centred in `r` at height `y` (laid out right to left for `rtl` text);
/// returns each chip's centre x.
fn chips(ui: &mut Ui, r: Rect, y: f32, size: f32, words: &[String], fill: &dyn Fn(usize) -> Color) -> Vec<f32> {
    let backwards = rtl(&words.concat());
    let gap = 6.0;
    let mut size = size;
    let mut widths = Vec::new();
    for _ in 0..5 {
        widths = words.iter().map(|w| ui.text_width(w, size, Font::Mono).max(size) + 12.0).collect::<Vec<f32>>();
        if widths.iter().sum::<f32>() + gap * words.len() as f32 <= r.w || size < 9.0 {
            break;
        }
        size *= 0.85;
    }
    let total = widths.iter().sum::<f32>() + gap * words.len().saturating_sub(1) as f32;
    let mut x = r.x + ((r.w - total) / 2.0).max(0.0);
    let mut out = vec![0.0; words.len()];
    let order: Vec<usize> = if backwards { (0..words.len()).rev().collect() } else { (0..words.len()).collect() };
    for i in order {
        let w = &words[i];
        let chip = Rect::new(x, y - size * 0.95, widths[i], size * 1.9);
        ui.canvas.fill_round_rect(chip, 5.0, fill(i));
        ui.text.draw_in(ui.canvas, w, chip, size, Font::Mono, c(INK), 0.5);
        out[i] = x + widths[i] / 2.0;
        x += widths[i] + gap;
    }
    out
}

/// Encoder–decoder: what went in (tokens, or the spectrogram) and what came out, with its
/// probabilities.
pub fn encdec(ui: &mut Ui, r: Rect, t: f32, m: &Measured, s: &SeqData) {
    let top = Rect::new(r.x, r.y + 8.0, r.w, r.h * 0.3);
    match (s.kind, &s.spectro) {
        (SeqKind::Speech, Some(sp)) => {
            let w = (r.w * 0.6).min(sp.w as f32 * 3.0);
            map_in(ui, sp, Rect::new(r.x + (r.w - w) / 2.0, top.y, w, top.h - 6.0), phase(t, 0.0, 1.2, Ease::OutCubic));
        }
        _ => {
            let words: Vec<String> = m.tokens.iter().map(|t| label(&t.0)).collect();
            chips(ui, top, top.y + top.h * 0.5, 15.0, &words, &|_| c(BLUE).with_alpha(0.25));
        }
    }
    let mid = r.y + r.h * 0.45;
    let k = phase(t, 0.8, 0.8, Ease::OutCubic);
    // The flow reads the interface's way: encoder first.
    let (ex, dx) = if ui.state.rtl { (0.55, 0.2) } else { (0.2, 0.55) };
    let enc = Rect::new(r.x + r.w * ex, mid - 16.0, r.w * 0.25, 32.0);
    let dec = Rect::new(r.x + r.w * dx, mid - 16.0, r.w * 0.25, 32.0);
    ui.canvas.fill_round_rect(enc, 8.0, c(TEAL).with_alpha(0.25 * k));
    ui.canvas.fill_round_rect(dec, 8.0, c(ORANGE).with_alpha(0.25 * k));
    say(ui, enc, &tr("encoder"), 13.0, c(INK).with_alpha(k));
    say(ui, dec, &tr("decoder"), 13.0, c(INK).with_alpha(k));
    ui.canvas.line(enc.right().min(dec.right()), mid, enc.x.max(dec.x), mid, 2.0, c(GOLD).with_alpha(k));
    let shown = ((t - 1.6).max(0.0) / 0.35) as usize;
    let words: Vec<String> = s.output.iter().take(shown.min(s.output.len())).map(|o| label(&o.text)).collect();
    let row = Rect::new(r.x, r.y + r.h * 0.62, r.w, r.h * 0.2);
    let xs = chips(ui, row, row.y + row.h * 0.4, 14.0, &words, &|i| if s.output[i].special { white(0.1) } else { c(ORANGE).with_alpha(0.15 + 0.5 * s.output[i].p) });
    for (i, x) in xs.iter().enumerate() {
        note(ui, Rect::new(x - 30.0, row.y + row.h * 0.4 + 16.0, 60.0, 14.0), &pct(s.output[i].p), 10.0, c(GOLD));
    }
    if !s.answer.is_empty() {
        ui.text.draw_in(ui.canvas, &format!("“{}”", s.answer), Rect::new(r.x, r.bottom() - 22.0, r.w, 20.0), 15.0, Font::Regular, c(INK).with_alpha(0.8), 0.5);
    }
}

/// Cross-attention: every written token (rows) over the source (columns).
pub fn cross(ui: &mut Ui, r: Rect, t: f32, s: &SeqData) {
    let cols = s.cross_cols.len();
    let rows = s.output.len();
    if cols == 0 || rows == 0 || s.cross.len() != rows * cols {
        return;
    }
    let lab_w = 100.0f32.min(r.w * 0.2);
    let head_h = 40.0;
    let cell_w = ((r.w - lab_w - 20.0) / cols as f32).min(60.0);
    let cell_h = ((r.h - head_h - 30.0) / rows as f32).clamp(4.0, 26.0);
    let ox = r.x + (r.w - lab_w - cell_w * cols as f32) / 2.0 + lab_w;
    let oy = r.y + head_h;
    let fill = phase(t, 0.3, 3.0, Ease::Linear) * rows as f32;
    let size = (cell_h * 0.6).clamp(8.0, 12.0);
    for (j, lab) in s.cross_cols.iter().enumerate() {
        let x = ox + j as f32 * cell_w;
        ui.text.draw_in(ui.canvas, &label(lab), Rect::new(x - 6.0, oy - 20.0, cell_w + 12.0, 16.0), (cell_w * 0.28).clamp(8.0, 11.0), Font::Mono, c(BLUE), 0.5);
    }
    for i in 0..rows {
        if i as f32 > fill {
            break;
        }
        let row = &s.cross[i * cols..(i + 1) * cols];
        let top = row.iter().copied().fold(1e-9f32, f32::max);
        for (j, &v) in row.iter().enumerate() {
            let cr = Rect::new(ox + j as f32 * cell_w + 0.5, oy + i as f32 * cell_h + 0.5, cell_w - 1.0, cell_h - 1.0);
            ui.canvas.fill_rect(cr, c(TEAL).with_alpha(0.05 + 0.95 * (v / top).max(0.0).sqrt() * if row.iter().sum::<f32>() > 0.0 { 1.0 } else { 0.0 }));
        }
        if cell_h >= 8.0 {
            let o = &s.output[i];
            ui.text.draw_in(ui.canvas, &label(&o.text), Rect::new(ox - lab_w - 6.0, oy + i as f32 * cell_h, lab_w, cell_h), size, Font::Mono, if o.special { c(MUTED) } else { c(ORANGE) }, 1.0);
        }
    }
    say(ui, Rect::new(r.x, r.y, r.w, 16.0), &format!("{}  ·  {}", if s.cross_layer == usize::MAX { tr("alignment heads averaged") } else { trf("layer {} · heads averaged", &[&(s.cross_layer + 1)]) }, if s.kind == SeqKind::Speech { tr("time →") } else { tr("source →") }), 12.0, c(MUTED));
}

/// The log-mel spectrogram of the clip, drawn as it is read.
pub fn spectro(ui: &mut Ui, r: Rect, t: f32, s: &SeqData) {
    let Some(sp) = &s.spectro else { return };
    let area = Rect::new(r.x + r.w * 0.05, r.y + 28.0, r.w * 0.9, r.h - 70.0);
    map_in(ui, sp, area, phase(t, 0.2, 2.5, Ease::Linear));
    say(ui, Rect::new(r.x, r.y, r.w, 18.0), &trf("{} s of audio · {} mel bands", &[&format!("{:.1}", s.seconds_of_audio), &sp.h]), 12.0, c(MUTED));
    note(ui, Rect::new(r.x, r.bottom() - 36.0, r.w, 18.0), &format!("“{}”", s.sample), 13.0, c(GOLD));
}

/// The convolution stem: spectrogram in, half as many frames of channels out.
pub fn conv(ui: &mut Ui, r: Rect, t: f32, s: &SeqData) {
    let (Some(sp), Some(cv)) = (&s.spectro, &s.conv) else { return };
    let w = r.w * 0.9;
    let a = Rect::new(r.x + r.w * 0.05, r.y + 26.0, w, r.h * 0.3);
    map_in(ui, sp, a, 1.0);
    let k = phase(t, 0.8, 2.5, Ease::Linear);
    let b = Rect::new(a.x, a.bottom() + 30.0, w * cv.w as f32 / sp.w.max(1) as f32, r.h * 0.42);
    map_in(ui, cv, b, k);
    let x = a.x + w * k;
    ui.canvas.line(x, a.bottom(), b.x + b.w * k, b.y, 1.5, c(GOLD).with_alpha(0.8));
    note(ui, Rect::new(r.x, r.y, r.w, 16.0), "log-mel", 11.0, c(MUTED));
    say(ui, Rect::new(r.x, b.bottom() + 4.0, r.w, 16.0), &format!("{}   ·   conv1 → GELU → conv2 (stride 2) → GELU", trf("{} channels shown of {}", &[&cv.h, &s.hidden])), 11.0, c(MUTED));
}

/// A real beam search as it runs: the running beams of each step (best first, with their sum
/// of log-probabilities) and the hypotheses that finished; falls back to the greedy candidates.
pub fn beam(ui: &mut Ui, r: Rect, t: f32, s: &SeqData) {
    if !s.beams.is_empty() {
        return real_beams(ui, r, t, s);
    }
    greedy_candidates(ui, r, t, s);
}

fn real_beams(ui: &mut Ui, r: Rect, t: f32, s: &SeqData) {
    let k = ((t / 0.5) as usize).min(s.beams.len() - 1);
    let (running, finished) = &s.beams[k];
    say(ui, Rect::new(r.x, r.y, r.w, 18.0), &trf("step {} of {} · {} beams kept, each a whole partial sentence", &[&(k + 1), &s.beams.len(), &running.len()]), 12.0, c(MUTED));
    let rows = running.len() + finished.len().min(4);
    let rh = ((r.h - 80.0) / rows.max(1) as f32).min(40.0);
    let best = running.first().map_or(0.0, |b| b.1);
    let mut y = r.y + 30.0;
    for (i, (text, score)) in running.iter().enumerate() {
        let cell = Rect::new(r.x, y, r.w, rh - 6.0);
        let w = (1.0 + (score - best) / 6.0).clamp(0.08, 1.0);
        ui.canvas.fill_round_rect(Rect::new(cell.x, cell.y, cell.w * w, cell.h), 5.0, if i == 0 { c(ORANGE).with_alpha(0.45) } else { c(BLUE).with_alpha(0.22) });
        note(ui, Rect::new(cell.x + 6.0, cell.y, 70.0, cell.h), &format!("{score:.2}"), 10.5, c(GOLD));
        ui.text.draw_in(ui.canvas, text, Rect::new(cell.x + 70.0, cell.y, cell.w - 76.0, cell.h), 13.0, Font::Regular, c(INK), 0.0);
        y += rh;
    }
    for (text, score) in finished.iter().take(4) {
        let cell = Rect::new(r.x, y, r.w, rh - 6.0);
        ui.canvas.stroke_round_rect(cell, 5.0, 1.0, c(TEAL).with_alpha(0.6));
        note(ui, Rect::new(cell.x + 6.0, cell.y, 70.0, cell.h), &format!("✓ {score:.2}"), 10.5, c(TEAL));
        ui.text.draw_in(ui.canvas, text, Rect::new(cell.x + 70.0, cell.y, cell.w - 76.0, cell.h), 13.0, Font::Regular, c(INK), 0.0);
        y += rh;
    }
    if !s.beam_answer.is_empty() && k + 1 == s.beams.len() {
        ui.text.draw_in(ui.canvas, &format!("“{}”", s.beam_answer), Rect::new(r.x, r.bottom() - 22.0, r.w, 20.0), 15.0, Font::Regular, c(GOLD), 0.5);
    }
}

/// For every step, the model's best candidates, the chosen one first.
fn greedy_candidates(ui: &mut Ui, r: Rect, t: f32, s: &SeqData) {
    let steps: Vec<&super::tutorial_seq::OutTok> = s.output.iter().filter(|o| !o.alts.is_empty()).take(10).collect();
    if steps.is_empty() {
        return;
    }
    let n = steps.len();
    let colw = r.w / n as f32;
    let shown = ((t / 0.6) as usize + 1).min(n);
    let rows = 4;
    let rh = ((r.h - 70.0) / rows as f32).min(44.0);
    let backwards = rtl(&s.answer);
    for (i, st) in steps.iter().take(shown).enumerate() {
        let x = if backwards { r.right() - (i + 1) as f32 * colw } else { r.x + i as f32 * colw };
        for (k, (w, p)) in st.alts.iter().take(rows).enumerate() {
            let chosen = w.trim() == st.text.trim();
            let cell = Rect::new(x + 3.0, r.y + 30.0 + k as f32 * rh, colw - 6.0, rh - 6.0);
            ui.canvas.fill_round_rect(cell, 5.0, if chosen { c(ORANGE).with_alpha(0.35 + 0.5 * p) } else { c(BLUE).with_alpha(0.08 + 0.5 * p) });
            ui.text.draw_in(ui.canvas, &label(w), Rect::new(cell.x, cell.y, cell.w, cell.h * 0.62), (colw * 0.16).clamp(8.0, 13.0), Font::Mono, c(INK), 0.5);
            note(ui, Rect::new(cell.x, cell.y + cell.h * 0.55, cell.w, cell.h * 0.4), &pct(*p), 9.5, c(GOLD));
        }
    }
    say(ui, Rect::new(r.x, r.y, r.w, 18.0), &tr("candidates at each step (the model's top choices)"), 12.0, c(MUTED));
    if !s.answer.is_empty() {
        ui.text.draw_in(ui.canvas, &format!("“{}”", s.answer), Rect::new(r.x, r.bottom() - 22.0, r.w, 20.0), 15.0, Font::Regular, c(GOLD), 0.5);
    }
}

/// Every token the decoder read or wrote, special ones marked, with probabilities.
pub fn special(ui: &mut Ui, r: Rect, t: f32, s: &SeqData) {
    let shown = ((t / 0.4) as usize + 1).min(s.output.len());
    let words: Vec<String> = s.output.iter().take(shown).map(|o| label(&o.text)).collect();
    let y = r.y + r.h * 0.42;
    let xs = chips(ui, Rect::new(r.x, r.y, r.w, r.h), y, 14.0, &words, &|i| if s.output[i].special { c(GOLD).with_alpha(0.35) } else { c(BLUE).with_alpha(0.15 + 0.5 * s.output[i].p) });
    for (i, x) in xs.iter().enumerate() {
        note(ui, Rect::new(x - 30.0, y + 18.0, 60.0, 14.0), &pct(s.output[i].p), 10.0, if s.output[i].special { c(GOLD) } else { c(TEAL) });
    }
    if let Some((code, p)) = &s.language {
        say(ui, Rect::new(r.x, r.y + 4.0, r.w, 18.0), &format!("{}  {}  ({})", tr("special token"), code, crate::lang::digits(&pct(*p))), 12.0, c(MUTED));
    }
    if !s.answer.is_empty() {
        note(ui, Rect::new(r.x, r.bottom() - 22.0, r.w, 18.0), &format!("“{}”", s.answer), 13.0, c(INK));
    }
}

fn picture_rect(r: Rect) -> Rect {
    let side = (r.h - 50.0).min(r.w * 0.42);
    Rect::new(r.x + r.w * 0.05, r.y + (r.h - side) / 2.0, side, side)
}

/// Patch embeddings: the size of every patch's vector on the grid, and a few vectors' first numbers.
pub fn patch_embed(ui: &mut Ui, r: Rect, t: f32, m: &Measured, s: &SeqData) {
    let pic = picture_rect(r);
    if let Some((w, h, px)) = &m.picture {
        ui.canvas.draw_image(px, *w, *h, pic, false);
    }
    if let Some(n) = &s.patch_norms {
        let k = phase(t, 0.6, 1.0, Ease::OutCubic);
        let mut px = n.px.clone();
        px.iter_mut().for_each(|p| *p = (*p & 0x00FF_FFFF) | (((200.0 * k) as u32) << 24));
        ui.canvas.draw_image(&px, n.w, n.h, pic, false);
    }
    if let Some(v) = &s.patch_vecs {
        let b = Rect::new(r.x + r.w * 0.52, r.y + r.h * 0.25, r.w * 0.44, r.h * 0.4);
        map_in(ui, v, b, phase(t, 1.2, 1.5, Ease::Linear));
        say(ui, Rect::new(b.x, b.bottom() + 6.0, b.w, 16.0), &trf("patch embeddings: first {} of {} numbers", &[&v.w, &s.hidden]), 11.0, c(MUTED));
    }
    note(ui, Rect::new(pic.x, pic.bottom() + 4.0, pic.w, 16.0), &format!("{} × {} · {} px", s.grid.1, s.grid.0, s.patch_px), 11.0, c(MUTED));
}

/// One query patch's attention over the whole grid, laid over the picture.
pub fn patch_attention(ui: &mut Ui, r: Rect, t: f32, m: &Measured, s: &SeqData) {
    let pic = picture_rect(r);
    if let Some((w, h, px)) = &m.picture {
        ui.canvas.draw_image(px, *w, *h, pic, false);
    }
    let Some(a) = &s.patch_attn else { return };
    let k = phase(t, 0.5, 1.2, Ease::OutCubic) * (0.85 + 0.15 * (looped(t, 3.0) * std::f32::consts::TAU).sin());
    let mut px = a.px.clone();
    px.iter_mut().for_each(|p| *p = (*p & 0x00FF_FFFF) | (((215.0 * k.clamp(0.0, 1.0)) as u32) << 24));
    ui.canvas.draw_image(&px, a.w, a.h, pic, true);
    let (gh, gw) = s.grid;
    let (cw, ch) = (pic.w / gw.max(1) as f32, pic.h / gh.max(1) as f32);
    let q = Rect::new(pic.x + s.focus.1 as f32 * cw, pic.y + s.focus.0 as f32 * ch, cw, ch);
    ui.canvas.stroke_round_rect(q, 2.0, 2.0, c(ORANGE));
    let side = Rect::new(r.x + r.w * 0.55, r.y + r.h * 0.3, r.w * 0.4, 60.0);
    say(ui, Rect::new(side.x, side.y, side.w, 18.0), &tr("query patch"), 13.0, c(ORANGE));
    say(ui, Rect::new(side.x, side.y + 24.0, side.w, 18.0), &trf("layer {} · heads averaged", &[&(s.attn_layer + 1)]), 12.0, c(MUTED));
    note(ui, Rect::new(side.x, side.y + 48.0, side.w, 18.0), &format!("{} × {} = {}", gw, gh, gw * gh), 13.0, c(GOLD));
}

/// The pooled output: one vector per 2 × 2 block of patches.
pub fn pooled(ui: &mut Ui, r: Rect, t: f32, m: &Measured, s: &SeqData) {
    let pic = picture_rect(r);
    if let Some((w, h, px)) = &m.picture {
        ui.canvas.draw_image(px, *w, *h, pic, false);
    }
    if let Some(n) = &s.pooled_norms {
        let k = phase(t, 0.5, 1.0, Ease::OutCubic);
        let mut px = n.px.clone();
        px.iter_mut().for_each(|p| *p = (*p & 0x00FF_FFFF) | (((200.0 * k) as u32) << 24));
        ui.canvas.draw_image(&px, n.w, n.h, pic, false);
        if let Some(v) = &s.pooled {
            let b = Rect::new(r.x + r.w * 0.52, r.y + r.h * 0.25, r.w * 0.44, r.h * 0.4);
            map_in(ui, v, b, phase(t, 1.2, 1.5, Ease::Linear));
            say(ui, Rect::new(b.x, b.bottom() + 6.0, b.w, 16.0), &trf("pooled: {} vectors of {}", &[&(n.w * n.h), &s.out_hidden]), 11.0, c(MUTED));
        }
    }
}
