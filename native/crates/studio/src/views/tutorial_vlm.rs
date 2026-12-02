//! The Tutorial's vision-language lessons, drawn from one measured run on the loaded model
//! (`live_vlm::VlmRun`, the same run the Live style replays): the real tile grid and image token
//! count, the connector's real widths, the share of the answer's attention that lands on the
//! picture in every layer, and where the answer looked.

use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, Ui};

use super::live_vlm::{draw_grid, draw_heat, draw_picture, draw_pipeline, VlmRun};
use crate::glossary::{c, GOLD, INK, MUTED, ORANGE, PANEL, TEAL};
use crate::jobs::Progress;
use crate::lang::{tr, trf};

pub const QUESTION: &str = "What is in this picture?";

/// The measured run for the lessons: the test picture and one question.
pub fn measure(vlm: &modeldive_engine::vlm::Vlm, p: &Progress) -> Result<super::tutorial_data::Measured, String> {
    let started = std::time::Instant::now();
    let run = super::live_vlm::measure(vlm, "", QUESTION, p)?;
    Ok(super::tutorial_data::Measured { vlm: Some(std::sync::Arc::new(run)), seconds: started.elapsed().as_secs_f64(), ..Default::default() })
}

fn caption(ui: &mut Ui, r: Rect, s: &str) {
    ui.label_center(Rect::new(r.x, r.bottom() - 18.0, r.w, 16.0), s, 10.5, Font::Mono, c(MUTED));
}

/// Patches to tokens: the picture, its tiles and patch cells appearing, and the counting.
pub fn patches(ui: &mut Ui, r: Rect, t: f32, run: &VlmRun) {
    let (left, right) = r.take_left(r.w * 0.55);
    let pr = draw_picture(ui, left.inset(8.0).pad(0.0, 0.0, 0.0, 22.0), run);
    draw_grid(ui, pr, run, (t / 3.0).clamp(0.0, 1.0));
    caption(ui, left, &format!("{}×{} px", run.size.1, run.size.0));
    let p = &run.plumbing;
    let per_tile = if p.tile > 0 && p.patch > 0 { (p.tile / p.patch).pow(2) } else { run.image_tokens * p.fold.max(1) };
    let per_token = run.image_tokens / run.tiles.max(1);
    let lines = [
        (if run.rows * run.cols > 1 { if run.global { trf("{} tiles: a {}×{} grid plus a global view", &[&run.tiles, &run.rows, &run.cols]) } else { trf("{} tiles: a {}×{} grid", &[&run.tiles, &run.rows, &run.cols]) } } else { trf("{} tile", &[&run.tiles]) }, GOLD),
        (if p.tile > 0 { trf("each tile {}×{} px, patches of {}×{} px", &[&p.tile, &p.tile, &p.patch, &p.patch]) } else { trf("patches of {}×{} px", &[&p.patch, &p.patch]) }, INK),
        (trf("{} patches per tile go into the vision tower", &[&per_tile]), TEAL),
        (trf("{} patches fold into one image token", &[&p.fold]), ORANGE),
        (trf("{} image tokens per tile × {} = {} image tokens", &[&per_token, &run.tiles, &run.image_tokens]), INK),
    ];
    let area = right.inset(12.0);
    for (i, (s, col)) in lines.iter().enumerate() {
        let k = (t - 0.6 * i as f32).clamp(0.0, 1.0);
        if k <= 0.0 {
            continue;
        }
        let y = area.y + 20.0 + i as f32 * 34.0;
        ui.canvas.fill_round_rect(Rect::new(area.x, y, area.w, 28.0), 6.0, c(PANEL));
        ui.label(Rect::new(area.x + 10.0, y + 6.0, area.w - 20.0, 16.0), s, 12.0, Font::Medium, c(*col).with_alpha(k));
    }
}

/// The connector: the pipeline with real widths, then the size of every image token it wrote.
pub fn connector(ui: &mut Ui, r: Rect, t: f32, run: &VlmRun) {
    let (top, bottom) = r.take_top(64.0);
    draw_pipeline(ui, top.pad(0.0, 4.0, 0.0, 0.0), run, (t / 3.0).clamp(0.0, 1.0));
    let p = &run.plumbing;
    let area = bottom.pad(0.0, 18.0, 0.0, 0.0);
    ui.label(Rect::new(area.x, area.y, area.w, 16.0), &trf("{}: {} numbers in ({} × {}), {} out, the language model's width", &[&crate::lang::tr_dyn(p.connector), &p.connector_in, &p.fold, &p.tower_hidden, &p.connector_out]), 12.0, Font::Medium, c(INK));
    let bars = area.pad(0.0, 26.0, 0.0, 22.0);
    ui.canvas.fill_round_rect(bars, 6.0, c(PANEL));
    let n = run.row_rms.len();
    if n == 0 {
        return;
    }
    let top_v = run.row_rms.iter().cloned().fold(1e-9f32, f32::max);
    let shown = ((t - 1.0).max(0.0) / 2.0 * n as f32).min(n as f32) as usize;
    let w = bars.w / n as f32;
    for (i, v) in run.row_rms.iter().take(shown).enumerate() {
        let h = (bars.h - 8.0) * v / top_v;
        ui.canvas.fill_rect(Rect::new(bars.x + i as f32 * w, bars.bottom() - 4.0 - h, w.max(0.6), h), c(TEAL).with_alpha(0.8));
    }
    let mean = run.row_rms.iter().sum::<f32>() / n as f32;
    caption(ui, area, &trf("size (RMS) of each of the {} image tokens · mean {} · largest {}", &[&n, &format!("{mean:.3}"), &format!("{top_v:.3}")]));
}

/// How much of the answer's attention lands on the picture, layer by layer.
pub fn share(ui: &mut Ui, r: Rect, t: f32, run: &VlmRun) {
    let n = run.share.len();
    if n == 0 {
        return;
    }
    let area = r.inset(10.0).pad(30.0, 10.0, 0.0, 30.0);
    ui.canvas.fill_round_rect(area, 6.0, c(PANEL));
    let w = area.w / n as f32;
    let tokens = run.image_tokens as f32 / (run.prompt.len() + run.answer.len()).max(1) as f32;
    // The share image tokens would get if attention were spread evenly over every position.
    let y_even = area.bottom() - area.h * tokens;
    let shown = (t / 2.5 * n as f32).min(n as f32) as usize;
    for (l, v) in run.share.iter().take(shown).enumerate() {
        let h = area.h * v.clamp(0.0, 1.0);
        ui.canvas.fill_rect(Rect::new(area.x + l as f32 * w + w * 0.15, area.bottom() - h, w * 0.7, h), c(TEAL).mix(c(ORANGE), *v));
        if n <= 40 || l % 2 == 0 {
            ui.label_center(Rect::new(area.x + l as f32 * w, area.bottom() + 2.0, w, 12.0), &l.to_string(), 8.5, Font::Mono, c(MUTED));
        }
    }
    ui.canvas.line(area.x, y_even, area.right(), y_even, 1.0, c(GOLD));
    ui.label(Rect::new(area.x + 6.0, y_even - 16.0, area.w, 14.0), &trf("image tokens are {}% of the positions", &[&format!("{:.0}", tokens * 100.0)]), 9.5, Font::Mono, c(GOLD));
    for (k, label) in [(1.0, "100%"), (0.5, "50%"), (0.0, "0%")] {
        ui.label(Rect::new(r.x, area.bottom() - area.h * k - 6.0, 30.0, 12.0), label, 8.5, Font::Mono, c(MUTED));
    }
    let best = run.share.iter().enumerate().fold((0, 0f32), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
    let mean = run.share.iter().sum::<f32>() / n as f32;
    caption(ui, r, &trf("share of the answer's attention on the {} image tokens per layer · mean {}% · most in layer {} ({}%)", &[&run.image_tokens, &format!("{:.0}", mean * 100.0), &best.0, &format!("{:.0}", best.1 * 100.0)]));
}

/// Where the whole answer looked, then its tokens one by one.
pub fn looked(ui: &mut Ui, r: Rect, t: f32, run: &VlmRun) {
    let (left, right) = r.take_left(r.w * 0.6);
    let pr = draw_picture(ui, left.inset(8.0).pad(0.0, 0.0, 0.0, 22.0), run);
    let n = run.answer.len();
    let k = ((t - 1.5) / 1.0).floor();
    let token = (k >= 0.0 && (k as usize) < n).then_some(k as usize);
    draw_heat(ui, pr, run, &run.look(token), (t / 1.0).clamp(0.0, 1.0), 0);
    caption(ui, left, &match token {
        Some(i) => trf("token “{}”: {}% of its attention on the picture", &[&run.answer[i].trim(), &format!("{:.0}", run.token_share.get(i).copied().unwrap_or(0.0) * 100.0)]),
        None => tr("the whole answer's attention over the picture"),
    });
    let area = right.inset(12.0);
    ui.label(Rect::new(area.x, area.y, area.w, 16.0), &format!("Q: {}", run.question), 12.0, Font::Medium, c(INK));
    ui.paragraph(Rect::new(area.x, area.y + 24.0, area.w, 60.0), &format!("A: {}", run.answer_text), 12.0, Font::Medium, c(GOLD));
    let bars = Rect::new(area.x, area.y + 90.0, area.w, (area.h - 100.0).max(20.0));
    let row = (bars.h / n.max(1) as f32).min(18.0);
    for (i, w) in run.answer.iter().enumerate() {
        let y = bars.y + i as f32 * row;
        if y + row > bars.bottom() {
            break;
        }
        let v = run.token_share.get(i).copied().unwrap_or(0.0);
        let on = token == Some(i);
        ui.label(Rect::new(bars.x, y, 80.0, row), w.trim(), 10.0, Font::Mono, c(if on { ORANGE } else { INK }));
        ui.canvas.fill_rect(Rect::new(bars.x + 84.0, y + row * 0.25, (bars.w - 130.0).max(10.0) * v.clamp(0.0, 1.0), row * 0.5), c(ORANGE).with_alpha(if on { 1.0 } else { 0.5 }));
        ui.label(Rect::new(bars.right() - 40.0, y, 40.0, row), &format!("{:.0}%", v * 100.0), 9.5, Font::Mono, c(MUTED));
    }
}
