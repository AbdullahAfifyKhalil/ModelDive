//! Tutorial scenes for time-series forecasters, measured on the loaded model: how the context is
//! cut into pieces (patches, value tokens, or lagged steps), where a forecast step looked, and the
//! probabilistic output as a growing fan of sample paths.

use std::sync::Arc;

use modeldive_engine::ts::{Arch, Forecast, Forecaster, Runner};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, Ui};

use super::ts_draw::{fan, short, Fan};
use crate::glossary::{c, BLUE, GOLD, INK, MUTED, PANEL, PINK, TEAL};
use crate::lang::{tr, trf};

#[derive(Debug, Clone)]
pub struct TsData {
    pub arch: Arch,
    pub history: Vec<f32>,
    pub forecast: Forecast,
    /// Patch length and stride (PatchTST, Bolt); bins and scale (Chronos); lags (TST family).
    pub patch: usize,
    pub stride: usize,
    pub bins: usize,
    pub lags: Vec<usize>,
}

/// Run the model on the built-in example for the lessons.
pub fn measure(m: &Forecaster) -> Result<super::tutorial_data::Measured, String> {
    let started = std::time::Instant::now();
    let monthly = matches!(m.arch, Arch::Tst | Arch::Informer | Arch::Autoformer);
    let s = super::forecast::Series::example(monthly);
    let horizon = m.prediction_length().min(48);
    let f = super::forecast::run(m, &s, horizon, 64, 0, None, &mut |_| modeldive_engine::inspect::Flow::Continue)?;
    let (patch, stride, bins, lags) = match &m.runner {
        Runner::PatchTst(p) => (p.patch_len, p.stride, 0, Vec::new()),
        Runner::Bolt(b) => (b.patch, b.stride, 0, Vec::new()),
        Runner::Chronos(ch) => (1, 1, ch.centers.len(), Vec::new()),
        Runner::Tst(t) => (1, 1, 0, t.lags.clone()),
    };
    let d = TsData { arch: m.arch, history: s.values(), forecast: f, patch, stride, bins, lags };
    Ok(super::tutorial_data::Measured { ts: Some(Arc::new(d)), seconds: started.elapsed().as_secs_f64(), ..Default::default() })
}

fn frame(ui: &mut Ui, r: Rect) -> Rect {
    let w = r.w.min(900.0);
    let h = r.h.min(380.0);
    let g = Rect::new(r.x + (r.w - w) / 2.0, r.y + (r.h - h) / 2.0, w, h);
    ui.canvas.fill_round_rect(g, 10.0, c(PANEL));
    g.inset(14.0)
}

/// The context cut into what the model reads: patches, value tokens, or one step with its lags.
pub fn pieces(ui: &mut Ui, r: Rect, t: f32, d: &TsData) {
    let g = frame(ui, r);
    let f = &d.forecast;
    let h = &d.history;
    let a = f.context_start;
    let n = h.len() - a;
    let show = n.min(if d.arch == Arch::Chronos { 96 } else { 240 });
    let a0 = h.len() - show;
    let (top, bottom) = g.take_top(g.h * 0.62);
    let lo = h[a0..].iter().copied().fold(f32::INFINITY, f32::min);
    let hi = h[a0..].iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let x = |i: f32| top.x + (i - a0 as f32) / (show.max(2) - 1) as f32 * top.w;
    let y = |v: f32| top.bottom() - 8.0 - (v - lo) / (hi - lo).max(1e-9) * (top.h - 26.0);
    let reveal = ((t / 3.0).clamp(0.0, 1.0) * f.spans.len() as f32) as usize;
    for (k, s) in f.spans.iter().enumerate().filter(|(_, s)| s.end > a0) {
        if k > reveal {
            break;
        }
        let (x0, x1) = (x(s.start.max(a0) as f32 - 0.5), x(s.end as f32 - 0.5));
        let col = if k % 2 == 0 { BLUE } else { TEAL };
        ui.canvas.fill_rect(Rect::new(x0, top.y + 18.0, (x1 - x0 - 1.0).max(1.0), top.h - 18.0), c(col).with_alpha(0.12));
    }
    let pts: Vec<(f32, f32)> = (a0..h.len()).map(|i| (x(i as f32), y(h[i]))).collect();
    ui.canvas.polyline(&pts, 1.5, c(INK));
    let title = match d.arch {
        Arch::PatchTst | Arch::ChronosBolt => trf("{} patches of {} steps (stride {})", &[&f.spans.len(), &d.patch, &d.stride]),
        Arch::Chronos => trf("{} values → {} value tokens (scale {})", &[&n, &f.context_tokens.len(), &short(f.scale)]),
        _ => trf("{} steps, each with lags {}", &[&n, &format!("{:?}", d.lags)]),
    };
    ui.label(Rect::new(top.x, top.y, top.w, 16.0), &title, 11.0, Font::Bold, c(INK));
    // Below: what one piece becomes.
    match d.arch {
        Arch::Chronos => {
            // Value tokens of the last values as bins.
            let k = 24.min(f.context_tokens.len().saturating_sub(1));
            let ids = &f.context_tokens[f.context_tokens.len() - 1 - k..f.context_tokens.len() - 1];
            let w = bottom.w / k.max(1) as f32;
            for (i, id) in ids.iter().enumerate() {
                let cell = Rect::new(bottom.x + i as f32 * w, bottom.y + 18.0, w - 2.0, 24.0);
                ui.canvas.fill_round_rect(cell, 3.0, c(GOLD).with_alpha(0.25));
                ui.label_center(cell, &id.to_string(), 9.0, Font::Mono, c(INK));
            }
            ui.label(Rect::new(bottom.x, bottom.y + 48.0, bottom.w, 14.0), &trf("each value ÷ scale falls in one of {} bins between −15 and 15; the bin number is the token", &[&d.bins]), 10.0, Font::Mono, c(MUTED));
        }
        Arch::PatchTst | Arch::ChronosBolt => {
            ui.label(Rect::new(bottom.x, bottom.y + 18.0, bottom.w, 14.0), &tr("each patch's values (scaled) go through one linear layer and become one vector: a token for the transformer"), 10.0, Font::Mono, c(MUTED));
        }
        _ => {
            ui.label(Rect::new(bottom.x, bottom.y + 18.0, bottom.w, 14.0), &tr("each step's vector: the value at the lags, the calendar features, and the series' scale"), 10.0, Font::Mono, c(MUTED));
        }
    }
}

/// Where each forecast step looked, cycling through the steps.
pub fn attention(ui: &mut Ui, r: Rect, t: f32, d: &TsData) {
    let g = frame(ui, r);
    let f = &d.forecast;
    let step = ((t * 1.5) as usize) % f.horizon.max(1);
    let w = f.step_attention.get(step).cloned();
    let from = d.history.len().saturating_sub((d.history.len() - f.context_start).min(240) + 4);
    let (head, body) = g.take_top(18.0);
    ui.label(head, &trf("step {}: {}", &[&(step + 1), &f.attention_note]), 10.5, Font::Bold, c(PINK));
    fan(ui, body, &Fan { history: &d.history, forecast: Some(f), from, upto: Some(step + 1), paths: 0, weights: w.as_deref(), step: Some(step), arcs: true, ..Default::default() });
    ui.state.animating = true;
}

/// The sampled futures appearing and the fan they make.
pub fn probabilistic(ui: &mut Ui, r: Rect, t: f32, d: &TsData) {
    let g = frame(ui, r);
    let f = &d.forecast;
    let from = d.history.len().saturating_sub((d.history.len() - f.context_start).min(200) + 4);
    let k = ((t * 12.0) as usize).clamp(1, f.samples.len().max(1));
    let mut partial = f.clone();
    partial.samples.truncate(k);
    let (head, body) = g.take_top(18.0);
    let note = if f.point {
        tr("this model gives one value per step (a point forecast)")
    } else if !f.direct_quantiles.is_empty() {
        tr("this model outputs 9 quantiles per step directly")
    } else {
        trf("{} sample paths so far; bands: 10–90% and 5–95% of them", &[&k])
    };
    ui.label(head, &note, 10.5, Font::Bold, c(GOLD));
    fan(ui, body, &Fan { history: &d.history, forecast: Some(&partial), from, paths: 40, ..Default::default() });
    if k < f.samples.len() {
        ui.state.animating = true;
    }
    let _ = c(MUTED);
}
