//! Tutorial scenes for GANs and normalising flows, measured on the loaded model: a grid of its
//! samples from consecutive seeds, one sample's path through the layers (StyleGAN2's picture at
//! every resolution), a walk between two latents, and for flows the per-layer log-determinants
//! adding up to an exact likelihood.

use std::sync::Arc;

use modeldive_engine::gen::Gen;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, Ui};

use super::gen_run::{interpolate, measure, GenRun, Picture};
use crate::glossary::{c, GOLD, INK, MUTED, PANEL, PINK, TEAL};
use crate::lang::{tr, trf};

pub struct GenData {
    pub run: Arc<GenRun>,
    /// Eight steps between seed 0 and seed 1 (spherical).
    pub walk: Vec<Picture>,
}

impl std::fmt::Debug for GenData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GenData({})", self.run.family)
    }
}

pub fn measure_gen(g: &Arc<Gen>) -> Result<super::tutorial_data::Measured, String> {
    let started = std::time::Instant::now();
    let run = Arc::new(measure(g, 0, 1.0, 12, None)?);
    let walk = (0..8).filter_map(|k| interpolate(g, 0, 1, k as f32 / 7.0, true, 1.0).ok()).collect();
    Ok(super::tutorial_data::Measured { generative: Some(Arc::new(GenData { run, walk })), seconds: started.elapsed().as_secs_f64(), ..Default::default() })
}

fn frame(ui: &mut Ui, r: Rect) -> Rect {
    let w = r.w.min(900.0);
    let h = r.h.min(380.0);
    let g = Rect::new(r.x + (r.w - w) / 2.0, r.y + (r.h - h) / 2.0, w, h);
    ui.canvas.fill_round_rect(g, 10.0, c(PANEL));
    g.inset(14.0)
}

fn pic(ui: &mut Ui, r: Rect, p: &Picture, alpha_in: f32) {
    if p.w == 0 || alpha_in <= 0.0 {
        return;
    }
    let f = super::generate::fit(r, p.w, p.h);
    ui.canvas.draw_image(&p.px, p.w, p.h, f, false);
    if alpha_in < 1.0 {
        ui.canvas.fill_rect(f, c(PANEL).with_alpha(1.0 - alpha_in));
    }
}

/// Samples from consecutive seeds appearing one by one.
pub fn grid(ui: &mut Ui, r: Rect, t: f32, d: &GenData) {
    let g = frame(ui, r);
    let (head, body) = g.take_top(22.0);
    ui.label(head, &trf("{} samples: seeds 0–{}, each a different latent of {} numbers", &[&d.run.grid.len(), &(d.run.grid.len().max(1) - 1), &d.run.latent_dim]), 11.0, Font::Bold, c(INK));
    let n = d.run.grid.len().max(1);
    let cols = n.min(6);
    let rows = n.div_ceil(cols);
    let cell = (body.w / cols as f32).min((body.h - 18.0) / rows as f32);
    for (k, p) in d.run.grid.iter().enumerate() {
        let a = (t * 4.0 - k as f32 * 0.35).clamp(0.0, 1.0);
        pic(ui, Rect::new(body.x + (k % cols) as f32 * cell, body.y + (k / cols) as f32 * cell, cell - 6.0, cell - 6.0), p, a);
    }
    ui.label(Rect::new(g.x, g.bottom() - 14.0, g.w, 14.0), &trf("{} ms per picture on this computer", &[&format!("{:.2}", d.run.ms_per_image)]), 10.0, Font::Mono, c(MUTED));
    ui.state.animating = t < 6.0;
}

/// One sample's path: StyleGAN2's picture at each resolution, DCGAN's layers, a flow's steps.
pub fn growing(ui: &mut Ui, r: Rect, t: f32, d: &GenData) {
    let g = frame(ui, r);
    let (head, body) = g.take_top(22.0);
    let stages: Vec<&super::gen_run::Stage> = if d.run.mapping.is_some() { d.run.stages.iter().filter(|s| s.rgb).collect() } else { d.run.stages.iter().collect() };
    let title = if d.run.mapping.is_some() { tr("seed 0 through the synthesis network: the picture doubles in size at every block") } else if d.run.flow { tr("seed 0's picture through the flow: every step keeps the size and is invertible") } else { tr("seed 0 through the generator: each layer upsamples its feature maps") };
    ui.label(head, &title, 11.0, Font::Bold, c(INK));
    let n = stages.len().max(1);
    let shown = n.min(10);
    let step = n.div_ceil(shown);
    let cw = body.w / shown as f32;
    for (k, s) in stages.iter().step_by(step).enumerate() {
        let a = (t * 2.5 - k as f32 * 0.4).clamp(0.0, 1.0);
        let rr = Rect::new(body.x + k as f32 * cw, body.y + 10.0, cw - 8.0, body.h - 60.0);
        pic(ui, rr, &s.pic, a);
        ui.label_center(Rect::new(rr.x, rr.bottom() + 4.0, rr.w, 12.0), &format!("{}×{}", s.shape.1, s.shape.2), 9.0, Font::Mono, c(if a >= 1.0 { GOLD } else { MUTED }));
    }
    ui.state.animating = t < 5.0;
}

/// A walk between two latents.
pub fn walk(ui: &mut Ui, r: Rect, t: f32, d: &GenData) {
    let g = frame(ui, r);
    let (head, body) = g.take_top(22.0);
    ui.label(head, &tr("from seed 0 to seed 1 along the sphere the latents live on: the pictures change smoothly"), 11.0, Font::Bold, c(INK));
    let n = d.walk.len().max(1);
    let cw = body.w / n as f32;
    let at = ((t * 0.8) % 1.6).min(1.0) * (n - 1) as f32;
    for (k, p) in d.walk.iter().enumerate() {
        let rr = Rect::new(body.x + k as f32 * cw, body.y + 20.0, cw - 6.0, (cw - 6.0).min(body.h - 50.0));
        pic(ui, rr, p, 1.0);
        if (k as f32 - at).abs() < 0.5 {
            ui.canvas.stroke_round_rect(rr, 2.0, 2.0, c(GOLD));
        }
    }
    ui.state.animating = true;
}

/// A flow's per-layer log-determinants and the likelihood they add up to.
pub fn logdets(ui: &mut Ui, r: Rect, t: f32, d: &GenData) {
    let g = frame(ui, r);
    let Some(e) = &d.run.encoding else { return };
    let (head, body) = g.take_top(22.0);
    ui.label(head, &trf("{}: how much each layer stretches (+) or squeezes (−) space, in nats", &[&e.source]), 11.0, Font::Bold, c(INK));
    let n = e.logdets.len().max(1);
    let top = e.logdets.iter().map(|x| x.1.abs()).fold(1e-9, f64::max);
    let grow = (t / 1.5).clamp(0.0, 1.0);
    let (foot, bars) = body.take_bottom(40.0);
    let mid = bars.y + bars.h / 2.0;
    let bw = bars.w / n as f32;
    for (k, (_, v)) in e.logdets.iter().enumerate() {
        let h = (v.abs() / top) as f32 * (bars.h / 2.0 - 6.0) * grow;
        let x = bars.x + k as f32 * bw;
        let rr = if *v >= 0.0 { Rect::new(x + 1.0, mid - h, (bw - 2.0).max(1.0), h) } else { Rect::new(x + 1.0, mid, (bw - 2.0).max(1.0), h) };
        ui.canvas.fill_rect(rr, c(if *v >= 0.0 { TEAL } else { PINK }));
    }
    ui.canvas.fill_rect(Rect::new(bars.x, mid, bars.w, 1.0), c(INK).with_alpha(0.25));
    let sum: f64 = e.logdets.iter().map(|x| x.1).sum();
    let mut s = trf("Σ log-det = {} · log p(x) = log p(z) + Σ log-det = {} nats", &[&format!("{sum:.2}"), &format!("{:.2}", e.log_px)]);
    if let Some(b) = e.bpd {
        s.push_str(&trf(" · {} bits per dimension", &[&format!("{b:.3}")]));
    }
    ui.label(foot, &s, 10.5, Font::Mono, c(GOLD));
    ui.state.animating = t < 2.0;
}
