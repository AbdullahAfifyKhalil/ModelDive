//! Generate's looking-inside tabs: cross-attention per prompt token (all stages, and each stage
//! on the shared grid or at its own resolution), the predicted noise against the clean
//! estimate and the latent channels, and the noise schedule.

use modeldive_engine::sd_pipe::StageMaps;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{ButtonKind, Font, Ui};

use super::generate::{fit, Generate};
use super::media::{c, ceiling, heat, panel, INK, MUTED, ORANGE, TEAL};
use super::sd_run::stage_name;
use crate::lang::{mark, tr, trf};

/// Signed values as a diverging picture (teal below zero, orange above).
pub fn signed(v: &[f32]) -> Vec<u32> {
    let top = v.iter().fold(1e-6f32, |m, x| m.max(x.abs()));
    v.iter()
        .map(|&x| {
            let t = (x / top).clamp(-1.0, 1.0);
            let col = if t >= 0.0 { c(0x101010).mix(c(ORANGE), t) } else { c(0x101010).mix(c(TEAL), -t) };
            modeldive_ui::canvas::pixel(col)
        })
        .collect()
}

/// One token's column of a stage's maps (`h·w × tokens`).
pub fn token_plane(m: &StageMaps, cells: usize, tok: usize) -> Vec<f32> {
    let tokens = m.maps.len() / cells.max(1);
    (0..cells).map(|p| m.maps.get(p * tokens + tok).copied().unwrap_or(0.0)).collect()
}

impl Generate {
    pub(super) fn draw_attention(&mut self, ui: &mut Ui, r: Rect, heads: usize, joint: bool) {
        let a = panel(ui, r, &tr(if joint { mark("JOINT ATTENTION · image patches reading each prompt token") } else { mark("CROSS-ATTENTION · which words drove which regions") }));
        let (opts, a) = a.take_top(28.0);
        self.extras.attention_options(ui, opts, heads);
        let Some(i) = self.shown_index() else { return };
        let n = self.tokens.len().max(1);
        let (chips, rest) = a.take_top(24.0);
        let cw = (chips.w / n as f32).min(90.0);
        for (k, t) in self.tokens.iter().enumerate() {
            let cr = Rect::new(chips.x + k as f32 * cw, chips.y, cw - 3.0, 20.0);
            if ui.button(cr, t, if k == self.token { ButtonKind::Primary } else { ButtonKind::Normal }) {
                self.token = k;
            }
        }
        let f = &self.frames[i];
        let (gh, gw) = f.grid;
        let stages: Vec<&StageMaps> = f.maps.iter().collect();
        if stages.is_empty() || gh * gw == 0 {
            return;
        }
        // All stages averaged, large; each stage small underneath.
        let tok = self.token.min(n - 1);
        let mut all = vec![0f32; gh * gw];
        for m in &stages {
            for (o, v) in all.iter_mut().zip(token_plane(m, gh * gw, tok)) {
                *o += v / stages.len() as f32;
            }
        }
        let (big, small) = rest.take_top(rest.h * 0.62);
        let br = fit(big.pad(0.0, 6.0, 0.0, 14.0), gw, gh);
        if let Some(Some((w, h, px))) = self.frames.last().map(|l| self.image.as_ref().or(l.preview.as_ref())) {
            ui.canvas.draw_image(px, *w, *h, br, false);
        }
        let top = ceiling(&all);
        let over: Vec<u32> = all.iter().map(|&v| modeldive_ui::canvas::pixel(c(ORANGE).with_alpha(0.75 * (v / top).clamp(0.0, 1.0).powf(0.7)))).collect();
        ui.canvas.draw_image(&over, gw, gh, br, false);
        let how = match (self.ran_head, self.ran_uncond) {
            (None, false) => tr("all heads averaged · conditional pass"),
            (None, true) => tr("all heads averaged · unconditional pass"),
            (Some(h), false) => trf("head {} · conditional pass", &[&(h + 1)]),
            (Some(h), true) => trf("head {} · unconditional pass", &[&(h + 1)]),
        };
        ui.label(Rect::new(big.x, br.bottom() + 2.0, big.w, 12.0), &trf("“{}” · step {} · all layers · {}", &[&self.tokens.get(tok).cloned().unwrap_or_default(), &(i + 1), &how]), 9.5, Font::Mono, c(INK));
        // Each stage: at its own resolution (the newest step keeps those) or on the shared grid.
        let native = self.extras.native && !f.native.is_empty();
        let list: Vec<(&StageMaps, usize, usize)> = if native { f.native.iter().map(|m| (m, m.h, m.w)).collect() } else { stages.iter().map(|m| (*m, gh, gw)).collect() };
        let m = list.len().max(1);
        let sw = ((small.w - 4.0 * m as f32) / m as f32).min(small.h - 18.0).max(8.0);
        for (k, (s, h, w)) in list.iter().enumerate() {
            let tr_ = Rect::new(small.x + k as f32 * (sw + 4.0), small.y + 16.0, sw, sw * *h as f32 / (*w).max(1) as f32);
            ui.canvas.draw_image(&heat(&token_plane(s, h * w, tok), c(ORANGE), 0.7), *w, *h, tr_, false);
            ui.label(Rect::new(tr_.x, small.y + 2.0, sw + 4.0, 12.0), &format!("{} {}×{}", stage_name(s.stage), s.h, s.w), 8.5, Font::Mono, c(MUTED));
        }
        if self.extras.native && f.native.is_empty() && i + 1 < self.frames.len() {
            ui.label(Rect::new(small.x, small.bottom() - 12.0, small.w, 12.0), &tr("own-resolution maps are kept for the newest step only; earlier steps show the shared grid"), 9.0, Font::Mono, c(MUTED));
        }
    }

    pub(super) fn draw_noise(&self, ui: &mut Ui, r: Rect) {
        let a = panel(ui, r, &tr("PREDICTED NOISE · CLEAN ESTIMATE · LATENT CHANNELS"));
        let Some(i) = self.shown_index() else { return };
        let f = &self.frames[i];
        let third = a.w / 3.0;
        for (k, (title, (w, h, v))) in [(tr("guided noise (channel 0)"), &f.noise), (tr("clean estimate (channel 0)"), &f.denoised)].into_iter().enumerate() {
            let cell = Rect::new(a.x + k as f32 * third, a.y, third - 8.0, a.h);
            ui.label(Rect::new(cell.x, cell.y, cell.w, 12.0), &title, 9.0, Font::Mono, c(MUTED));
            ui.canvas.draw_image(&signed(v), *w, *h, fit(cell.pad(0.0, 16.0, 0.0, 0.0), *w, *h), false);
        }
        let cell = Rect::new(a.x + 2.0 * third, a.y, third, a.h);
        ui.label(Rect::new(cell.x, cell.y, cell.w, 12.0), &tr("latent channels"), 9.0, Font::Mono, c(MUTED));
        let (w, h, v) = &f.latent;
        ui.canvas.draw_image(&signed(v), *w, *h, fit(cell.pad(0.0, 16.0, 0.0, 0.0), *w, *h), false);
    }

    pub(super) fn draw_schedule(&self, ui: &mut Ui, r: Rect) {
        let a = panel(ui, r, &tr("NOISE SCHEDULE · sigma per step"));
        if self.frames.is_empty() {
            return;
        }
        let top = self.frames.iter().fold(1e-6f32, |m, f| m.max(f.sigma));
        let n = self.total.max(self.frames.len()).max(1);
        let bw = a.w / n as f32;
        let shown = self.shown_index();
        for (k, f) in self.frames.iter().enumerate() {
            let hgt = (a.h - 20.0) * (f.sigma / top).sqrt();
            let b = Rect::new(a.x + k as f32 * bw, a.bottom() - 14.0 - hgt, (bw - 2.0).max(1.0), hgt);
            ui.canvas.fill_rect(b, c(if Some(k) == shown { ORANGE } else { TEAL }));
            if ui.hover(b) {
                ui.tip_here(trf("step {} · t = {} · sigma {} · {} s", &[&(k + 1), &format!("{:.0}", f.t), &format!("{:.3}", f.sigma), &format!("{:.2}", f.seconds)]));
            }
        }
        ui.label(Rect::new(a.x, a.bottom() - 12.0, a.w, 12.0), &tr("bar height: square root of sigma (the noise level the sampler removes)"), 9.0, Font::Mono, c(MUTED));
    }
}
