//! The Benchmark view's settings for image generation suites: sampler, steps, guidance, size
//! and the companion CLIP model that scores the pictures, plus why FID is not offered.

use modeldive_core::Json;
use modeldive_engine::sd_sched::{Kind, KINDS};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use crate::bench_sd::Settings;
use crate::lang::{tr, trf};

pub struct SdBench {
    pub sampler: usize,
    pub steps: f32,
    pub guidance: f32,
    pub size: f32,
    /// The CLIP / SigLIP folder that scores the pictures.
    pub clip: String,
    pub choosing: bool,
}

impl Default for SdBench {
    fn default() -> Self {
        SdBench { sampler: KINDS.iter().position(|&k| k == Kind::Euler).unwrap_or(0), steps: 12.0, guidance: 7.5, size: 256.0, clip: std::env::var("MODELDIVE_BENCH_CLIP").unwrap_or_default(), choosing: false }
    }
}

impl SdBench {
    pub fn settings(&self, loras: Vec<(String, f32)>) -> Settings {
        Settings { steps: self.steps.round().max(1.0) as usize, guidance: self.guidance, size: self.size as usize, sampler: KINDS[self.sampler % KINDS.len()], clip: self.clip.clone(), loras }
    }

    /// `suite` action arguments: "clip", "sampler", "steps", "size", "guidance".
    pub fn act(&mut self, args: &Json) {
        if let Some(c) = args.get("clip").and_then(Json::as_str) {
            self.clip = c.to_string();
        }
        if let Some(k) = args.get("sampler").and_then(Json::as_str).and_then(Kind::from_short) {
            self.sampler = KINDS.iter().position(|&x| x == k).unwrap_or(0);
        }
        if let Some(v) = args.get("steps").and_then(Json::as_f64) {
            self.steps = v.clamp(1.0, 50.0) as f32;
        }
        if let Some(v) = args.get("size").and_then(Json::as_f64) {
            self.size = v.clamp(64.0, 1024.0) as f32;
        }
        if let Some(v) = args.get("guidance").and_then(Json::as_f64) {
            self.guidance = v.clamp(0.0, 20.0) as f32;
        }
    }

    /// The settings rows from `y`; returns the next free `y`.
    pub fn draw(&mut self, ui: &mut Ui, main: Rect, mut y: f32, label_w: f32, clip_suite: bool) -> f32 {
        let t = ui.theme.clone();
        let label = |ui: &mut Ui, y: f32, s: &str| ui.label(ui.at(main, 0.0, label_w, y, 26.0), s, 12.5, Font::Regular, t.ink2);
        label(ui, y, &tr("sampler"));
        if ui.button(ui.at(main, label_w, 220.0, y, 26.0), KINDS[self.sampler % KINDS.len()].label(), ButtonKind::Normal) {
            self.sampler = (self.sampler + 1) % KINDS.len();
        }
        y += 32.0;
        let row = |ui: &mut Ui, y: &mut f32, name: String, wid: &str, v: &mut f32, lo: f32, hi: f32, step: f32| {
            label(ui, *y, &name);
            ui.slider(id(wid), ui.at(main, label_w, 220.0, *y + 2.0, 22.0), v, lo, hi);
            *v = (*v / step).round() * step;
            ui.label(ui.at(main, label_w + 232.0, 80.0, *y, 26.0), &format!("{}", *v), 12.5, Font::Mono, t.ink);
            *y += 32.0;
        };
        row(ui, &mut y, tr("steps"), "bsd-steps", &mut self.steps, 1.0, 50.0, 1.0);
        if clip_suite {
            row(ui, &mut y, tr("guidance"), "bsd-guid", &mut self.guidance, 0.0, 15.0, 0.5);
            row(ui, &mut y, tr("size"), "bsd-size", &mut self.size, 128.0, 512.0, 64.0);
            label(ui, y, &tr("CLIP model"));
            let shown = if self.clip.is_empty() { tr("none chosen — pick a CLIP or SigLIP folder") } else { self.clip.clone() };
            let bw = ui.button_width(&tr("Choose…")).max(96.0);
            ui.label(ui.at(main, label_w, (main.w - label_w - bw - 12.0).max(100.0), y, 28.0), &shown, 12.0, Font::Mono, t.ink2);
            if ui.button(ui.at(main, label_w + (main.w - label_w - bw).max(100.0), bw, y, 28.0), &tr("Choose…"), ButtonKind::Normal) {
                self.choosing = true;
                modeldive_ui::request_open(true);
            }
            y += 36.0;
            let note = tr("FID is not offered: it needs thousands of pictures and an Inception reference set.");
            y += ui.paragraph(Rect::new(main.x, y, main.w.min(760.0), 40.0), &note, 11.5, Font::Regular, t.muted) + 6.0;
        } else {
            let line = trf("{} steps at 256, 384 and 512 px; sizes that do not fit in free memory are skipped", &[&(self.steps as usize)]);
            ui.label(ui.at(main, 0.0, main.w, y, 20.0), &line, 11.5, Font::Regular, t.muted);
            y += 26.0;
        }
        y
    }
}
