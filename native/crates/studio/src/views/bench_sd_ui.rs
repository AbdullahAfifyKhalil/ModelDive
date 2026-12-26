//! The Benchmark view's settings for image generation suites: sampler, steps, guidance, size
//! and the companion CLIP model that scores the pictures, plus why FID is not offered.

use modeldive_core::Json;
use modeldive_engine::sd_sched::{Kind, KINDS};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use crate::bench_sd::Settings;
use crate::components::act;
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
        let label = |ui: &mut Ui, y: f32, s: &str| {
            let at = ui.at(main, 0.0, label_w - 8.0, y, 30.0);
            ui.label(at, s, 12.5, Font::Regular, ui.theme.ink2);
        };
        let field = (main.w - label_w).max(80.0);
        label(ui, y, &tr("Sampler"));
        let names: Vec<String> = KINDS.iter().map(|k| k.label().to_string()).collect();
        if let Some(k) = act::dropdown(ui, "suite", id("bsd-sampler"), ui.at(main, label_w, field.min(240.0), y, 30.0), &names, self.sampler % KINDS.len()) {
            self.sampler = k;
        }
        y += 36.0;
        let row = |ui: &mut Ui, y: &mut f32, name: String, wid: &str, v: &mut f32, (lo, hi, step): (f32, f32, f32)| {
            label(ui, *y, &name);
            let w = (field - 56.0).clamp(60.0, 240.0);
            act::slider(ui, "suite", id(wid), ui.at(main, label_w, w, *y + 4.0, 22.0), v, lo, hi);
            *v = (*v / step).round() * step;
            ui.label(ui.at(main, label_w + w + 10.0, 46.0, *y, 30.0), &format!("{}", *v), 12.5, Font::Mono, t.ink);
            *y += 34.0;
        };
        row(ui, &mut y, tr("Steps"), "bsd-steps", &mut self.steps, (1.0, 50.0, 1.0));
        if clip_suite {
            row(ui, &mut y, tr("Guidance"), "bsd-guid", &mut self.guidance, (0.0, 15.0, 0.5));
            row(ui, &mut y, tr("Picture size"), "bsd-size", &mut self.size, (128.0, 512.0, 64.0));
            label(ui, y, &tr("Judge"));
            let shown = if self.clip.is_empty() { tr("Choose a CLIP or SigLIP folder") } else { std::path::Path::new(&self.clip).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default() };
            let choose = tr("Choose…");
            let bw = ui.button_width(&choose).min(field);
            if act::button(ui, "suite", ui.at(main, label_w, bw, y, 30.0), &choose, ButtonKind::Normal) {
                self.choosing = true;
                modeldive_ui::request_open(true);
            }
            let at = ui.at(main, label_w + bw + 10.0, (field - bw - 10.0).max(0.0), y, 30.0);
            ui.label(at, &shown, 12.0, Font::Regular, t.ink2);
            if !self.clip.is_empty() {
                ui.tooltip(at, self.clip.clone());
            }
            y += 38.0;
            let note = tr("The judge says how well each picture fits its words. FID, another common measure, needs thousands of real pictures, so it is not offered.");
            y += ui.paragraph(ui.at(main, 0.0, main.w.min(760.0), y, 40.0), &note, 12.0, Font::Regular, t.muted) + 6.0;
        } else {
            let line = trf("{} steps at 256, 384 and 512 pixels. A size that does not fit in the free memory is left out.", &[&(self.steps as usize)]);
            y += ui.paragraph(ui.at(main, 0.0, main.w.min(760.0), y, 20.0), &line, 12.0, Font::Regular, t.muted) + 6.0;
        }
        y
    }
}
