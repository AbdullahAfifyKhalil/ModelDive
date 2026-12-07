//! Creative features (ROADMAP F): Fingerprint (F38), Model zoo (F47), Cost & carbon (F50).
//! The work is in `analysis::{fingerprint, zoo, cost}`; these views show it forming live.

use std::path::PathBuf;
use std::sync::Arc;

use modeldive_analysis::{cost, fingerprint as fp, zoo};
use modeldive_core::{obj, Json, Source};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Font, Theme, Ui};

use super::{stat, ActionSpec, View};
use crate::jobs::Stream;
use crate::lang::{mark, tr, trf};
use crate::util;
use crate::Ctx;

fn verdict_name(v: fp::Verdict) -> String {
    tr(match v {
        fp::Verdict::Identical => mark("Identical weights"),
        fp::Verdict::SameWeights => mark("Same weights (re-saved, converted or quantised)"),
        fp::Verdict::Derived => mark("Derived from the same base (fine-tuned or merged)"),
        fp::Verdict::SameArchitecture => mark("Same architecture, independent weights"),
        fp::Verdict::Unrelated => mark("Unrelated"),
    })
}

fn verdict_color(t: &Theme, v: fp::Verdict) -> Color {
    match v {
        fp::Verdict::Identical | fp::Verdict::SameWeights => t.good,
        fp::Verdict::Derived => t.series,
        fp::Verdict::SameArchitecture => t.warning,
        fp::Verdict::Unrelated => t.muted,
    }
}

/// Correlation → colour: strong blue for 1, grey for 0, warm for negative.
fn r_color(t: &Theme, r: f32) -> Color {
    let base = t.track;
    let (hi, k) = if r >= 0.0 { (t.series_strong, r.min(1.0)) } else { (t.critical, (-r).min(1.0)) };
    base.mix(hi, k)
}

// ---------------------------------------------------------------------------------------------
// Fingerprint

enum FpEvent {
    Tensor(f32, f32),
    Own(Arc<fp::Fingerprint>),
    Other(String, String, fp::Match),
    Failed(String),
}

#[derive(Default)]
pub struct Fingerprint {
    stream: Option<Stream<FpEvent>>,
    own: Option<Arc<fp::Fingerprint>>,
    /// (mean, std) per tensor as the print forms: the barcode.
    bars: Vec<(f32, f32)>,
    results: Vec<(String, String, fp::Match)>,
    path: String,
    error: Option<String>,
    model: String,
}

impl Fingerprint {
    fn start(&mut self, ctx: &Ctx, others: Vec<PathBuf>, scan_zoo: bool) -> bool {
        let Some(m) = &ctx.model else { return false };
        if self.stream.as_ref().is_some_and(|s| s.open) {
            return false;
        }
        let src: Arc<dyn Source> = m.source.clone();
        let own_path = m.path.clone();
        let known = self.own.clone();
        if known.is_none() {
            self.bars.clear();
        }
        self.results.clear();
        self.error = None;
        self.stream = Some(
            Stream::spawn(move |send, p| {
                let progress = modeldive_analysis::Progress::new();
                let own = match known {
                    Some(k) => k,
                    None => match fp::fingerprint(&*src, &progress, &mut |t| {
                        send(FpEvent::Tensor(t.mean, t.std));
                    }) {
                        Ok(f) => Arc::new(f),
                        Err(e) => {
                            send(FpEvent::Failed(e.to_string()));
                            return;
                        }
                    },
                };
                send(FpEvent::Own(own.clone()));
                let mut list = others;
                if scan_zoo {
                    // Candidates: models on disk within a factor of four in size.
                    let size = own.params as f64;
                    zoo::scan(&[], &mut |e| {
                        if e.path != own_path && (e.bytes as f64) < size * 8.0 && (e.bytes as f64) > size / 8.0 && list.len() < 24 {
                            list.push(e.path);
                        }
                        !p.cancelled()
                    });
                }
                for (i, path) in list.iter().enumerate() {
                    p.set(i as f32 / list.len().max(1) as f32, path.display().to_string());
                    let Ok(other) = modeldive_core::open(path) else { continue };
                    let Ok(print) = fp::fingerprint(&*other, &progress, &mut |_| {}) else { continue };
                    let name = modeldive_core::source::display_name(path);
                    if !send(FpEvent::Other(name, path.display().to_string(), fp::compare(&own, &print))) {
                        return;
                    }
                }
            })
            .named(&tr("Fingerprint")),
        );
        true
    }

    fn pump(&mut self) {
        let Some(s) = self.stream.as_mut() else { return };
        let open = s.pump();
        for e in s.items.drain(..) {
            match e {
                FpEvent::Tensor(m, sd) => self.bars.push((m, sd)),
                FpEvent::Own(f) => self.own = Some(f),
                FpEvent::Other(n, p, m) => {
                    self.results.push((n, p, m));
                    self.results.sort_by(|a, b| b.2.similarity.total_cmp(&a.2.similarity));
                }
                FpEvent::Failed(e) => self.error = Some(e),
            }
        }
        if !open {
            self.stream = None;
        }
    }

    fn summary(&self) -> String {
        let mut s = match &self.own {
            Some(f) => format!("Fingerprint {} of {} ({} tensors sampled, {} parameters).", f.id(), self.model, f.tensors.len(), f.params),
            None => "Fingerprint not made yet.".into(),
        };
        for (n, _, m) in self.results.iter().take(12) {
            s += &format!(" {n}: {} (median r {:.3}, {:.0}% of tensors paired).", m.verdict.english(), m.similarity, m.coverage * 100.0);
        }
        s
    }
}

impl View for Fingerprint {
    /// The run recorded while it formed, as curves in the headset (6p).
    fn scene(&self, _ctx: &Ctx) -> Option<crate::xr::scene::Scene> {
        crate::recordings::view_scene(self.name())
    }
    fn name(&self) -> &'static str {
        mark("Fingerprint")
    }
    fn group(&self) -> &'static str {
        mark("Compare")
    }
    fn hint(&self) -> &'static str {
        mark("A weight fingerprint: is another model the same weights, a fine-tune, a quantised copy or unrelated?")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn reset(&mut self) {
        *self = Fingerprint::default();
    }
    fn busy(&self) -> bool {
        self.stream.is_some()
    }
    fn context(&self, _ctx: &Ctx) -> String {
        format!("Fingerprint view. {}", self.summary())
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let results: Vec<Json> = self.results.iter().map(|(n, p, m)| {
            let mut j = m.to_json(3);
            j.insert("name", n.clone());
            j.insert("path", p.clone());
            j
        }).collect();
        obj! { "fingerprint" => self.own.as_ref().map(|f| f.to_json()), "compared" => results, "error" => self.error.clone() }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("make", mark("Make the fingerprint"), "Sample 256 values from every tensor of the open model (fixed positions, format-independent) and return its fingerprint id. Reads weights only; fast even for large models.").long(),
            A::new("compare", mark("Compare with a model file"), "Fingerprint another model file or folder and compare it with the open model: verdict identical / same_weights (re-saved, converted, quantised) / derived (fine-tuned or merged from the same base) / same_architecture (independent weights) / unrelated, with the median per-tensor correlation and the share of tensors paired.").path("path", "Path of the other model (file or folder).").req().long(),
            A::new("scan", mark("Find relatives on this computer"), "Compare the open model with every model of similar size found on this computer (Hugging Face cache, Ollama, LM Studio, ~/models, ~/Downloads); results are sorted by similarity.").long(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "make" => Some(if self.start(ctx, Vec::new(), false) { "making the fingerprint".into() } else { "no model is open, or work is running".into() }),
            "compare" => {
                let p = args.get("path").and_then(Json::as_str).unwrap_or_default().to_string();
                self.path = p.clone();
                Some(if self.start(ctx, vec![PathBuf::from(p)], false) { "comparing".into() } else { "no model is open, or work is running".into() })
            }
            "scan" => Some(if self.start(ctx, Vec::new(), true) { "looking for relatives on this computer".into() } else { "no model is open, or work is running".into() }),
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump();
        let t = ui.theme.clone();
        let r = super::header(ui, r, &tr("Fingerprint"), &tr("256 values from every tensor, read at the same places in any format, make a fingerprint. Two models are compared tensor by tensor: a quantised or converted copy correlates near 1, a fine-tune stays high, independent weights of the same shape are near 0."));
        let Some(m) = &ctx.model else {
            super::empty(ui, r, &tr("No model open"), &tr("Open a model to fingerprint it."));
            return;
        };
        self.model = modeldive_core::source::display_name(&m.path);
        if self.own.is_none() && self.stream.is_none() && self.error.is_none() && std::env::var("MODELDIVE_FP_SCAN").is_err() {
            self.start(ctx, Vec::new(), false);
        }
        if let Ok(p) = std::env::var("MODELDIVE_FP_SCAN") {
            if self.own.is_none() && self.stream.is_none() {
                let others: Vec<PathBuf> = p.split(':').filter(|s| !s.is_empty()).map(PathBuf::from).collect();
                self.start(ctx, others, false);
            }
        }
        let running = self.stream.is_some();
        if running {
            ui.state.animating = true;
        }
        let mut y = r.y;
        // Controls: a path to compare, and the search of this computer.
        let bw = 180.0;
        let field = ui.at(r, 0.0, (r.w - 2.0 * bw - 24.0).clamp(160.0, 520.0), y, 30.0);
        ui.text_field(id("fp-path"), field, &mut self.path, &tr("Path of another model…"));
        let fx = field.w + 12.0;
        if ui.button_enabled(ui.at(r, fx, bw - 40.0, y, 30.0), &tr("Compare"), ButtonKind::Normal, !running && !self.path.trim().is_empty()) {
            let p = PathBuf::from(self.path.trim());
            self.start(ctx, vec![p], false);
        }
        if ui.button_enabled(ui.at(r, fx + bw - 28.0, bw + 40.0, y, 30.0), &tr("Find relatives on this computer"), ButtonKind::Primary, !running) {
            self.start(ctx, Vec::new(), true);
        }
        y += 42.0;
        let tiles = Rect::new(r.x, y, r.w, 64.0).columns(4, 10.0);
        let own = self.own.clone();
        stat(ui, tiles[0], &tr("Fingerprint"), &own.as_ref().map_or("…".into(), |f| f.id()));
        stat(ui, tiles[1], &tr("Tensors sampled"), &self.bars.len().to_string());
        stat(ui, tiles[2], &tr("Parameters"), &own.as_ref().map_or("…".into(), |f| util::count(f.params as f64)));
        stat(ui, tiles[3], &tr("Models compared"), &self.results.len().to_string());
        y += 76.0;
        // The barcode: one stripe per tensor, height by spread, colour by mean.
        let code = ui.panel(Rect::new(r.x, y, r.w, 96.0), &tr("The print, tensor by tensor"));
        if !self.bars.is_empty() {
            let n = self.bars.len();
            let max_sd = self.bars.iter().map(|b| b.1).fold(1e-9_f32, f32::max);
            let max_mean = self.bars.iter().map(|b| b.0.abs()).fold(1e-9_f32, f32::max);
            let w = (code.w / n as f32).max(0.5);
            for (i, (mean, sd)) in self.bars.iter().enumerate() {
                let h = (sd / max_sd).sqrt() * code.h;
                let c = if *mean >= 0.0 { t.track.mix(t.series_strong, (mean / max_mean).sqrt()) } else { t.track.mix(t.critical, (-mean / max_mean).sqrt()) };
                let x = code.x + i as f32 * code.w / n as f32;
                ui.canvas.fill_rect(Rect::new(x, code.bottom() - h, w, h), c);
            }
        }
        y += 108.0;
        if let Some(e) = &self.error {
            ui.label(ui.at(r, 0.0, r.w, y, 20.0), &trf("⚠ {}", &[e]), 12.5, Font::Medium, t.critical);
            y += 24.0;
        }
        if running {
            let (f, what) = self.stream.as_ref().map(|s| s.progress.get()).unwrap_or_default();
            ui.progress(ui.at(r, 0.0, 200.0, y + 6.0, 6.0), f);
            ui.label(ui.at(r, 210.0, r.w - 210.0, y, 18.0), &what, 11.5, Font::Regular, t.muted);
            y += 24.0;
        }
        // Results: one row per compared model, with its per-tensor correlations as a strip.
        let body = Rect::new(r.x, y, r.w, (r.bottom() - y).max(40.0));
        let results = &self.results;
        if results.is_empty() {
            ui.paragraph(ui.at(r, 0.0, r.w.min(760.0), y, 20.0), &tr("Compare with a file, or let ModelDive look for relatives among the models on this computer."), 12.5, Font::Regular, t.muted);
            return;
        }
        ui.scroll(id("fp-results"), body, |ui, a| {
            let mut yy = a.y;
            for (name, path, m) in results {
                let row = Rect::new(a.x, yy, a.w - 8.0, 62.0);
                ui.card(row);
                let inner = row.inset(10.0);
                ui.label(ui.at(inner, 0.0, inner.w * 0.4, inner.y, 18.0), name, 13.0, Font::Bold, t.ink);
                ui.tooltip(Rect::new(inner.x, inner.y, inner.w * 0.4, 18.0), path.clone());
                let vc = verdict_color(&t, m.verdict);
                let vx = ui.at(inner, inner.w * 0.4, inner.w * 0.6, inner.y, 18.0);
                ui.label(vx, &verdict_name(m.verdict), 12.5, Font::Medium, vc);
                ui.label(ui.at(inner, 0.0, inner.w, inner.y + 22.0, 16.0), &trf("Median correlation {} · {}% of tensors paired", &[&format!("{:.3}", m.similarity), &format!("{:.0}", m.coverage * 100.0)]), 11.5, Font::Regular, t.muted);
                // Strip, numeric axis left to right.
                let strip = Rect::new(inner.x + inner.w * 0.4, inner.y + 26.0, inner.w * 0.6, 14.0);
                let n = m.pairs.len().max(1);
                for (i, p) in m.pairs.iter().enumerate() {
                    let x = strip.x + i as f32 * strip.w / n as f32;
                    ui.canvas.fill_rect(Rect::new(x, strip.y, (strip.w / n as f32).max(0.5), strip.h), r_color(&t, p.r));
                }
                yy += 70.0;
            }
            yy - a.y
        });
    }
}

// ---------------------------------------------------------------------------------------------
// Model zoo

#[derive(Default)]
pub struct Zoo {
    stream: Option<Stream<zoo::Entry>>,
    entries: Vec<zoo::Entry>,
    scanned: bool,
    folder: String,
    extra: Vec<PathBuf>,
    filter: String,
}

impl Zoo {
    fn start(&mut self) -> bool {
        if self.stream.is_some() {
            return false;
        }
        self.entries.clear();
        self.scanned = true;
        let extra = self.extra.clone();
        self.stream = Some(
            Stream::spawn(move |send, _p| {
                zoo::scan(&extra, &mut |e| send(e));
            })
            .named(&tr("Model zoo")),
        );
        true
    }
    fn pump(&mut self) {
        let Some(s) = self.stream.as_mut() else { return };
        let open = s.pump();
        self.entries.append(&mut s.items);
        if !open {
            self.stream = None;
        }
    }
    fn total(&self) -> u64 {
        self.entries.iter().map(|e| e.bytes).sum()
    }
    /// Bytes that copies take beyond one of each.
    fn wasted(&self) -> u64 {
        zoo::duplicates(&self.entries).iter().map(|g| g[1..].iter().map(|&i| self.entries[i].bytes).sum::<u64>()).sum()
    }
}

impl View for Zoo {
    /// The run recorded while it formed, as curves in the headset (6p).
    fn scene(&self, _ctx: &Ctx) -> Option<crate::xr::scene::Scene> {
        crate::recordings::view_scene(self.name())
    }
    fn name(&self) -> &'static str {
        mark("Model zoo")
    }
    fn group(&self) -> &'static str {
        mark("App")
    }
    fn hint(&self) -> &'static str {
        mark("Every model already on this computer, with its format, size and copies")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.stream.is_some()
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let mut s = format!("Model zoo: {} models on this computer, {} in all, {} duplicate groups.", self.entries.len(), util::bytes(self.total() as f64), zoo::duplicates(&self.entries).len());
        for e in self.entries.iter().take(30) {
            s += &format!(" {} ({}, {}, {}).", e.name, e.format, util::bytes(e.bytes as f64), e.place);
        }
        s
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let dups: Vec<Json> = zoo::duplicates(&self.entries).iter().map(|g| Json::Array(g.iter().map(|&i| Json::from(self.entries[i].path.display().to_string())).collect())).collect();
        obj! { "scanning" => self.stream.is_some(), "models" => self.entries.len(), "bytes" => self.total(), "duplicate_bytes" => self.wasted(), "duplicates" => dups, "entries" => Json::Array(self.entries.iter().map(zoo::Entry::to_json).collect()) }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("scan", mark("Find the models on this computer"), "List every model on this computer: the Hugging Face cache, Ollama's library, LM Studio's folders, ~/models, ~/Downloads and added folders. Reads directory listings, and the first and last 64 KB of each model's largest file to find copies. Results arrive as they are found.").long(),
            A::new("add_folder", mark("Add a folder to the zoo"), "Also look in this folder (then scan again).").path("path", "Folder to add.").req(),
            A::new("open", mark("Open a model from the zoo"), "Open one of the listed models in ModelDive.").path("path", "Path from the zoo's entries.").req(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let path = args.get("path").and_then(Json::as_str).unwrap_or_default().to_string();
        match action {
            "scan" => Some(if self.start() { "scanning".into() } else { "a scan is already running".into() }),
            "add_folder" => {
                if path.is_empty() || !std::path::Path::new(&path).is_dir() {
                    return Some(format!("not a folder: {path}"));
                }
                self.extra.push(PathBuf::from(&path));
                self.stream = None;
                self.start();
                Some(format!("added {path}; scanning again"))
            }
            "open" => {
                if !std::path::Path::new(&path).exists() {
                    return Some(format!("no such path: {path}"));
                }
                ctx.opening = Some(crate::open(PathBuf::from(&path)));
                Some(format!("opening {path}"))
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        if !self.scanned {
            self.start();
        }
        self.pump();
        let t = ui.theme.clone();
        let r = super::header(ui, r, &tr("Model zoo"), &tr("The models already on this computer — the Hugging Face cache, Ollama, LM Studio, your models and Downloads folders — found from directory listings alone. Copies are matched by size and the ends of the largest file."));
        let running = self.stream.is_some();
        if running {
            ui.state.animating = true;
        }
        let mut y = r.y;
        let fw = (r.w - 360.0).clamp(160.0, 420.0);
        ui.text_field(id("zoo-folder"), ui.at(r, 0.0, fw, y, 30.0), &mut self.folder, &tr("Another folder to look in…"));
        if ui.button_enabled(ui.at(r, fw + 10.0, 120.0, y, 30.0), &tr("Add folder"), ButtonKind::Normal, !self.folder.trim().is_empty()) {
            let f = self.folder.trim().to_string();
            if std::path::Path::new(&f).is_dir() {
                self.extra.push(PathBuf::from(f));
                self.folder.clear();
                self.stream = None;
                self.start();
            }
        }
        if ui.button_enabled(ui.at(r, fw + 140.0, 120.0, y, 30.0), &tr("Scan again"), ButtonKind::Primary, !running) {
            self.start();
        }
        y += 42.0;
        let dups = zoo::duplicates(&self.entries);
        let tiles = Rect::new(r.x, y, r.w, 64.0).columns(4, 10.0);
        stat(ui, tiles[0], &if running { tr("Models found so far") } else { tr("Models found") }, &self.entries.len().to_string());
        stat(ui, tiles[1], &tr("On disk"), &util::bytes(self.total() as f64));
        stat(ui, tiles[2], &tr("Copies"), &dups.len().to_string());
        stat(ui, tiles[3], &tr("Space taken by copies"), &util::bytes(self.wasted() as f64));
        y += 76.0;
        // Bytes by format, as one stacked bar.
        let mut by_format: Vec<(String, u64)> = Vec::new();
        for e in &self.entries {
            match by_format.iter_mut().find(|f| f.0 == e.format) {
                Some(f) => f.1 += e.bytes,
                None => by_format.push((e.format.clone(), e.bytes)),
            }
        }
        by_format.sort_by_key(|f| std::cmp::Reverse(f.1));
        let total = self.total().max(1) as f32;
        let bar = Rect::new(r.x, y, r.w, 12.0);
        let mut x = bar.x;
        for (i, (_, b)) in by_format.iter().enumerate() {
            let w = *b as f32 / total * bar.w;
            ui.canvas.fill_rect(Rect::new(x, bar.y, w, bar.h), t.palette[i % 8]);
            x += w;
        }
        let mut lx = 0.0;
        for (i, (f, b)) in by_format.iter().take(6).enumerate() {
            let label = format!("{f} {}", util::bytes(*b as f64));
            let w = ui.text_width(&label, 11.5, Font::Regular) + 26.0;
            let at = ui.at(r, lx, w, y + 18.0, 16.0);
            ui.canvas.fill_round_rect(Rect::new(at.x, at.y + 4.0, 9.0, 9.0), 2.0, t.palette[i % 8]);
            ui.label(Rect::new(at.x + 14.0, at.y, w - 14.0, 16.0), &label, 11.5, Font::Regular, t.ink2);
            lx += w;
        }
        y += 44.0;
        ui.text_field(id("zoo-filter"), ui.at(r, 0.0, 260.0_f32.min(r.w), y, 28.0), &mut self.filter, &tr("Filter by name or format"));
        y += 38.0;
        let dup_of: std::collections::HashSet<usize> = dups.iter().flat_map(|g| g.iter().copied()).collect();
        let needle = self.filter.to_lowercase();
        let rows: Vec<usize> = (0..self.entries.len()).filter(|&i| needle.is_empty() || self.entries[i].name.to_lowercase().contains(&needle) || self.entries[i].format.contains(&needle)).collect();
        let body = Rect::new(r.x, y, r.w, (r.bottom() - y).max(40.0));
        let mut open = None;
        let entries = &self.entries;
        ui.scroll(id("zoo-rows"), body, |ui, a| {
            let mut yy = a.y;
            for &i in &rows {
                let e = &entries[i];
                let row = Rect::new(a.x, yy, a.w - 8.0, 30.0);
                if ui.hover(row) {
                    ui.canvas.fill_round_rect(row, 6.0, t.wash);
                }
                ui.label(ui.at(row, 8.0, row.w * 0.42, row.y + 6.0, 18.0), &e.name, 12.5, Font::Medium, t.ink);
                ui.tooltip(row, e.path.display().to_string());
                ui.label(ui.at(row, row.w * 0.44, row.w * 0.16, row.y + 6.0, 18.0), &e.format, 12.0, Font::Regular, t.ink2);
                ui.label(ui.at(row, row.w * 0.60, row.w * 0.12, row.y + 6.0, 18.0), &util::bytes(e.bytes as f64), 12.0, Font::Regular, t.ink2);
                let place = tr(match e.place.as_str() {
                    "huggingface" => mark("Hugging Face cache"),
                    "ollama" => mark("Ollama"),
                    "lmstudio" => mark("LM Studio"),
                    _ => mark("Folder"),
                });
                ui.label(ui.at(row, row.w * 0.72, row.w * 0.14, row.y + 6.0, 18.0), &place, 12.0, Font::Regular, t.muted);
                if dup_of.contains(&i) {
                    let b = ui.at(row, row.w * 0.86, 60.0, row.y + 7.0, 16.0);
                    ui.badge(b.x, b.y, &tr("copy"), t.warning);
                }
                if ui.button(ui.at(row, row.w - 64.0, 60.0, row.y + 3.0, 24.0), &tr("Open"), ButtonKind::Normal) {
                    open = Some(e.path.clone());
                }
                yy += 32.0;
            }
            yy - a.y
        });
        if let Some(p) = open {
            ctx.opening = Some(crate::open(p));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Cost and carbon

pub struct CostMeter {
    watts: f32,
    price: f32,
    grams: f32,
    tflops: f32,
    /// log10 of the training tokens.
    train_log: f32,
    runs: Vec<(f64, f64)>,
    loaded_at: f64,
    clock: std::time::Instant,
    bandwidth: Option<f64>,
    cached_model: String,
    cached_active: Option<cost::ActiveSize>,
}

impl Default for CostMeter {
    fn default() -> Self {
        let d = cost::Inputs::default();
        CostMeter { watts: d.watts as f32, price: d.price_kwh as f32, grams: d.grams_kwh as f32, tflops: d.train_tflops as f32, train_log: 9.0, runs: Vec::new(), loaded_at: -10.0, clock: std::time::Instant::now(), bandwidth: modeldive_ui::sys::machine().bandwidth, cached_model: String::new(), cached_active: None }
    }
}

impl CostMeter {
    fn inputs(&self, ctx: &Ctx) -> cost::Inputs {
        let (params, bytes) = match (&self.cached_active, ctx.model.as_ref()) {
            (Some(sz), Some(m)) if m.path.to_string_lossy() == self.cached_model => (sz.active_params as f64, sz.active_bytes as f64),
            (_, Some(m)) => {
                let sz = cost::active_size(m.source.as_ref());
                (sz.active_params as f64, sz.active_bytes as f64)
            }
            (_, None) => (0.0, 0.0),
        };
        let measured = (!self.runs.is_empty()).then(|| {
            let (t, s) = self.runs.iter().fold((0.0, 0.0), |a, r| (a.0 + r.0, a.1 + r.1));
            t / s.max(1e-9)
        });
        cost::Inputs { params, weight_bytes: bytes, watts: self.watts as f64, price_kwh: self.price as f64, grams_kwh: self.grams as f64, tokens_per_s: measured, bandwidth_gbs: self.bandwidth, train_tflops: self.tflops as f64, train_tokens: 10f64.powf(self.train_log as f64) }
    }
    /// The open model's finished generations (tokens, seconds), reread every two seconds so
    /// the meter climbs while text is written elsewhere.
    fn refresh(&mut self, ctx: &Ctx) {
        if let Some(m) = ctx.model.as_ref() {
            let path = m.path.to_string_lossy();
            if self.cached_active.is_none() || self.cached_model != path {
                self.cached_model = path.into_owned();
                self.cached_active = Some(cost::active_size(m.source.as_ref()));
            }
        } else {
            self.cached_model.clear();
            self.cached_active = None;
        }
        let now = self.clock.elapsed().as_secs_f64();
        if now - self.loaded_at < 2.0 {
            return;
        }
        self.loaded_at = now;
        let name = ctx.model.as_ref().map(|m| modeldive_core::source::display_name(&m.path)).unwrap_or_default();
        self.runs = crate::results::load("generation")
            .iter()
            .filter(|r| r.model == name)
            .filter_map(|r| {
                let tok = r.metric("tokens")?;
                let rate = r.metric("tokens per second").filter(|v| *v > 0.0)?;
                Some((tok, tok / rate))
            })
            .collect();
    }
}

impl View for CostMeter {
    fn name(&self) -> &'static str {
        mark("Cost & carbon")
    }
    fn group(&self) -> &'static str {
        mark("Test")
    }
    fn hint(&self) -> &'static str {
        mark("Energy, money and CO₂ per million tokens and for training, from this model's size and speed")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn reset(&mut self) {
        self.runs.clear();
        self.loaded_at = -10.0;
        self.cached_model.clear();
        self.cached_active = None;
    }
    fn context(&self, ctx: &Ctx) -> String {
        let i = self.inputs(ctx);
        let e = cost::estimate(&i);
        format!("Cost & carbon: {:.1} tokens/s ({}), {:.3} J/token, {:.4} kWh, {:.4} money and {:.1} g CO2e per million tokens at {} W, {}/kWh, {} g/kWh. Training on {:.2e} tokens: {:.2e} FLOPs, {:.1} h at {} TFLOP/s, {:.2} kWh, {:.2} kg CO2e.", e.tokens_per_s, if e.measured { "measured" } else { "estimated from bandwidth" }, e.joules_per_token, e.kwh_per_million, e.cost_per_million, e.grams_per_million, i.watts, i.price_kwh, i.grams_kwh, i.train_tokens, e.train_flops, e.train_hours, i.train_tflops, e.train_kwh, e.train_kg)
    }
    fn data(&self, ctx: &Ctx) -> Json {
        let i = self.inputs(ctx);
        let mut j = cost::estimate(&i).to_json();
        let (tok, joules, money, grams) = cost::session(&self.runs, &i);
        j.insert("so_far", obj! { "tokens" => tok, "joules" => joules, "cost" => money, "grams_co2" => grams, "runs" => self.runs.len() });
        j.insert("inputs", obj! { "watts" => i.watts, "price_kwh" => i.price_kwh, "grams_kwh" => i.grams_kwh, "train_tflops" => i.train_tflops, "train_tokens" => i.train_tokens, "bandwidth_gbs" => i.bandwidth_gbs });
        j
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("estimate", mark("Estimate cost and carbon"), "Energy (J/token, kWh per million tokens), money and grams of CO2e per million tokens for the open model, from its measured speed (finished generations in the results store) or a memory-bandwidth estimate; plus training compute (6·N·D FLOPs), hours, energy and CO2e. Optionally sets the inputs first.")
                .num("watts", "Device power under load, W.").range(1.0, 5000.0)
                .num("price_kwh", "Electricity price per kWh.").range(0.0, 10.0)
                .num("grams_kwh", "Grid carbon intensity, g CO2e per kWh.").range(0.0, 2000.0)
                .num("train_tflops", "Sustained training throughput, TFLOP/s.").range(0.01, 100000.0)
                .num("train_tokens", "Training tokens.").range(1.0, 1e14)
                .read_only(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        if action != "estimate" {
            return None;
        }
        let g = |k: &str| args.get(k).and_then(Json::as_f64);
        if let Some(v) = g("watts") {
            self.watts = v as f32;
        }
        if let Some(v) = g("price_kwh") {
            self.price = v as f32;
        }
        if let Some(v) = g("grams_kwh") {
            self.grams = v as f32;
        }
        if let Some(v) = g("train_tflops") {
            self.tflops = v as f32;
        }
        if let Some(v) = g("train_tokens") {
            self.train_log = v.max(1.0).log10() as f32;
        }
        self.loaded_at = -10.0;
        self.refresh(ctx);
        Some(self.context(ctx))
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.refresh(ctx);
        let t = ui.theme.clone();
        let r = super::header(ui, r, &tr("Cost & carbon"), &tr("What running and training this model costs in energy, money and CO₂. Energy per token is power divided by speed; a token takes about 2 operations per parameter to run and 6 to train. Every number is an estimate, with its inputs below."));
        if ctx.model.is_none() {
            super::empty(ui, r, &tr("No model open"), &tr("Open a model to estimate its cost."));
            return;
        }
        let i = self.inputs(ctx);
        let e = cost::estimate(&i);
        let mut y = r.y;
        let tiles = Rect::new(r.x, y, r.w, 64.0).columns(4, 10.0);
        let speed = format!("{:.1}", e.tokens_per_s);
        stat(ui, tiles[0], &if e.measured { tr("Tokens per second (measured)") } else { tr("Tokens per second (estimated)") }, &speed);
        stat(ui, tiles[1], &tr("Energy per token"), &format!("{:.3} J", e.joules_per_token));
        stat(ui, tiles[2], &tr("Per million tokens"), &format!("{:.3} kWh · {:.3}", e.kwh_per_million, e.cost_per_million));
        stat(ui, tiles[3], &tr("CO₂ per million tokens"), &format!("{:.0} g", e.grams_per_million));
        y += 76.0;
        // Live: everything this model has written so far, climbing as generations finish.
        let (tok, joules, money, grams) = cost::session(&self.runs, &i);
        let (tok, joules, money, grams) = (tok + 0.0, joules + 0.0, money + 0.0, grams + 0.0);
        let so_far = ui.panel(Rect::new(r.x, y, r.w, 104.0), &tr("So far with this model"));
        let cols = so_far.columns(4, 10.0);
        for (c, label, value) in [(cols[0], tr("Tokens written"), util::count(tok)), (cols[1], tr("Energy"), format!("{:.1} J", joules)), (cols[2], tr("Cost"), format!("{:.6}", money)), (cols[3], tr("CO₂"), format!("{:.3} g", grams))] {
            ui.label(Rect::new(c.x, c.y, c.w, 16.0), &label, 11.5, Font::Regular, t.ink2);
            ui.label(Rect::new(c.x, c.y + 18.0, c.w, 24.0), &value, 18.0, Font::Bold, t.ink);
        }
        if self.runs.is_empty() {
            ui.label(Rect::new(so_far.x, so_far.y + 50.0, so_far.w, 16.0), &tr("Nothing written yet: generations in Live or Chat are counted here as they finish."), 11.5, Font::Regular, t.muted);
        }
        y += 116.0;
        // Inputs.
        let inputs = ui.panel(Rect::new(r.x, y, r.w, 206.0), &tr("Inputs"));
        let sliders: [(&str, String, u64, f32, f32); 5] = [
            (mark("Device power"), format!("{:.0} W", self.watts), id("cost-w"), 5.0, 700.0),
            (mark("Electricity price per kWh"), format!("{:.2}", self.price), id("cost-p"), 0.0, 1.0),
            (mark("Grid carbon, g CO₂ per kWh"), format!("{:.0}", self.grams), id("cost-g"), 0.0, 1000.0),
            (mark("Training throughput, TFLOP/s"), format!("{:.0}", self.tflops), id("cost-f"), 1.0, 1000.0),
            (mark("Training tokens"), util::count(10f64.powf(self.train_log as f64)), id("cost-d"), 6.0, 13.0),
        ];
        let mut vals = [self.watts, self.price, self.grams, self.tflops, self.train_log];
        for (k, (label, shown, wid, lo, hi)) in sliders.iter().enumerate() {
            let yy = inputs.y + k as f32 * 32.0;
            ui.label(ui.at(inputs, 0.0, 230.0, yy + 4.0, 18.0), &tr(label), 12.0, Font::Regular, t.ink2);
            ui.slider(*wid, ui.at(inputs, 240.0, (inputs.w - 340.0).max(80.0), yy, 26.0), &mut vals[k], *lo, *hi);
            ui.label(ui.at(inputs, inputs.w - 90.0, 90.0, yy + 4.0, 18.0), shown, 12.0, Font::Medium, t.ink);
        }
        [self.watts, self.price, self.grams, self.tflops, self.train_log] = vals;
        y += 218.0;
        // Training.
        let train = ui.panel(Rect::new(r.x, y, r.w, 84.0), &trf("Training on {} tokens", &[&util::count(i.train_tokens)]));
        let cols = train.columns(4, 10.0);
        for (c, label, value) in [(cols[0], tr("Compute"), format!("{:.2e} FLOPs", e.train_flops)), (cols[1], tr("Time"), format!("{:.1} h", e.train_hours)), (cols[2], tr("Energy"), format!("{:.2} kWh · {:.2}", e.train_kwh, e.train_cost)), (cols[3], tr("CO₂"), format!("{:.2} kg", e.train_kg))] {
            ui.label(Rect::new(c.x, c.y, c.w, 16.0), &label, 11.5, Font::Regular, t.ink2);
            ui.label(Rect::new(c.x, c.y + 18.0, c.w, 24.0), &value, 16.0, Font::Bold, t.ink);
        }
        y += 96.0;
        let note = if e.measured { trf("Speed from {} finished generations of this model.", &[&self.runs.len()]) } else { trf("Speed estimated from memory bandwidth ({} GB/s, 60% used): run a generation to measure it.", &[&format!("{:.0}", i.bandwidth_gbs.unwrap_or(100.0))]) };
        ui.paragraph(ui.at(r, 0.0, r.w.min(900.0), y, 18.0), &note, 11.5, Font::Regular, t.muted);
    }
}
