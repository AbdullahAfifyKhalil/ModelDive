//! Fingerprint and Cost & carbon (a file each), and the Model zoo, whose work is in
//! `analysis::zoo`.

use std::path::PathBuf;

use modeldive_analysis::zoo;
use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::{stat, ActionSpec, View};
use crate::jobs::Stream;
use crate::lang::{mark, tr};
use crate::util;
use crate::Ctx;

#[path = "kinship.rs"]
mod kinship;
pub use kinship::Fingerprint;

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
                let (label, room) = (tr("Open"), row.w * 0.14 - 8.0);
                let bw = ui.button_width(&label).clamp(60.0, room.max(60.0));
                if ui.button(ui.at(row, row.w - bw - 4.0, bw, row.y + 3.0, 24.0), &label, ButtonKind::Normal) {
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

#[path = "costmeter.rs"]
mod costmeter;
pub use costmeter::CostMeter;
