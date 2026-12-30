//! Fingerprint and Cost & carbon (a file each), and the Model zoo, whose work is in
//! `analysis::zoo`.

use std::path::PathBuf;

use modeldive_analysis::zoo;
use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::{ActionSpec, View};
use crate::components::stagecraft::{self, Sign};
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
    /// How many models the picture last showed, and when that changed.
    seen: usize,
    since: f64,
}

/// Lay `weights` (largest first) out in `r`: the list is cut where its two parts weigh most
/// alike, the room is cut across its longer side in the same proportion, and each part is laid
/// out in its piece.
fn tiles(r: Rect, weights: &[f64], from: usize, out: &mut [Rect]) {
    match weights.len() {
        0 => return,
        1 => {
            out[from] = r;
            return;
        }
        _ => {}
    }
    let total: f64 = weights.iter().sum();
    let (mut cut, mut acc) = (1, weights[0]);
    while cut < weights.len() - 1 && acc + weights[cut] / 2.0 < total / 2.0 {
        acc += weights[cut];
        cut += 1;
    }
    let share = (acc / total.max(1e-9)) as f32;
    let (a, b) = if r.w >= r.h { r.take_left(r.w * share) } else { r.take_top(r.h * share) };
    tiles(a, &weights[..cut], from, out);
    tiles(b, &weights[cut..], from + cut, out);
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
        y += 40.0;
        let dups = zoo::duplicates(&self.entries);
        let dup_of: std::collections::HashSet<usize> = dups.iter().flat_map(|g| g.iter().copied()).collect();
        let needle = self.filter.to_lowercase();
        let rows: Vec<usize> = (0..self.entries.len()).filter(|&i| needle.is_empty() || self.entries[i].name.to_lowercase().contains(&needle) || self.entries[i].format.contains(&needle)).collect();
        // Bytes by format: each format has its colour, on the chips and on the shelf.
        let mut by_format: Vec<(String, u64)> = Vec::new();
        for e in &self.entries {
            match by_format.iter_mut().find(|f| f.0 == e.format) {
                Some(f) => f.1 += e.bytes,
                None => by_format.push((e.format.clone(), e.bytes)),
            }
        }
        by_format.sort_by_key(|f| std::cmp::Reverse(f.1));
        let tint = |format: &str| t.palette[by_format.iter().position(|f| f.0 == format).unwrap_or(0) % 8];
        // The picture: the disk as a floor, every model a tile as large as the room it takes.
        let now = ui.input.time;
        if self.seen != rows.len() {
            self.seen = rows.len();
            self.since = now;
        }
        let grow = if now > 0.0 { ((now - self.since) / 0.6).clamp(0.0, 1.0) as f32 } else { 1.0 };
        if grow < 1.0 {
            ui.state.animating = true;
        }
        // The list under it is a short strip: four rows show, the rest scroll.
        let strip = 46.0 + 32.0 * rows.len().clamp(1, 4) as f32;
        // A handful of models are cards of a fair size, not one flat floor: the stage is as
        // tall as they need and the list has the rest.
        let few = rows.len() <= 6;
        let stage = Rect::new(r.x, y, r.w, if few { 250.0_f32.min((r.bottom() - y - 80.0).max(150.0)) } else { (r.bottom() - y - strip).max(150.0) });
        stagecraft::ground(ui, stage);
        let mut chips = vec![
            (format!("{} {}", if running { tr("Models found so far") } else { tr("Models found") }, self.entries.len()), Some(t.series), String::new()),
            (format!("{} {}", tr("On disk"), util::bytes(self.total() as f64)), None, String::new()),
            (format!("{} {} · {}", tr("Copies"), dups.len(), util::bytes(self.wasted() as f64)), if dups.is_empty() { None } else { Some(t.warning) }, tr("Space taken by copies")),
        ];
        chips.extend(by_format.iter().take(6).map(|(f, b)| (format!("{f} {}", util::bytes(*b as f64)), Some(tint(f)), String::new())));
        stagecraft::chips(ui, stage, 10.0, &chips);
        let floor = stage.pad(10.0, 44.0, 10.0, 10.0);
        let mut open = None;
        let mut big: Vec<usize> = rows.clone();
        big.sort_by_key(|&i| std::cmp::Reverse(self.entries[i].bytes));
        big.truncate(80);
        let weights: Vec<f64> = big.iter().map(|&i| (self.entries[i].bytes as f64).max(1.0)).collect();
        let mut places = vec![Rect::new(0.0, 0.0, 0.0, 0.0); big.len()];
        if few {
            let most = weights.iter().cloned().fold(1.0, f64::max);
            let mut x = 0.0;
            for (k, w) in weights.iter().enumerate() {
                let u = (w / most).sqrt() as f32;
                let (cw, chh) = ((150.0 + 130.0 * u).min(floor.w), (floor.h * (0.6 + 0.4 * u)).min(floor.h));
                if x + cw <= floor.w + 0.5 {
                    places[k] = ui.at(floor, x, cw, floor.bottom() - chh, chh);
                }
                x += cw + 10.0;
            }
        } else {
            tiles(floor, &weights, 0, &mut places);
        }
        for (k, &i) in big.iter().enumerate() {
            let e = &self.entries[i];
            let full = places[k].inset(2.0);
            if full.w < 3.0 || full.h < 3.0 {
                continue;
            }
            // A tile opens from its middle when the list changes.
            let cell = Rect::new(full.x + full.w * (1.0 - grow) / 2.0, full.y + full.h * (1.0 - grow) / 2.0, full.w * grow, full.h * grow);
            let c = tint(&e.format);
            let hover = ui.hover(full);
            ui.canvas.fill_round_rect(cell, 8.0_f32.min(cell.w / 3.0), t.surface.mix(c, if hover { 0.5 } else if t.dark { 0.34 } else { 0.24 }));
            ui.canvas.stroke_round_rect(cell, 8.0_f32.min(cell.w / 3.0), if dup_of.contains(&i) { 2.0 } else { 1.0 }, if dup_of.contains(&i) { t.warning } else { c.with_alpha(0.6) });
            if grow >= 1.0 && cell.w > 110.0 && cell.h > 96.0 {
                // What kind of file it is, as a sign that moves when pointed at.
                let kind = match e.format.as_str() { "gguf" => Sign::Table, "safetensors" => Sign::Dots, "onnx" => Sign::States, "mlx" => Sign::Orbit, _ => Sign::Reads };
                stagecraft::sign(ui, Rect::new(cell.x + 10.0, cell.bottom() - 40.0, 30.0, 30.0), kind, if hover { now as f32 } else { 0.6 }, c);
                ui.state.animating |= hover;
            }
            if grow >= 1.0 && cell.w > 70.0 && cell.h > 24.0 {
                let two = cell.h > 46.0;
                ui.label(Rect::new(cell.x + 8.0, cell.y + if two { 6.0 } else { (cell.h - 18.0) / 2.0 }, cell.w - 16.0, 18.0), &e.name, 12.0, Font::Medium, t.ink);
                if two {
                    ui.label(Rect::new(cell.x + 8.0, cell.y + 24.0, cell.w - 16.0, 16.0), &format!("{} · {}", util::bytes(e.bytes as f64), e.format), 11.0, Font::Regular, t.ink2);
                }
            }
            ui.tooltip(full, format!("{} · {} · {}\n{}", e.name, e.format, util::bytes(e.bytes as f64), e.path.display()));
            if hover {
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            if ui.clicked(full) {
                open = Some(e.path.clone());
            }
        }
        if running && big.is_empty() {
            // Nothing found yet: the floor is swept while the folders are read.
            let u = (now * 0.6).fract() as f32;
            ui.canvas.fill_round_rect(Rect::new(floor.x + (floor.w - 80.0) * u, floor.y, 80.0, floor.h), 8.0, t.series.with_alpha(0.10));
        }
        y = stage.bottom() + 10.0;
        ui.text_field(id("zoo-filter"), ui.at(r, 0.0, 260.0_f32.min(r.w), y, 28.0), &mut self.filter, &tr("Filter by name or format"));
        y += 36.0;
        let body = Rect::new(r.x, y, r.w, (r.bottom() - y).max(40.0));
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
