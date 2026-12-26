//! Architecture map: how the open model is stored on disk, byte by byte, and how those bytes map
//! to the network's layers.
//!
//! A byte-proportional strip of each file (zoom with the wheel or the buttons, drag to pan, the
//! minimap below shows where you are), coloured by what each region holds: magic, header,
//! metadata, tokenizer, tensor table, padding, tensor data, index, config, graph. Beside it the
//! logical layers (click one to light its tensors in the strip), the regions of the file, and the
//! chosen region in detail: offsets, length, alignment, dtype and shape, and for a quantised
//! tensor its block layout drawn bit by bit. Tensors open in Tensors, layers in Architecture.
//!
//! Examples: a tiny model generated in every format (`layout::templates`), with a guided
//! walkthrough, works with no model open. Live: "Watch" follows a file being written (a
//! conversion's output) and lights the bytes as they arrive; regions the header declares but
//! the file does not hold yet are hatched.

use std::path::PathBuf;
use std::sync::Arc;

use modeldive_core::layout::{self, templates, Kind, Layout};
use modeldive_core::Json;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{ButtonKind, Font, Theme, Ui};

use super::{ActionSpec, Section, View};
use crate::jobs::Job;
use crate::lang::{mark, tr, tr_dyn, tr_s, trf};
use crate::util::bytes;
use crate::workspace::Target;
use crate::{Ctx, ModelKind};

/// Template titles, translated in the picker.
const TEMPLATE_TITLES: [&str; 7] = [mark("GGUF (llama.cpp), Q8_0 and Q4_K"), mark("safetensors"), mark("Hugging Face GPTQ folder, two shards and an index"), mark("MLX 4-bit folder"), mark("PyTorch zip checkpoint"), mark("ONNX"), mark("NumPy .npy")];

/// One step of a walkthrough: the file (name contains), the region kind and label prefix it
/// points at, and what to say.
type Step = (&'static str, Kind, &'static str, &'static str);

fn steps(template: &str) -> &'static [Step] {
    match template {
        "gguf" => {
            const S: &[Step] = &[
            ("", Kind::Magic, "magic", mark("Every GGUF file starts with the four bytes GGUF, then a version number and two counts: how many tensors and how many metadata entries follow.")),
            ("", Kind::Metadata, "general.architecture", mark("Metadata is a list of key/value pairs. general.architecture names the model family; keys that start with that name (llama.block_count…) give the shape of the network.")),
            ("", Kind::Tokenizer, "tokenizer.ggml.tokens", mark("The tokenizer travels inside the file: tokenizer.ggml.tokens is an array of every token string, with merges, scores and special token ids beside it.")),
            ("", Kind::Table, "info: blk.0.attn_q.weight", mark("The tensor table: for each tensor its name, dimensions, type and offset into the data section. No values yet, only where to find them.")),
            ("", Kind::Padding, "padding", mark("Zero bytes pad the header to general.alignment (32 here), so the data section and every tensor start on an aligned boundary and can be memory-mapped.")),
            ("", Kind::Tensor, "blk.0.ffn_down.weight", mark("A Q4_K tensor: super-blocks of 256 weights in 144 bytes each, a scale and a minimum for the block, 6-bit scales for its eight sub-blocks, then the 4-bit values. The block is drawn bit by bit in the detail panel.")),
        ];
            S
        }
        "safetensors" => {
            const S: &[Step] = &[
            ("", Kind::Header, "header length", mark("Eight bytes: the length of the JSON header that follows, as a little-endian 64-bit integer.")),
            ("", Kind::Metadata, "JSON header", mark("The JSON header names each tensor with its dtype, shape and data_offsets (start and end within the data that follows); __metadata__ holds free-form strings.")),
            ("", Kind::Padding, "padding", mark("Spaces pad the header so the data starts on an 8-byte boundary.")),
            ("", Kind::Tensor, "layers.0.mlp.weight", mark("Then the raw values, tensor after tensor, with nothing between them. Reading a tensor is one seek and one read, or a memory map.")),
        ];
            S
        }
        "hf_gptq" => {
            const S: &[Step] = &[
            ("config.json", Kind::Config, "", mark("config.json describes the network; its quantization_config says GPTQ, 4 bits, groups of 32.")),
            ("index", Kind::Index, "", mark("model.safetensors.index.json maps every tensor name to the shard that holds it, so a large model can be split into several files.")),
            ("00001", Kind::Tensor, "model.layers.0.self_attn.q_proj.qweight", mark("GPTQ keeps each linear layer as qweight (eight 4-bit values per int32), qzeros (packed zero points), scales (one per group and output column) and g_idx (the group of each input row).")),
        ];
            S
        }
        "mlx" => {
            const S: &[Step] = &[
            ("config.json", Kind::Config, "", mark("config.json's quantization entry says how the weights are stored: 4 bits in groups of 32.")),
            ("model.safetensors", Kind::Tensor, "model.layers.0.self_attn.q_proj.weight", mark("An MLX quantised layer is three tensors: weight holds the values packed eight to a 32-bit word, scales and biases one f16 each per group, so w = q · scale + bias.")),
            ("tokenizer", Kind::Tokenizer, "", mark("The tokenizer and its settings are plain files beside the weights.")),
        ];
            S
        }
        "pytorch" => {
            const S: &[Step] = &[
            ("", Kind::Container, "local header", mark("A PyTorch checkpoint is a zip archive. Every member starts with a local header; torch.save pads them so each member's data begins on a 64-byte boundary.")),
            ("", Kind::Graph, "", mark("data.pkl is a pickle of the state dict: for each tensor its storage key, offset, shape and strides. ModelDive reads it with its own parser and never runs it.")),
            ("", Kind::Tensor, "layers.0.fc.weight", mark("Each storage is a member under data/ holding raw little-endian values. A tensor is a window into one storage; several tensors can share one.")),
            ("", Kind::Table, "central directory", mark("At the end, the central directory lists every member and where its header is.")),
        ];
            S
        }
        "onnx" => {
            const S: &[Step] = &[
            ("", Kind::Header, "ir_version", mark("ONNX is a protobuf message: each field is a tag (field number and wire type) and a value. ir_version and producer_name come first.")),
            ("", Kind::Graph, "nodes", mark("The graph holds the operators in order (MatMul, Relu…), each naming its inputs and outputs.")),
            ("", Kind::Tensor, "layers.0.W", mark("Weights are initializers: a TensorProto with dims, a data type and raw_data. Large models move raw_data to an external file and keep its location and offset here.")),
        ];
            S
        }
        "npy" => {
            const S: &[Step] = &[
            ("", Kind::Magic, "magic", mark("A .npy file starts with the byte 0x93, the letters NUMPY and a version.")),
            ("", Kind::Metadata, "header dict", mark("The header is a Python dict literal: dtype ('<f4' is little-endian float32), memory order and shape, padded so the data is 64-byte aligned.")),
            ("", Kind::Tensor, "", mark("Then the values, all of them, in one block.")),
        ];
            S
        }
        _ => &[],
    }
}

fn kind_name(k: Kind) -> &'static str {
    match k {
        Kind::Magic => mark("magic"),
        Kind::Header => mark("header"),
        Kind::Metadata => mark("metadata"),
        Kind::Tokenizer => mark("tokenizer"),
        Kind::Table => mark("tensor table"),
        Kind::Padding => mark("padding"),
        Kind::Tensor => mark("tensor data"),
        Kind::Index => mark("index"),
        Kind::Config => mark("config"),
        Kind::Graph => mark("graph"),
        Kind::Container => mark("container"),
        Kind::Other => mark("other"),
    }
}

fn kind_color(t: &Theme, k: Kind) -> Color {
    let p = &t.palette;
    match k {
        Kind::Magic => p[6],
        Kind::Header => p[4],
        Kind::Metadata => p[1],
        Kind::Tokenizer => p[3],
        Kind::Table => p[5],
        Kind::Padding => t.grid,
        Kind::Tensor => p[0],
        Kind::Index | Kind::Config => p[2],
        Kind::Graph => p[7],
        Kind::Container => t.axis.with_alpha(0.5),
        Kind::Other => t.muted.with_alpha(0.35),
    }
}

/// A file being written, followed live.
struct Watch {
    path: PathBuf,
    size: u64,
    checked: f64,
    /// (time, from, to): bytes that arrived, lit for a moment.
    arrived: Vec<(f64, u64, u64)>,
    since: f64,
}

#[derive(Default)]
pub struct ArchMap {
    /// The map of the open model, built in the background.
    job: Option<Job<Arc<Layout>>>,
    built_for: Option<PathBuf>,
    /// The example shown instead of the model (index into TEMPLATES), and its map and path.
    template: Option<usize>,
    example: Option<(Result<Arc<Layout>, String>, PathBuf)>,
    step: usize,
    file: usize,
    region: Option<usize>,
    layer: Option<usize>,
    /// Bytes per point is size / (width · zoom); `start` is the first byte shown.
    zoom: f64,
    start: f64,
    drag: Option<(f32, f64)>,
    watch: Option<Watch>,
    watch_job: Option<Job<Arc<Layout>>>,
    watched: Option<Arc<Layout>>,
    /// Nobody has chosen a file yet.
    fresh: bool,
}

impl ArchMap {
    /// The map shown now: a watched file's, an example's, or the open model's.
    fn layout(&self) -> Option<Arc<Layout>> {
        if self.watch.is_some() {
            return self.watched.clone();
        }
        if self.template.is_some() {
            return self.example.as_ref().and_then(|(r, _)| r.as_ref().ok().cloned());
        }
        self.job.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok().cloned())
    }

    /// Why there is no map, when building it failed.
    fn failure(&self) -> Option<String> {
        if self.watch.is_some() {
            return None;
        }
        if self.template.is_some() {
            return self.example.as_ref().and_then(|(r, _)| r.as_ref().err().cloned());
        }
        self.job.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().err().cloned())
    }

    fn set_template(&mut self, i: usize) {
        let (id, _) = templates::TEMPLATES[i.min(templates::TEMPLATES.len() - 1)];
        let dir = crate::settings::dir().join("architecture-map").join(id);
        let r = templates::write(id, &dir).and_then(|p| layout::build(&p).map(|l| (Arc::new(l), p)));
        self.example = Some(match r {
            Ok((l, p)) => (Ok(l), p),
            Err(e) => (Err(e.to_string()), dir),
        });
        self.template = Some(i);
        self.watch = None;
        self.step = 0;
        self.go_step();
    }

    fn reset_view(&mut self) {
        self.file = 0;
        self.fresh = true;
        self.region = None;
        self.layer = None;
        self.zoom = 1.0;
        self.start = 0.0;
    }

    /// Select the region a walkthrough step points at and bring it into view.
    fn go_step(&mut self) {
        self.reset_view();
        let Some(i) = self.template else { return };
        let Some(&(file, kind, label, _)) = steps(templates::TEMPLATES[i].0).get(self.step) else { return };
        let Some(l) = self.layout() else { return };
        for (fi, f) in l.files.iter().enumerate() {
            if !f.name.contains(file) {
                continue;
            }
            if let Some(ri) = f.regions.iter().position(|r| r.kind == kind && r.label.starts_with(label)) {
                self.file = fi;
                self.fresh = false;
                self.region = Some(ri);
                self.focus(&l);
                return;
            }
        }
    }

    /// Zoom so the chosen region fills about a third of the strip (whole file for big regions).
    fn focus(&mut self, l: &Layout) {
        let (Some(f), Some(ri)) = (l.files.get(self.file), self.region) else { return };
        let Some(r) = f.regions.get(ri) else { return };
        let total = extent(l, self.file) as f64;
        let span = (r.len as f64 * 3.0).max(total / 4000.0).max(64.0).min(total);
        self.zoom = (total / span).max(1.0);
        self.start = (r.start as f64 + r.len as f64 / 2.0 - span / 2.0).clamp(0.0, (total - span).max(0.0));
    }

    fn select_tensor(&mut self, l: &Layout, name: &str) -> bool {
        match l.tensor_region(name) {
            Some((fi, ri)) => {
                self.file = fi;
                self.fresh = false;
                self.region = Some(ri);
                self.layer = l.tensors.iter().find(|t| t.name == name).map(|t| t.layer);
                self.focus(l);
                true
            }
            None => false,
        }
    }

    fn ensure_built(&mut self, ctx: &Ctx) {
        let Some(m) = &ctx.model else { return };
        if self.built_for.as_deref() == Some(m.path.as_path()) {
            return;
        }
        self.built_for = Some(m.path.clone());
        let p = m.path.clone();
        self.job = Some(Job::spawn(move |_| layout::build(&p).map(Arc::new).map_err(|e| e.to_string())).named(&tr("Mapping the file")));
        self.reset_view();
    }

    /// Poll the watched file; rebuild its map when it grew.
    fn poll_watch(&mut self, now: f64) {
        if let Some(j) = self.watch_job.as_mut() {
            if let Some(r) = j.done() {
                if let Ok(l) = r {
                    self.watched = Some(l.clone());
                }
                self.watch_job = None;
            }
        }
        let Some(w) = self.watch.as_mut() else { return };
        if now - w.checked < 0.5 || self.watch_job.is_some() {
            return;
        }
        w.checked = now;
        let size = std::fs::metadata(&w.path).map(|m| m.len()).unwrap_or(0);
        if size != w.size || self.watched.is_none() && size > 0 {
            if size > w.size {
                w.arrived.push((now, w.size, size));
            }
            w.size = size;
            let p = w.path.clone();
            self.watch_job = Some(Job::spawn(move |_| layout::build(&p).map(Arc::new).map_err(|e| e.to_string())));
        }
        w.arrived.retain(|a| now - a.0 < 1.5);
    }

    fn start_watch(&mut self, path: &str, now: f64) {
        self.watch = Some(Watch { path: PathBuf::from(path), size: 0, checked: -1.0, arrived: Vec::new(), since: now });
        self.watched = None;
        self.template = None;
        self.reset_view();
    }
}

/// The end of the last byte the map of file `fi` describes (past the file's size when the
/// header declares data not written yet).
fn extent(l: &Layout, fi: usize) -> u64 {
    l.files.get(fi).map_or(1, |f| f.regions.iter().map(|r| r.end()).max().unwrap_or(0).max(f.size).max(1))
}

fn hex(n: u64) -> String {
    format!("0x{n:X}")
}

impl View for ArchMap {
    fn name(&self) -> &'static str {
        mark("Architecture map")
    }
    fn group(&self) -> &'static str {
        mark("Model")
    }
    fn hint(&self) -> &'static str {
        mark("How the model is stored on disk, byte by byte")
    }
    fn section(&self) -> Section {
        Section::Inspect
    }
    fn applies(&self, _kind: ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn reset(&mut self) {
        *self = ArchMap::default();
    }
    fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none())
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let now = ui.input.time;
        if ctx.model.is_none() && self.template.is_none() && self.watch.is_none() {
            self.set_template(0);
        }
        if self.template.is_none() {
            self.ensure_built(ctx);
        }
        if let Some(j) = self.job.as_mut() {
            j.running();
        }
        self.poll_watch(now);
        if self.watch.is_some() || self.busy() {
            ui.state.animating = true;
        }
        let body = super::header(ui, r, &tr("Architecture map"), &tr("How the model's file is laid out: header, metadata, tokenizer, tensor table, alignment and the data of every tensor, mapped to the layers they belong to. Scroll on the strip to zoom, drag to pan, click a region."));
        // The bar: model or example, template picker, file picker, zoom, watch.
        let mut y = body.y;
        let mut x = 0.0;
        let sources = [mark("Open model"), mark("Examples")];
        let chosen = if self.template.is_some() { 1 } else { 0 };
        if ctx.model.is_some() || self.watch.is_some() {
            let w = 220.0;
            if let Some(c) = super::segmented(ui, ui.at(body, x, w, y, 30.0), &sources, chosen) {
                if c == 1 && self.template.is_none() {
                    self.set_template(0);
                } else if c == 0 {
                    self.template = None;
                    self.watch = None;
                    self.reset_view();
                }
            }
            x += w + 12.0;
        }
        if let Some(i) = self.template {
            let names: Vec<String> = TEMPLATE_TITLES.iter().map(|s| tr(s)).collect();
            let w = if ctx.model.is_none() { (body.w - 490.0).clamp(180.0, 310.0) } else { 330.0 };
            if let Some(c) = ui.dropdown(modeldive_ui::id("archmap-template"), ui.at(body, x, w, y, 30.0), &names, i) {
                self.set_template(c);
            }
            x += w + 10.0;
            let badge_x = ui.at(body, x, 72.0, y + 5.0, 20.0).x;
            let bw = ui.badge(badge_x, y + 5.0, tr_s("Example"), t.warning);
            x += bw + 10.0;
            if ctx.model.is_none() {
                let dl = tr_s("Try Demo Model");
                let dw = ui.button_width(dl) + 4.0;
                if x + dw + 160.0 < body.w {
                    let dr = ui.at(body, x, dw, y, 30.0);
                    if ui.button(dr, dl, ButtonKind::Normal) {
                        match crate::demo_model::ensure() {
                            Ok(dir) => {
                                self.template = None;
                                self.watch = None;
                                self.reset_view();
                                ctx.opening = Some(crate::open(dir));
                            }
                            Err(e) => ctx.notify(modeldive_ui::NoticeKind::Error, e),
                        }
                    }
                    if ui.hover(dr) {
                        ui.tooltip(dr, tr_s("Open ModelDive's built-in <1 MB Transformer offline in 0.1 s"));
                    }
                    x += dw + 8.0;
                }
                let ol = tr_s("Open a model…");
                let ow = ui.button_width(ol);
                if x + ow + 160.0 < body.w && ui.button(ui.at(body, x, ow, y, 30.0), ol, ButtonKind::Ghost) {
                    modeldive_ui::request_open(true);
                }
                x += ow + 10.0;
            }
        }
        let Some(l) = self.layout() else {
            let area = Rect::new(body.x, y + 44.0, body.w, body.h - 44.0);
            if let Some(w) = &self.watch {
                super::empty(ui, area, &tr("Waiting for the file"), &trf("Watching {}: the map appears once its header is written.", &[&w.path.display()]));
            } else if let Some(e) = self.failure() {
                super::error(ui, area, &e);
            } else {
                super::working(ui, area, &tr("Mapping the file"), 0.3);
            }
            return;
        };
        if l.files.len() > 1 {
            let names: Vec<String> = l.files.iter().map(|f| format!("{} · {}", f.name, bytes(f.size as f64))).collect();
            let w = 300.0f32.min(body.w - x - 260.0).max(160.0);
            if let Some(c) = ui.dropdown(modeldive_ui::id("archmap-file"), ui.at(body, x, w, y, 30.0), &names, self.file.min(l.files.len() - 1)) {
                self.file = c;
                self.region = None;
                self.zoom = 1.0;
                self.start = 0.0;
            }
        }
        self.file = self.file.min(l.files.len().saturating_sub(1));
        // Open on the file that holds the most weights, not on the first name in the folder.
        if self.fresh && self.template.is_none() {
            let mut held = vec![0u64; l.files.len()];
            for p in &l.tensors {
                if let Some(h) = p.file.and_then(|f| held.get_mut(f)) {
                    *h += p.len;
                }
            }
            if let Some(best) = (0..held.len()).max_by_key(|&i| (held[i], std::cmp::Reverse(i))) {
                self.file = best;
            }
        }
        self.fresh = false;
        // Zoom and watch buttons at the trailing end.
        let mut bx = 0.0;
        for (label, what) in [("+", 0), ("−", 1), (mark("Fit"), 2)] {
            let text = if what == 2 { tr(label) } else { label.to_string() };
            let w = ui.button_width(&text) + 6.0;
            let br = Rect::new(if ui.state.rtl { body.x + bx } else { body.right() - bx - w }, y, w, 30.0);
            if ui.button(br, &text, ButtonKind::Normal) {
                let total = extent(&l, self.file) as f64;
                let mid = self.start + total / self.zoom / 2.0;
                self.zoom = match what {
                    0 => (self.zoom * 2.0).min(total / 16.0).max(1.0),
                    1 => (self.zoom / 2.0).max(1.0),
                    _ => 1.0,
                };
                let span = total / self.zoom;
                self.start = (mid - span / 2.0).clamp(0.0, (total - span).max(0.0));
            }
            bx += w + 6.0;
        }
        y += 42.0;
        // Framed Byte-Map Studio Card: summary metrics, interactive byte strip, minimap & legend.
        let map_card_h = 152.0;
        let map_card = Rect::new(body.x, y, body.w, map_card_h);
        ui.canvas.fill_round_rect(map_card, 10.0, t.surface);
        if t.high_contrast {
            ui.canvas.stroke_round_rect(map_card, 10.0, 1.0, t.border);
        }
        let mp = map_card.pad(14.0, 10.0, 14.0, 10.0);
        let mut my = mp.y;

        // Top bar inside Byte-Map card: icon + title + single-line scrollable summary pills.
        let ic_r = ui.at(mp, 0.0, 22.0, my + 1.0, 22.0);
        ui.canvas.fill_round_rect(ic_r, 6.0, t.series.with_alpha(if t.dark { 0.16 } else { 0.11 }));
        ui.canvas.fill_round_rect(Rect::new(ic_r.x + 4.0, ic_r.y + 5.0, 5.0, 12.0), 1.5, t.series);
        ui.canvas.fill_round_rect(Rect::new(ic_r.x + 10.5, ic_r.y + 5.0, 7.5, 5.0), 1.5, t.good);
        ui.canvas.fill_round_rect(Rect::new(ic_r.x + 10.5, ic_r.y + 12.0, 7.5, 5.0), 1.5, t.palette[4]);
        let map_title = tr("File Byte Map");
        let mtw = ui.text_width(&map_title, 12.5, Font::Bold) + 10.0;
        ui.label(ui.at(mp, 28.0, mtw, my + 3.0, 18.0), &map_title, 12.5, Font::Bold, t.ink);

        let mut chips = vec![
            (tr("Format"), tr_dyn(&l.format).to_uppercase()),
            (tr("Files"), l.files.len().to_string()),
            (tr("Size"), bytes(l.total_bytes() as f64)),
            (tr("Tensors"), l.tensors.len().to_string()),
            (tr("Layers"), l.layers.iter().filter(|x| x.number.is_some()).count().to_string()),
        ];
        if let Some(w) = &self.watch {
            chips.push((tr("Watching"), format!("{} · {:.0} s", bytes(w.size as f64), now - w.since)));
        }
        let chip_strs: Vec<String> = chips.iter().map(|(k, v)| format!("{k}  {v}")).collect();
        let cwidths: Vec<f32> = chip_strs.iter().map(|s| ui.text_width(s, 10.5, Font::Mono) + 16.0).collect();
        let ctotal: f32 = cwidths.iter().sum::<f32>() + (cwidths.len().saturating_sub(1)) as f32 * 6.0;
        let strip_chips = ui.at(mp, 30.0 + mtw, (mp.w - 30.0 - mtw).max(80.0), my, 24.0);
        crate::components::hstrip(ui, modeldive_ui::id("archmap-chips-strip"), strip_chips, ctotal, t.surface, |ui, sr, sx| {
            let mut ox = 0.0f32;
            for ((k, v), &w) in chips.iter().zip(&cwidths) {
                let cr = ui.at(sr, ox - sx, w, sr.y + 1.0, 22.0);
                ui.canvas.fill_round_rect(cr, 11.0, t.inset);
                if t.high_contrast {
                    ui.canvas.stroke_round_rect(cr, 11.0, 1.0, t.border);
                }
                let kw = ui.text_width(k, 10.5, Font::Medium);
                ui.label(ui.at(cr, 8.0, kw + 2.0, cr.y, cr.h), k, 10.5, Font::Medium, t.muted);
                ui.label(ui.at(cr, 12.0 + kw, (cr.w - 18.0 - kw).max(12.0), cr.y, cr.h), v, 10.5, Font::Mono, t.ink);
                ox += w + 6.0;
            }
        });
        my += 30.0;

        // Interactive byte strip + minimap + single-line scrollable kind legend.
        let strip = Rect::new(mp.x, my, mp.w, 56.0);
        self.draw_strip(ui, &l, strip, now);
        my += 62.0;
        let mini = Rect::new(mp.x, my, mp.w, 10.0);
        self.draw_mini(ui, &l, mini);
        my += 16.0;
        let mut present: Vec<Kind> = l.files[self.file].regions.iter().map(|r| r.kind).collect();
        present.sort_by_key(|k| Kind::ALL.iter().position(|x| x == k));
        present.dedup();
        let leg_items: Vec<(String, Color)> = present.iter().map(|&k| (tr(kind_name(k)), kind_color(&t, k))).collect();
        let lwidths: Vec<f32> = leg_items.iter().map(|(s, _)| ui.text_width(s, 10.5, Font::Medium) + 30.0).collect();
        let ltotal: f32 = lwidths.iter().sum::<f32>() + (lwidths.len().saturating_sub(1)) as f32 * 6.0;
        crate::components::hstrip(ui, modeldive_ui::id("archmap-legend-strip"), Rect::new(mp.x, my, mp.w, 22.0), ltotal, t.surface, |ui, sr, sx| {
            let mut ox = 0.0f32;
            for ((lbl, col), &w) in leg_items.iter().zip(&lwidths) {
                let cr = ui.at(sr, ox - sx, w, sr.y + 1.0, 20.0);
                ui.canvas.fill_round_rect(cr, 10.0, col.with_alpha(if t.dark { 0.16 } else { 0.10 }));
                ui.canvas.fill_round_rect(ui.at(cr, 7.0, 8.0, cr.y + 6.0, 8.0), 2.5, *col);
                ui.label(ui.at(cr, 19.0, (cr.w - 23.0).max(12.0), cr.y, cr.h), lbl, 10.5, Font::Medium, t.ink2);
                ox += w + 6.0;
            }
        });
        y = map_card.bottom() + 10.0;

        // Walkthrough banner card with step indicator dots.
        if let Some(i) = self.template {
            let s = steps(templates::TEMPLATES[i].0);
            if let Some(&(_, _, _, text)) = s.get(self.step) {
                let card = Rect::new(body.x, y, body.w, 68.0);
                ui.canvas.fill_round_rect(card, 10.0, t.surface);
                if t.high_contrast {
                    ui.canvas.stroke_round_rect(card, 10.0, 1.0, t.series);
                }
                let inner = card.pad(14.0, 10.0, 14.0, 10.0);
                let bw = 84.0;
                let step_lbl = trf("Step {} of {}", &[&(self.step + 1), &s.len()]);
                let slw = ui.text_width(&step_lbl, 10.5, Font::Bold) + 16.0;
                let pill_r = ui.at(inner, 0.0, slw, inner.y, 19.0);
                ui.canvas.fill_round_rect(pill_r, 9.5, t.series.with_alpha(if t.dark { 0.24 } else { 0.14 }));
                ui.label_center(pill_r, &step_lbl, 10.5, Font::Bold, t.series_strong);
                // Step progress dots beside pill.
                let mut dx = slw + 10.0;
                for si in 0..s.len() {
                    let active = si == self.step;
                    let dw = if active { 14.0 } else { 6.0 };
                    ui.canvas.fill_round_rect(
                        ui.at(inner, dx, dw, inner.y + 6.5, 6.0),
                        3.0,
                        if active { t.series } else if si < self.step { t.series.with_alpha(0.45) } else { t.border },
                    );
                    dx += dw + 4.0;
                }
                ui.paragraph(
                    Rect::new(if ui.state.rtl { inner.x + 2.0 * bw + 18.0 } else { inner.x }, inner.y + 24.0, (inner.w - 2.0 * bw - 22.0).max(80.0), 34.0),
                    &tr_dyn(text),
                    12.5,
                    Font::Regular,
                    t.ink,
                );
                if ui.button_enabled(ui.at(inner, inner.w - 2.0 * bw - 8.0, bw, inner.y + 10.0, 28.0), &tr("Back"), ButtonKind::Normal, self.step > 0) {
                    self.step -= 1;
                    self.go_step();
                }
                if ui.button_enabled(ui.at(inner, inner.w - bw, bw, inner.y + 10.0, 28.0), &tr("Next"), ButtonKind::Primary, self.step + 1 < s.len()) {
                    self.step += 1;
                    self.go_step();
                }
                y = card.bottom() + 10.0;
            }
        }
        // Three framed studio columns: Logical Layers, Regions, and Region Inspector.
        let lower = Rect::new(body.x, y, body.w, (body.bottom() - y).max(140.0));
        let gap = 10.0;
        let (layers_r, rest) = ui.lead(lower, (lower.w * 0.24).clamp(200.0, 276.0));
        let rest = if ui.state.rtl { rest.pad(0.0, 0.0, gap, 0.0) } else { rest.pad(gap, 0.0, 0.0, 0.0) };
        let (detail_r, regions_r) = ui.trail(rest, (rest.w * 0.42).clamp(280.0, 420.0));
        let regions_r = if ui.state.rtl { regions_r.pad(gap, 0.0, 0.0, 0.0) } else { regions_r.pad(0.0, 0.0, gap, 0.0) };
        self.draw_layers(ui, &l, layers_r);
        self.draw_regions(ui, &l, regions_r);
        self.draw_detail(ui, ctx, &l, detail_r);
    }

    fn context(&self, ctx: &Ctx) -> String {
        let Some(l) = self.layout() else { return "Architecture map: mapping the file.".into() };
        let what = match (self.template, &self.watch, &ctx.model) {
            (Some(i), _, _) => format!("the {} example (step {} of its walkthrough)", templates::TEMPLATES[i].0, self.step + 1),
            (_, Some(w), _) => format!("a file being written, watched live: {}", w.path.display()),
            _ => "the open model".into(),
        };
        let mut s = format!("Architecture map of {what}: format {}, {} files, {} bytes, {} tensors, {} layers.", l.format, l.files.len(), l.total_bytes(), l.tensors.len(), l.layers.len());
        for (k, b) in l.bytes_by_kind() {
            s.push_str(&format!(" {}: {b} bytes.", k.id()));
        }
        for q in &l.quant {
            s.push_str(&format!(" Block layout {}: {} weights, {:.3} bits per weight.", q.name, q.weights, q.bits_per_weight()));
        }
        for n in &l.notes {
            s.push_str(&format!(" {n}."));
        }
        if let (Some(f), Some(ri)) = (l.files.get(self.file), self.region) {
            if let Some(r) = f.regions.get(ri) {
                s.push_str(&format!(" Chosen region in {}: {} \"{}\" bytes {}..{} ({}).", f.name, r.kind.id(), r.label, r.start, r.end(), r.detail));
            }
        }
        s
    }

    fn data(&self, _ctx: &Ctx) -> Json {
        let Some(l) = self.layout() else { return Json::Null };
        let mut j = l.to_json(400);
        j.insert("template", self.template.map(|i| templates::TEMPLATES[i].0));
        j.insert("step", self.template.map(|_| (self.step + 1) as i64));
        j.insert("file", self.file as i64);
        j.insert("region", self.region.map(|r| r as i64));
        j.insert("layer", self.layer.map(|x| l.layers.get(x).map(|y| y.key.clone()).unwrap_or_default()));
        j.insert("watching", self.watch.as_ref().map(|w| w.path.display().to_string()));
        let chosen: Vec<Json> = match self.layer {
            Some(li) => l.layers.get(li).map(|x| x.tensors.iter().take(200).map(|&i| l.tensor_json(i)).collect()).unwrap_or_default(),
            None => (0..l.tensors.len().min(200)).map(|i| l.tensor_json(i)).collect(),
        };
        j.insert("tensor_list", Json::Array(chosen));
        j
    }

    fn actions(&self) -> Vec<ActionSpec> {
        use crate::catalog::spec::t;
        let data = t("object", "format, root, bytes, files [{name, path, size, role, region_list [{start, len, kind, label, detail, tensor}]}], layers [{key, number, tensors, bytes}], quant_blocks [{name, weights, bytes, bits_per_weight, fields [{name, bits, what}]}], bytes_by_kind, notes, tensor_list [{name, dtype, shape, file, start, end, bytes, aligned_to, layer, quant}], template, step, file, region, layer, watching.");
        const IDS: [&str; 7] = ["gguf", "safetensors", "hf_gptq", "mlx", "pytorch", "onnx", "npy"];
        const KINDS: [&str; 12] = ["magic", "header", "metadata", "tokenizer", "table", "padding", "tensor", "index", "config", "graph", "container", "other"];
        vec![
            ActionSpec::new("read", mark("Read the map"), "The architecture map of what is shown (the open model, an example, or a watched file) as data: every file's regions with byte offsets, tensors with their place and alignment, layers, quantisation block layouts.").read_only().returns("data", data.clone()),
            ActionSpec::new("template", mark("Show an example format"), "Show a generated tiny example model in one format, with its guided walkthrough (works with no model open). step: 1-based walkthrough step.").choice("id", "Which example.", &IDS).req().int("step", "Walkthrough step (1-based).").returns("data", data.clone()),
            ActionSpec::new("step", mark("Go to a walkthrough step"), "Go to a step of the example's walkthrough (1-based); selects and zooms to the region it explains.").int("step", "1-based step.").req().range(1.0, 20.0).returns("data", data.clone()),
            ActionSpec::new("model", mark("Show the open model's map"), "Go back from an example or a watched file to the map of the open model.").returns("data", data.clone()),
            ActionSpec::new("file", mark("Choose a file of the model"), "Choose which file of a multi-file model the strip shows, by index (0-based) or by name.").any("file", "Index or name.").req().returns("data", data.clone()),
            ActionSpec::new("select", mark("Select a region or tensor"), "Select a region and zoom to it: by tensor name (any file), or by kind and label prefix in the chosen file, or by byte offset in the chosen file.").str("tensor", "Tensor name.").choice("kind", "Region kind.", &KINDS).str("label", "Label prefix (with kind).").int("offset", "A byte offset in the chosen file.").returns("data", data.clone()),
            ActionSpec::new("layer", mark("Select a layer"), "Highlight the tensors of one logical layer, by its key (e.g. blk.3, model.layers.3, embedding, output) or by number.").any("layer", "Key or number.").req().returns("data", data.clone()),
            ActionSpec::new("zoom", mark("Zoom the byte strip"), "Zoom the strip: factor (1 = whole file) and optionally centre it on a byte offset.").num("factor", "Zoom factor, 1 or more.").req().range(1.0, 1e12).int("offset", "Byte to centre on.").returns("data", data.clone()),
            ActionSpec::new("watch", mark("Watch a file being written"), "Follow a file live as a conversion writes it: the map is rebuilt as it grows, newly written bytes light up, declared but unwritten regions are hatched. An empty path stops watching.").path("path", "The file to watch.").returns("data", data.clone()),
            ActionSpec::new("open_tensor", mark("Open the chosen tensor in Tensors"), "Open the selected (or named) tensor in the Tensors view (open model only).").str("tensor", "Tensor name (default: the selected region's)."),
            ActionSpec::new("open_layer", mark("Open the chosen layer in Architecture"), "Open the selected layer in the Architecture view (open model only)."),
        ]
    }

    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(str::to_string);
        let n = |k: &str| args.get(k).and_then(Json::as_f64);
        // Start mapping the open model's file now, so a call waits for the map (the first draw
        // would only start it after the call had answered "mapping the file").
        if self.template.is_none() && self.watch.is_none() {
            self.ensure_built(ctx);
        }
        match action {
            "read" => Some("read".into()),
            "template" => {
                let id = s("id")?;
                let i = templates::TEMPLATES.iter().position(|(x, _)| *x == id)?;
                self.set_template(i);
                if let Some(st) = n("step") {
                    self.step = (st.max(1.0) as usize - 1).min(steps(&id).len().saturating_sub(1));
                    self.go_step();
                }
                Some(format!("showing the {id} example, step {}", self.step + 1))
            }
            "step" => {
                let i = self.template?;
                let total = steps(templates::TEMPLATES[i].0).len();
                self.step = (n("step")?.max(1.0) as usize - 1).min(total.saturating_sub(1));
                self.go_step();
                Some(format!("step {} of {total}", self.step + 1))
            }
            "model" => {
                ctx.model.as_ref()?;
                self.template = None;
                self.watch = None;
                self.reset_view();
                Some("showing the open model".into())
            }
            "file" => {
                let l = self.layout()?;
                let f = args.get("file")?;
                let i = f.as_i64().map(|i| i as usize).or_else(|| f.as_str().and_then(|n| l.files.iter().position(|x| x.name == n || x.name.ends_with(n))))?;
                (i < l.files.len()).then_some(())?;
                self.file = i;
                self.fresh = false;
                self.region = None;
                self.zoom = 1.0;
                self.start = 0.0;
                Some(format!("file {}", l.files[i].name))
            }
            "select" => {
                let l = self.layout()?;
                if let Some(name) = s("tensor") {
                    return self.select_tensor(&l, &name).then(|| format!("selected {name}"));
                }
                let f = l.files.get(self.file)?;
                let ri = if let Some(o) = n("offset") {
                    let o = o as u64;
                    f.regions.iter().enumerate().filter(|(_, r)| r.start <= o && o < r.end()).min_by_key(|(_, r)| r.len).map(|(i, _)| i)?
                } else {
                    let k = Kind::from_id(&s("kind")?)?;
                    let label = s("label").unwrap_or_default();
                    f.regions.iter().position(|r| r.kind == k && r.label.starts_with(&label))?
                };
                self.region = Some(ri);
                self.focus(&l);
                Some(format!("selected {}", f.regions[ri].label))
            }
            "layer" => {
                let l = self.layout()?;
                let v = args.get("layer")?;
                let i = match v.as_i64() {
                    Some(num) => l.layers.iter().position(|x| x.number == Some(num as usize)),
                    None => v.as_str().and_then(|k| l.layers.iter().position(|x| x.key == k || x.key.ends_with(&format!(".{k}")))),
                }?;
                self.layer = Some(i);
                Some(format!("layer {}", l.layers[i].key))
            }
            "zoom" => {
                let l = self.layout()?;
                let total = extent(&l, self.file) as f64;
                self.zoom = n("factor")?.max(1.0).min(total);
                let span = total / self.zoom;
                let centre = n("offset").unwrap_or(self.start + span / 2.0);
                self.start = (centre - span / 2.0).clamp(0.0, (total - span).max(0.0));
                Some(format!("zoom ×{}", self.zoom))
            }
            "watch" => {
                let p = s("path").unwrap_or_default();
                if p.is_empty() {
                    self.watch = None;
                    return Some("stopped watching".into());
                }
                self.start_watch(&p, 0.0);
                self.poll_watch(1.0);
                Some(format!("watching {p}"))
            }
            "open_tensor" => {
                ctx.model.as_ref()?;
                (self.template.is_none()).then_some(())?;
                let l = self.layout()?;
                let name = s("tensor").or_else(|| self.region.and_then(|ri| l.files.get(self.file)?.regions.get(ri)?.tensor.clone()))?;
                ctx.open_in("Tensors", Target::new().tensor(&name));
                Some(format!("opening {name} in Tensors"))
            }
            "open_layer" => {
                ctx.model.as_ref()?;
                let l = self.layout()?;
                let num = l.layers.get(self.layer?)?.number?;
                ctx.open_in("Architecture", Target::new().layer(num));
                Some(format!("opening layer {num} in Architecture"))
            }
            _ => None,
        }
    }

    fn apply(&mut self, _ctx: &mut Ctx, target: &Target) {
        // Arriving with a tensor (from Tensors, Health…): show where it is.
        if let (Some(name), Some(l)) = (target.tensor.clone(), self.layout()) {
            self.select_tensor(&l, &name);
        }
    }
}

impl ArchMap {
    fn draw_strip(&mut self, ui: &mut Ui, l: &Layout, r: Rect, now: f64) {
        let t = ui.theme.clone();
        let f = &l.files[self.file];
        let total = extent(l, self.file) as f64;
        let span = total / self.zoom.max(1.0);
        self.start = self.start.clamp(0.0, (total - span).max(0.0));
        let per = span / r.w as f64;
        ui.canvas.fill_round_rect(r, 6.0, t.wash);
        ui.canvas.push_clip(r);
        let x_of = |b: f64| r.x + ((b - self.start) / per) as f32;
        let (v0, v1) = (self.start, self.start + span);
        let chosen_layer: Option<std::collections::HashSet<&str>> = self.layer.and_then(|li| l.layers.get(li)).map(|x| x.tensors.iter().map(|&i| l.tensors[i].name.as_str()).collect());
        let bar = Rect::new(r.x, r.y + 4.0, r.w, r.h - 22.0);
        ui.canvas.fill_round_rect(bar, 4.0, t.inset);
        // Regions, containers first (they sort before what they hold), tiny ones as 1-point marks.
        let mut last_px = f32::MIN;
        for (i, reg) in f.regions.iter().enumerate() {
            let (s, e) = (reg.start as f64, reg.end() as f64);
            if e < v0 || s > v1 {
                continue;
            }
            let x0 = x_of(s).max(r.x - 1.0);
            let x1 = x_of(e).min(r.right() + 1.0);
            let w = (x1 - x0).max(1.0);
            if w <= 1.0 && x0.floor() == last_px {
                continue;
            }
            last_px = x0.floor();
            let nested = reg.kind != Kind::Container && f.regions[..i].iter().rev().take(64).any(|p| p.kind == Kind::Container && p.start <= reg.start && p.end() >= reg.end());
            let rr = if nested { Rect::new(x0, bar.y + 6.0, w, bar.h - 12.0) } else { Rect::new(x0, bar.y, w, bar.h) };
            let mut c = kind_color(&t, reg.kind);
            let mut dimmed = false;
            if let Some(set) = &chosen_layer {
                if !reg.tensor.as_deref().is_some_and(|n| set.contains(n)) {
                    c = c.with_alpha(0.25);
                    dimmed = true;
                }
            }
            if w > 5.0 {
                let seg = Rect::new(rr.x, rr.y, (rr.w - 1.0).max(1.0), rr.h);
                let rad = (if nested { 3.0f32 } else { 4.0f32 }).min(seg.w * 0.4).min(seg.h * 0.4);
                ui.canvas.fill_round_rect(seg, rad, c);
            } else {
                ui.canvas.fill_rect(rr, c);
                if w > 3.0 {
                    ui.canvas.fill_rect(Rect::new(rr.x, rr.y, 1.0, rr.h), t.surface.with_alpha(0.7));
                }
            }
            if w > 60.0 {
                let label = if reg.kind == Kind::Tensor || reg.label != "unmapped" { reg.label.clone() } else { tr("unmapped") };
                let label_ink = if reg.kind == Kind::Padding || reg.kind == Kind::Other || reg.kind == Kind::Container {
                    t.ink2
                } else if dimmed && !t.dark {
                    t.ink
                } else {
                    Color::hex(0xffffff)
                };
                ui.label(Rect::new(rr.x + 4.0, rr.y, w - 8.0, rr.h), &label, 10.5, Font::Medium, label_ink);
            }
            if self.region == Some(i) {
                ui.canvas.stroke_round_rect(Rect::new(rr.x - 1.0, rr.y - 2.0, w + 2.0, rr.h + 4.0), 4.0, 2.0, t.ink);
            }
        }
        // Declared but not written yet (a file being written, or truncated).
        if (f.size as f64) < total {
            let x0 = x_of(f.size as f64).max(r.x);
            let mut x = x0;
            while x < r.right() {
                ui.canvas.line(x, bar.bottom(), x + 8.0, bar.y, 1.0, t.ink.with_alpha(0.25));
                x += 6.0;
            }
            let uw = (r.right() - x0).max(0.0);
            ui.canvas.fill_round_rect(Rect::new(x0, bar.y, uw, bar.h), 4.0f32.min(uw * 0.4), t.page.with_alpha(0.55));
        }
        // Bytes that just arrived.
        if let Some(w) = &self.watch {
            for &(at, a, b) in &w.arrived {
                let k = (1.0 - (now - at) / 1.5).clamp(0.0, 1.0) as f32;
                let x0 = x_of(a as f64).max(r.x);
                let x1 = x_of(b as f64).min(r.right());
                let aw = (x1 - x0).max(2.0);
                ui.canvas.fill_round_rect(Rect::new(x0, bar.y, aw, bar.h), 4.0f32.min(aw * 0.4), t.warning.with_alpha(0.6 * k));
            }
        }
        if t.high_contrast {
            ui.canvas.stroke_round_rect(bar, 4.0, 1.0, t.border);
        }
        // Offset ruler (byte offsets stay left to right in every language).
        let ticks = 6;
        for i in 0..=ticks {
            let b = v0 + span * i as f64 / ticks as f64;
            let x = r.x + r.w * i as f32 / ticks as f32;
            ui.canvas.line(x, bar.bottom(), x, bar.bottom() + 4.0, 1.0, t.axis);
            let s = if span < 1e5 { format!("{}", b as u64) } else { hex(b as u64) };
            let tw = ui.text_width(&s, 10.0, Font::Mono);
            let lx = (x - tw / 2.0).clamp(r.x + 2.0, (r.right() - tw - 2.0).max(r.x + 2.0));
            ui.text.draw_in(ui.canvas, &s, Rect::new(lx, bar.bottom() + 4.0, tw + 2.0, 14.0), 10.0, Font::Mono, t.muted, 0.0);
        }
        ui.canvas.pop_clip();
        // Interaction: wheel zooms about the pointer, drag pans, click selects, hover explains.
        if ui.hover(r) {
            let (mx, _) = ui.input.mouse;
            let at = self.start + (mx - r.x) as f64 * per;
            let dy = ui.input.scroll.1 as f64;
            if dy.abs() > 0.0 || ui.input.zoom != 0.0 {
                let factor = if ui.input.zoom != 0.0 { 1.0 + ui.input.zoom as f64 } else { (1.0f64 + 0.01).powf(dy) };
                let z = (self.zoom * factor).clamp(1.0, (total / 16.0).max(1.0));
                let new_span = total / z;
                self.zoom = z;
                self.start = (at - (mx - r.x) as f64 * new_span / r.w as f64).clamp(0.0, (total - new_span).max(0.0));
            }
            if ui.input.pressed {
                self.drag = Some((mx, self.start));
            }
            let hit = f.regions.iter().enumerate().filter(|(_, g)| (g.start as f64) <= at && at < g.end() as f64 || g.len == 0 && (g.start as f64 - at).abs() < per).min_by_key(|(_, g)| g.len);
            if let Some((i, g)) = hit {
                ui.set_cursor(modeldive_ui::Cursor::Hand);
                let mut tip = format!("{} · {}\n{} – {} ({})\n{}", g.label, tr(kind_name(g.kind)), hex(g.start), hex(g.end()), bytes(g.len as f64), g.detail);
                if g.start as f64 >= f.size as f64 {
                    tip.push_str(&format!("\n{}", tr("not written yet")));
                }
                ui.tip(tip.trim_end().to_string(), Rect::new(mx - 4.0, r.y, 8.0, r.h));
                if ui.input.released && self.drag.is_some_and(|(x0, _)| (x0 - mx).abs() < 3.0) {
                    self.region = Some(i);
                    self.layer = g.tensor.as_ref().and_then(|n| l.tensors.iter().find(|t| &t.name == n)).map(|t| t.layer);
                }
            }
        }
        if let Some((x0, s0)) = self.drag {
            if ui.input.down {
                let dx = (ui.input.mouse.0 - x0) as f64;
                self.start = (s0 - dx * per).clamp(0.0, (total - span).max(0.0));
            } else {
                self.drag = None;
            }
        }
    }

    fn draw_mini(&mut self, ui: &mut Ui, l: &Layout, r: Rect) {
        let t = ui.theme.clone();
        let f = &l.files[self.file];
        let total = extent(l, self.file) as f64;
        ui.canvas.fill_round_rect(r, 4.0, t.wash);
        // At most one mark per point: the kind with the most bytes there wins (approximately: the
        // first region seen in each point column).
        let mut last = -1i64;
        for reg in &f.regions {
            let x0 = r.x + (reg.start as f64 / total) as f32 * r.w;
            let x1 = r.x + (reg.end() as f64 / total) as f32 * r.w;
            if x1 - x0 < 1.0 && x0 as i64 == last {
                continue;
            }
            last = x0 as i64;
            let rw = (x1 - x0).max(1.0);
            let rr = Rect::new(x0, r.y, rw, r.h);
            if rw >= 5.0 {
                ui.canvas.fill_round_rect(rr, 4.0f32.min(rw * 0.4), kind_color(&t, reg.kind));
            } else {
                ui.canvas.fill_rect(rr, kind_color(&t, reg.kind));
            }
        }
        let span = total / self.zoom.max(1.0);
        let w0 = r.x + (self.start / total) as f32 * r.w;
        let ww = ((span / total) as f32 * r.w).max(3.0);
        ui.canvas.stroke_round_rect(Rect::new(w0, r.y - 2.0, ww, r.h + 4.0), 4.0, 1.5, t.ink);
        if ui.hover(r) && ui.input.down && self.drag.is_none() {
            let at = ((ui.input.mouse.0 - r.x) / r.w) as f64 * total;
            self.start = (at - span / 2.0).clamp(0.0, (total - span).max(0.0));
        }
    }

    fn draw_layers(&mut self, ui: &mut Ui, l: &Layout, r: Rect) {
        let t = ui.theme.clone();
        ui.canvas.fill_round_rect(r, 10.0, t.surface);
        if t.high_contrast {
            ui.canvas.stroke_round_rect(r, 10.0, 1.0, t.border);
        }
        let p = r.pad(12.0, 10.0, 12.0, 10.0);
        // Header with crisp stacked-layers vector icon + count pill.
        let ic = ui.at(p, 0.0, 20.0, p.y, 20.0);
        ui.canvas.fill_round_rect(ic, 5.0, t.series.with_alpha(if t.dark { 0.22 } else { 0.12 }));
        ui.canvas.line(ic.x + 5.0, ic.y + 7.0, ic.x + 15.0, ic.y + 7.0, 1.4, t.series);
        ui.canvas.line(ic.x + 5.0, ic.y + 10.5, ic.x + 15.0, ic.y + 10.5, 1.4, t.series);
        ui.canvas.line(ic.x + 5.0, ic.y + 14.0, ic.x + 15.0, ic.y + 14.0, 1.4, t.series);
        let cnt = format!("{}", l.layers.len());
        let cw = (ui.text_width(&cnt, 10.0, Font::Mono) + 12.0).max(22.0);
        let cr = ui.at(p, p.w - cw, cw, p.y + 1.0, 18.0);
        ui.canvas.fill_round_rect(cr, 9.0, t.chrome);
        ui.label_center(cr, &cnt, 10.0, Font::Mono, t.muted);
        ui.label(ui.at(p, 26.0, (p.w - 30.0 - cw).max(40.0), p.y + 1.0, 18.0), &tr("Logical layers"), 12.0, Font::Bold, t.ink);
        ui.canvas.fill_rect(Rect::new(p.x, p.y + 26.0, p.w, 1.0), t.border.with_alpha(0.5));

        let list = Rect::new(p.x, p.y + 32.0, p.w, (p.bottom() - (p.y + 32.0)).max(40.0));
        let fi = self.file;
        let total = extent(l, fi) as f64;
        let mut clicked = None;
        ui.scroll(modeldive_ui::id("archmap-layers"), list, |ui, a| {
            let mut y = a.y;
            for (i, layer) in l.layers.iter().enumerate() {
                let row = Rect::new(a.x, y, (a.w - 6.0).max(40.0), 42.0);
                let sel = self.layer == Some(i);
                let hov = ui.hover(row);
                ui.canvas.fill_round_rect(row, 7.0, if sel { t.series.with_alpha(0.16) } else if hov { t.inset.mix(t.ink, 0.05) } else { t.inset });
                if t.high_contrast {
                    ui.canvas.stroke_round_rect(row, 7.0, 1.0, if sel { t.series } else { t.border });
                }
                if hov {
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                }
                let name = match (layer.key.as_str(), layer.number) {
                    ("embedding", _) => tr("Embedding"),
                    ("output", _) => tr("Output"),
                    ("other", _) => tr("Other"),
                    // "model.layers.12" is cut before its number in a narrow column: the number leads.
                    (_, Some(n)) => trf("Layer {}", &[&n]),
                    (k, _) => k.to_string(),
                };
                let inner = row.pad(8.0, 5.0, 8.0, 5.0);
                let size = format!("{} · {}", layer.tensors.len(), bytes(layer.bytes as f64));
                let sw = ui.text_width(&size, 10.0, Font::Mono).ceil() + 4.0;
                ui.label(ui.at(inner, 0.0, (inner.w - sw - 6.0).max(30.0), inner.y, 16.0), &name, 12.0, Font::Bold, if sel { t.series_strong } else { t.ink });
                ui.label_right(Rect::new(inner.x, inner.y, inner.w, 16.0), &size, 10.0, Font::Mono, t.muted);
                // Where its tensors sit in the chosen file (byte axis left to right).
                let lane = Rect::new(inner.x, inner.y + 22.0, inner.w, 7.0);
                ui.canvas.fill_round_rect(lane, 3.5, t.track);
                for &ti in &layer.tensors {
                    let p = &l.tensors[ti];
                    if p.file != Some(fi) {
                        continue;
                    }
                    let x0 = lane.x + (p.start as f64 / total) as f32 * lane.w;
                    let w = ((p.len as f64 / total) as f32 * lane.w).max(2.0);
                    let tr_r = Rect::new(x0, lane.y, w, lane.h);
                    if w >= 4.0 {
                        ui.canvas.fill_round_rect(tr_r, 3.0f32.min(w * 0.4), kind_color(&t, Kind::Tensor));
                    } else {
                        ui.canvas.fill_rect(tr_r, kind_color(&t, Kind::Tensor));
                    }
                }
                if ui.clicked(row) {
                    clicked = Some(i);
                }
                y += 47.0;
            }
            y - a.y
        });
        if let Some(i) = clicked {
            self.layer = if self.layer == Some(i) { None } else { Some(i) };
            // Bring the layer's first tensor in this file into view.
            if let Some(li) = self.layer {
                if let Some(first) = l.layers[li].tensors.iter().map(|&ti| &l.tensors[ti]).filter(|p| p.file.is_some()).min_by_key(|p| (p.file, p.start)) {
                    let name = first.name.clone();
                    self.select_tensor(l, &name);
                    self.layer = Some(li);
                }
            }
        }
    }

    fn draw_regions(&mut self, ui: &mut Ui, l: &Layout, r: Rect) {
        let t = ui.theme.clone();
        let f = &l.files[self.file];
        ui.canvas.fill_round_rect(r, 10.0, t.surface);
        if t.high_contrast {
            ui.canvas.stroke_round_rect(r, 10.0, 1.0, t.border);
        }
        let p = r.pad(12.0, 10.0, 12.0, 10.0);
        let set: Option<std::collections::HashSet<&str>> = self.layer.and_then(|li| l.layers.get(li)).map(|x| x.tensors.iter().map(|&i| l.tensors[i].name.as_str()).collect());
        let rows: Vec<usize> = (0..f.regions.len()).filter(|&i| set.as_ref().is_none_or(|s| f.regions[i].tensor.as_deref().is_some_and(|n| s.contains(n)))).collect();

        // Header with crisp list icon + count badge.
        let ic = ui.at(p, 0.0, 20.0, p.y, 20.0);
        let col_r = t.palette[4];
        ui.canvas.fill_round_rect(ic, 5.0, col_r.with_alpha(if t.dark { 0.22 } else { 0.12 }));
        for k in 0..3 {
            let ly = ic.y + 6.0 + k as f32 * 4.0;
            ui.canvas.fill_circle(ic.x + 5.5, ly, 1.3, col_r);
            ui.canvas.line(ic.x + 8.5, ly, ic.x + 15.5, ly, 1.3, col_r);
        }
        let cnt = format!("{}", rows.len());
        let cw = (ui.text_width(&cnt, 10.0, Font::Mono) + 12.0).max(22.0);
        let cr = ui.at(p, p.w - cw, cw, p.y + 1.0, 18.0);
        ui.canvas.fill_round_rect(cr, 9.0, t.chrome);
        ui.label_center(cr, &cnt, 10.0, Font::Mono, t.muted);
        ui.label(ui.at(p, 26.0, (p.w - 30.0 - cw).max(40.0), p.y + 1.0, 18.0), &trf("Regions of {}", &[&f.name]), 12.0, Font::Bold, t.ink);
        ui.canvas.fill_rect(Rect::new(p.x, p.y + 26.0, p.w, 1.0), t.border.with_alpha(0.5));

        let list = Rect::new(p.x, p.y + 32.0, p.w, (p.bottom() - (p.y + 32.0)).max(40.0));
        let mut clicked = None;
        let row_h = 28.0;
        let wid = modeldive_ui::id2("archmap-regions", self.file);
        ui.scroll(wid, list, |ui, a| {
            // Only the rows in sight are drawn.
            let first = (((list.y - a.y) / row_h).floor().max(0.0)) as usize;
            let count = (list.h / row_h).ceil() as usize + 2;
            for (k, &i) in rows.iter().enumerate().skip(first).take(count) {
                let reg = &f.regions[i];
                let y = a.y + k as f32 * row_h;
                let row = Rect::new(a.x, y, (a.w - 6.0).max(40.0), row_h - 3.0);
                let sel = self.region == Some(i);
                let hov = ui.hover(row);
                if sel {
                    ui.canvas.fill_round_rect(row, 6.0, t.series.with_alpha(0.16));
                    if t.high_contrast {
                        ui.canvas.stroke_round_rect(row, 6.0, 1.0, t.series);
                    }
                } else if hov {
                    ui.canvas.fill_round_rect(row, 6.0, t.wash);
                }
                if hov {
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                }
                let sw = ui.at(row, 8.0, 9.0, y + 8.0, 9.0);
                ui.canvas.fill_round_rect(sw, 2.5, kind_color(&t, reg.kind));
                let label = if reg.label == "unmapped" { tr("unmapped") } else { reg.label.clone() };
                let meta = format!("{} · {}", hex(reg.start), bytes(reg.len as f64));
                let mw = (ui.text_width(&meta, 10.0, Font::Mono) + 12.0).min(row.w * 0.44);
                ui.label(ui.at(row, 23.0, (row.w - 28.0 - mw).max(40.0), y, row.h), &label, 11.5, if sel { Font::Bold } else { Font::Regular }, if sel { t.series_strong } else { t.ink });
                ui.label_right(Rect::new(row.x + 4.0, y, row.w - 10.0, row.h), &meta, 10.0, Font::Mono, t.muted);
                if ui.clicked(row) {
                    clicked = Some(i);
                }
            }
            rows.len() as f32 * row_h
        });
        if let Some(i) = clicked {
            self.region = Some(i);
            if ui.input.double {
                self.focus(l);
            }
        }
    }

    fn draw_detail(&mut self, ui: &mut Ui, ctx: &mut Ctx, l: &Layout, r: Rect) {
        let t = ui.theme.clone();
        let f = &l.files[self.file];
        ui.canvas.fill_round_rect(r, 10.0, t.surface);
        if t.high_contrast {
            ui.canvas.stroke_round_rect(r, 10.0, 1.0, t.border);
        }
        let r = r.pad(14.0, 12.0, 14.0, 12.0);
        let Some(reg) = self.region.and_then(|i| f.regions.get(i)) else {
            // Nothing chosen: what the file is, and the notes.
            let ic = ui.at(r, 0.0, 20.0, r.y, 20.0);
            ui.canvas.fill_round_rect(ic, 5.0, t.series.with_alpha(if t.dark { 0.22 } else { 0.12 }));
            ui.canvas.stroke_circle(ic.x + 9.0, ic.y + 9.0, 4.0, 1.4, t.series);
            ui.canvas.line(ic.x + 12.0, ic.y + 12.0, ic.x + 15.5, ic.y + 15.5, 1.5, t.series);
            ui.label(ui.at(r, 26.0, (r.w - 26.0).max(40.0), r.y + 1.0, 18.0), &f.name, 12.5, Font::Bold, t.ink);
            ui.canvas.fill_rect(Rect::new(r.x, r.y + 26.0, r.w, 1.0), t.border.with_alpha(0.5));
            let mut items = vec![(tr("Role"), tr_dyn(&f.role)), (tr("Size"), format!("{} ({})", bytes(f.size as f64), f.size))];
            for (k, b) in l.bytes_by_kind() {
                items.push((tr(kind_name(k)), bytes(b as f64)));
            }
            let h = super::pairs(ui, Rect::new(r.x, r.y + 34.0, r.w, r.h - 34.0), &items);
            let mut y = r.y + 42.0 + h;
            for n in &l.notes {
                y += ui.paragraph(Rect::new(r.x, y, r.w, 60.0), n, 11.5, Font::Regular, t.ink2) + 6.0;
            }
            ui.paragraph(Rect::new(r.x, y + 4.0, r.w, 40.0), &tr("Click a region in the strip or the list to see it in detail."), 11.5, Font::Regular, t.muted);
            return;
        };
        let reg = reg.clone();
        let kc = kind_color(&t, reg.kind);
        let k_lbl = tr(kind_name(reg.kind)).to_uppercase();
        let kw = ui.text_width(&k_lbl, 10.0, Font::Bold) + 16.0;
        let kpill = ui.at(r, 0.0, kw, r.y, 20.0);
        ui.canvas.fill_round_rect(kpill, 10.0, kc.with_alpha(if t.dark { 0.18 } else { 0.12 }));
        if t.high_contrast {
            ui.canvas.stroke_round_rect(kpill, 10.0, 1.0, kc);
        }
        ui.label_center(kpill, &k_lbl, 10.0, Font::Bold, kc);
        ui.label(Rect::new(r.x, r.y + 26.0, r.w, 22.0), &reg.label, 15.0, Font::Bold, t.ink);
        ui.canvas.fill_rect(Rect::new(r.x, r.y + 52.0, r.w, 1.0), t.border.with_alpha(0.5));
        let place = reg.tensor.as_ref().and_then(|n| l.tensors.iter().find(|p| &p.name == n));
        let mut items = vec![
            (tr("Start"), format!("{} ({})", hex(reg.start), reg.start)),
            (tr("End"), format!("{} ({})", hex(reg.end()), reg.end())),
            (tr("Length"), format!("{} ({})", bytes(reg.len as f64), reg.len)),
            (tr("Aligned to"), trf("{} bytes", &[&layout::alignment(reg.start)])),
        ];
        if !reg.detail.is_empty() {
            items.push((tr("Holds"), reg.detail.clone()));
        }
        if let Some(p) = place {
            items.push((tr("Layer"), l.layers[p.layer].key.clone()));
        }
        if reg.end() > f.size {
            items.push((tr("Written"), trf("{} of {}", &[&bytes(f.size.saturating_sub(reg.start) as f64), &bytes(reg.len as f64)])));
        }
        let h = super::pairs(ui, Rect::new(r.x, r.y + 58.0, r.w, r.h - 58.0), &items);
        let mut y = r.y + 66.0 + h;
        // The quantised block, bit by bit.
        if let Some(q) = place.and_then(|p| p.quant).and_then(|qi| l.quant.get(qi)) {
            ui.label(Rect::new(r.x, y, r.w, 18.0), &trf("Block layout: {}", &[&q.name]), 12.0, Font::Bold, t.ink);
            y += 20.0;
            let line = if q.bytes > 0 { trf("{} weights in {} bytes: {} bits per weight", &[&q.weights, &q.bytes, &format!("{:.3}", q.bits_per_weight())]) } else { trf("{} weights per group: {} bits per weight", &[&q.weights, &format!("{:.3}", q.bits_per_weight())]) };
            ui.label(Rect::new(r.x, y, r.w, 16.0), &line, 11.0, Font::Regular, t.muted);
            y += 20.0;
            let total: u32 = q.fields.iter().map(|x| x.bits).sum::<u32>().max(1);
            let bar = Rect::new(r.x, y, r.w, 26.0);
            // Bits keep their byte order (left to right) in every language, as offsets do.
            let mut x = bar.x;
            for (i, fld) in q.fields.iter().enumerate() {
                let w = (fld.bits as f32 / total as f32 * bar.w).max(if fld.bits > 0 { 2.0 } else { 0.0 });
                let c = t.palette[i % t.palette.len()];
                let cell = Rect::new(x, bar.y, w, bar.h);
                ui.canvas.fill_rect(cell, c);
                // Bit ticks when they are wide enough to see.
                let px_per_bit = w / fld.bits.max(1) as f32;
                if px_per_bit >= 3.0 {
                    for b in 1..fld.bits {
                        let bx = x + b as f32 * px_per_bit;
                        ui.canvas.line(bx, bar.y + if b % 8 == 0 { 0.0 } else { bar.h * 0.6 }, bx, bar.bottom(), 1.0, t.surface.with_alpha(0.6));
                    }
                }
                if w > 30.0 {
                    ui.label_center(cell, fld.name, 10.5, Font::Medium, Color::hex(0xffffff));
                }
                ui.tooltip(cell, format!("{} · {} bits\n{}", fld.name, fld.bits, fld.what));
                x += w;
            }
            y += 32.0;
            for (i, fld) in q.fields.iter().enumerate() {
                let sw = ui.at(Rect::new(r.x, y, r.w, 16.0), 0.0, 10.0, y + 3.0, 10.0);
                ui.canvas.fill_round_rect(sw, 2.0, t.palette[i % t.palette.len()]);
                let hh = ui.paragraph(ui.at(Rect::new(r.x, y, r.w, 16.0), 16.0, r.w - 16.0, y, 30.0), &format!("{} ({} bits): {}", fld.name, fld.bits, fld.what), 11.0, Font::Regular, t.ink2);
                y += hh.max(16.0) + 3.0;
            }
            if !q.note.is_empty() {
                y += ui.paragraph(Rect::new(r.x, y, r.w, 30.0), &q.note, 11.0, Font::Regular, t.muted) + 4.0;
            }
            y += 6.0;
        }
        // Hand-offs.
        let mut bx = 0.0;
        let model_open = ctx.model.is_some() && self.template.is_none() && self.watch.is_none();
        if let Some(name) = reg.tensor.clone().filter(|_| model_open) {
            let label = tr("Open in Tensors");
            let w = ui.button_width(&label) + 8.0;
            if ui.button(ui.at(r, bx, w, y, 30.0), &label, ButtonKind::Normal) {
                ctx.open_in("Tensors", Target::new().tensor(&name));
            }
            bx += w + 8.0;
        }
        if let Some(num) = place.and_then(|p| l.layers[p.layer].number).filter(|_| model_open) {
            let label = tr("Open the layer in Architecture");
            let w = ui.button_width(&label) + 8.0;
            if ui.button(ui.at(r, bx, w, y, 30.0), &label, ButtonKind::Normal) {
                ctx.open_in("Architecture", Target::new().layer(num));
            }
            bx += w + 8.0;
        }
        let label = tr("Zoom to it");
        let w = ui.button_width(&label) + 8.0;
        if ui.button(ui.at(r, bx, w, y, 30.0), &label, ButtonKind::Ghost) {
            self.focus(l);
        }
        if self.template.is_some() {
            if let Some((_, p)) = &self.example {
                let label = tr("Open this example as the model");
                let w = ui.button_width(&label) + 8.0;
                if ui.button(ui.at(r, 0.0, w, y + 38.0, 30.0), &label, ButtonKind::Normal) {
                    ctx.opening = Some(crate::open(p.clone()));
                    self.template = None;
                }
            }
        }
    }
}

/// The examples' folder (tests and the CLI).
pub fn examples_dir() -> PathBuf {
    crate::settings::dir().join("architecture-map")
}
