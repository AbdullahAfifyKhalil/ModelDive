//! F29 Model MRI: the model's weights as a stack of scan slices you fly through. Every block
//! is one slice; every projection in it (q, k, v, o, gate, up, down) is a panel the shape of its
//! matrix, showing the real weight magnitudes pooled into a 32-cell grid (log of mean |w| per
//! cell against the matrix median: bright = heavier rows/columns, outlier channels show as
//! lines). A spine of spheres runs beside the stack, one per block, sized by its weight norm and
//! coloured by its share of outlier weights (|w| > 6σ). Slices are measured one after another
//! and appear live; "Fly through" moves the camera through the stack, "Record video" saves that
//! flight as an MP4 (macOS). Measurements are recorded (Recordings) and the scene is the view's
//! headset scene.

use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::linear::Linear;
use modeldive_engine::train::llm::{linear_of, ROLES};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{ButtonKind, Font, Ui};

use super::f3d::{mix, model_name, rgb, scene_spec, Stage};
use super::{ActionSpec, View};
use crate::jobs::Stream;
use crate::lang::{mark, tr, trf};
use crate::xr::scene::{Edge, Node, Pick, Scene};
use crate::{Ctx, Engine};

const SOURCE: &str = "Model MRI";
/// Cells along the longer side of a panel.
pub const GRID: usize = 32;
/// At most this many rows are read from one matrix (an embedding table is sampled evenly).
const MAX_ROWS: usize = 16384;

/// One matrix as scanned.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Scan {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub mean: f64,
    pub std: f64,
    pub mean_abs: f64,
    pub max_abs: f64,
    /// Share of weights with |w − mean| > 6σ.
    pub outliers: f64,
    pub frobenius: f64,
    /// Rows were sampled (every k-th), so the numbers are estimates.
    pub sampled: bool,
    /// Pooled mean |w|, `grid.0 × grid.1` row-major.
    pub grid: (usize, usize),
    pub cells: Vec<f32>,
}

/// Scan one matrix: exact statistics over every weight (or evenly sampled rows when it has more
/// than `MAX_ROWS`) and the pooled magnitude grid.
pub fn scan(name: &str, w: &Linear) -> Scan {
    let (rows, cols) = (w.rows, w.cols);
    let big = rows.max(cols).max(1);
    let gr = ((GRID * rows).div_ceil(big)).clamp(2, GRID);
    let gc = ((GRID * cols).div_ceil(big)).clamp(2, GRID);
    let step = rows.div_ceil(MAX_ROWS).max(1);
    let mut acc = vec![0f64; gr * gc];
    let mut cnt = vec![0u64; gr * gc];
    let (mut s1, mut s2, mut sa, mut mx, mut n) = (0f64, 0f64, 0f64, 0f64, 0u64);
    let mut row = vec![0f32; cols];
    let mut keep: Vec<f32> = Vec::new();
    for r in (0..rows).step_by(step) {
        w.row(r, &mut row);
        let gi = r * gr / rows.max(1);
        for (c, &v) in row.iter().enumerate() {
            let v64 = v as f64;
            s1 += v64;
            s2 += v64 * v64;
            sa += v64.abs();
            mx = mx.max(v64.abs());
            let k = gi * gc + c * gc / cols.max(1);
            acc[k] += v64.abs();
            cnt[k] += 1;
        }
        n += cols as u64;
        keep.extend_from_slice(&row);
        // Second pass needs σ: keep at most ~32M values, else count outliers against a running σ.
        if keep.len() > 32 << 20 {
            keep.clear();
            keep.shrink_to_fit();
            keep.push(f32::NAN);
        }
    }
    let nf = n.max(1) as f64;
    let mean = s1 / nf;
    let std = (s2 / nf - mean * mean).max(0.0).sqrt();
    let outliers = if keep.first().is_some_and(|v| v.is_nan()) {
        // Too big to hold: a second read of the rows.
        let mut o = 0u64;
        for r in (0..rows).step_by(step) {
            w.row(r, &mut row);
            o += row.iter().filter(|&&v| (v as f64 - mean).abs() > 6.0 * std).count() as u64;
        }
        o as f64 / nf
    } else {
        keep.iter().filter(|&&v| (v as f64 - mean).abs() > 6.0 * std).count() as f64 / nf
    };
    let cells = acc.iter().zip(&cnt).map(|(a, c)| (a / (*c).max(1) as f64) as f32).collect();
    Scan { name: name.to_string(), rows, cols, mean, std, mean_abs: sa / nf, max_abs: mx, outliers, frobenius: (s2 * step as f64).sqrt(), sampled: step > 1, grid: (gr, gc), cells }
}

/// A slice: the embedding table (layer None) or one block's projections.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Slice {
    pub layer: Option<usize>,
    pub scans: Vec<Scan>,
}

impl Slice {
    pub fn norm(&self) -> f64 {
        self.scans.iter().map(|s| s.frobenius * s.frobenius).sum::<f64>().sqrt()
    }
    pub fn outliers(&self) -> f64 {
        let n: f64 = self.scans.iter().map(|s| (s.rows * s.cols) as f64).sum();
        self.scans.iter().map(|s| s.outliers * (s.rows * s.cols) as f64).sum::<f64>() / n.max(1.0)
    }
}

enum Msg {
    Slice(Slice),
    Failed(String),
}

#[derive(Default)]
pub struct Mri {
    slices: Vec<Slice>,
    stream: Option<Stream<Msg>>,
    error: Option<String>,
    start_next: bool,
    fly_next: Option<bool>,
    stage: Stage,
    model: String,
}

/// Distance between slices along −z.
const GAP: f32 = 0.42;

impl Mri {
    fn start(&mut self, e: Arc<Engine>, model: String) {
        self.slices.clear();
        self.error = None;
        self.model = model.clone();
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    let m = &e.model;
                    let layers = m.layers();
                    p.set(0.0, tr("Scanning the embedding table"));
                    let emb = Slice { layer: None, scans: vec![scan("embed_tokens", &m.embed)] };
                    if !send(Msg::Slice(emb)) {
                        return;
                    }
                    for l in 0..layers {
                        if p.cancelled() {
                            return;
                        }
                        p.set((l + 1) as f32 / (layers + 1) as f32, trf("Scanning block {} of {}", &[&(l + 1), &layers]));
                        let mats: Vec<(&'static str, &Linear)> = ROLES.iter().filter_map(|r| Some((r.short(), linear_of(m, l, *r)?))).filter(|(_, w)| w.rows > 0).collect();
                        let scans: Vec<Scan> = std::thread::scope(|s| {
                            let hs: Vec<_> = mats.iter().map(|(n, w)| s.spawn(move || scan(n, w))).collect();
                            hs.into_iter().filter_map(|h| h.join().ok()).collect()
                        });
                        let sl = Slice { layer: Some(l), scans };
                        crate::recordings::push(SOURCE, &tr("Weight scan"), &model, l, (l + 1) as f32 / layers as f32, &format!("block {}", l + 1), &[("block weight norm", sl.norm()), ("outlier weights %", sl.outliers() * 100.0), ("mean |w|", sl.scans.iter().map(|s| s.mean_abs).sum::<f64>() / sl.scans.len().max(1) as f64)]);
                        if !send(Msg::Slice(sl)) {
                            return;
                        }
                    }
                    crate::recordings::finish(SOURCE);
                },
                Msg::Failed,
            )
            .named(&tr("Model MRI")),
        );
    }

    fn pump(&mut self) {
        let Some(s) = self.stream.as_mut() else { return };
        let open = s.pump();
        for m in std::mem::take(&mut s.items) {
            match m {
                Msg::Slice(x) => self.slices.push(x),
                Msg::Failed(e) => self.error = Some(e),
            }
        }
        if !open {
            self.stream = None;
        }
    }

    fn build(&self, ui: &Ui) -> Scene {
        let th = ui.theme;
        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let max_norm = self.slices.iter().filter(|s| s.layer.is_some()).map(Slice::norm).fold(1e-9, f64::max);
        let max_out = self.slices.iter().map(Slice::outliers).fold(1e-9, f64::max);
        for (k, sl) in self.slices.iter().enumerate() {
            let z = -(k as f32) * GAP;
            let n = sl.scans.len().max(1);
            // Panels side by side; widths follow the matrix shapes.
            let big = sl.scans.iter().map(|s| s.rows.max(s.cols)).max().unwrap_or(1) as f32;
            let size = |s: &Scan| ((s.cols as f32 / big).sqrt() * 0.34, (s.rows as f32 / big).sqrt() * 0.34);
            let total: f32 = sl.scans.iter().map(|s| size(s).0).sum::<f32>() + 0.04 * (n as f32 - 1.0);
            let mut x = -total / 2.0;
            for (j, s) in sl.scans.iter().enumerate() {
                let (w, h) = size(s);
                let med = {
                    let mut v: Vec<f32> = s.cells.iter().copied().filter(|v| *v > 0.0).collect();
                    v.sort_by(f32::total_cmp);
                    v.get(v.len() / 2).copied().unwrap_or(1.0).max(1e-12)
                };
                let vals: Vec<f32> = s.cells.iter().map(|c| (c.max(1e-12) / med).ln()).collect();
                let id = format!("m{k}_{j}");
                let label = match sl.layer {
                    Some(l) => format!("{} {}", l + 1, s.name),
                    None => tr("embedding"),
                };
                let info = trf("{}: {}×{}, mean {}, σ {}, mean |w| {}, max |w| {}, outliers (>6σ) {}%, norm {}{}", &[&label, &s.rows, &s.cols, &format!("{:.2e}", s.mean), &format!("{:.4}", s.std), &format!("{:.4}", s.mean_abs), &format!("{:.3}", s.max_abs), &format!("{:.4}", s.outliers * 100.0), &format!("{:.2}", s.frobenius), &if s.sampled { format!(" {}", tr(" (rows sampled)").trim_start()) } else { String::new() }]);
                let mut node = Node::panel(id, [x + w / 2.0, 0.55, z], w, h).heat(s.grid.0, s.grid.1, &vals).info(info).label(if k <= 1 || sl.layer.is_some_and(|l| l % 4 == 3) { label } else { String::new() });
                node.pick = Pick { layer: sl.layer, unit: Some(j), ..Default::default() };
                node.color = mix(th.surface, th.ink, 0.15);
                nodes.push(node);
                x += w + 0.04;
            }
            // Spine bead.
            let norm = sl.norm() / max_norm;
            let out = sl.outliers() / max_out;
            let px = -total / 2.0 - 0.16;
            let id = format!("b{k}");
            let label = sl.layer.map_or(tr("embedding"), |l| trf("block {}", &[&(l + 1)]));
            nodes.push(
                Node::sphere(id.clone(), "layer", [px, 0.55, z], 0.02 + 0.05 * norm.min(1.5) as f32, mix(th.sequential(0.25), th.diverge[1], out as f32))
                    .pick(Pick { layer: sl.layer, ..Default::default() })
                    .info(trf("{}: weight norm {}, outlier weights {}%", &[&label, &format!("{:.2}", sl.norm()), &format!("{:.4}", sl.outliers() * 100.0)]))
                    .label(label),
            );
            if k > 0 {
                edges.push(Edge::new(format!("e{k}"), format!("b{}", k - 1), id, 0.6, rgb(th.muted)));
            }
        }
        Scene { source: SOURCE.into(), style: "mri".into(), title: tr("Model MRI"), family: "layers".into(), nodes, edges, timeline: None }
    }

    fn fly(&mut self, record: bool) {
        let n = self.slices.len().max(1) as f32;
        let secs = (n as f64 * 0.45).clamp(5.0, 30.0);
        self.stage.fly([0.0, 0.55, 0.9], [0.0, 0.55, -(n - 1.0) * GAP - 0.5], secs, record);
    }

    fn summary(&self) -> String {
        let mut s = format!("Model MRI of {}: {} slices scanned.\n", self.model, self.slices.len());
        for sl in &self.slices {
            let name = sl.layer.map_or("embedding".to_string(), |l| format!("block {}", l + 1));
            s += &format!("{name}: norm {:.2}, outliers {:.4}% —", sl.norm(), sl.outliers() * 100.0);
            for x in &sl.scans {
                s += &format!(" {} {}×{} σ {:.4} max {:.3};", x.name, x.rows, x.cols, x.std, x.max_abs);
            }
            s.push('\n');
        }
        if let Some(p) = &self.stage.video_path {
            s += &format!("Fly-through video: {p}\n");
        }
        s
    }
}

impl View for Mri {
    fn name(&self) -> &'static str {
        mark("Model MRI")
    }
    fn group(&self) -> &'static str {
        "Model"
    }
    fn hint(&self) -> &'static str {
        mark("Fly through the model's weights slice by slice in 3-D, and record the flight as a video")
    }
    fn applies(&self, kind: crate::ModelKind) -> bool {
        matches!(kind, crate::ModelKind::TextGeneration | crate::ModelKind::Unknown)
    }
    fn busy(&self) -> bool {
        self.stream.is_some() || self.stage.flying()
    }
    fn undo_depth(&self) -> usize {
        self.stage.undo_depth()
    }
    fn redo_depth(&self) -> usize {
        self.stage.redo_depth()
    }
    fn undo_label(&self) -> Option<String> {
        (self.stage.undo_depth() > 0).then(|| tr("Model MRI 3-D edit"))
    }
    fn redo_label(&self) -> Option<String> {
        (self.stage.redo_depth() > 0).then(|| tr("Model MRI 3-D edit"))
    }
    fn undo(&mut self, _ctx: &mut Ctx) -> Option<String> {
        self.stage.undo().then(|| tr("Model MRI 3-D edit"))
    }
    fn redo(&mut self, _ctx: &mut Ctx) -> Option<String> {
        self.stage.redo().then(|| tr("Model MRI 3-D edit"))
    }
    fn reset(&mut self) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
        self.stream = None;
        self.slices.clear();
        self.error = None;
        self.model.clear();
        self.stage.reset();
    }
    fn context(&self, _ctx: &Ctx) -> String {
        self.summary() + &self.stage.stats()
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let slices = self
            .slices
            .iter()
            .map(|sl| {
                obj! {
                    "layer" => sl.layer.map(|l| l as i64),
                    "norm" => sl.norm(),
                    "outliers" => sl.outliers(),
                    "matrices" => Json::Array(sl.scans.iter().map(|s| obj! { "name" => s.name.clone(), "rows" => s.rows, "cols" => s.cols, "mean" => s.mean, "std" => s.std, "mean_abs" => s.mean_abs, "max_abs" => s.max_abs, "outliers" => s.outliers, "frobenius" => s.frobenius, "sampled" => s.sampled }).collect())
                }
            })
            .collect();
        obj! { "slices" => Json::Array(slices), "video" => self.stage.video_path.clone() }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        vec![
            ActionSpec::new("scan", mark("Scan the weights"), "Scan every matrix of the open model, slice by slice (embedding, then each block's q, k, v, o, gate, up, down): mean, σ, mean |w|, max |w|, outliers beyond 6σ, Frobenius norm and a pooled magnitude grid. Live, recorded.").long(),
            ActionSpec::new("fly", mark("Fly through"), "Move the camera first person through the stack of slices, front to back.").bool("record", "Also save the flight as an MP4 video (macOS; saved in the recordings folder from Settings)."),
            scene_spec("The MRI stack: select, isolate, colour, walk inside, orbit, spin, stats."),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "scan" => {
                self.start_next = true;
                Some("scanning".into())
            }
            "fly" => {
                let record = args.get("record").and_then(Json::as_bool).unwrap_or(false);
                if self.slices.is_empty() {
                    self.start_next = true;
                }
                self.fly_next = Some(record);
                Some(if record { "flying through, recording a video" } else { "flying through" }.into())
            }
            "scene" => self.stage.op(args),
            _ => None,
        }
    }
    fn scene(&self, _ctx: &Ctx) -> Option<Scene> {
        self.stage.scene()
    }
    fn apply(&mut self, _ctx: &mut Ctx, target: &crate::workspace::Target) {
        if target.run {
            self.start_next = true;
        }
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump();
        let t = ui.theme;
        let body = crate::components::waiting::header(ui, r, &tr("Model MRI"), &tr("The weights as scan slices: one slice per block, one panel per matrix (shaped like it), showing where the weight is heavy (log of mean |w| per cell against the matrix median). The beads on the left are the blocks, sized by weight norm and redder with more outlier weights. Drag to orbit, F or the button to fly through, click a panel for its numbers."));
        let Some(engine) = super::need_engine(ui, ctx, body) else { return };
        let auto = std::env::var("MODELDIVE_AUTOSTART").is_ok_and(|v| v == "1");
        if auto && self.slices.is_empty() && self.stream.is_none() && self.error.is_none() {
            self.start_next = true;
        }
        let running = self.stream.is_some();
        let mut y = body.y;
        let labels = [tr("Scan the weights"), tr("Fly through"), tr("Record video")];
        let mut x = 0.0;
        let mut pressed = [false; 3];
        for (i, l) in labels.iter().enumerate() {
            let w = super::button_width(ui, l, 110.0);
            let action = if i == 0 { "scan" } else { "fly" };
            let video_supported = cfg!(target_os = "macos");
            let enabled = if i == 0 {
                !running
            } else if i == 2 && !video_supported {
                false
            } else {
                !self.slices.is_empty() && !self.stage.flying()
            };
            let br = ui.at(body, x, w, y, 30.0);
            pressed[i] = crate::components::act::button_enabled(ui, action, br, l, if i == 0 { crate::components::waiting::beside(self.error.is_none() && self.slices.is_empty()) } else { ButtonKind::Normal }, enabled);
            if i == 2 && !video_supported && ui.hover(br) {
                ui.tooltip(br, tr("Video recording requires macOS"));
            }
            x += w + 8.0;
        }
        if (pressed[0] || std::mem::take(&mut self.start_next)) && !running {
            self.start(engine.clone(), model_name(ctx));
        }
        if pressed[1] {
            self.fly_next = Some(false);
        }
        if pressed[2] {
            self.fly_next = Some(true);
        }
        if auto && std::env::var("MODELDIVE_MRI_FLY").is_ok() && self.stream.is_none() && !self.slices.is_empty() && self.fly_next.is_none() && !self.stage.flying() && self.stage.video_path.is_none() && self.stage.video_error.is_none() {
            self.fly_next = Some(std::env::var("MODELDIVE_MRI_FLY").is_ok_and(|v| v == "record"));
            // Only once per run.
            std::env::remove_var("MODELDIVE_MRI_FLY");
        }
        if let Some(rec) = self.fly_next {
            if self.stream.is_none() && !self.slices.is_empty() && !self.stage.flying() {
                self.fly_next = None;
                self.fly(rec);
            }
        }
        let info = ui.at(body, x + 4.0, (body.w - x - 4.0).max(80.0), y + 6.0, 18.0);
        if let Some(s) = &self.stream {
            let (k, msg) = s.progress.get();
            ui.label(info, &msg, 12.0, Font::Regular, t.ink2);
            ui.progress(ui.at(body, x + 4.0, (body.w - x - 4.0).max(80.0), y + 26.0, 4.0), k);
            ui.state.animating = true;
        } else if let Some(p) = &self.stage.video_path {
            ui.label(info, &trf("Recording saved to {}", &[p]), 12.0, Font::Regular, t.ink2);
        } else if let Some(e) = &self.stage.video_error {
            ui.label(info, e, 12.0, Font::Regular, t.critical);
        } else if !self.slices.is_empty() {
            let params: usize = self.slices.iter().flat_map(|s| &s.scans).map(|s| s.rows * s.cols).sum();
            ui.label(info, &trf("{} slices, {} weights read", &[&self.slices.len(), &crate::util::count(params as f64)]), 12.0, Font::Regular, t.ink2);
        }
        y += 40.0;
        if let Some(e) = &self.error {
            return super::error(ui, ui.at(body, 0.0, body.w, y, 80.0), e);
        }
        let stage = Rect::new(body.x, y, body.w, (body.bottom() - y).max(120.0));
        if self.slices.is_empty() {
            if running {
                return crate::components::waiting::working(ui, stage, crate::components::waiting::Ghost::Scan, engine.model.layers(), &tr("Reading the weights"), -1.0);
            }
            self.start_next |= crate::components::waiting::stage(ui, stage, crate::components::waiting::Ghost::Scan, engine.model.layers(), &tr(self.hint()), "scan", &tr("Scan the weights"));
            return;
        }
        let key = format!("{}:{}", self.slices.len(), t.dark);
        if !self.slices.is_empty() && key != self.stage.s3.key {
            let s = self.build(ui);
            self.stage.set(key, s, ui.input.time);
        }
        self.stage.draw(ui, ctx, stage, &[], running);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_matches_direct_statistics() {
        let (rows, cols) = (40, 24);
        let mut v: Vec<f32> = (0..rows * cols).map(|i| ((i * 37 % 101) as f32 - 50.0) / 100.0).collect();
        v[5] = 40.0; // one outlier
        let w = Linear::from_f32(rows, cols, v.clone());
        let s = scan("t", &w);
        let n = v.len() as f64;
        let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n;
        let std = (v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n).sqrt();
        assert!((s.mean - mean).abs() < 1e-9 && (s.std - std).abs() < 1e-9);
        assert_eq!(s.max_abs, 40.0);
        assert!((s.outliers - 1.0 / n).abs() < 1e-12);
        assert_eq!(s.grid, (32, 20));
        assert!(!s.sampled);
    }
}
