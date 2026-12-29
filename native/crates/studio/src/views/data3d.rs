//! Datasets 3-D (ROADMAP 6o): any dataset as a navigable point cloud. Rows are embedded (text by
//! an open sentence encoder, pictures by a vision encoder, sound by an audio encoder, tables as
//! standardised features, graphs by a force layout), projected with our own PCA / UMAP / t-SNE
//! (`analysis::manifold`), and coloured by label, split, cluster, near-duplicate group, outlier
//! score, length, time, or a model's prediction / confidence / loss / errors. Points fill in
//! while rows stream and move while the map forms. Click a point to open its row; lasso to
//! select, filter and export; walk inside; the same cloud is the headset scene (`scene`).
//!
//! The work runs in `data3d_embed` (and `data3d_graph`), the drawing in `data3d_draw`.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::Ordering;

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, Ui};

use super::data3d_draw::{self as stage, Camera, Stage};
use super::data3d_embed::{Clusterer, Method, Modality, Plan, Worker};
use super::View;
use crate::lang::{mark, tr, tr_dyn, trf};
use crate::{Ctx, ModelKind};

#[path = "data3d_panel.rs"]
mod panel;

/// What the points are coloured by.
pub const COLOR_BY: [&str; 12] = ["label", "split", "cluster", "duplicate", "outlier", "length", "time", "prediction", "confidence", "loss", "error", "field"];
const COLOR_NAMES: [&str; 12] = [mark("Label"), mark("Split"), mark("Group"), mark("Nearly the same rows"), mark("How unusual"), mark("Length"), mark("Time"), mark("Model prediction"), mark("Model confidence"), mark("Model loss"), mark("Model errors"), mark("Most-attended field")];

pub struct Data3d {
    path: String,
    model: String,
    column: Option<String>,
    method: Method,
    clusterer: Clusterer,
    color: usize,
    worker: Option<Worker>,
    cam: Camera,
    stage: Stage,
    /// Selected rows (lasso, actions).
    selected: Vec<bool>,
    only_selected: bool,
    /// Rows taken out by hand, and what each edit replaced (for undo). The file is never written.
    dropped: HashSet<usize>,
    undo: Vec<Edit>,
    edit_error: Option<String>,
    label_field: Option<String>,
    /// The built-in sample's rows (text, label), shown at once while the map is worked out.
    preview: Vec<(String, String)>,
    focus: Option<usize>,
    lasso: bool,
    time_axis: bool,
    /// The headset's space: columns of cards instead of the map, sorted by this column (or group).
    table: bool,
    sort: Option<String>,
    /// The last scene, and what it was made from.
    #[allow(clippy::type_complexity)]
    made: std::cell::RefCell<Option<(String, crate::xr::scene::Scene)>>,
    autostart: bool,
    limit: usize,
    /// Derived per-point drawing data, rebuilt when its inputs change.
    derived: Derived,
    choosing: bool,
    export_csv: bool,
    notice: Option<String>,
    /// The page has opened something by itself.
    started: bool,
    /// The user chose this data (the practice table is mapped by its numbers, without the open model).
    own: bool,
    /// (map, (share of rows whose nearest row has the same label, the same by chance)).
    #[allow(clippy::type_complexity)]
    agree: Option<((String, usize, usize), Option<(f64, f64)>)>,
    /// Frame times of the stage for the fps readout.
    frames: Vec<f32>,
}

/// The built-in datasets: key, rows, and the column that is text (tables are placed by their numbers).
const SAMPLES: [(&str, &str, Option<&str>); 4] = [
    ("sentences", include_str!("samples/sentences.jsonl"), Some("text")),
    ("colours", include_str!("samples/colours.jsonl"), None),
    ("cities", include_str!("samples/cities.jsonl"), None),
    ("messages", include_str!("samples/messages.jsonl"), Some("text")),
];
const SAMPLE_KEYS: [&str; 4] = ["sentences", "colours", "cities", "messages"];

/// A built-in dataset's rows as (words, label), to show before its map is worked out.
fn sample_rows(text: &str) -> Vec<(String, String)> {
    text.lines()
        .filter_map(|l| Json::parse(l).ok())
        .filter_map(|r| Some((super::data3d_scene::own_words(&r, r.get("label").and_then(Json::as_str))?, r.get("label")?.as_str()?.to_string())))
        .collect()
}

/// One edit of the rows, as what to put back.
enum Edit {
    Label(Vec<(usize, Option<String>, Json)>),
    Drop(Vec<usize>),
}

#[derive(Default)]
struct Derived {
    key: u64,
    colors: Vec<Color>,
    state: Vec<u8>,
    pos: Vec<[f32; 3]>,
    legend: Vec<(String, Color, usize)>,
    /// Each row's place in the legend, or -1.
    cat: Vec<i32>,
    version: u64,
}

impl Default for Data3d {
    fn default() -> Self {
        let env = |k: &str| std::env::var(k).ok().filter(|s| !s.is_empty());
        let mut cam = Camera::default();
        if env("MODELDIVE_DATA3D_WALK").is_some() {
            cam.auto = false;
            cam.dist = 1.6;
            cam.set_walk(true);
        }
        if let Some(y) = env("MODELDIVE_DATA3D_YAW").and_then(|s| s.parse().ok()) {
            cam.yaw = y;
            cam.auto = false;
        }
        Data3d {
            path: env("MODELDIVE_DATA3D").unwrap_or_default(),
            model: env("MODELDIVE_DATA3D_MODEL").unwrap_or_default(),
            column: env("MODELDIVE_DATA3D_COLUMN"),
            method: env("MODELDIVE_DATA3D_METHOD").and_then(|m| Method::from(&m)).unwrap_or(Method::Umap),
            clusterer: if env("MODELDIVE_DATA3D_CLUSTER").as_deref() == Some("hdbscan") { Clusterer::Hdbscan } else { Clusterer::KMeans },
            color: env("MODELDIVE_DATA3D_COLOR").and_then(|c| COLOR_BY.iter().position(|x| *x == c)).unwrap_or(0),
            worker: None,
            cam,
            stage: Stage::default(),
            selected: Vec::new(),
            only_selected: false,
            dropped: HashSet::new(),
            undo: Vec::new(),
            edit_error: None,
            label_field: None,
            preview: Vec::new(),
            focus: env("MODELDIVE_DATA3D_FOCUS").and_then(|s| s.parse().ok()),
            lasso: false,
            time_axis: env("MODELDIVE_DATA3D_TIME").is_some(),
            table: false,
            sort: None,
            made: std::cell::RefCell::new(None),
            autostart: env("MODELDIVE_DATA3D").is_some(),
            limit: env("MODELDIVE_DATA3D_LIMIT").and_then(|s| s.parse().ok()).unwrap_or(super::data3d_embed::MAX_POINTS),
            derived: Derived::default(),
            choosing: false,
            export_csv: false,
            notice: None,
            started: false,
            own: env("MODELDIVE_DATA3D").is_some(),
            agree: None,
            frames: Vec::new(),
        }
    }
}

/// A categorical colour: the theme's eight, then lighter and darker turns of them.
fn category(t: &modeldive_ui::Theme, k: usize) -> Color {
    let c = t.palette[k % 8];
    match (k / 8) % 3 {
        0 => c,
        1 => c.mix(t.ink, 0.35),
        _ => c.mix(t.surface, 0.4),
    }
}

impl Data3d {
    fn start(&mut self, ctx: &Ctx, reuse: bool) {
        if self.path.trim().is_empty() {
            return;
        }
        let model = if !self.model.trim().is_empty() {
            Some(PathBuf::from(self.model.trim()))
        } else if !self.own {
            None
        } else {
            ctx.model.as_ref().filter(|m| matches!(m.kind, ModelKind::Encoder | ModelKind::VisionEncoder | ModelKind::SpeechToText | ModelKind::TextGeneration) || m.vit.is_some() || m.audio.is_some()).map(|m| m.path.clone())
        };
        let prev = self.worker.take();
        if let Some(w) = &prev {
            w.stop.store(true, Ordering::Relaxed);
        }
        let reuse_emb = if reuse {
            prev.as_ref().and_then(|w| w.shared.lock().ok().filter(|s| s.done && !s.emb.is_empty() && s.modality != Some(Modality::Graph)).map(|s| (std::sync::Arc::new(s.emb.clone()), s.dim)))
        } else {
            None
        };
        let plan = Plan { path: PathBuf::from(self.path.trim()), model, method: self.method, clusterer: self.clusterer, limit: self.limit, column: self.column.clone(), seed: 0, reuse: reuse_emb.clone() };
        self.worker = Some(Worker::start(plan, if reuse_emb.is_some() { prev.as_ref().map(|w| &w.shared) } else { None }));
        if reuse_emb.is_none() {
            // New rows are seen from the start, not from where the last ones were read.
            let (walk, size) = (self.cam.walk, self.cam.size);
            if !walk {
                self.cam = Camera { size, ..Camera::default() };
            }
            self.selected.clear();
            self.dropped.clear();
            self.undo.clear();
            self.label_field = None;
            self.sort = None;
            self.preview.clear();
            self.focus = self.focus.filter(|_| self.autostart);
        }
        self.started = true;
        self.notice = None;
        self.agree = None;
        self.derived.key = u64::MAX;
        self.cam.auto = self.cam.auto && !self.cam.walk;
    }

    /// Rebuild colours, point states and positions when anything they depend on changed.
    fn derive(&mut self, t: &modeldive_ui::Theme) {
        let Some(w) = &self.worker else { return };
        let Ok(s) = w.shared.lock() else { return };
        let n = s.pos.len().min(s.rows.len());
        let sel_hash = self.selected.iter().enumerate().filter(|(_, v)| **v).fold(self.selected.len() as u64, |h, (i, _)| h.wrapping_mul(31).wrapping_add(i as u64));
        let key = s.version.wrapping_mul(1_000_003) ^ (self.color as u64) << 56 ^ sel_hash.rotate_left(17) ^ (self.only_selected as u64) << 50 ^ (self.time_axis as u64) << 51 ^ (t.dark as u64) << 52 ^ (s.cluster.len() as u64) << 20 ^ n as u64;
        if key == self.derived.key && self.derived.pos.len() == n {
            return;
        }
        let by = COLOR_BY[self.color];
        let mut colors = Vec::with_capacity(n);
        let mut placed: Vec<i32> = Vec::with_capacity(n);
        let last = std::cell::Cell::new(-1i32);
        let mut legend: Vec<(String, Color, usize)> = Vec::new();
        let mut cats: HashMap<String, usize> = HashMap::new();
        let mut cat = |name: String, legend: &mut Vec<(String, Color, usize)>| -> Color {
            let k = match cats.get(&name) {
                Some(&k) => k,
                None => {
                    let k = cats.len();
                    cats.insert(name.clone(), k);
                    legend.push((name, category(t, k), 0));
                    k
                }
            };
            legend[k].2 += 1;
            last.set(k as i32);
            legend[k].1
        };
        let range = |v: &[f32]| v.iter().filter(|x| x.is_finite()).fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
        let (llo, lhi) = range(&s.lengths);
        let tv: Vec<f32> = s.times.iter().map(|t| t.map_or(f32::NAN, |v| v as f32)).collect();
        let (tlo, thi) = range(&tv);
        let lossv: Vec<f32> = s.loss.iter().map(|l| l.unwrap_or(f32::NAN)).collect();
        let (_, losshi) = range(&lossv);
        for i in 0..n {
            let c = match by {
                "label" => match s.labels.get(i).cloned().flatten() {
                    Some(l) => cat(l, &mut legend),
                    None => cat(tr("No label"), &mut legend),
                },
                "split" => cat(s.splits.get(i).cloned().unwrap_or_default(), &mut legend),
                "cluster" => match s.cluster.get(i).copied() {
                    Some(c) if c >= 0 => cat(trf("Group {}", &[&(c + 1)]), &mut legend),
                    Some(_) => cat(tr("In no group"), &mut legend),
                    None => t.muted,
                },
                "duplicate" => match s.dup.get(i).copied() {
                    Some(g) if g >= 0 => category(t, g as usize),
                    _ => t.muted.with_alpha(0.5),
                },
                "outlier" => s.outlier.get(i).map_or(t.muted, |v| t.sequential(*v)),
                "length" => s.lengths.get(i).map_or(t.muted, |v| t.sequential(((v - llo) / (lhi - llo).max(1e-6)).clamp(0.0, 1.0))),
                "time" => tv.get(i).filter(|v| v.is_finite()).map_or(t.muted, |v| t.sequential((v - tlo) / (thi - tlo).max(1e-9))),
                "prediction" => match s.pred.get(i).cloned().flatten() {
                    Some((l, _)) => cat(l, &mut legend),
                    None => t.muted,
                },
                "confidence" => s.pred.get(i).cloned().flatten().map_or(t.muted, |(_, p)| t.sequential(p)),
                "field" => match s.fields.get(i).cloned().flatten().and_then(|f| f.into_iter().max_by(|a, b| a.1.total_cmp(&b.1))) {
                    Some((name, _)) => cat(name, &mut legend),
                    None => t.muted,
                },
                "loss" => lossv.get(i).filter(|v| v.is_finite()).map_or(t.muted, |v| t.sequential((v / losshi.max(1e-6)).clamp(0.0, 1.0))),
                _ => match (s.pred.get(i).cloned().flatten(), s.labels.get(i).cloned().flatten()) {
                    (Some((p, _)), Some(l)) if p.eq_ignore_ascii_case(&l) => t.good,
                    (Some(_), Some(_)) => t.critical,
                    _ => t.muted,
                },
            };
            colors.push(c);
            placed.push(last.replace(-1));
        }
        // The largest first; each row keeps its own entry.
        let mut order: Vec<usize> = (0..legend.len()).collect();
        order.sort_by_key(|k| std::cmp::Reverse(legend[*k].2));
        let mut to = vec![0i32; order.len()];
        order.iter().enumerate().for_each(|(new, old)| to[*old] = new as i32);
        placed.iter_mut().filter(|k| **k >= 0).for_each(|k| *k = to[*k as usize]);
        legend.sort_by_key(|e| std::cmp::Reverse(e.2));
        if self.selected.len() != n {
            self.selected.resize(n, false);
        }
        let any = self.selected.iter().any(|v| *v);
        let state: Vec<u8> = (0..n).map(|i| match (self.selected[i], any, self.only_selected) {
            _ if self.dropped.contains(&i) => stage::HIDDEN,
            (true, _, _) => stage::PICKED,
            (false, true, true) => stage::HIDDEN,
            (false, true, false) => stage::DIM,
            _ => stage::SHOWN,
        }).collect();
        let mut pos = s.pos[..n].to_vec();
        if self.time_axis && thi > tlo {
            for (i, p) in pos.iter_mut().enumerate() {
                if let Some(v) = tv.get(i).filter(|v| v.is_finite()) {
                    p[0] = (v - tlo) / (thi - tlo) * 2.4 - 1.2;
                }
            }
        }
        self.derived = Derived { key, colors, state, pos, legend, cat: placed, version: key };
    }

    /// Screen readers: the scene as an image with a summary, and the selected points (and the
    /// focused one) as a list; pressing an item focuses that point.
    fn a11y_scene(&mut self, ui: &mut Ui, view: Rect, shared: &super::data3d_embed::Handle) {
        use modeldive_ui::a11y::{Node, Role};
        let sel = self.rows_selected();
        let Ok(s) = shared.lock() else { return };
        let n = s.pos.len().min(s.rows.len());
        let scene = id("d3-stage.a11y");
        let mut img = Node::new(scene, Role::Image, &tr("3-D data view"), view);
        let focus = self.focus.map(|f| format!(", focused row {f}")).unwrap_or_default();
        img.value = Some(format!("{n} points, {} selected{focus}", sel.len()));
        ui.a11y_node(img);
        let list = id("d3-stage.a11y.selection");
        let mut ln = Node::new(list, Role::List, &tr("Selected points"), view);
        ln.parent = Some(scene);
        ui.a11y_node(ln);
        let mut rows: Vec<usize> = self.focus.into_iter().chain(sel).collect();
        rows.dedup();
        for i in rows.into_iter().take(200) {
            let Some(row) = s.rows.get(i) else { continue };
            let r = self.stage.screen.get(i).map(|&(x, y)| Rect::new(x - 7.0, y - 7.0, 14.0, 14.0)).unwrap_or(view);
            let label = format!("{} {i}: {}", tr("row"), preview(row, 90));
            if ui.a11y_item(list, r, &label, self.focus == Some(i)) {
                self.focus = Some(i);
            }
        }
    }

    /// The app's own words for the set on the page, when it is one of its examples.
    fn known(&self) -> Option<(String, String)> {
        use super::data3d_scene::SAMPLE_WORDS;
        let p = std::path::Path::new(&self.path);
        let name = p.file_stem().and_then(|f| f.to_str()).unwrap_or(SAMPLE_KEYS[0]);
        if self.path.is_empty() || p.parent() == Some(crate::settings::dir().join("samples").as_path()) {
            return SAMPLE_WORDS.iter().find(|x| x.0 == name).map(|x| (tr_dyn(x.1), tr_dyn(x.2)));
        }
        if p.parent() == Some(crate::practice_data::dir().as_path()) {
            return crate::practice_data::find(name).map(|x| (tr_dyn(x.title), tr_dyn(x.about)));
        }
        None
    }

    fn rows_selected(&self) -> Vec<usize> {
        self.selected.iter().enumerate().filter(|(_, v)| **v).map(|(i, _)| i).collect()
    }

    /// Change rows by hand: give them a label, take them out, or undo the last change. Only the map
    /// changes; `export` writes the result.
    fn edit(&mut self, op: &str, rows: &[usize], label: Option<String>) -> Result<String, String> {
        let w = self.worker.as_ref().ok_or_else(|| tr("Open a dataset first"))?;
        let mut s = w.shared.lock().map_err(|_| "busy")?;
        if !s.done {
            return Err(tr("The map is still forming"));
        }
        let mut rows: Vec<usize> = rows.iter().copied().filter(|i| *i < s.rows.len() && !self.dropped.contains(i)).collect();
        rows.sort_unstable();
        rows.dedup();
        let said = match op {
            "label" => {
                let to = label.filter(|l| !l.trim().is_empty()).ok_or("label: give the new label")?;
                if rows.is_empty() {
                    return Err("rows: none of them is on the map".into());
                }
                if self.undo.is_empty() {
                    self.label_field = super::data3d_embed::label_column(&s.rows);
                }
                let field = self.label_field.clone().unwrap_or_else(|| "label".into());
                let mut old = Vec::with_capacity(rows.len());
                for &i in &rows {
                    old.push((i, s.labels.get(i).cloned().flatten(), s.rows[i].clone()));
                    if s.rows[i].as_object().is_some() {
                        // A numeric column stays numeric.
                        let v = match (s.rows[i].get(&field).and_then(Json::as_f64), to.parse::<i64>()) {
                            (Some(_), Ok(k)) => Json::from(k),
                            _ => Json::from(to.as_str()),
                        };
                        s.rows[i].insert(&field, v);
                    }
                    if let Some(l) = s.labels.get_mut(i) {
                        *l = Some(to.clone());
                    }
                }
                self.undo.push(Edit::Label(old));
                format!("{} → {to}", rows.len())
            }
            "drop" => {
                if rows.is_empty() {
                    return Err("rows: none of them is on the map".into());
                }
                self.dropped.extend(rows.iter().copied());
                let n = rows.len();
                self.undo.push(Edit::Drop(rows));
                format!("−{n}")
            }
            "undo" => match self.undo.pop() {
                Some(Edit::Label(old)) => {
                    let n = old.len();
                    for (i, l, r) in old {
                        s.rows[i] = r;
                        if let Some(x) = s.labels.get_mut(i) {
                            *x = l;
                        }
                    }
                    format!("↶ {n}")
                }
                Some(Edit::Drop(rows)) => {
                    rows.iter().for_each(|i| {
                        self.dropped.remove(i);
                    });
                    format!("↶ {}", rows.len())
                }
                None => return Err(tr("Nothing to undo")),
            },
            _ => return Err("op: label, drop or undo".into()),
        };
        s.version = s.version.wrapping_add(1);
        Ok(said)
    }

    fn export(&self, path: &str, csv: bool) -> Result<usize, String> {
        let w = self.worker.as_ref().ok_or("nothing to export")?;
        let s = w.shared.lock().map_err(|_| "busy")?;
        let sel = self.rows_selected();
        let idx: Vec<usize> = if sel.is_empty() { (0..s.rows.len()).collect() } else { sel };
        let rows: Vec<Json> = idx.iter().filter(|i| !self.dropped.contains(i)).filter_map(|&i| {
            let mut r = s.rows.get(i)?.clone();
            if r.as_object().is_some() {
                r.insert("_row", i as i64);
                if let Some(c) = s.cluster.get(i) {
                    r.insert("_cluster", *c as i64);
                }
                if let Some(v) = s.outlier.get(i) {
                    r.insert("_outlier", *v as f64);
                }
                if let Some(v) = s.lof.get(i) {
                    r.insert("_lof", *v as f64);
                }
                if let Some(p) = s.pos.get(i) {
                    r.insert("_xyz", Json::Array(p.iter().map(|v| Json::from(*v as f64)).collect()));
                }
            }
            Some(r)
        }).collect();
        let text = if csv || path.to_lowercase().ends_with(".csv") { modeldive_core::datasets::to_csv(&rows) } else { modeldive_core::datasets::to_jsonl(&rows) };
        std::fs::write(path, text).map_err(|e| e.to_string())?;
        Ok(rows.len())
    }

    fn select_where(&mut self, f: impl Fn(&super::data3d_embed::Shared, usize) -> bool) -> usize {
        let Some(w) = &self.worker else { return 0 };
        let Ok(s) = w.shared.lock() else { return 0 };
        let n = s.rows.len();
        self.selected = (0..n).map(|i| f(&s, i)).collect();
        self.selected.iter().filter(|v| **v).count()
    }
}

impl View for Data3d {
    fn name(&self) -> &'static str {
        mark("Datasets 3-D")
    }
    fn group(&self) -> &'static str {
        mark("Data")
    }
    fn hint(&self) -> &'static str {
        mark("Every row of a dataset as a point: see its groups, repeats and odd rows, and whether a model could tell the labels apart")
    }
    fn applies(&self, _kind: ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.worker.as_ref().is_some_and(|w| w.shared.lock().map(|s| !s.done).unwrap_or(false)) || self.autostart && self.worker.is_none()
    }
    fn wants_path(&self) -> bool {
        self.choosing
    }
    fn cancel_path(&mut self) {
        self.choosing = false;
    }
    fn accepts_drop(&self, path: &str) -> bool {
        let lower = path.to_ascii_lowercase();
        matches!(std::path::Path::new(&lower).extension().and_then(|s| s.to_str()), Some("csv" | "tsv" | "json" | "jsonl" | "parquet" | "arrow" | "feather" | "ipc" | "txt"))
    }
    fn path_chosen(&mut self, ctx: &mut Ctx, path: &str) {
        self.choosing = false;
        self.path = path.to_string();
        self.own = true;
        self.start(ctx, false);
    }
    fn save_to(&mut self, ctx: &mut Ctx, path: &str) {
        match self.export(path, self.export_csv) {
            Ok(n) => ctx.notify(modeldive_ui::NoticeKind::Success, trf("Saved {} rows to {}", &[&n, &path])),
            Err(e) => ctx.notice = Some((e, 0.0)),
        }
    }
    fn reset(&mut self) {}
    fn context(&self, _ctx: &Ctx) -> String {
        let Some(w) = &self.worker else { return "Datasets 3-D: no dataset mapped yet. The user can give a file or folder (JSONL, CSV, Parquet, Arrow, image or sound folders, edge lists).".into() };
        let Ok(s) = w.shared.lock() else { return String::new() };
        format!(
            "Datasets 3-D of {}: {} of {} rows as points, {} via {} ({} dims), map {}, coloured by {}, {} clusters, {} near-duplicate groups, {} selected, phase: {}.",
            self.path, s.pos.len(), s.total, s.modality.map_or("?", Modality::name), s.embedder, s.dim, s.method.map_or("pca", Method::name), COLOR_BY[self.color], s.clusters, s.dup_groups, self.selected.iter().filter(|v| **v).count(), s.phase
        )
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "path, phase, done, modality, embedder, dims, points, total, method, step, explained, neighbours_kept, label_agreement {nearest_has_same_label, by_chance}, color_by, legend [{name, count}], clusters, duplicate_groups, outliers_top [{row, score}], selected, focus {row, fields, label, cluster, outlier, prediction, confidence, loss}, arrange, sort, camera, fps, lod.");
        vec![
            A::new("open", mark("Map a dataset"), "Embed every row of a dataset file or folder (JSONL, CSV, Parquet, Arrow, folders of pictures or sound, edge lists) and lay it out in 3-D; points appear while rows stream in.").path("path", "Dataset file or folder.").req().path("model", "Encoder to embed with (a sentence encoder for text, ViT/DeiT for pictures, wav2vec 2.0/HuBERT for sound); empty uses the open model when it fits, else own features.").str("column", "Column to embed (default: the picture, sound or longest text column).").choice("method", "Projection.", &["pca", "umap", "tsne"]).int("limit", "At most this many rows.").range(3.0, 1.0e6).long().returns("data", data.clone()),
            A::new("sample", mark("Show a sample dataset"), "Map a small built-in dataset, to try the view without a file: sentences by topic, colours by their red, green and blue, cities on the globe, or customer messages by what they ask.").choice("name", "Which one (default: sentences).", &SAMPLE_KEYS).returns("data", data.clone()),
            A::new("method", mark("Projection method"), "Lay the same embeddings out again with PCA, UMAP or t-SNE (own code; t-SNE / UMAP fit on a sample and place the rest by their nearest neighbours).").choice("method", "The method.", &["pca", "umap", "tsne"]).req().long().returns("data", data.clone()),
            A::new("cluster", mark("Clustering"), "Group the rows with k-means (k from the labels or √(n/2)) or a light HDBSCAN (noise allowed).").choice("method", "The clustering.", &["kmeans", "hdbscan"]).req().long().returns("data", data.clone()),
            A::new("color", mark("Colour points by"), "Colour the points by label, split, cluster, near-duplicate group, outlier score (LOF), length, time, the model's prediction, confidence, loss (per-token for language models) or errors, or the field an encoder attends to most.").choice("by", "What sets the colour.", &COLOR_BY).req().returns("data", data.clone()),
            A::new("focus", mark("Open a row"), "Open one row (its fields, label, cluster, outlier score and the model's guess) and fly the camera to its point.").int("row", "Row index in the map.").req().range(0.0, 1.0e7).returns("data", data.clone()),
            A::new("select", mark("Select points"), "Select rows by index, cluster, label, near-duplicate groups, or outlier score (what a lasso does).").any("rows", "Row indices, a list of numbers.").int("cluster", "Every row of this cluster.").str("label", "Every row with this label.").bool("duplicates", "Every row that has a near twin.").num("outlier_above", "Rows whose outlier score is at least this (0..1).").bool("errors", "Rows the model gets wrong.").returns("data", data.clone()),
            A::new("edit", mark("Edit rows by hand"), "Give rows a new label, take rows out, or undo the last change. Only the map changes; the file on disk stays as it is, and export writes the edited rows.").choice("op", "The change.", &["label", "drop", "undo"]).req().any("rows", "Row indices, a list of numbers (label, drop).").str("label", "The new label (label).").returns("data", data.clone()),
            A::new("clear", mark("Clear the selection"), "Select nothing; every point shows again.").returns("data", data.clone()),
            A::new("filter", mark("Show only the selection"), "Hide every point outside the selection (or show them again, dimmed).").bool("on", "Show only the selection.").req().returns("data", data.clone()),
            A::new("export", mark("Export the selection"), "Write the selected rows (all rows when none is selected) with their cluster, outlier score and 3-D position to JSONL or CSV.").path("path", "Output file (.jsonl or .csv).").req().returns("data", data.clone()),
            A::new("camera", mark("Move the camera"), "Turn, zoom, walk inside or stop the turning; sets point size.").num("yaw", "Turn (radians).").num("pitch", "Tilt (radians).").range(-1.45, 1.45).num("distance", "Distance from the centre.").range(0.15, 20.0).bool("walk", "Walk inside the cloud (first person).").bool("turning", "Turn by itself.").num("point_size", "Point size multiplier.").range(0.3, 4.0).returns("data", data.clone()),
            A::new("time_axis", mark("Time axis"), "Put time along the first axis (rows with a time, date or step column), the map's other two directions across.").bool("on", "Time along the first axis.").req().returns("data", data.clone()),
            A::new("arrange", mark("Arrange the rows"), "How the rows stand in the headset: as a map (an island per group, rows that are alike close together) or as a table (columns of cards, one per group, or sorted by a column from low to high).").choice("how", "The arrangement.", &["map", "table"]).req().str("column", "Column to sort the table by (default: the groups shown by colour).").returns("data", data.clone()),
            A::new("lasso", mark("Lasso tool"), "Turn the lasso tool on or off (drag round points to select them; ⇧-drag works without it).").bool("on", "Lasso on.").req().returns("data", data.clone()),
            A::new("read", mark("Read the map"), "The map's state as data: rows, method, colours, legend, clusters, duplicates, outliers, selection, the open row, camera and frame rate.").read_only().returns("data", data),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        let b = |k: &str| args.get(k).and_then(Json::as_bool);
        match action {
            "open" => {
                self.path = s("path")?;
                self.own = true;
                if let Some(m) = s("model") {
                    self.model = m;
                }
                self.column = s("column").filter(|c| !c.is_empty());
                if let Some(m) = s("method").and_then(|m| Method::from(&m)) {
                    self.method = m;
                }
                if let Some(l) = args.get("limit").and_then(Json::as_i64) {
                    self.limit = l.max(3) as usize;
                }
                self.start(ctx, false);
                Some(format!("mapping {}", self.path))
            }
            "sample" => {
                let want = s("name").unwrap_or_else(|| SAMPLE_KEYS[0].into());
                let (key, rows, column) = SAMPLES.into_iter().find(|x| x.0 == want)?;
                let file = crate::settings::dir().join("samples").join(format!("{key}.jsonl"));
                let made = file.parent().map_or(Ok(()), std::fs::create_dir_all).and_then(|()| std::fs::write(&file, rows));
                if let Err(e) = made {
                    return Some(format!("error: {e}"));
                }
                self.path = file.display().to_string();
                self.column = column.map(Into::into);
                self.color = 0;
                self.start(ctx, false);
                self.preview = sample_rows(rows);
                Some("sample".into())
            }
            "method" => {
                self.method = Method::from(&s("method")?)?;
                self.start(ctx, true);
                Some(self.method.name().into())
            }
            "cluster" => {
                self.clusterer = if s("method")? == "hdbscan" { Clusterer::Hdbscan } else { Clusterer::KMeans };
                self.start(ctx, true);
                Some("clustering".into())
            }
            "color" => {
                let by = s("by")?;
                self.color = COLOR_BY.iter().position(|c| *c == by)?;
                Some(by)
            }
            "focus" => {
                let r = args.get("row").and_then(Json::as_i64).filter(|v| *v >= 0)? as usize;
                self.focus = Some(r);
                if let Some(p) = self.derived.pos.get(r) {
                    self.cam.fly_to(*p);
                }
                Some(format!("row {r}"))
            }
            "select" => {
                let rows: Vec<usize> = args.get("rows").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_i64).map(|v| v as usize).collect()).unwrap_or_default();
                let cluster = args.get("cluster").and_then(Json::as_i64);
                let label = s("label");
                let dups = b("duplicates").unwrap_or(false);
                let above = args.get("outlier_above").and_then(Json::as_f64);
                let errors = b("errors").unwrap_or(false);
                let n = self.select_where(|sh, i| {
                    rows.contains(&i)
                        || cluster.is_some_and(|c| sh.cluster.get(i).copied() == Some(c as i32))
                        || label.as_ref().is_some_and(|l| sh.labels.get(i).cloned().flatten().as_deref() == Some(l.as_str()))
                        || dups && sh.dup.get(i).is_some_and(|g| *g >= 0)
                        || above.is_some_and(|a| sh.outlier.get(i).is_some_and(|v| *v as f64 >= a))
                        || errors && matches!((sh.pred.get(i).cloned().flatten(), sh.labels.get(i).cloned().flatten()), (Some((p, _)), Some(l)) if !p.eq_ignore_ascii_case(&l))
                });
                Some(format!("{n} selected"))
            }
            "edit" => {
                let rows: Vec<usize> = args.get("rows").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_i64).filter(|v| *v >= 0).map(|v| v as usize).collect()).unwrap_or_default();
                let r = self.edit(&s("op")?, &rows, s("label"));
                self.edit_error = r.as_ref().err().cloned();
                Some(r.unwrap_or_else(|e| format!("error: {e}")))
            }
            "clear" => {
                self.selected.iter_mut().for_each(|v| *v = false);
                Some("cleared".into())
            }
            "filter" => {
                self.only_selected = b("on")?;
                Some(if self.only_selected { "only the selection".into() } else { "everything".into() })
            }
            "export" => {
                let p = s("path")?;
                match self.export(&p, p.to_lowercase().ends_with(".csv")) {
                    Ok(n) => Some(format!("{n} rows written to {p}")),
                    Err(e) => Some(format!("error: {e}")),
                }
            }
            "camera" => {
                let f = |k: &str| args.get(k).and_then(Json::as_f64).map(|v| v as f32);
                if let Some(v) = f("yaw") {
                    self.cam.yaw = v;
                    self.cam.auto = false;
                }
                if let Some(v) = f("pitch") {
                    self.cam.pitch = v.clamp(-1.45, 1.45);
                }
                if let Some(v) = f("distance") {
                    self.cam.dist = v.clamp(0.15, 20.0);
                }
                if let Some(v) = b("walk") {
                    self.cam.set_walk(v);
                }
                if let Some(v) = b("turning") {
                    self.cam.auto = v;
                }
                if let Some(v) = f("point_size") {
                    self.cam.size = v.clamp(0.3, 4.0);
                }
                Some("camera set".into())
            }
            "time_axis" => {
                self.time_axis = b("on")?;
                Some(format!("time axis {}", self.time_axis))
            }
            "arrange" => {
                let table = match s("how")?.as_str() {
                    "map" => false,
                    "table" => true,
                    _ => return Some("error: how: map or table".into()),
                };
                let column = s("column").filter(|c| !c.trim().is_empty());
                if let Some(c) = &column {
                    let found = self.worker.as_ref().and_then(|w| w.shared.lock().ok().map(|s| super::data3d_scene::has_column(&s.rows, c)));
                    if found != Some(true) {
                        return Some(format!("error: column: no row has “{c}”"));
                    }
                }
                self.table = table;
                self.sort = column.filter(|_| table);
                Some(if table { "table".into() } else { "map".into() })
            }
            "lasso" => {
                self.lasso = b("on")?;
                Some(format!("lasso {}", self.lasso))
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let Some(w) = &self.worker else { return obj! { "path" => self.path.as_str(), "phase" => "idle", "done" => false } };
        let Ok(s) = w.shared.lock() else { return Json::Null };
        let n = s.pos.len().min(s.rows.len());
        let mut top: Vec<(usize, f32)> = s.outlier.iter().copied().enumerate().collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        let focus = self.focus.filter(|f| *f < n).map(|f| {
            obj! {
                "row" => f as i64,
                "fields" => s.rows[f].clone(),
                "label" => s.labels.get(f).cloned().flatten(),
                "split" => s.splits.get(f).cloned(),
                "cluster" => s.cluster.get(f).map(|c| *c as i64),
                "duplicate_group" => s.dup.get(f).filter(|g| **g >= 0).map(|g| *g as i64),
                "outlier" => s.outlier.get(f).map(|v| *v as f64),
                "lof" => s.lof.get(f).map(|v| *v as f64),
                "prediction" => s.pred.get(f).cloned().flatten().map(|p| p.0),
                "confidence" => s.pred.get(f).cloned().flatten().map(|p| p.1 as f64),
                "loss" => s.loss.get(f).copied().flatten().map(|v| v as f64),
                "field_attention" => s.fields.get(f).cloned().flatten().map(|fl| Json::Array(fl.iter().map(|(k, a)| obj! { "field" => k.as_str(), "share" => *a as f64 }).collect())),
                "position" => s.pos.get(f).map(|p| Json::Array(p.iter().map(|v| Json::from(*v as f64)).collect())),
            }
        });
        let fps = if self.frames.is_empty() { 0.0 } else { 1000.0 / (self.frames.iter().sum::<f32>() / self.frames.len() as f32).max(0.01) };
        obj! {
            "path" => self.path.as_str(),
            "phase" => s.phase.as_str(),
            "done" => s.done,
            "error" => s.error.clone(),
            "modality" => s.modality.map(Modality::name),
            "embedder" => s.embedder.as_str(),
            "dims" => s.dim as i64,
            "points" => n as i64,
            "total" => s.total as i64,
            "method" => s.method.unwrap_or(Method::Pca).name(),
            "step" => obj! { "at" => s.method_step.0 as i64, "of" => s.method_step.1 as i64 },
            "explained" => Json::Array(s.explained.iter().map(|v| Json::from(*v as f64)).collect()),
            "neighbours_kept" => s.kept.map(|v| v as f64),
            "label_agreement" => panel::agreement_json(self.agree.as_ref().and_then(|a| a.1)),
            "color_by" => COLOR_BY[self.color],
            "legend" => Json::Array(self.derived.legend.iter().take(24).map(|(nm, _, c)| obj! { "name" => nm.as_str(), "count" => *c as i64 }).collect()),
            "clusters" => s.clusters as i64,
            "duplicate_groups" => s.dup_groups as i64,
            "duplicate_rows" => s.dup.iter().filter(|g| **g >= 0).count() as i64,
            "outliers_top" => Json::Array(top.iter().take(10).map(|(i, v)| obj! { "row" => *i as i64, "score" => *v as f64 }).collect()),
            "edges" => s.edges.len() as i64,
            "selected" => self.selected.iter().filter(|v| **v).count() as i64,
            "only_selected" => self.only_selected,
            "edits" => self.undo.len() as i64,
            "edit_error" => self.edit_error.clone(),
            "taken_out" => self.dropped.len() as i64,
            "time_axis" => self.time_axis,
            "arrange" => if self.table { "table" } else { "map" },
            "sort" => self.sort.clone(),
            "focus" => focus,
            "camera" => self.cam.to_json(),
            "fps" => fps as f64,
            "stage_ms" => self.stage.frame_ms as f64,
            "drawn" => self.stage.drawn as i64,
            "lod" => self.stage.lod,
            "rows_per_second" => s.rows_per_second as f64,
            "seconds" => s.seconds,
        }
    }

    fn scene(&self, _ctx: &Ctx) -> Option<crate::xr::scene::Scene> {
        // While the rows are read and embedded: what is happening, not somebody else's scene.
        let forming = |text: String, part: f32| {
            use crate::xr::scene::{Node, Scene};
            // Nothing opened yet: what the first sample would look like.
            let first = if self.worker.is_none() { sample_rows(SAMPLES[0].1) } else { Vec::new() };
            let preview = if self.preview.is_empty() { &first } else { &self.preview };
            if !preview.is_empty() {
                // The rows themselves as cards in columns by label: they move from here to their
                // places on the map (the same ids).
                let mut s = super::data3d_embed::Shared { modality: Some(Modality::Text), total: preview.len(), ..Default::default() };
                for (text, label) in preview {
                    s.rows.push(obj! { "text" => text.as_str(), "label" => label.as_str() });
                    s.labels.push(Some(label.clone()));
                    s.lengths.push(text.chars().count() as f32);
                }
                let th = modeldive_ui::Theme::for_frame(true);
                let palette: Vec<Color> = (0..24).map(|k| category(&th, k)).collect();
                let n = preview.len();
                let (pos, colors, state) = (vec![[0.0; 3]; n], vec![palette[0]; n], vec![stage::SHOWN; n]);
                let path = if self.path.is_empty() { SAMPLE_KEYS[0].to_string() } else { self.path.clone() };
                let look = super::data3d_scene::Look { pos: &pos, colors: &colors, state: &state, cat: &[], legend: &[], focus: None, path: &path, by: "label", color_by: tr("Label"), taken_out: 0, table: true, sort: None, time: false, known: self.known(), palette: &palette };
                if let Some(made) = super::data3d_scene::scene(&s, &look) {
                    return made;
                }
            }
            let bar = Node::cube("forming_bar", "block", [-0.4 + 0.4 * part, 1.2, 0.0], [(0.4 * part).max(0.005), 0.012, 0.012], [95, 214, 168]);
            let rail = Node::cube("forming_rail", "block", [0.0, 1.2, 0.0], [0.41, 0.006, 0.006], [70, 90, 120]);
            Scene { source: self.path.clone(), style: "forming".into(), title: "Datasets 3-D".into(), family: "dataset".into(), nodes: vec![Node::sphere("forming", "label", [0.0, 1.32, 0.0], 0.004, [95, 214, 168]).label(text), rail, bar], ..Default::default() }
        };
        let Some(w) = self.worker.as_ref() else { return Some(forming(tr("Datasets 3-D"), 0.0)) };
        if self.derived.pos.is_empty() {
            return w.shared.lock().ok().map(|s| forming(s.phase.clone(), s.fraction));
        }
        let s = w.shared.lock().ok()?;
        // Made again only when something it shows has changed.
        let key = format!("{:p} {} {} {} {:?} {:?} {} {:?} {} {} {} {}", std::sync::Arc::as_ptr(&w.shared), self.derived.key, s.version, s.done, s.method_step, self.focus, self.table, self.sort, self.dropped.len(), s.lof.len(), s.rows.len(), crate::lang::code());
        if let Some((_, made)) = self.made.borrow().as_ref().filter(|m| m.0 == key) {
            return Some(made.clone());
        }
        let th = modeldive_ui::Theme::for_frame(true);
        let palette: Vec<Color> = (0..24).map(|k| category(&th, k)).collect();
        let d = &self.derived;
        let look = super::data3d_scene::Look {
            pos: &d.pos,
            colors: &d.colors,
            state: &d.state,
            cat: &d.cat,
            legend: &d.legend,
            focus: self.focus,
            path: &self.path,
            by: COLOR_BY[self.color],
            color_by: tr_dyn(COLOR_NAMES[self.color]),
            taken_out: self.dropped.len(),
            table: self.table,
            sort: self.sort.as_deref(),
            time: self.time_axis && s.times.iter().any(Option::is_some),
            known: self.known(),
            palette: &palette,
        };
        let made = super::data3d_scene::scene(&s, &look)?;
        drop(s);
        *self.made.borrow_mut() = Some((key, made.clone()));
        Some(made)
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        if self.autostart && self.worker.is_none() {
            self.start(ctx, false);
            self.autostart = false;
        }
        if !self.started {
            self.started = true;
            // The page opens on the practice table, already on the map.
            if self.worker.is_none() && self.path.trim().is_empty() {
                match crate::practice_data::path("flowers.csv") {
                    Ok(p) => {
                        self.path = p.to_string_lossy().into();
                        self.start(ctx, false);
                    }
                    Err(e) => self.notice = Some(e.to_string()),
                }
            }
        }
        self.draw_page(ui, ctx, r);
    }
}

/// A row in one line for the hover tip.
fn preview(row: &Json, max: usize) -> String {
    let text = modeldive_core::datasets::stats::main_text(row, "");
    let s = if text.trim().is_empty() { modeldive_core::datasets::stats::brief(row, max) } else { text };
    let s: String = s.chars().take(max).collect();
    s.replace('\n', " ")
}

#[cfg(test)]
mod edit_tests {
    use super::*;

    fn map() -> Data3d {
        let dir = std::env::temp_dir().join(format!("modeldive-edit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("rows.jsonl");
        let text: String = (0..24).map(|i| format!("{{\"text\": \"row number {i}\", \"label\": \"{}\"}}\n", if i % 2 == 0 { "even" } else { "odd" })).collect();
        std::fs::write(&file, text).unwrap();
        let mut d = Data3d { path: file.to_string_lossy().into(), method: Method::Pca, ..Data3d::default() };
        let plan = Plan { path: PathBuf::from(&d.path), model: None, method: Method::Pca, clusterer: Clusterer::KMeans, limit: 100, column: None, seed: 1, reuse: None };
        d.worker = Some(Worker::start(plan, None));
        for _ in 0..600 {
            if d.worker.as_ref().unwrap().shared.lock().unwrap().done {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        d
    }

    #[test]
    fn rows_are_relabelled_taken_out_and_put_back_and_the_file_stays() {
        let mut d = map();
        let before = std::fs::read_to_string(&d.path).unwrap();
        d.edit("label", &[1, 3], Some("even".into())).unwrap();
        d.edit("drop", &[0], None).unwrap();
        let out = format!("{}.out.jsonl", d.path);
        assert_eq!(d.export(&out, false).unwrap(), 23);
        let text = std::fs::read_to_string(&out).unwrap();
        assert!(!text.contains("row number 0\""));
        let row1 = text.lines().find(|l| l.contains("row number 1\"")).unwrap();
        assert_eq!(Json::parse(row1).unwrap().get("label").and_then(Json::as_str), Some("even"));
        d.edit("undo", &[], None).unwrap();
        d.edit("undo", &[], None).unwrap();
        assert!(d.edit("undo", &[], None).is_err());
        assert_eq!(d.worker.as_ref().unwrap().shared.lock().unwrap().labels[1].as_deref(), Some("odd"));
        assert_eq!(d.export(&out, false).unwrap(), 24);
        assert_eq!(std::fs::read_to_string(&d.path).unwrap(), before);
    }

    #[test]
    fn a_real_map_knows_the_rows_most_like_each_one() {
        let d = map();
        let s = d.worker.as_ref().unwrap().shared.lock().unwrap();
        assert_eq!((s.near_k, s.near.len()), (5, 24 * 5));
        // Every row's nearest are other rows.
        assert!((0..24).all(|i| s.near[i * 5..(i + 1) * 5].iter().all(|j| *j as usize != i && (*j as usize) < 24)));
    }
}
