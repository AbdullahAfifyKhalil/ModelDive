//! Data prep (ROADMAP 6q): profile, clean, transform and chart a dataset, every step recorded in
//! a recipe (undo / redo, JSON, a pandas script, a streaming run over the whole file). The work
//! is `modeldive_core::datatk`; drawing is in `datatk_draw`.
//!
//! Opening a file reads up to `MEMORY_ROWS` rows into memory for interactive steps while a
//! streaming profile of the whole file forms in the background (partial results shown live).

use std::path::Path;
use std::sync::{Arc, Mutex};

use modeldive_core::datatk::{self, chart, ops, profile, recipe, stream, Frame, History, Recipe};
use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{ButtonKind, Font, Ui};

use super::datatk_draw as draw;
use super::View;
use crate::components::act;
use crate::jobs::Job;
use crate::lang::{mark, tr, tr_dyn, trf};
use crate::{Ctx, ModelKind};

#[path = "datatk_show.rs"]
mod show;
#[path = "datatk_steps.rs"]
pub mod steps;

/// Rows kept in memory for interactive steps (the whole file streams for profiles and runs).
pub const MEMORY_ROWS: usize = 2_000_000;

pub const TABS: [&str; 6] = [mark("The table"), mark("Clean and change"), mark("Charts"), mark("Checks"), mark("Wrong labels"), mark("Recipe")];
const TAB_KEYS: [&str; 6] = ["profile", "steps", "charts", "checks", "review", "recipe"];

pub const CHARTS: [&str; 14] = [mark("Histogram"), mark("Box plot"), mark("Violin plot"), mark("Scatter plot"), mark("All pairs"), mark("Correlation"), mark("Time series"), mark("Bar chart"), mark("Share below each value"), mark("Against a bell curve"), mark("Empty cells"), mark("Smooth curve"), mark("Parallel lines"), mark("Flow between groups")];

/// A brush: the rows whose values lie in every range (linked across charts and the table).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Brush {
    pub ranges: Vec<(String, f64, f64)>,
}

impl Brush {
    pub fn mask(&self, f: &Frame) -> Vec<bool> {
        let mut m = vec![true; f.rows()];
        for (c, lo, hi) in &self.ranges {
            let Ok(col) = f.col(c) else { continue };
            let v = col.data.to_f64();
            for (k, x) in m.iter_mut().zip(&v) {
                *k = *k && x.is_finite() && *x >= *lo && *x <= *hi;
            }
        }
        m
    }
    fn key(&self) -> String {
        self.ranges.iter().map(|(c, a, b)| format!("{c}:{a}:{b}")).collect::<Vec<_>>().join("|")
    }
}

/// Generate (once) a realistic 60-row AI benchmark & model-eval sample CSV database in the
/// settings folder so Data prep and Datasets 3-D work instantaneously offline with zero setup.
#[cfg(test)]
pub(crate) fn ensure_sample_database() -> Result<std::path::PathBuf, String> {
    let dir = crate::settings::dir().join("demos");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let path = dir.join("sample_models_database.csv");
    if path.is_file() && std::fs::metadata(&path).map(|m| m.len() > 200).unwrap_or(false) {
        return Ok(path);
    }
    let mut csv = String::from("model,family,params_b,context_k,mmlu,humaneval,tok_per_sec,vram_gb,split,label\n");
    let rows: [(&str, &str, f32, u32, f32, f32, f32, f32, &str, &str); 20] = [
        ("gemma-3-1b-it", "DeepMind Gemma", 1.0, 32, 41.2, 34.5, 248.0, 0.8, "train", "edge"),
        ("gemma-3-4b-it", "DeepMind Gemma", 4.0, 128, 59.6, 51.2, 142.0, 2.8, "train", "desktop"),
        ("gemma-3-12b-it", "DeepMind Gemma", 12.0, 128, 74.5, 68.1, 64.0, 7.6, "val", "workstation"),
        ("gemma-3-27b-it", "DeepMind Gemma", 27.0, 128, 78.9, 73.4, 31.0, 16.4, "test", "workstation"),
        ("gemma-2-2b-it", "DeepMind Gemma", 2.6, 8, 52.2, 40.2, 185.0, 1.9, "train", "edge"),
        ("gemma-2-9b-it", "DeepMind Gemma", 9.2, 8, 71.3, 62.4, 79.0, 5.8, "train", "desktop"),
        ("qwen2.5-0.5b", "Qwen", 0.5, 32, 47.5, 39.0, 310.0, 0.4, "train", "edge"),
        ("qwen2.5-1.5b", "Qwen", 1.5, 32, 60.9, 55.2, 212.0, 1.1, "train", "edge"),
        ("qwen2.5-3b", "Qwen", 3.1, 32, 65.6, 63.4, 158.0, 2.2, "val", "desktop"),
        ("qwen2.5-7b", "Qwen", 7.6, 128, 74.2, 75.8, 92.0, 4.9, "train", "desktop"),
        ("qwen2.5-14b", "Qwen", 14.7, 128, 79.7, 79.2, 51.0, 9.2, "test", "workstation"),
        ("smollm2-360m", "HuggingFace", 0.36, 8, 34.8, 22.1, 410.0, 0.3, "train", "edge"),
        ("smollm2-1.7b", "HuggingFace", 1.7, 8, 50.4, 38.7, 196.0, 1.2, "val", "edge"),
        ("llama-3.2-1b", "Meta Llama", 1.2, 128, 49.3, 36.1, 226.0, 0.9, "train", "edge"),
        ("llama-3.2-3b", "Meta Llama", 3.2, 128, 63.4, 54.0, 149.0, 2.3, "train", "desktop"),
        ("llama-3.1-8b", "Meta Llama", 8.0, 128, 69.4, 66.2, 86.0, 5.1, "test", "desktop"),
        ("mistral-7b-v0.3", "Mistral", 7.2, 32, 62.5, 58.0, 94.0, 4.6, "train", "desktop"),
        ("phi-3.5-mini", "Microsoft Phi", 3.8, 128, 69.0, 62.8, 134.0, 2.6, "val", "desktop"),
        ("flan-t5-small", "DeepMind T5", 0.08, 1, 30.1, 14.5, 520.0, 0.2, "train", "edge"),
        ("whisper-tiny", "OpenAI Audio", 0.04, 1, 28.0, 0.0, 640.0, 0.15, "test", "edge"),
    ];
    for rep in 0..3 {
        let suffix = ["", "-q4", "-q8"][rep];
        let q_mult = [1.0f32, 1.45, 1.15][rep];
        let m_off = [0.0f32, -1.2, -0.3][rep];
        let v_mult = [1.0f32, 0.55, 0.85][rep];
        for (idx, &(m, fam, p, ctx_k, mmlu, he, tps, vram, split, lbl)) in rows.iter().enumerate() {
            let mmlu_str = if rep == 1 && idx == 7 { String::new() } else { format!("{:.1}", (mmlu + m_off).max(0.0)) };
            csv.push_str(&format!(
                "{m}{suffix},{fam},{p:.2},{ctx_k},{mmlu_str},{:.1},{:.1},{:.2},{split},{lbl}\n",
                (he + m_off).max(0.0),
                tps * q_mult,
                vram * v_mult
            ));
        }
    }
    std::fs::write(&path, csv).map_err(|e| e.to_string())?;
    Ok(path)
}

/// Register the engine's decoders and encoders with the toolkit (pictures / sounds in formats
/// the core does not read itself, embedding near-duplicates). Safe to call more than once.
pub fn register_hooks() {
    use modeldive_core::datatk::media::{set_hooks, Hooks, Img, Sound};
    fn image(p: &Path) -> modeldive_core::Result<Img> {
        let i = modeldive_engine::image::open(p)?;
        Ok(Img { w: i.width, h: i.height, c: 3, px: i.rgb.iter().map(|v| v.round().clamp(0.0, 255.0) as u8).collect() })
    }
    fn audio(p: &Path) -> modeldive_core::Result<Sound> {
        Ok(Sound { rate: modeldive_engine::audio::SAMPLE_RATE, channels: vec![modeldive_engine::audio::load(p)?] })
    }
    fn embed(model: &Path, items: &[String], images: bool) -> modeldive_core::Result<Vec<Vec<f32>>> {
        if images {
            let vit = modeldive_engine::vit::open(model)?;
            items
                .iter()
                .map(|p| {
                    let img = modeldive_engine::image::open(Path::new(p))?;
                    let (_, out) = vit.classify(&img, modeldive_engine::vit::Focus::Class, |_| {})?;
                    Ok(if out.pooled.is_empty() { out.features } else { out.pooled })
                })
                .collect()
        } else {
            let e = modeldive_engine::encoder::open(model)?;
            items.iter().map(|t| e.embed(t)).collect()
        }
    }
    set_hooks(Hooks { image, audio, embed });
}

/// A column whose values look like picture (`images`) or sound file paths.
fn media_column(f: &Frame, images: bool) -> Option<String> {
    let exts: &[&str] = if images { &["png", "jpg", "jpeg", "ppm", "pgm", "bmp", "gif", "webp", "tif", "tiff", "heic"] } else { &["wav", "mp3", "flac", "ogg", "m4a", "aac", "aiff", "caf"] };
    f.cols.iter().find(|c| {
        let t = c.data.to_text();
        let seen: Vec<&String> = t.iter().flatten().take(20).collect();
        !seen.is_empty() && seen.iter().all(|p| p.rsplit('.').next().is_some_and(|e| exts.contains(&e.to_ascii_lowercase().as_str())))
    }).map(|c| c.name.clone())
}

/// The step form: which step, on which column (0: all), with which choice and typed value.
#[derive(Clone, Default)]
struct Form {
    step: usize,
    column: usize,
    pick: usize,
    text: String,
}

struct Loaded {
    path: String,
    frame: Frame,
    /// Rows in the file (when the whole file was read).
    complete: bool,
}

/// What the background streaming profile has found so far.
#[derive(Default)]
struct Live {
    partial: Option<Json>,
}

pub struct DataPrep {
    path: String,
    tab: usize,
    load: Option<Job<Loaded>>,
    hist: Option<History>,
    error: Option<String>,
    notice: Option<String>,
    profile_job: Option<Job<Json>>,
    live: Arc<Mutex<Live>>,
    /// Profile of the data in memory after the recipe (recomputed when the recipe changes).
    current_profile: Option<(usize, usize, Json)>,
    /// Steps to replay once the data is in (snapshots).
    step_text: String,
    form: Form,
    foreseen: Option<(String, Result<String, String>)>,
    faults: Option<((usize, usize), steps::Faults)>,
    /// The cells of the table as shown (by step, steps recorded and rows that fit).
    field: Option<((usize, usize, usize), steps::Field)>,
    /// The picture before "Clean it" was pressed and when: its cells are shown being mended.
    mended: Option<(steps::Field, f64)>,
    /// The page has opened something by itself.
    started: bool,
    chart_ready: bool,
    code: usize,
    check_kind: usize,
    check_ready: bool,
    /// The check whose result is shown (its kind, data and columns).
    check_done: String,
    label_ready: bool,
    label_key: String,
    label_job: Option<Job<Json>>,
    /// Labels that disagree with their neighbours: [{row, label, suggested}].
    labels: Option<Json>,
    chart_kind: usize,
    chart_x: usize,
    chart_y: usize,
    chart_by: usize,
    chart_cache: Option<(String, Json)>,
    run_out: String,
    run_job: Option<Job<Json>>,
    run_report: Option<Json>,
    table: crate::components::table::Table,
    choosing: bool,
    saving: Option<&'static str>,
    autostart: bool,
    brush: Option<Brush>,
    drag: Option<(f32, f32)>,
    sel_cache: Option<(String, Vec<bool>)>,
    sel_table: crate::components::table::Table,
    check_job: Option<Job<Json>>,
    checks: Option<Json>,
    check_split: usize,
    check_target: usize,
    review: std::collections::BTreeMap<usize, String>,
    review_label: usize,
    frame_ms: f32,
}

impl Default for DataPrep {
    fn default() -> Self {
        register_hooks();
        let tab = std::env::var("MODELDIVE_DATATK_TAB").ok().and_then(|t| TAB_KEYS.iter().position(|k| *k == t)).unwrap_or(0);
        let chart_kind = std::env::var("MODELDIVE_DATATK_CHART").ok().and_then(|t| chart::KINDS.iter().position(|k| *k == t)).unwrap_or(0);
        DataPrep {
            path: std::env::var("MODELDIVE_DATATK_FILE").or_else(|_| std::env::var("MODELDIVE_FILE")).unwrap_or_default(),
            tab,
            load: None,
            hist: None,
            error: None,
            notice: None,
            profile_job: None,
            live: Arc::new(Mutex::new(Live::default())),
            current_profile: None,
            step_text: String::new(),
            form: Form::default(),
            foreseen: None,
            faults: None,
            field: None,
            mended: None,
            started: false,
            chart_ready: std::env::var_os("MODELDIVE_DATATK_X").is_some(),
            code: 0,
            check_kind: 0,
            check_ready: false,
            check_done: String::new(),
            label_ready: false,
            label_key: String::new(),
            label_job: None,
            labels: None,
            chart_kind,
            chart_x: 0,
            chart_y: 1,
            chart_by: 0,
            chart_cache: None,
            run_out: String::new(),
            run_job: None,
            run_report: None,
            table: Default::default(),
            choosing: false,
            saving: None,
            brush: None,
            drag: None,
            sel_cache: None,
            sel_table: Default::default(),
            check_job: None,
            checks: None,
            check_split: 0,
            check_target: 0,
            review: Default::default(),
            review_label: usize::MAX,
            frame_ms: 0.0,
            autostart: std::env::var_os("MODELDIVE_AUTOSTART").is_some() || std::env::var_os("MODELDIVE_DATATK_FILE").is_some(),
        }
    }
}

impl DataPrep {
    fn open(&mut self, path: &str) {
        let path = path.trim().to_string();
        if path.is_empty() {
            return;
        }
        self.path = path.clone();
        self.error = None;
        self.hist = None;
        self.current_profile = None;
        self.chart_cache = None;
        self.run_report = None;
        self.notice = None;
        self.started = true;
        self.form = Form::default();
        (self.foreseen, self.faults, self.checks, self.labels, self.brush) = (None, None, None, None, None);
        (self.check_job, self.label_job) = (None, None);
        (self.chart_ready, self.check_ready, self.label_ready) = (false, false, false);
        (self.check_split, self.check_target) = (0, 0);
        self.check_done.clear();
        self.label_key.clear();
        self.review.clear();
        if !Path::new(&path).exists() {
            self.error = Some(trf("There is no file at {}.", &[&path]));
            return;
        }
        let p = path.clone();
        self.load = Some(
            Job::spawn(move |pr| {
                let mut limit_hit = false;
                let f = datatk::frame::read(Path::new(&p), MEMORY_ROWS + 1, &|k, m| {
                    pr.set(k * 0.95, format!("{} {}", tr("Reading"), tr_dyn(m)));
                    !pr.cancelled()
                })
                .map_err(|e| e.to_string())?;
                if f.cols.is_empty() || f.rows() == 0 {
                    let p = Path::new(&p).file_name().map_or(p.clone(), |n| n.to_string_lossy().to_string());
                    return Err(if f.cols.is_empty() { trf("{} is empty: there are no columns and no rows to prepare.", &[&p]) } else { trf("{} has column names ({}) and no rows yet: there is nothing to prepare.", &[&p, &f.cols.iter().map(|c| c.name.as_str()).collect::<Vec<_>>().join(", ")]) });
                }
                let f = if f.rows() > MEMORY_ROWS {
                    limit_hit = true;
                    f.head(MEMORY_ROWS)
                } else {
                    f
                };
                Ok(Loaded { path: p, frame: f, complete: !limit_hit })
            })
            .named(&tr("Reading data")),
        );
        // The whole file, streamed, in the background.
        let live = self.live.clone();
        if let Ok(mut l) = live.lock() {
            l.partial = None;
        }
        let p = path;
        self.profile_job = Some(
            Job::spawn(move |pr| {
                stream::profile(Path::new(&p), 65_536, &|k, _| {
                    pr.set(k, tr("Profiling the whole file"));
                    !pr.cancelled()
                }, &mut |j| {
                    if let Ok(mut l) = live.lock() {
                        l.partial = Some(j.clone());
                    }
                })
                .map_err(|e| e.to_string())
            })
            .named(&tr("Profiling data")),
        );
    }

    fn pump(&mut self) {
        if let Some(j) = &mut self.label_job {
            if let Some(r) = j.done() {
                match r {
                    Ok(q) => self.labels = Some(q.clone()),
                    Err(e) => self.error = Some(e.clone()),
                }
                self.label_job = None;
            }
        }
        if let Some(j) = &mut self.check_job {
            if let Some(r) = j.done() {
                match r {
                    Ok(c) => self.checks = Some(c.clone()),
                    Err(e) => self.error = Some(e.clone()),
                }
                self.check_job = None;
            }
        }
        if let Some(j) = &mut self.load {
            if let Some(r) = j.done() {
                match r {
                    Ok(l) => {
                        let l = Loaded { path: l.path.clone(), frame: l.frame.clone(), complete: l.complete };
                        if !l.complete {
                            self.notice = Some(trf("Working on the first {} rows. The whole file is read for its summary and when the recipe runs.", &[&MEMORY_ROWS]));
                        }
                        self.hist = Some(History::new(l.frame, &l.path));
                    }
                    Err(e) => self.error = Some(e.clone()),
                }
                self.load = None;
            }
        }
        if let Some(j) = &mut self.run_job {
            if let Some(r) = j.done() {
                match r {
                    Ok(rep) => {
                        let rep = rep.clone();
                        let mut rec = crate::results::Record::new("data_recipe", "", &format!("{} → {}", self.path, rep.get("output").and_then(Json::as_str).unwrap_or("")), vec![("rows_in".into(), rep.get("rows_in").and_then(Json::as_f64).unwrap_or(0.0)), ("rows_out".into(), rep.get("rows_out").and_then(Json::as_f64).unwrap_or(0.0)), ("seconds".into(), rep.get("seconds").and_then(Json::as_f64).unwrap_or(0.0))]);
                        rec.detail = obj! {"report" => rep.clone(), "recipe" => self.hist.as_ref().map(|h| h.applied().to_json()).unwrap_or(Json::Null)};
                        crate::results::append(&rec);
                        self.run_report = Some(rep);
                    }
                    Err(e) => self.error = Some(e.clone()),
                }
                self.run_job = None;
            }
        }
    }

    fn whole_profile(&mut self) -> Option<(Json, bool, f32)> {
        if let Some(j) = &mut self.profile_job {
            if let Some(Ok(p)) = j.done() {
                return Some((p.clone(), true, 1.0));
            }
            let k = j.progress.get().0;
            if let Ok(l) = self.live.lock() {
                return l.partial.clone().map(|p| (p, false, k));
            }
        }
        None
    }

    fn profile_now(&mut self) -> Option<&Json> {
        let h = self.hist.as_ref()?;
        let key = (h.cursor, h.recipe.steps.len());
        if self.current_profile.as_ref().map(|c| (c.0, c.1)) != Some(key) {
            let f = h.current();
            // Large frames: profile a 200 000-row prefix interactively (the streamed profile has the rest).
            let p = if f.rows() > 200_000 { let mut p = profile::profile(&f.head(200_000)); p.insert("prefix_rows", 200_000); p } else { profile::profile(f) };
            self.current_profile = Some((key.0, key.1, p));
        }
        self.current_profile.as_ref().map(|c| &c.2)
    }

    fn push_step(&mut self, step: Json) -> Result<Json, String> {
        let h = self.hist.as_mut().ok_or_else(|| tr("Open a dataset first"))?;
        let r = h.push(step).map_err(|e| e.to_string())?;
        self.chart_cache = None;
        Ok(r)
    }

    fn chart_spec(&self) -> Json {
        let names = self.hist.as_ref().map(|h| h.current().names()).unwrap_or_default();
        let pick = |i: usize| names.get(i).cloned().unwrap_or_default();
        let kind = chart::KINDS[self.chart_kind.min(chart::KINDS.len() - 1)];
        let mut s = obj! {"kind" => kind};
        if !names.is_empty() {
            s.insert("x", pick(self.chart_x));
            if matches!(kind, "scatter" | "timeseries" | "box" | "violin") {
                s.insert("y", pick(self.chart_y));
            }
            if matches!(kind, "sankey") {
                // Category columns: the chosen x / y when they are categories, else the first
                // low-cardinality text columns.
                if let Some(h) = &self.hist {
                    let f = h.current();
                    let cat = |n: &str| f.col(n).is_ok_and(|c| !matches!(c.data, datatk::Data::Num(_)) && (0..c.data.len().min(2000)).map(|i| c.data.cell(i).text()).collect::<std::collections::HashSet<_>>().len() <= 40);
                    let mut cols: Vec<String> = [pick(self.chart_x), pick(self.chart_y)].into_iter().filter(|n| cat(n)).collect();
                    for n in &names {
                        if cols.len() >= 2 {
                            break;
                        }
                        if cat(n) && !cols.contains(n) {
                            cols.push(n.clone());
                        }
                    }
                    s.insert("columns", Json::Array(cols.into_iter().map(Json::Str).collect()));
                }
            }
            if self.chart_by > 0 && matches!(kind, "histogram" | "box" | "violin" | "scatter" | "ecdf" | "kde" | "parallel") {
                s.insert("by", pick(self.chart_by - 1));
            }
        }
        if kind == "box" || kind == "violin" {
            s.insert("y", pick(self.chart_y));
        }
        s
    }

    fn chart_data(&mut self) -> Result<Json, String> {
        let spec = self.chart_spec();
        let key = format!("{}#{}#{}", spec.to_compact(), self.hist.as_ref().map(|h| h.cursor).unwrap_or(0), self.brush.as_ref().map(Brush::key).unwrap_or_default());
        if let Some((k, v)) = &self.chart_cache {
            if *k == key {
                return Ok(v.clone());
            }
        }
        let sel = self.selection();
        let h = self.hist.as_ref().ok_or_else(|| tr("Open a dataset first"))?;
        let v = chart::chart_sel(h.current(), &spec, sel.as_deref()).map_err(|e| e.to_string())?;
        self.chart_cache = Some((key, v.clone()));
        Ok(v)
    }

    /// The brushed rows of the current data (cached per recipe position and brush).
    fn selection(&mut self) -> Option<Vec<bool>> {
        let b = self.brush.clone()?;
        let h = self.hist.as_ref()?;
        let key = format!("{}#{}", h.cursor, b.key());
        if self.sel_cache.as_ref().map(|c| &c.0) != Some(&key) {
            self.sel_cache = Some((key, b.mask(h.current())));
        }
        self.sel_cache.as_ref().map(|c| c.1.clone())
    }

    fn set_brush(&mut self, b: Option<Brush>) {
        self.brush = b.filter(|b| !b.ranges.is_empty());
        self.chart_cache = None;
    }

    /// Drift, leakage or schema checks of the current data in the background (live progress).
    fn start_check(&mut self, kind: &str, split: &str, target: &str, group: &str) -> Result<String, String> {
        let h = self.hist.as_ref().ok_or_else(|| tr("Open a dataset first"))?;
        let f = h.current().clone();
        // Rules are read from the cleaned rows and tried on the file as it was opened.
        let original = (h.cursor > 0).then(|| h.input().clone());
        let (kind, split, target, group) = (kind.to_string(), split.to_string(), target.to_string(), group.to_string());
        let k2 = kind.clone();
        self.check_job = Some(
            Job::spawn(move |pr| {
                pr.set(0.05, tr("Checking"));
                let mut out = obj! {"kind" => kind.clone()};
                match kind.as_str() {
                    "schema" => {
                        let schema = datatk::checks::infer_schema(&f);
                        // Columns a step added are not in the file, so their rules are not tried on it.
                        let of = original.as_ref().unwrap_or(&f);
                        let kept: Vec<(String, Json)> = schema.as_object().unwrap_or(&[]).iter().filter(|(k, _)| of.col(k).is_ok()).cloned().collect();
                        let (ok, found) = datatk::checks::validate(of, &Json::Object(kept)).map_err(|e| e.to_string())?;
                        out.insert("original", original.is_some());
                        out.insert("schema", schema);
                        out.insert("invalid_rows", ok.iter().filter(|b| !**b).count());
                        out.insert("violations", found);
                    }
                    "anomalies" => {
                        let cols: Vec<String> = f.cols.iter().filter(|c| matches!(c.data, datatk::Data::Num(_))).map(|c| c.name.clone()).collect();
                        let (x, p) = datatk::checks::matrix(&f, &cols, false).map_err(|e| e.to_string())?;
                        pr.set(0.3, tr("Looking for unusual rows"));
                        let s = datatk::checks::isolation_forest(&x, p, 100, 0);
                        let mut idx: Vec<usize> = (0..s.len()).collect();
                        idx.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
                        out.insert("columns", Json::Array(cols.into_iter().map(Json::Str).collect()));
                        out.insert("anomalies", s.iter().filter(|v| **v > 0.6).count());
                        out.insert("top", Json::Array(idx.iter().take(12).map(|&i| obj! {"row" => i, "score" => s[i], "why" => steps::stands_out(&f, i).map_or(Json::Null, |(c, v, m)| obj! {"column" => c, "value" => v, "middle" => m})}).collect()));
                    }
                    _ => {
                        // No split yet: divide a copy by chance, so repeats and leaks still show.
                        let temporary = split.is_empty() || f.col(&split).is_err();
                        let (f, split) = if temporary {
                            let step = obj! {"op" => "split", "method" => "random", "ratios" => Json::Array(vec![0.8.into(), 0.1.into(), 0.1.into()]), "seed" => 0, "as" => "_part"};
                            let (g, _) = Recipe { source: String::new(), steps: vec![step] }.apply(f, None).map_err(|e| e.to_string())?;
                            (g, "_part".to_string())
                        } else {
                            (f, split)
                        };
                        out.insert("temporary", temporary);
                        let cols: Vec<String> = f.names().into_iter().filter(|c| *c != split).collect();
                        let mut rows = Vec::new();
                        for (i, c) in cols.iter().enumerate() {
                            pr.set(0.1 + 0.7 * i as f32 / cols.len().max(1) as f32, trf("Comparing {}", &[c]));
                            if pr.cancelled() {
                                return Err(tr("Stopped"));
                            }
                            if let Ok(Json::Array(d)) = datatk::checks::drift(&f, &split, std::slice::from_ref(c)) {
                                rows.extend(d);
                            }
                        }
                        out.insert("drift", Json::Array(rows));
                        pr.set(0.9, tr("Looking for shared rows"));
                        out.insert("leakage", datatk::checks::leakage(&f, &split, &[], &group, &target).map_err(|e| e.to_string())?);
                    }
                }
                Ok(out)
            })
            .named(&tr("Checking data")),
        );
        Ok(trf("Checking: {}", &[&k2]))
    }

    fn start_run(&mut self, output: &str) -> Result<String, String> {
        let h = self.hist.as_ref().ok_or_else(|| tr("Open a dataset first"))?;
        let r = h.applied();
        let blocked = stream::blockers(&r);
        let out = if output.trim().is_empty() { default_output(&self.path) } else { output.trim().to_string() };
        let input = self.path.clone();
        if !blocked.is_empty() {
            // Steps that need all rows: run in memory on what is loaded.
            let (f, _) = r.apply(h.input().clone(), Path::new(&input).parent()).map_err(|e| e.to_string())?;
            f.save(Path::new(&out)).map_err(|e| e.to_string())?;
            crate::journal::cleaned(&input, &out, f.rows());
            self.run_report = Some(obj! {"output" => out.clone(), "rows_out" => f.rows(), "in_memory" => true, "steps_needing_memory" => Json::Array(blocked.iter().map(|b| Json::Str(b.1.clone())).collect())});
            return Ok(trf("Wrote {} rows to {} (in memory: the recipe has steps that need every row)", &[&f.rows(), &out]));
        }
        let o = out.clone();
        self.run_job = Some(
            Job::spawn(move |pr| {
                let done = stream::run(&r, Path::new(&input), Path::new(&o), 65_536, &|k, m| {
                    pr.set(k, m.to_string());
                    !pr.cancelled()
                })
                .map_err(|e| e.to_string())?;
                crate::journal::cleaned(&input, &o, done.get("rows_out").and_then(Json::as_i64).unwrap_or(0).max(0) as usize);
                Ok(done)
            })
            .named(&tr("Running the recipe")),
        );
        Ok(trf("Running the recipe over the whole file into {}", &[&out]))
    }
}

fn default_output(input: &str) -> String {
    let p = Path::new(input);
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("data");
    p.with_file_name(format!("{stem}.prepared.csv")).display().to_string()
}

impl View for DataPrep {
    /// The run recorded while it formed, as curves in the headset (6p).
    fn scene(&self, _ctx: &Ctx) -> Option<crate::xr::scene::Scene> {
        crate::recordings::view_scene(self.name())
    }
    fn name(&self) -> &'static str {
        mark("Data prep")
    }
    fn group(&self) -> &'static str {
        mark("Data")
    }
    fn hint(&self) -> &'static str {
        mark("Clean a table before training: see what is wrong with it, mend it step by step, and run the same steps on the whole file")
    }
    fn applies(&self, _kind: ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.load.as_ref().is_some_and(|j| j.result.is_none()) || self.run_job.as_ref().is_some_and(|j| j.result.is_none()) || self.check_job.as_ref().is_some_and(|j| j.result.is_none()) || self.label_job.as_ref().is_some_and(|j| j.result.is_none())
    }
    fn undo_depth(&self) -> usize {
        self.hist.as_ref().map_or(0, |h| h.cursor)
    }
    fn redo_depth(&self) -> usize {
        self.hist.as_ref().map_or(0, |h| h.recipe.steps.len().saturating_sub(h.cursor))
    }
    fn undo_label(&self) -> Option<String> {
        let h = self.hist.as_ref()?;
        let step = h.cursor.checked_sub(1).and_then(|i| h.recipe.steps.get(i))?;
        Some(steps::words(step))
    }
    fn redo_label(&self) -> Option<String> {
        let h = self.hist.as_ref()?;
        let step = h.recipe.steps.get(h.cursor)?;
        Some(steps::words(step))
    }
    fn undo(&mut self, _ctx: &mut Ctx) -> Option<String> {
        let label = self.undo_label();
        if self.hist.as_mut().is_some_and(History::undo) {
            self.chart_cache = None;
            Some(label.unwrap_or_else(|| tr("Undone")))
        } else {
            None
        }
    }
    fn redo(&mut self, _ctx: &mut Ctx) -> Option<String> {
        let label = self.redo_label();
        match self.hist.as_mut().map(History::redo) {
            Some(Ok(true)) => {
                self.chart_cache = None;
                Some(label.unwrap_or_else(|| tr("Redone")))
            }
            Some(Err(e)) => {
                self.notice = Some(e.to_string());
                None
            }
            _ => None,
        }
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
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        self.choosing = false;
        self.open(path);
    }
    fn save_to(&mut self, _ctx: &mut Ctx, path: &str) {
        let what = self.saving.take().unwrap_or("json");
        self.notice = Some(match self.save(what, path) {
            Ok(m) => m,
            Err(e) => e,
        });
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let Some(h) = &self.hist else {
            return "Data prep view. No dataset is open. The user can open a CSV, TSV, JSONL, JSON, Parquet or Arrow file to profile, clean, transform, split and chart it.".into();
        };
        let f = h.current();
        let mut s = format!("Data prep view. File {}: {} rows × {} columns after {} recipe steps (of {} recorded). Columns: {}. ", self.path, f.rows(), f.cols.len(), h.cursor, h.recipe.steps.len(), f.cols.iter().map(|c| format!("{} {}", c.name, c.data.kind())).collect::<Vec<_>>().join(", "));
        s.push_str(&format!("Recipe: {}. ", h.applied().to_json().to_compact()));
        if let Some((k, v)) = &self.chart_cache {
            s.push_str(&format!("Chart {}: {}. ", k, v.to_compact().chars().take(400).collect::<String>()));
        }
        s.push_str(&format!("Steps available: {}.", ops::OPS.iter().chain(ops::ops2_table()).map(|o| o.0).collect::<Vec<_>>().join(", ")));
        s
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let Some(h) = &self.hist else { return obj! {"path" => self.path.clone(), "open" => false, "loading" => self.load.is_some(), "error" => self.error.clone().map_or(Json::Null, Json::Str)} };
        let f = h.current();
        let whole = self.profile_job.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).cloned();
        obj! {
            "path" => self.path.clone(),
            "open" => true,
            "rows" => f.rows(),
            "columns" => Json::Array(f.cols.iter().map(|c| obj! {"name" => c.name.clone(), "type" => c.data.kind()}).collect()),
            "cursor" => h.cursor,
            "recipe" => h.recipe.to_json(),
            "steps_in_words" => Json::Array(h.recipe.steps.iter().map(|s| Json::Str(steps::words(s))).collect()),
            "reports" => Json::Array(h.reports.clone()),
            "faults" => { let b = steps::faults(f); obj! {"empty_cells" => b.empty, "repeated_rows" => b.repeated, "far_values" => Json::Array(b.far.iter().map(|(c, n)| obj! {"column" => c.clone(), "values" => *n}).collect()), "numbers_as_text" => Json::Array(b.as_text.iter().map(|c| Json::Str(c.clone())).collect()), "words_written_differently" => Json::Array(b.mixed.iter().map(|c| Json::Str(c.clone())).collect())} },
            "suggested_steps" => Json::Array(steps::faults(f).mend()),
            "profile" => self.current_profile.as_ref().map_or(Json::Null, |p| p.2.clone()),
            "chart" => self.chart_cache.as_ref().map_or(Json::Null, |c| c.1.clone()),
            "wrong_labels" => self.labels.clone().unwrap_or(Json::Null),
            "error" => self.error.clone().map_or(Json::Null, Json::Str),
            "head" => Json::Array(f.to_rows(10)),
            "whole_file_profile" => whole.unwrap_or(Json::Null),
            "run" => self.run_report.clone().unwrap_or(Json::Null),
            "tab" => TAB_KEYS[self.tab],
            "brush" => self.brush.as_ref().map_or(Json::Null, |b| Json::Array(b.ranges.iter().map(|(c, lo, hi)| obj! {"column" => c.clone(), "lo" => *lo, "hi" => *hi}).collect())),
            "checks" => self.checks.clone().unwrap_or(Json::Null),
            "chart_ms" => self.frame_ms as f64,
        }
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "path, open, rows, columns [{name, type}], cursor, recipe, reports, head, whole_file_profile, run, tab, steps_in_words, faults {empty_cells, repeated_rows, far_values}, suggested_steps, profile, chart, checks, wrong_labels [{row, label, suggested}].");
        vec![
            A::new("open", mark("Open data to prepare"), "Open a CSV/TSV/JSONL/JSON/Parquet/Arrow file: up to 2 million rows in memory for steps, and a streaming profile of the whole file.").path("path", "The data file.").req().long().returns("data", data.clone()),
            A::new("tab", mark("Show a Data prep tab"), "Switch tab: profile, steps, charts, checks, review or recipe.").choice("tab", "The tab.", &TAB_KEYS).req(),
            A::new("profile", mark("Profile the data"), "Types, missing values, distinct values, distributions, top values, correlations, duplicates and class balance of the data after the recipe (or the whole file's streamed profile).").bool("whole_file", "The streamed profile of the whole file instead.").choice("correlation", "Correlation method.", &["pearson", "spearman", "kendall", "cramers_v", "mutual_info"]).read_only().returns("profile", crate::catalog::spec::t("object", "rows, columns, missing_cells, duplicate_rows, column_profiles, correlations, imbalance")),
            A::new("step", mark("Add a recipe step"), "Add a step to the recipe and run it: {op, ...}. Ops: drop_missing, fill_missing, cast, infer_types, outliers, dedup, near_dedup, normalize_text, pii, label_noise, replace, clip, filter, select, drop, rename, sort, derive, group, join, pivot, melt, window, scale, encode, bin, datetime_parts, text_features, chunk_text, split, sample, balance, image, image_quality, image_dedup, audio, audio_quality, audio_features, anomalies, validate, parse_units, relabel, embed_dedup (see ops for parameters).").any("step", "The step object, e.g. {\"op\":\"fill_missing\",\"columns\":[\"age\"],\"strategy\":\"median\"}.").req().returns("data", data.clone()),
            A::new("clean", mark("Clean the table"), "Add the steps the table needs: remove repeated rows, remove values far from the rest, fill empty cells.").returns("data", data.clone()),
            A::new("split", mark("Split the rows"), "Add a step that puts 80% of the rows in train, 10% in val and 10% in test (column split).").returns("data", data.clone()),
            A::new("wrong_labels", mark("Find wrong labels"), "Compare every row's label with its ten most similar rows on a copy; the answer is in wrong_labels, and review applies fixes.").str("label", "The label column.").returns("data", data.clone()),
            A::new("undo", mark("Undo the last step"), "Step back one recipe step (it can be redone).").returns("data", data.clone()),
            A::new("redo", mark("Redo a step"), "Re-apply the next undone step.").returns("data", data.clone()),
            A::new("remove", mark("Remove a step"), "Remove one step (1-based) and replay the rest.").int("index", "Step number, from 1.").req().range(1.0, 1.0e4).returns("data", data.clone()),
            A::new("recipe", mark("Load a recipe"), "Replace the recipe with a saved one (a file or the JSON itself) and replay it on the open data.").path("path", "A .json recipe file.").any("recipe", "The recipe JSON.").returns("data", data.clone()),
            A::new("export", mark("Export the recipe"), "Save the recipe as JSON or a Python / pandas script, or the prepared data as Parquet, Arrow or WebDataset shards.").choice("format", "json, python, parquet, arrow or tar.", &["json", "python", "parquet", "arrow", "tar"]).req().path("path", "Where to save (empty: return the text).").returns("text", crate::catalog::spec::t("string", "The recipe JSON or the script.")),
            A::new("chart", mark("Chart the data"), "Compute and show a chart: histogram, box, violin, scatter, pair, heatmap, timeseries, bar, ecdf, qq, missingness, kde, parallel, sankey; returns its data (with the brushed rows' overlay when a brush is set).").choice("kind", "Chart kind.", chart::KINDS).req().str("x", "Column on x.").str("y", "Column on y.").str("by", "Group / colour column.").returns("chart", crate::catalog::spec::t("object", "The chart's data (bins, quartiles, points…).")),
            A::new("run", mark("Run the recipe on the whole file"), "Stream the whole file through the recipe (fitting passes, then chunk by chunk) into CSV, JSONL, Parquet, Arrow or WebDataset .tar shards; steps that need every row run in memory on the loaded rows.").path("output", "Output .csv, .jsonl, .parquet, .arrow or .tar (default: NAME.prepared.csv beside the input).").long().returns("data", data.clone()),
            A::new("check", mark("Check the data"), "Drift and leakage between splits (PSI, KS, χ², shared rows, target leaks), an inferred schema with every row validated, or isolation-forest anomaly scores; runs in the background and shows on the Checks tab.").choice("kind", "What to check.", &["splits", "schema", "anomalies"]).req().str("split", "The split column (splits).").str("target", "The target column (target leakage).").str("group", "A group column (group leakage).").long(),
            A::new("brush", mark("Select rows by range"), "Linked brushing: select the rows whose column lies in [lo, hi] (added to the current brush); every chart highlights them and the Charts tab lists them. clear removes the brush.").str("column", "The column.").num("lo", "Lowest value.").num("hi", "Highest value.").bool("clear", "Remove the brush.").returns("count", crate::catalog::spec::t("number", "Rows selected.")),
            A::new("review", mark("Fix labels from the review queue"), "Record label fixes (rows flagged by a label_noise step) as one relabel step: fixes [{row, to}], or accept_all to take every suggestion.").any("fixes", "[{row, to}]").bool("accept_all", "Accept every suggested label.").returns("data", data.clone()),
            A::new("ops", mark("List the recipe steps"), "Every step the toolkit has, its family, whether it streams, and its parameters.").read_only().returns("ops", crate::catalog::spec::t("array", "[{op, family, streams, mode, params}]")),
            A::new("read", mark("Read the data prep state"), "The open data, recipe, reports, first rows and the whole-file profile.").read_only().returns("data", data),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        let res: Result<String, String> = match action {
            "open" => {
                let p = s("path")?;
                self.open(&p);
                Ok(trf("Opening {}", &[&p]))
            }
            "tab" => {
                let t = s("tab")?;
                self.tab = TAB_KEYS.iter().position(|k| *k == t)?;
                Ok(format!("Tab {t}"))
            }
            "profile" => {
                let p = if args.get("whole_file").and_then(Json::as_bool).unwrap_or(false) { self.whole_profile().map(|p| p.0) } else { self.profile_now().cloned() };
                match (p, s("correlation"), &self.hist) {
                    (Some(mut p), Some(m), Some(h)) => {
                        p.insert("correlations", profile::correlations(h.current(), &m));
                        Ok(p.to_compact())
                    }
                    (Some(p), _, _) => Ok(p.to_compact()),
                    _ => Err(tr("Open a dataset first")),
                }
            }
            "step" => {
                let st = match args.get("step") {
                    Some(Json::Str(t)) => Json::parse(t).map_err(|e| e.to_string()),
                    Some(j) => Ok(j.clone()),
                    None => Err("step is required".into()),
                };
                st.and_then(|st| {
                    let op = ops::s(&st, "op");
                    self.push_step(st).map(|r| format!("{op}: {}", r.to_compact()))
                })
            }
            "clean" => {
                let all = steps::faults(self.hist.as_ref()?.current()).mend();
                let said = if all.is_empty() { tr("There is nothing to clean.") } else { all.iter().map(steps::words).collect::<Vec<_>>().join("; ") };
                self.push_all(all);
                self.error.take().map_or(Ok(said), Err)
            }
            "split" => self.push_step(obj! {"op" => "split", "method" => "random", "ratios" => Json::Array(vec![0.8.into(), 0.1.into(), 0.1.into()]), "seed" => 0}).map(|r| r.to_compact()),
            "wrong_labels" => {
                self.tab = 4;
                let f = self.hist.as_ref()?.current();
                match s("label").or_else(|| steps::label_of(f)) {
                    Some(l) => {
                        self.review_label = f.names().iter().position(|n| *n == l).unwrap_or(usize::MAX);
                        self.label_ready = true;
                        self.start_labels(&l).map(|_| trf("Checking: {}", &[&l]))
                    }
                    None => Err(tr("Choose a column.")),
                }
            }
            "undo" => Ok(if self.hist.as_mut().is_some_and(History::undo) { self.chart_cache = None; tr("Undone") } else { tr("Nothing to undo") }),
            "redo" => match self.hist.as_mut().map(History::redo) {
                Some(Ok(true)) => {
                    self.chart_cache = None;
                    Ok(tr("Redone"))
                }
                Some(Err(e)) => Err(e.to_string()),
                _ => Ok(tr("Nothing to redo")),
            },
            "remove" => {
                let i = args.get("index").and_then(Json::as_i64).unwrap_or(0) as usize;
                match self.hist.as_mut() {
                    Some(h) if i >= 1 => h.remove(i - 1).map(|_| format!("Removed step {i}")).map_err(|e| e.to_string()),
                    _ => Err(tr("Open a dataset first")),
                }
            }
            "recipe" => {
                let j = match (s("path"), args.get("recipe")) {
                    (Some(p), _) => std::fs::read_to_string(&p).map_err(|e| e.to_string()).and_then(|t| Json::parse(&t).map_err(|e| e.to_string())),
                    (None, Some(Json::Str(t))) => Json::parse(t).map_err(|e| e.to_string()),
                    (None, Some(j)) => Ok(j.clone()),
                    _ => Err("path or recipe is required".into()),
                };
                j.and_then(|j| Recipe::from_json(&j).map_err(|e| e.to_string())).and_then(|r| {
                    let h = self.hist.as_mut().ok_or_else(|| tr("Open a dataset first"))?;
                    let n = r.steps.len();
                    h.replace(r.steps).map_err(|e| e.to_string())?;
                    self.chart_cache = None;
                    Ok(format!("Loaded a recipe of {n} steps"))
                })
            }
            "export" => {
                let to = s("path").unwrap_or_default().to_lowercase();
                // A name that ends in .csv asks for the table, not for the steps.
                let table = s("format").is_none() && [".csv", ".jsonl"].iter().any(|x| to.ends_with(x));
                let by_name = [(".py", "python"), (".parquet", "parquet"), (".arrow", "arrow"), (".tar", "tar")].iter().find(|(x, _)| to.ends_with(x)).map_or("json", |(_, f)| f);
                let fmt = s("format").unwrap_or(by_name.into());
                match s("path").filter(|p| !p.is_empty()) {
                    Some(p) if table => self.start_run(&p),
                    Some(p) => self.save(&fmt, &p),
                    None => self.hist.as_ref().map(|h| if fmt == "python" { h.applied().python() } else { h.applied().to_json().to_pretty() }).ok_or_else(|| tr("Open a dataset first")),
                }
            }
            "chart" => {
                if let Some(k) = s("kind") {
                    self.chart_kind = chart::KINDS.iter().position(|x| *x == k).unwrap_or(0);
                }
                let names = self.hist.as_ref().map(|h| h.current().names()).unwrap_or_default();
                let at = |c: Option<String>| c.and_then(|c| names.iter().position(|n| *n == c));
                if let Some(i) = at(s("x")) {
                    self.chart_x = i;
                }
                if let Some(i) = at(s("y")) {
                    self.chart_y = i;
                }
                self.chart_by = at(s("by")).map_or(0, |i| i + 1);
                self.tab = 2;
                self.chart_ready = true;
                self.chart_data().map(|c| c.to_compact())
            }
            "run" => self.start_run(&s("output").unwrap_or_default()),
            "check" => {
                self.tab = 3;
                let names = self.hist.as_ref().map(|h| h.current().names()).unwrap_or_default();
                let at = |c: &str| names.iter().position(|n| n == c).map_or(0, |i| i + 1);
                let (kind, split, target) = (s("kind").unwrap_or("splits".into()), s("split").unwrap_or("split".into()), s("target").unwrap_or_default());
                self.check_kind = show::CHECKS.iter().position(|c| c.0 == kind).unwrap_or(0);
                (self.check_split, self.check_target, self.check_ready) = (at(&split), at(&target), true);
                let r = self.start_check(&kind, &split, &target, &s("group").unwrap_or_default());
                self.check_done = self.check_key();
                r
            }
            "brush" => {
                if args.get("clear").and_then(Json::as_bool).unwrap_or(false) {
                    self.set_brush(None);
                    Ok(tr("Selection cleared"))
                } else {
                    let c = s("column")?;
                    let lo = args.get("lo").and_then(Json::as_f64).unwrap_or(f64::NEG_INFINITY);
                    let hi = args.get("hi").and_then(Json::as_f64).unwrap_or(f64::INFINITY);
                    let mut b = self.brush.clone().unwrap_or_default();
                    b.ranges.retain(|r| r.0 != c);
                    b.ranges.push((c, lo, hi));
                    self.set_brush(Some(b));
                    let n = self.selection().map_or(0, |m| m.iter().filter(|b| **b).count());
                    Ok(n.to_string())
                }
            }
            "review" => {
                let label = self.hist.as_ref().and_then(|h| h.recipe.steps[..h.cursor].iter().rev().find(|s| ops::s(s, "op") == "label_noise").map(|s| ops::s(s, "label"))).or_else(|| self.labels.as_ref().and_then(|_| self.hist.as_ref()?.current().names().get(self.review_label).cloned())).unwrap_or_default();
                let fixes = if args.get("accept_all").and_then(Json::as_bool).unwrap_or(false) {
                    let q = self.labels.clone().unwrap_or_else(|| self.hist.as_ref().map(|h| datatk::ops2::review_queue(h.current(), &label, usize::MAX)).unwrap_or(Json::Null));
                    Json::Array(q.as_array().unwrap_or(&[]).iter().map(|it| obj! {"row" => it.get("row").cloned().unwrap_or(Json::Null), "to" => it.get("suggested").cloned().unwrap_or(Json::Null)}).collect())
                } else {
                    args.get("fixes").cloned().unwrap_or(Json::Array(Vec::new()))
                };
                if label.is_empty() {
                    Err(tr("Find wrong labels first."))
                } else {
                    self.push_step(obj! {"op" => "relabel", "column" => label, "fixes" => fixes}).map(|r| r.to_compact())
                }
            }
            "ops" => Ok(datatk::ops_help().to_compact()),
            "read" => Ok(String::new()),
            _ => return None,
        };
        Some(match res {
            Ok(m) => m,
            Err(e) => {
                self.error = Some(e.clone());
                format!("Error: {e}")
            }
        })
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump();
        if self.autostart && !self.path.is_empty() && self.load.is_none() && self.hist.is_none() {
            self.autostart = false;
            let p = self.path.clone();
            self.open(&p);
            if let Ok(steps) = std::env::var("MODELDIVE_DATATK_RECIPE") {
                // Snapshots: wait for the data, then replay (below).
                self.step_text = steps;
            }
        }
        if let (Some(h), Ok(_)) = (&self.hist, std::env::var("MODELDIVE_DATATK_RECIPE")) {
            if h.recipe.steps.is_empty() && !self.step_text.is_empty() {
                if let Ok(r) = Json::parse(&self.step_text).map_err(|e| e.to_string()).and_then(|j| Recipe::from_json(&j).map_err(|e| e.to_string())) {
                    if let Some(h) = self.hist.as_mut() {
                        let _ = h.replace(r.steps);
                    }
                }
                self.step_text.clear();
            }
        }
        if let (Ok(b), None, true) = (std::env::var("MODELDIVE_DATATK_BRUSH"), &self.brush, self.hist.is_some()) {
            // Snapshots: "col:lo:hi;col:lo:hi".
            let ranges = b.split(';').filter_map(|r| { let p: Vec<&str> = r.split(':').collect(); Some((p.first()?.to_string(), p.get(1)?.parse().ok()?, p.get(2)?.parse().ok()?)) }).collect();
            self.set_brush(Some(Brush { ranges }));
        }
        if let (Ok(k), true) = (std::env::var("MODELDIVE_DATATK_CHECK"), self.hist.as_ref().is_some_and(|h| h.recipe.steps.len() == h.cursor && self.step_text.is_empty())) {
            // Snapshots: run a check once the data (and recipe) are in.
            if self.checks.is_none() && self.check_job.is_none() {
                let split = if self.hist.as_ref().is_some_and(|h| h.current().col("split").is_ok()) { "split" } else { "" };
                let _ = self.start_check(&k, split, "label", "");
            }
        }
        if std::env::var_os("MODELDIVE_DATATK_WAIT").is_some() {
            while self.check_job.as_mut().is_some_and(|j| j.running()) {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            // Snapshots: let the whole-file profile finish.
            while self.profile_job.as_mut().is_some_and(|j| j.running()) || self.load.as_mut().is_some_and(|j| j.running()) {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            self.pump();
        }
        if !self.started {
            self.started = true;
            // The page opens on the messy practice table, so every tab has something to show.
            if self.path.is_empty() && self.load.is_none() && self.hist.is_none() {
                match crate::practice_data::path("messy.csv") {
                    Ok(p) => self.open(&p.to_string_lossy()),
                    Err(e) => self.error = Some(e.to_string()),
                }
            }
        }
        let r = super::header(ui, r, &tr("Data prep"), &tr("Clean a table before a model learns from it. Every change is a step you can undo, save and run again on another file."));
        super::depth_parts::tall(ui, modeldive_ui::id("dtk-whole"), r, if r.w >= 660.0 { 440.0 } else { 600.0 }, |ui, r| self.draw_body(ui, ctx, r));
    }
}

impl DataPrep {
    fn draw_body(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let mut rest = self.draw_bar(ui, ctx, r);
        if let Some(n) = self.notice.clone() {
            let h = ui.paragraph(ui.at(rest, 0.0, rest.w.min(860.0), rest.y, 18.0), &n, 12.0, Font::Regular, t.muted) + 8.0;
            rest = rest.pad(0.0, h, 0.0, 0.0);
        }
        if let Some(e) = self.error.clone() {
            let h = super::depth_parts::warn(ui, rest, &e);
            rest = rest.pad(0.0, h, 0.0, 0.0);
        }
        if let Some(j) = &self.load {
            let (k, m) = j.progress.get();
            super::depth_parts::working(ui, rest, k, &m);
            ui.state.animating = true;
            return;
        }
        if self.hist.is_none() {
            ui.paragraph(ui.at(rest, 0.0, rest.w.min(700.0), rest.y, 20.0), &tr("Choose a table, or one of the practice tables above."), 13.0, Font::Regular, t.ink2);
            return;
        }
        if self.profile_job.as_mut().is_some_and(|j| j.running()) || self.run_job.as_mut().is_some_and(|j| j.running()) || self.check_job.as_mut().is_some_and(|j| j.running()) {
            ui.state.animating = true;
        }
        match self.tab {
            // The table as a picture where there is room for it; in a small window, its figures.
            0 if rest.w >= 620.0 && rest.h >= 300.0 => self.draw_field(ui, rest),
            0 => self.draw_profile(ui, rest),
            1 => self.draw_steps(ui, ctx, rest),
            2 => self.draw_charts(ui, ctx, rest),
            3 => self.draw_checks(ui, rest),
            4 => self.draw_review(ui, rest),
            _ => self.draw_recipe(ui, ctx, rest),
        }
    }
}

impl DataPrep {
    fn save(&mut self, what: &str, path: &str) -> Result<String, String> {
        let h = self.hist.as_ref().ok_or_else(|| tr("Open a dataset first"))?;
        let r = h.applied();
        if matches!(what, "parquet" | "arrow" | "tar") {
            // The data itself, as it is after the recipe (WebDataset packs path columns' files).
            let f = h.current();
            let files: Vec<String> = [media_column(f, true), media_column(f, false)].into_iter().flatten().collect();
            let written = datatk::export::save(f, Path::new(path), &files, 1000).map_err(|e| e.to_string())?;
            crate::journal::cleaned(&self.path, path, f.rows());
            return Ok(trf("Wrote {} rows to {}", &[&f.rows(), &written.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")]));
        }
        let text = if what == "python" { r.python() } else { r.to_json().to_pretty() };
        std::fs::write(path, text).map_err(|e| e.to_string())?;
        Ok(trf("Saved {}", &[&path]))
    }
}

impl DataPrep {
    /// The chart with linked brushing: drag across a histogram / density (x range), a scatter
    /// (box) or a parallel-coordinates axis (vertical range); the selection highlights in every
    /// chart and fills the table below. Double-click or "Clear" removes it.
    fn draw_chart_stage(&mut self, ui: &mut Ui, ctx: &mut Ctx, stage: Rect) {
        let t = ui.theme.clone();
        let t0 = std::time::Instant::now();
        let sel = self.selection();
        let (bar, stage) = stage.pad(0.0, 6.0, 0.0, 0.0).take_top(26.0);
        let total = self.hist.as_ref().map_or(0, |h| h.current().rows());
        let nsel = sel.as_ref().map(|m| m.iter().filter(|b| **b).count());
        let msg = match (&self.brush, nsel) {
            (Some(b), Some(n)) => trf("{} of {} rows selected ({})", &[&n, &total, &b.ranges.iter().map(|(c, lo, hi)| format!("{c} {} – {}", draw::short(*lo), draw::short(*hi))).collect::<Vec<_>>().join(", ")]),
            _ => tr("Drag across the chart to choose rows; every chart then shows them"),
        };
        let (clear_r, msg_r) = bar.take_right(90.0);
        ui.label(msg_r, &msg, 12.0, Font::Regular, if self.brush.is_some() { t.ink } else { t.muted });
        if self.brush.is_some() && act::button(ui, "brush", clear_r.pad(0.0, 0.0, 0.0, 2.0), &tr("Clear"), ButtonKind::Ghost) {
            self.set_brush(None);
        }
        let (chart_r, table_r) = if self.brush.is_some() { stage.take_top(stage.h * 0.64) } else { (stage, Rect::new(stage.x, stage.bottom(), stage.w, 0.0)) };
        let plot = match self.chart_data() {
            Ok(c) => draw::chart(ui, chart_r.pad(0.0, 4.0, 0.0, 0.0), &c),
            Err(e) => {
                crate::components::error(ui, chart_r, &e);
                None
            }
        };
        // Brushing.
        if let Some(p) = &plot {
            let (mx, my) = ui.input.mouse;
            let inside = p.rect.inset(-6.0).contains(mx, my) && ui.hover(p.rect.inset(-6.0));
            if inside && ui.input.double {
                self.set_brush(None);
            } else if inside && ui.input.pressed {
                self.drag = Some((mx, my));
            }
            if let Some((x0, y0)) = self.drag {
                let r = Rect::new(x0.min(mx), y0.min(my), (mx - x0).abs(), (my - y0).abs());
                let shown = if !p.axes.is_empty() { Rect::new(x0 - 10.0, r.y, 20.0, r.h) } else if p.ycol.is_some() { r } else { Rect::new(r.x, p.rect.y, r.w, p.rect.h) };
                ui.canvas.fill_rect(shown, t.series_strong.with_alpha(0.14));
                ui.canvas.stroke_round_rect(shown, 2.0, 1.0, t.series_strong);
                ui.state.animating = true;
                if !ui.input.down || ui.input.released {
                    self.drag = None;
                    if r.w > 3.0 || r.h > 3.0 {
                        let mut b = Brush::default();
                        if !p.axes.is_empty() {
                            if let Some((_, c, lo, hi)) = p.axes.iter().min_by(|a, b| (a.0 - x0).abs().total_cmp(&(b.0 - x0).abs())) {
                                let u = |py: f32| ((p.rect.bottom() - py) / p.rect.h.max(1.0)).clamp(0.0, 1.0) as f64;
                                let (a, z) = (u(r.bottom()), u(r.y));
                                b.ranges.push((c.clone(), lo + a * (hi - lo), lo + z * (hi - lo)));
                            }
                        } else {
                            let (a, z) = (p.data_x(r.x), p.data_x(r.right()));
                            b.ranges.push((p.xcol.clone(), a.min(z), a.max(z)));
                            if let Some(yc) = &p.ycol {
                                let (a, z) = (p.data_y(r.bottom()), p.data_y(r.y));
                                b.ranges.push((yc.clone(), a.min(z), a.max(z)));
                            }
                        }
                        // A new brush on another column narrows the old one (linked charts).
                        if let Some(old) = &self.brush {
                            for o in &old.ranges {
                                if !b.ranges.iter().any(|n| n.0 == o.0) {
                                    b.ranges.push(o.clone());
                                }
                            }
                        }
                        self.set_brush(Some(b));
                    }
                }
            }
            if inside {
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
        } else {
            self.drag = None;
        }
        // The linked table: the selected rows.
        if let (Some(m), true) = (self.selection(), table_r.h > 40.0) {
            let Some(h) = &self.hist else { return };
            let f = h.current();
            let idx: Vec<usize> = (0..f.rows()).filter(|&i| m[i]).take(5000).collect();
            use crate::components::table::{Column, Value};
            let shown = f.cols.len().min(10);
            let cols: Vec<Column> = std::iter::once(Column::named("#", 0.5)).chain(f.cols.iter().take(shown).map(|c| Column::named(&c.name, 1.0))).collect();
            let cell = |r: usize, c: usize| -> Value {
                let i = idx[r];
                if c == 0 {
                    return Value::Num(i as f64, i.to_string());
                }
                match f.cols[c - 1].data.cell(i) {
                    modeldive_core::datatk::frame::Cell::Num(v) => Value::Num(v, modeldive_core::datatk::frame::fmt_num((v * 1e6).round() / 1e6)),
                    modeldive_core::datatk::frame::Cell::Null if matches!(f.cols[c - 1].data, datatk::Data::Num(_)) => Value::Num(f64::NAN, tr("empty")),
                    modeldive_core::datatk::frame::Cell::Null => Value::Text(tr("empty")),
                    other => Value::Text(other.text().chars().take(60).collect()),
                }
            };
            self.sel_table.draw(ui, ctx, "dtk-sel", table_r.pad(0.0, 8.0, 0.0, 0.0), &cols, idx.len(), 24.0, &cell, None);
        }
        self.frame_ms = t0.elapsed().as_secs_f32() * 1000.0;
    }
}

/// Seconds the cells take to be mended after "Clean it".
const MEND_SECS: f64 = 1.6;

impl DataPrep {
    /// The table itself as the page: one row of cells for every record and one column for every
    /// field, the empty, repeated, far-off and mixed cells in colour; a chip for every kind of
    /// fault lights its cells when pointed at; the column cards stand over their columns. A large
    /// table shows an even sample of its rows and says so. "Clean it" plays the cells being mended.
    fn draw_field(&mut self, ui: &mut Ui, r: Rect) {
        use crate::components::stagecraft as sc;
        let t = ui.theme.clone();
        let now = ui.input.time;
        let whole = self.whole_profile();
        let p = self.profile_now().cloned().unwrap_or(Json::Null);
        let bad = self.found();
        let Some(h) = &self.hist else { return };
        let f = h.current();
        let (steps_done, nrows, ncols) = (h.cursor, f.rows(), f.cols.len());
        let names = f.names();
        // The links between columns stand beside the field in a wide window.
        let side = if r.w >= 1000.0 { 250.0 } else { 0.0 };
        let cards = ncols > 0 && (r.w - side) / ncols as f32 >= 118.0 && r.h >= 470.0;
        let top = 38.0 + if cards { 132.0 } else { 24.0 };
        let room = Rect::new(r.x, r.y + top, r.w - side, (r.h - top - 2.0).max(40.0));
        // As many rows as the height shows at four points each.
        let most = ((room.h - 16.0) / 4.0).floor().max(8.0) as usize;
        let key = (h.cursor, h.recipe.steps.len(), most);
        if self.field.as_ref().map(|x| x.0) != Some(key) {
            let fresh = steps::field(f, most);
            self.field = Some((key, fresh));
        }
        let field = self.field.as_ref().map(|x| x.1.clone()).unwrap_or_default();
        // The chips: the size of the table, then a chip for each kind of fault with its count.
        let colour = |m: u8| match m {
            steps::EMPTY => t.warning,
            steps::REPEATED => t.palette[4 % t.palette.len()],
            steps::FAR => t.critical,
            steps::WORD => t.palette[1],
            steps::WAYS => t.palette[3 % t.palette.len()],
            _ => t.inset,
        };
        let cut = |s: String| s.trim_end_matches(['.', '。']).to_string();
        let mut chips: Vec<(String, u8, String)> = vec![(cut(trf("{} rows and {} columns.", &[&nrows, &ncols])), steps::FINE, bad.sentence(nrows, ncols))];
        if bad.repeated > 0 {
            chips.push((cut(trf("Repeated rows: {}.", &[&bad.repeated])), steps::REPEATED, String::new()));
        }
        if bad.empty > 0 {
            chips.push((cut(trf("Empty cells: {}.", &[&bad.empty])), steps::EMPTY, String::new()));
        }
        if !bad.far.is_empty() {
            let all = bad.far.iter().map(|x| x.0.as_str()).collect::<Vec<_>>().join(", ");
            let whole = cut(trf("Numbers far from the rest: {} (in {}).", &[&bad.far.iter().map(|x| x.1).sum::<usize>(), &all]));
            chips.push((whole.split(" (").next().unwrap_or(&whole).to_string(), steps::FAR, whole));
        }
        if !bad.as_text.is_empty() {
            let whole = cut(trf("Numbers mixed with words: {}.", &[&bad.as_text.join(", ")]));
            chips.push((whole.clone(), steps::WORD, whole));
        }
        if !bad.mixed.is_empty() {
            let whole = cut(trf("One word written in several ways: {}.", &[&bad.mixed.join(", ")]));
            chips.push((whole.clone(), steps::WAYS, whole));
        }
        if field.rows.len() < field.total {
            chips.push((trf("{} of {} rows shown", &[&field.rows.len(), &field.total]), steps::FINE, String::new()));
        }
        if let Some((w, true, _)) = &whole {
            let rows_of = |j: &Json, k: &str| j.get(k).and_then(Json::as_f64).unwrap_or(0.0);
            if steps_done > 0 || rows_of(w, "rows") > rows_of(&p, "rows") {
                chips[0].2 = format!("{}\n{}", chips[0].2, trf("The file itself has {} rows, {} of them repeated. The steps have not changed it.", &[&draw::short(rows_of(w, "rows")), &draw::short(rows_of(w, "duplicate_rows"))]));
            }
        }
        if let Some(im) = p.get("imbalance").filter(|x| !x.is_null()) {
            let ratio = im.get("ratio").and_then(Json::as_f64).unwrap_or(0.0);
            if ratio >= 3.0 {
                let col = im.get("column").and_then(Json::as_str).unwrap_or("");
                chips.push((format!("⚠ {col} ×{}", draw::short(ratio)), steps::FINE, trf("In {}, the most common value appears {} times as often as the rarest. A model may learn to say the common one always.", &[&col, &draw::short(ratio)])));
            }
        }
        let c = p.get("correlations").cloned().unwrap_or(Json::Null);
        if side == 0.0 {
            let pairs: Vec<String> = draw::strongest(&c).iter().take(8).map(|(a, b, v)| format!("{a} × {b}  {v:.2}")).collect();
            if !pairs.is_empty() {
                chips.push((tr("Columns that move together"), steps::FINE, pairs.join("\n")));
            }
        }
        // The button that mends, at the row's end.
        let mend = bad.mend();
        let label = tr("Clean it");
        let bw = if mend.is_empty() { 0.0 } else { ui.button_width(&label) + 10.0 };
        if !mend.is_empty() {
            let b = ui.at(r, r.w - bw + 10.0, bw - 10.0, r.y, 30.0);
            ui.tooltip(b, mend.iter().map(steps::words).collect::<Vec<_>>().join("\n"));
            if act::button(ui, "clean", b, &label, ButtonKind::Primary) {
                // The picture as it was is kept, to show its cells being mended.
                self.mended = Some((field.clone(), now));
                self.push_all(mend);
            }
        }
        let mut lit = steps::FINE;
        let mut x = 0.0;
        for (text, kind, tip) in &chips {
            let w = sc::chip_width(ui, text).min(r.w - bw);
            if x + w > r.w - bw {
                break;
            }
            let b = ui.at(r, x, w, r.y + 3.0, 24.0);
            sc::chip(ui, b, text, (*kind != steps::FINE).then(|| colour(*kind)));
            if ui.hover(b) {
                lit = *kind;
                if !tip.is_empty() {
                    ui.tooltip(b, tip.clone());
                }
            }
            x += w + 6.0;
        }
        if side > 0.0 {
            draw::links(ui, ui.at(r, r.w - side + 16.0, side - 16.0, r.y + 40.0, 400.0), &c);
        }
        // The cards (or only the names) over their columns.
        let cw = room.w / ncols.max(1) as f32;
        let profiles = p.get("column_profiles").and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default();
        for (i, name) in names.iter().enumerate() {
            let head = ui.at(room, i as f32 * cw, cw - if cards { 6.0 } else { 2.0 }, r.y + 38.0, top - 44.0);
            match profiles.get(i).filter(|_| cards) {
                Some(c) => draw::column_card(ui, head, c, i),
                None => {
                    ui.label(head, name, 11.0, Font::Medium, t.ink2);
                    ui.tooltip(head, name.clone());
                }
            }
        }
        // While the mending plays, the picture is the one from before it.
        let mut k = 1.0f32;
        if let Some((_, at)) = &self.mended {
            k = if now > 0.0 { ((now - at) / MEND_SECS).clamp(0.0, 1.0) as f32 } else { 1.0 };
            if k >= 1.0 {
                self.mended = None;
            } else {
                ui.state.animating = true;
            }
        }
        let shown = self.mended.as_ref().map_or(&field, |m| &m.0);
        let n = shown.rows.len().max(1);
        let ch = ((room.h - 4.0) / n as f32).clamp(1.0, 26.0);
        let gap = if ch >= 6.0 { 1.5 } else if ch >= 3.0 { 0.5 } else { 0.0 };
        let words = ch >= 17.0 && cw >= 60.0;
        let scw = cw / shown.cols.max(1) as f32 * ncols.max(1) as f32;
        let mut tip = None;
        for row in 0..shown.rows.len() {
            // The mending passes down the table.
            let done = if self.mended.is_some() { ((k * 1.4 - row as f32 / n as f32) * 3.0).clamp(0.0, 1.0) } else { 0.0 };
            for col in 0..shown.cols {
                let m = shown.mark(row, col);
                let mut cell = ui.at(room, col as f32 * scw, scw - if cards { 6.0 } else { 2.0 }, room.y + row as f32 * ch, (ch - gap).max(1.0));
                let mut fill = if m == steps::FINE { t.inset } else { colour(m) };
                if m != steps::FINE {
                    if lit != steps::FINE && lit != m {
                        fill = t.inset.mix(fill, 0.25);
                    }
                    // A repeated row closes up; the other faults turn good.
                    if m == steps::REPEATED {
                        cell.h *= 1.0 - done;
                        fill = fill.with_alpha(1.0 - done);
                    } else {
                        fill = fill.mix(t.good, done);
                    }
                } else if lit != steps::FINE {
                    fill = fill.with_alpha(0.5);
                }
                if cell.h < 0.4 {
                    continue;
                }
                if ch >= 8.0 {
                    ui.canvas.fill_round_rect(cell, 2.5, fill);
                } else {
                    ui.canvas.fill_rect(cell, fill);
                }
                if words && done == 0.0 {
                    let text = shown.text.get(row * shown.cols + col).map(String::as_str).unwrap_or("");
                    ui.label(Rect::new(cell.x + 6.0, cell.y, cell.w - 10.0, cell.h), text, 11.0, Font::Mono, if m == steps::FINE { t.ink2 } else { t.on_accent });
                }
                if tip.is_none() && ui.hover(Rect::new(cell.x, cell.y, cell.w, ch)) {
                    let text = shown.text.get(row * shown.cols + col).cloned().unwrap_or_default();
                    let place = format!("{} · {}", names.get(col).cloned().unwrap_or_default(), crate::lang::digits(&(shown.rows[row] + 1).to_string()));
                    tip = Some((Rect::new(cell.x, cell.y, cell.w, ch), if text.is_empty() { place } else { format!("{place}\n{text}") }));
                }
            }
        }
        if let Some((at, text)) = tip {
            ui.canvas.stroke_round_rect(at, 2.5, 1.2, t.ink);
            ui.tooltip(at, text);
        }
    }
}


/// For other views and tests: the recipe JSON of a list of steps.
pub fn recipe_of(steps: Vec<Json>) -> Json {
    recipe::Recipe { source: String::new(), steps }.to_json()
}
