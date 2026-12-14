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
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

use super::datatk_draw as draw;
use super::View;
use crate::components::act;
use crate::components::motion_previews::{self, PreviewKind};
use crate::jobs::Job;
use crate::lang::{mark, tr, tr_dyn, tr_s, trf};
use crate::{Ctx, ModelKind};

/// Rows kept in memory for interactive steps (the whole file streams for profiles and runs).
pub const MEMORY_ROWS: usize = 2_000_000;

pub const TABS: [&str; 6] = [mark("Profile"), mark("Clean & transform"), mark("Charts"), mark("Checks"), mark("Review labels"), mark("Recipe")];
const TAB_KEYS: [&str; 6] = ["profile", "steps", "charts", "checks", "review", "recipe"];

/// Quick steps offered as buttons (each opens its JSON in the step box to adjust).
pub const QUICK: [(&str, &str); 18] = [
    (mark("Infer types"), r#"{"op":"infer_types"}"#),
    (mark("Fill missing (median)"), r#"{"op":"fill_missing","strategy":"median"}"#),
    (mark("Drop rows with missing"), r#"{"op":"drop_missing"}"#),
    (mark("Remove duplicates"), r#"{"op":"dedup"}"#),
    (mark("Remove outliers (IQR)"), r#"{"op":"outliers","method":"iqr","action":"remove"}"#),
    (mark("Normalise text"), r#"{"op":"normalize_text"}"#),
    (mark("Redact PII"), r#"{"op":"pii","action":"redact"}"#),
    (mark("Standardise numbers"), r#"{"op":"scale","method":"standard"}"#),
    (mark("One-hot encode"), r#"{"op":"encode","method":"onehot","columns":[]}"#),
    (mark("Train / validation / test split"), r#"{"op":"split","method":"random","ratios":[0.8,0.1,0.1]}"#),
    (mark("Filter rows"), r#"{"op":"filter","expr":""}"#),
    (mark("Group and aggregate"), r#"{"op":"group","by":[],"aggs":[{"column":"","fn":"mean"}]}"#),
    (mark("Fill missing (iterative)"), r#"{"op":"fill_missing","strategy":"iterative"}"#),
    (mark("Flag anomalies"), r#"{"op":"anomalies","method":"isolation_forest","action":"flag"}"#),
    (mark("Validate schema"), r#"{"op":"validate","action":"flag"}"#),
    (mark("Find label issues"), r#"{"op":"label_noise","label":"","action":"flag"}"#),
    (mark("Picture quality"), r#"{"op":"image_quality","column":""}"#),
    (mark("Sound quality"), r#"{"op":"audio_quality","column":""}"#),
];

pub const CHARTS: [&str; 14] = [mark("Histogram"), mark("Box"), mark("Violin"), mark("Scatter"), mark("Pairs"), mark("Correlation"), mark("Time series"), mark("Bar"), mark("ECDF"), mark("QQ"), mark("Missing values"), mark("Density"), mark("Parallel"), mark("Sankey")];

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
    step_text: String,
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
            review_label: 0,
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
        let p = path.clone();
        self.load = Some(
            Job::spawn(move |pr| {
                let mut limit_hit = false;
                let f = datatk::frame::read(Path::new(&p), MEMORY_ROWS + 1, &|k, m| {
                    pr.set(k * 0.95, format!("{} {}", tr("Reading"), tr_dyn(m)));
                    !pr.cancelled()
                })
                .map_err(|e| e.to_string())?;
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
                            self.notice = Some(trf("Working on the first {} rows in memory; profiles and recipe runs cover the whole file.", &[&MEMORY_ROWS]));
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
        let (kind, split, target, group) = (kind.to_string(), split.to_string(), target.to_string(), group.to_string());
        let k2 = kind.clone();
        self.check_job = Some(
            Job::spawn(move |pr| {
                pr.set(0.05, tr("Checking"));
                let mut out = obj! {"kind" => kind.clone()};
                match kind.as_str() {
                    "schema" => {
                        let schema = datatk::checks::infer_schema(&f);
                        let (ok, found) = datatk::checks::validate(&f, &schema).map_err(|e| e.to_string())?;
                        out.insert("schema", schema);
                        out.insert("invalid_rows", ok.iter().filter(|b| !**b).count());
                        out.insert("violations", found);
                    }
                    "anomalies" => {
                        let cols: Vec<String> = f.cols.iter().filter(|c| matches!(c.data, datatk::Data::Num(_))).map(|c| c.name.clone()).collect();
                        let (x, p) = datatk::checks::matrix(&f, &cols, false).map_err(|e| e.to_string())?;
                        pr.set(0.3, tr("Isolation forest"));
                        let s = datatk::checks::isolation_forest(&x, p, 100, 0);
                        let mut idx: Vec<usize> = (0..s.len()).collect();
                        idx.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
                        out.insert("columns", Json::Array(cols.into_iter().map(Json::Str).collect()));
                        out.insert("anomalies", s.iter().filter(|v| **v > 0.6).count());
                        out.insert("top", Json::Array(idx.iter().take(12).map(|&i| obj! {"row" => i, "score" => s[i]}).collect()));
                    }
                    _ => {
                        if split.is_empty() {
                            return Err(tr("Choose the split column (add a split step first)"));
                        }
                        let cols: Vec<String> = f.names().into_iter().filter(|c| *c != split).collect();
                        let mut rows = Vec::new();
                        for (i, c) in cols.iter().enumerate() {
                            pr.set(0.1 + 0.7 * i as f32 / cols.len().max(1) as f32, trf("Drift of {}", &[c]));
                            if pr.cancelled() {
                                return Err(tr("Stopped"));
                            }
                            if let Ok(Json::Array(d)) = datatk::checks::drift(&f, &split, std::slice::from_ref(c)) {
                                rows.extend(d);
                            }
                        }
                        out.insert("drift", Json::Array(rows));
                        pr.set(0.9, tr("Leakage"));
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
            self.run_report = Some(obj! {"output" => out.clone(), "rows_out" => f.rows(), "in_memory" => true, "steps_needing_memory" => Json::Array(blocked.iter().map(|b| Json::Str(b.1.clone())).collect())});
            return Ok(trf("Wrote {} rows to {} (in memory: the recipe has steps that need every row)", &[&f.rows(), &out]));
        }
        let o = out.clone();
        self.run_job = Some(
            Job::spawn(move |pr| {
                stream::run(&r, Path::new(&input), Path::new(&o), 65_536, &|k, m| {
                    pr.set(k, m.to_string());
                    !pr.cancelled()
                })
                .map_err(|e| e.to_string())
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
        mark("Profile, clean, transform, split and chart a dataset; every step is a recipe you can undo, export as pandas and run over files larger than memory")
    }
    fn applies(&self, _kind: ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.load.as_ref().is_some_and(|j| j.result.is_none()) || self.run_job.as_ref().is_some_and(|j| j.result.is_none()) || self.check_job.as_ref().is_some_and(|j| j.result.is_none())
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
        let op = ops::s(step, "op");
        Some(if op.is_empty() { tr("Data Prep step") } else { format!("{}: {op}", tr("Data Prep")) })
    }
    fn redo_label(&self) -> Option<String> {
        let h = self.hist.as_ref()?;
        let step = h.recipe.steps.get(h.cursor)?;
        let op = ops::s(step, "op");
        Some(if op.is_empty() { tr("Data Prep step") } else { format!("{}: {op}", tr("Data Prep")) })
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
        let Some(h) = &self.hist else { return obj! {"path" => self.path.clone(), "open" => false, "loading" => self.load.is_some()} };
        let f = h.current();
        let whole = self.profile_job.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).cloned();
        obj! {
            "path" => self.path.clone(),
            "open" => true,
            "rows" => f.rows(),
            "columns" => Json::Array(f.cols.iter().map(|c| obj! {"name" => c.name.clone(), "type" => c.data.kind()}).collect()),
            "cursor" => h.cursor,
            "recipe" => h.recipe.to_json(),
            "reports" => Json::Array(h.reports.clone()),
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
        let data = crate::catalog::spec::t("object", "path, open, rows, columns [{name, type}], cursor, recipe, reports, head, whole_file_profile, run, tab.");
        vec![
            A::new("open", mark("Open data to prepare"), "Open a CSV/TSV/JSONL/JSON/Parquet/Arrow file: up to 2 million rows in memory for steps, and a streaming profile of the whole file.").path("path", "The data file.").req().long().returns("data", data.clone()),
            A::new("tab", mark("Show a Data prep tab"), "Switch tab: profile, steps, charts, checks, review or recipe.").choice("tab", "The tab.", &TAB_KEYS).req(),
            A::new("profile", mark("Profile the data"), "Types, missing values, distinct values, distributions, top values, correlations, duplicates and class balance of the data after the recipe (or the whole file's streamed profile).").bool("whole_file", "The streamed profile of the whole file instead.").choice("correlation", "Correlation method.", &["pearson", "spearman", "kendall", "cramers_v", "mutual_info"]).read_only().returns("profile", crate::catalog::spec::t("object", "rows, columns, missing_cells, duplicate_rows, column_profiles, correlations, imbalance")),
            A::new("step", mark("Add a recipe step"), "Add a step to the recipe and run it: {op, ...}. Ops: drop_missing, fill_missing, cast, infer_types, outliers, dedup, near_dedup, normalize_text, pii, label_noise, replace, clip, filter, select, drop, rename, sort, derive, group, join, pivot, melt, window, scale, encode, bin, datetime_parts, text_features, chunk_text, split, sample, balance, image, image_quality, image_dedup, audio, audio_quality, audio_features, anomalies, validate, parse_units, relabel, embed_dedup (see ops for parameters).").any("step", "The step object, e.g. {\"op\":\"fill_missing\",\"columns\":[\"age\"],\"strategy\":\"median\"}.").req().returns("data", data.clone()),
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
                let fmt = s("format").unwrap_or("json".into());
                match s("path").filter(|p| !p.is_empty()) {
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
                self.chart_data().map(|c| c.to_compact())
            }
            "run" => self.start_run(&s("output").unwrap_or_default()),
            "check" => {
                self.tab = 3;
                self.start_check(&s("kind").unwrap_or("splits".into()), &s("split").unwrap_or("split".into()), &s("target").unwrap_or_default(), &s("group").unwrap_or_default())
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
                let label = self.hist.as_ref().and_then(|h| h.recipe.steps[..h.cursor].iter().rev().find(|s| ops::s(s, "op") == "label_noise").map(|s| ops::s(s, "label"))).unwrap_or_default();
                let fixes = if args.get("accept_all").and_then(Json::as_bool).unwrap_or(false) {
                    let q = self.hist.as_ref().map(|h| datatk::ops2::review_queue(h.current(), &label, usize::MAX)).unwrap_or(Json::Null);
                    Json::Array(q.as_array().unwrap_or(&[]).iter().map(|it| obj! {"row" => it.get("row").cloned().unwrap_or(Json::Null), "to" => it.get("suggested").cloned().unwrap_or(Json::Null)}).collect())
                } else {
                    args.get("fixes").cloned().unwrap_or(Json::Array(Vec::new()))
                };
                if label.is_empty() {
                    Err(tr("Add a label_noise step first"))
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
        let t = ui.theme.clone();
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
        let body = super::header(ui, r, &tr("Data prep"), &tr("Profile, clean, transform and chart data. Every step goes into a recipe you can undo, save, export as a pandas script and run over the whole file, however large."));
        // Framed Source Bar.
        let (bar_wrap, rest) = body.take_top(50.0);
        let bar_card = Rect::new(bar_wrap.x, bar_wrap.y, bar_wrap.w, 44.0);
        ui.canvas.fill_round_rect(bar_card, 10.0, t.surface);
        ui.canvas.stroke_round_rect(bar_card, 10.0, 1.0, t.border);
        let bar = bar_card.pad(10.0, 7.0, 10.0, 7.0);
        let l_choose = tr("Choose…");
        let l_undo = tr("Undo");
        let l_redo = tr("Redo");
        let w0 = super::button_width(ui, &l_choose, 92.0);
        let w1 = super::button_width(ui, &l_undo, 74.0);
        let w2 = super::button_width(ui, &l_redo, 74.0);
        let btn_total = (w0 + w1 + w2 + 12.0).min((bar.w * 0.55).max(260.0));
        let (buttons, field) = bar.take_right(btn_total);
        if act::text_field(ui, "open", id("dtk-path"), field.pad(0.0, 0.0, 8.0, 0.0), &mut self.path, &tr("data.csv, train.parquet, rows.jsonl…")) {
            let p = self.path.clone();
            self.open(&p);
        }
        let s = (buttons.w - 12.0) / (w0 + w1 + w2).max(1.0);
        let bw0 = w0 * s;
        let bw1 = w1 * s;
        let bw2 = (buttons.w - 12.0 - bw0 - bw1).max(0.0);
        let b0 = Rect::new(buttons.x, buttons.y, bw0, buttons.h);
        let b1 = Rect::new(buttons.x + bw0 + 6.0, buttons.y, bw1, buttons.h);
        let b2 = Rect::new(buttons.x + bw0 + bw1 + 12.0, buttons.y, bw2, buttons.h);
        if act::button(ui, "open", b0, &l_choose, ButtonKind::Normal) {
            self.choosing = true;
            modeldive_ui::request_open(false);
        }
        let can_undo = self.hist.as_ref().is_some_and(|h| h.cursor > 0);
        let can_redo = self.hist.as_ref().is_some_and(|h| h.cursor < h.recipe.steps.len());
        if act::button_enabled(ui, "undo", b1, &l_undo, ButtonKind::Normal, can_undo) {
            self.act(ctx, "undo", &Json::Null);
        }
        if act::button_enabled(ui, "redo", b2, &l_redo, ButtonKind::Normal, can_redo) {
            self.act(ctx, "redo", &Json::Null);
        }

        // Single-line icon mode switcher bar (`hstrip` — crisp icons, never wraps!).
        let (tabs_r, rest) = rest.take_top(42.0);
        let labels: Vec<String> = TABS.iter().map(|x| tr(x)).collect();
        let tab_ws: Vec<f32> = labels.iter().map(|l| ui.text_width(l, 12.0, Font::Bold) + 42.0).collect();
        let tab_tot: f32 = tab_ws.iter().sum::<f32>() + (TABS.len() - 1) as f32 * 8.0;
        modeldive_ui::audit::bind("tab");
        crate::components::hstrip(ui, id("dtk-mode-tabs"), Rect::new(tabs_r.x, tabs_r.y + 2.0, tabs_r.w, 34.0), tab_tot, t.page, |ui, sr, sx| {
            let mut ox = 0.0f32;
            for (i, (lbl, &w)) in labels.iter().zip(&tab_ws).enumerate() {
                let tr_r = ui.at(sr, ox - sx, w, sr.y + 1.0, 32.0);
                let active = self.tab == i;
                let hov = ui.hover(tr_r);
                ui.canvas.fill_round_rect(tr_r, 8.0, if active { t.series.with_alpha(if t.dark { 0.22 } else { 0.11 }) } else if hov { t.wash } else { t.surface });
                ui.canvas.stroke_round_rect(tr_r, 8.0, 1.0, if active { t.series.with_alpha(0.55) } else { t.border });
                if hov {
                    ui.set_cursor(Cursor::Hand);
                }
                let col = if active { t.series_strong } else if hov { t.ink } else { t.ink2 };
                let ic = ui.at(tr_r, 10.0, 14.0, tr_r.y + 9.0, 14.0);
                let cx = ic.x + 7.0;
                let cy = ic.y + 7.0;
                match i {
                    0 => {
                        // Profile / table
                        ui.canvas.stroke_round_rect(Rect::new(cx - 5.5, cy - 5.0, 11.0, 10.0), 1.5, 1.3, col);
                        ui.canvas.line(cx - 5.5, cy - 1.5, cx + 5.5, cy - 1.5, 1.2, col);
                    }
                    1 => {
                        // Clean & transform / funnel
                        ui.canvas.polyline(&[(cx - 5.5, cy - 4.5), (cx + 5.5, cy - 4.5), (cx + 1.5, cy + 0.5), (cx + 1.5, cy + 5.0), (cx - 1.5, cy + 5.0), (cx - 1.5, cy + 0.5), (cx - 5.5, cy - 4.5)], 1.3, col);
                    }
                    2 => {
                        // Charts / bars
                        ui.canvas.fill_round_rect(Rect::new(cx - 5.5, cy, 2.8, 5.0), 1.0, col);
                        ui.canvas.fill_round_rect(Rect::new(cx - 1.4, cy - 3.0, 2.8, 8.0), 1.0, col);
                        ui.canvas.fill_round_rect(Rect::new(cx + 2.7, cy - 5.5, 2.8, 10.5), 1.0, col);
                    }
                    3 => {
                        // Checks / checkmark circle
                        ui.canvas.stroke_circle(cx, cy, 5.5, 1.3, col);
                        ui.canvas.line(cx - 2.4, cy + 0.2, cx - 0.6, cy + 2.2, 1.3, col);
                        ui.canvas.line(cx - 0.6, cy + 2.2, cx + 2.8, cy - 2.0, 1.3, col);
                    }
                    4 => {
                        // Review labels / tag
                        ui.canvas.stroke_round_rect(Rect::new(cx - 5.5, cy - 4.0, 11.0, 8.0), 2.0, 1.3, col);
                        ui.canvas.fill_circle(cx - 2.5, cy, 1.3, col);
                    }
                    _ => {
                        // Recipe / code brackets
                        ui.canvas.polyline(&[(cx - 2.0, cy - 4.0), (cx - 5.5, cy), (cx - 2.0, cy + 4.0)], 1.35, col);
                        ui.canvas.polyline(&[(cx + 2.0, cy - 4.0), (cx + 5.5, cy), (cx + 2.0, cy + 4.0)], 1.35, col);
                    }
                }
                ui.label(ui.at(tr_r, 29.0, (tr_r.w - 36.0).max(20.0), tr_r.y, tr_r.h), lbl, 12.0, if active { Font::Bold } else { Font::Medium }, col);
                if ui.clicked(tr_r) | ui.a11y_control(modeldive_ui::a11y::Role::Tab, tr_r, lbl, active) {
                    self.tab = i;
                }
                ox += w + 8.0;
            }
        });
        let mut rest = rest;
        if let Some(n) = self.notice.clone() {
            let (nr, r2) = rest.take_top(24.0);
            ui.label(nr, &n, 12.0, Font::Regular, t.muted);
            rest = r2;
        }
        if let Some(e) = self.error.clone() {
            let (er, r2) = rest.take_top(26.0);
            ui.label(er, &e, 12.5, Font::Medium, t.critical);
            if ui.clicked(er) {
                self.error = None;
            }
            rest = r2;
        }
        if let Some(j) = &self.load {
            let (k, m) = j.progress.get();
            crate::components::working(ui, rest, &m, k);
            ui.state.animating = true;
            return;
        }
        if self.hist.is_none() {
            let guide = motion_previews::guide_for("Data prep");
            let accent = Color::hex(guide.accent_hex);
            let mut do_demo = false;
            let mut do_choose = false;
            let mut open_ds: Option<&'static str> = None;
            ui.scroll(id("dtk-empty-scroll"), rest, |ui, a| {
                let col_w = a.w.max(240.0);
                let stacked = col_w < 680.0;
                let cpad = 18.0;
                let inner_w = (col_w - cpad * 2.0).max(200.0);
                let stage_w = if stacked { inner_w } else { (inner_w * 0.44).clamp(240.0, 380.0) };
                let info_w = if stacked { inner_w } else { (inner_w - stage_w - 22.0).max(220.0) };
                let head = tr_s(guide.headline);
                let sum = tr_s(guide.summary);
                let hlines = ui.text.wrap(head, info_w, 16.5, Font::Bold, ui.canvas.scale);
                let hh = hlines.len().max(1) as f32 * 22.0;
                let slines = ui.text.wrap(sum, info_w, 12.5, Font::Regular, ui.canvas.scale);
                let sh = slines.len().max(1) as f32 * 18.5;
                let bh: f32 = guide.bullets.iter().map(|b| ui.text.wrap(tr_s(b), (info_w - 22.0).max(120.0), 12.0, Font::Regular, ui.canvas.scale).len().max(1) as f32 * 17.5 + 4.0).sum();
                let info_h = 26.0 + hh + 6.0 + sh + 10.0 + bh;
                let stage_h = if stacked { 172.0 } else { info_h.max(200.0) };
                let top_h = if stacked { stage_h + 16.0 + info_h } else { stage_h.max(info_h) };
                let hero_h = cpad + top_h + 18.0 + 34.0 + cpad;
                let hero = Rect::new(a.x, a.y + 4.0, col_w, hero_h);
                ui.canvas.fill_round_rect(hero, 14.0, t.surface);
                ui.canvas.stroke_round_rect(hero, 14.0, 1.0, accent.with_alpha(if t.dark { 0.34 } else { 0.24 }));

                let inner = Rect::new(hero.x + cpad, hero.y + cpad, inner_w, hero_h - cpad * 2.0);
                let (stage_r, info_r) = if stacked {
                    (Rect::new(inner.x, inner.y, stage_w, stage_h), Rect::new(inner.x, inner.y + stage_h + 16.0, info_w, info_h))
                } else {
                    (ui.at(inner, 0.0, stage_w, inner.y, stage_h), ui.at(inner, stage_w + 22.0, info_w, inner.y, top_h))
                };
                motion_previews::draw_preview(ui, stage_r, PreviewKind::DataPrep, accent, guide.badge);

                let mut iy = info_r.y;
                let tag = tr("No data open yet");
                let tw = (ui.text_width(&tag, 10.5, Font::Bold) + 18.0).min(info_r.w);
                let pr = ui.at(info_r, 0.0, tw, iy, 20.0);
                ui.canvas.fill_round_rect(pr, 10.0, accent.with_alpha(if t.dark { 0.20 } else { 0.11 }));
                ui.canvas.stroke_round_rect(pr, 10.0, 1.0, accent.with_alpha(0.32));
                ui.label_center(pr, &tag, 10.5, Font::Bold, if t.dark { accent.mix(Color::WHITE, 0.25) } else { accent });
                iy += 26.0;
                for l in &hlines {
                    ui.label(Rect::new(info_r.x, iy, info_r.w, 22.0), l, 16.5, Font::Bold, t.ink);
                    iy += 22.0;
                }
                iy += 4.0;
                for l in &slines {
                    ui.label(Rect::new(info_r.x, iy, info_r.w, 18.5), l, 12.5, Font::Regular, t.ink2);
                    iy += 18.5;
                }
                iy += 10.0;
                for b in &guide.bullets {
                    let bt = tr_s(b);
                    let blines = ui.text.wrap(bt, (info_r.w - 22.0).max(120.0), 12.0, Font::Regular, ui.canvas.scale);
                    let dot = ui.at(info_r, 0.0, 14.0, iy + 2.0, 14.0);
                    ui.canvas.fill_circle(dot.x + 7.0, dot.y + 7.0, 6.5, accent.with_alpha(if t.dark { 0.22 } else { 0.13 }));
                    let ck = if t.dark { accent.mix(Color::WHITE, 0.28) } else { accent };
                    ui.canvas.line(dot.x + 4.4, dot.y + 7.1, dot.x + 6.4, dot.y + 9.2, 1.4, ck);
                    ui.canvas.line(dot.x + 6.4, dot.y + 9.2, dot.x + 10.0, dot.y + 5.0, 1.4, ck);
                    for (li, bl) in blines.iter().enumerate() {
                        ui.label(ui.at(info_r, 20.0, (info_r.w - 20.0).max(80.0), iy + li as f32 * 17.5, 17.5), bl, 12.0, Font::Regular, t.ink);
                    }
                    iy += blines.len().max(1) as f32 * 17.5 + 4.0;
                }

                let by = inner.y + top_h + 18.0;
                ui.canvas.fill_rect(Rect::new(inner.x, by - 10.0, inner.w, 1.0), t.border.with_alpha(0.55));
                let demo_l = tr("Load sample database (Instant offline)");
                let choose_l = tr("Choose file…");
                let dw = ui.button_width(&demo_l) + 6.0;
                let cw = ui.button_width(&choose_l) + 6.0;
                crate::components::hstrip(ui, id("dtk-empty-btns"), Rect::new(inner.x, by, inner.w, 34.0), dw + cw + 8.0, t.surface, |ui, sr, sx| {
                    if ui.button(ui.at(sr, -sx, dw, sr.y, 32.0), &demo_l, ButtonKind::Primary) {
                        do_demo = true;
                    }
                    if ui.button(ui.at(sr, dw + 8.0 - sx, cw, sr.y, 32.0), &choose_l, ButtonKind::Normal) {
                        do_choose = true;
                    }
                });

                // Single-line scrollable Ready Databases strip with genuine Hugging Face & Kaggle icons!
                let mut y = hero.bottom() + 18.0;
                ui.label(Rect::new(a.x, y, col_w, 18.0), &tr("Ready databases").to_uppercase(), 10.5, Font::Bold, t.muted);
                y += 22.0;
                let chips = [
                    (tr("Hugging Face Datasets"), "stanfordnlp/imdb", "https://huggingface.co/datasets/stanfordnlp/imdb", true),
                    (tr("HF · GSM8K Math"), "openai/gsm8k", "https://huggingface.co/datasets/openai/gsm8k", true),
                    (tr("HF · Iris"), "scikit-learn/iris", "https://huggingface.co/datasets/scikit-learn/iris", true),
                    (tr("Kaggle Databases"), "__kaggle__", "https://www.kaggle.com/datasets", false),
                ];
                let cws: Vec<f32> = chips.iter().map(|(l, _, _, _)| ui.text_width(l, 12.0, Font::Medium) + 42.0).collect();
                let ctot: f32 = cws.iter().sum::<f32>() + (chips.len() - 1) as f32 * 8.0;
                crate::components::hstrip(ui, id("dtk-ready-ds"), Rect::new(a.x, y, col_w, 34.0), ctot, t.page, |ui, sr, sx| {
                    let mut ox = 0.0f32;
                    for ((lbl, target, tip, is_hf), &w) in chips.iter().zip(&cws) {
                        let cr = ui.at(sr, ox - sx, w, sr.y + 1.0, 32.0);
                        let hov = ui.hover(cr);
                        let bcol = if *is_hf { Color::hex(0xE09600) } else { Color::hex(0x20BEFF) };
                        ui.canvas.fill_round_rect(cr, 8.0, if hov { bcol.with_alpha(if t.dark { 0.20 } else { 0.10 }) } else { t.surface });
                        ui.canvas.stroke_round_rect(cr, 8.0, 1.0, if hov { bcol.with_alpha(0.55) } else { t.border });
                        if hov {
                            ui.set_cursor(Cursor::Hand);
                            ui.tooltip(cr, *tip);
                        }
                        let ir = ui.at(cr, 9.0, 16.0, cr.y + 8.0, 16.0);
                        if *is_hf {
                            // Crisp Hugging Face mascot badge
                            let cx = ir.x + 8.0;
                            let cy = ir.y + 8.0;
                            ui.canvas.fill_circle(cx, cy, 7.0, Color::hex(0xFFD21E));
                            ui.canvas.stroke_circle(cx, cy, 7.0, 1.0, Color::hex(0xB46B00));
                            ui.canvas.fill_circle(cx - 2.3, cy - 1.5, 1.2, Color::hex(0x1E1B18));
                            ui.canvas.fill_circle(cx + 2.3, cy - 1.5, 1.2, Color::hex(0x1E1B18));
                            ui.canvas.line(cx - 2.5, cy + 2.0, cx, cy + 3.4, 1.2, Color::hex(0x1E1B18));
                            ui.canvas.line(cx, cy + 3.4, cx + 2.5, cy + 2.0, 1.2, Color::hex(0x1E1B18));
                        } else {
                            // Crisp Kaggle cyan 'k' glyph
                            let x = ir.x + 4.0;
                            ui.canvas.line(x, ir.y + 2.0, x, ir.bottom() - 2.0, 2.2, bcol);
                            ui.canvas.line(x + 1.0, ir.y + 8.5, x + 6.5, ir.y + 3.5, 2.0, bcol);
                            ui.canvas.line(x + 2.5, ir.y + 7.5, x + 7.0, ir.bottom() - 2.0, 2.0, bcol);
                        }
                        ui.label(ui.at(cr, 30.0, (cr.w - 38.0).max(20.0), cr.y, cr.h), lbl, 12.0, Font::Medium, if hov { t.ink } else { t.ink2 });
                        if ui.clicked(cr) {
                            open_ds = Some(target);
                        }
                        ox += w + 8.0;
                    }
                });
                (y + 42.0) - a.y + 12.0
            });
            if do_demo {
                match ensure_sample_database() {
                    Ok(p) => {
                        let s = p.display().to_string();
                        self.path = s.clone();
                        self.open(&s);
                    }
                    Err(e) => self.error = Some(e),
                }
            } else if do_choose {
                self.choosing = true;
                modeldive_ui::request_open(false);
            } else if let Some(target) = open_ds {
                if target == "__kaggle__" {
                    ctx.open_in(mark("Datasets"), crate::workspace::Target::new());
                } else {
                    ctx.open_in(
                        mark("Datasets"),
                        crate::workspace::Target { action: Some(("open".into(), obj! { "path" => format!("hf://datasets/{target}") })), ..Default::default() },
                    );
                }
            }
            return;
        }
        if self.profile_job.as_mut().is_some_and(|j| j.running()) || self.run_job.as_mut().is_some_and(|j| j.running()) || self.check_job.as_mut().is_some_and(|j| j.running()) {
            ui.state.animating = true;
        }
        match self.tab {
            0 => {
                let whole = self.whole_profile();
                let p = self.profile_now().cloned().unwrap_or(Json::Null);
                draw::profile_tab(ui, rest, &p, whole.as_ref());
            }
            1 => self.draw_steps(ui, ctx, rest),
            2 => {
                let names = self.hist.as_ref().map(|h| h.current().names()).unwrap_or_default();
                let (controls, stage) = rest.take_top(76.0);
                let kinds: Vec<String> = CHARTS.iter().map(|c| tr(c)).collect();
                let kr: Vec<&str> = kinds.iter().map(String::as_str).collect();
                if let Some(k) = act::tabs(ui, "chart", Rect::new(controls.x, controls.y, controls.w, 30.0), &kr, self.chart_kind) {
                    self.chart_kind = k;
                }
                let row = Rect::new(controls.x, controls.y + 38.0, controls.w.min(720.0), 30.0).columns(3, 10.0);
                let mut by: Vec<String> = vec![tr("No grouping")];
                by.extend(names.iter().cloned());
                let xs: Vec<String> = names.iter().map(|n| format!("x: {n}")).collect();
                let ys: Vec<String> = names.iter().map(|n| format!("y: {n}")).collect();
                if !names.is_empty() {
                    if let Some(i) = act::dropdown(ui, "chart", id("dtk-x"), row[0], &xs, self.chart_x.min(names.len() - 1)) {
                        self.chart_x = i;
                    }
                    if let Some(i) = act::dropdown(ui, "chart", id("dtk-y"), row[1], &ys, self.chart_y.min(names.len() - 1)) {
                        self.chart_y = i;
                    }
                    if let Some(i) = act::dropdown(ui, "chart", id("dtk-by"), row[2], &by, self.chart_by.min(by.len() - 1)) {
                        self.chart_by = i;
                    }
                }
                self.draw_chart_stage(ui, ctx, stage);
            }
            3 => self.draw_checks(ui, ctx, rest),
            4 => self.draw_review(ui, ctx, rest),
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
            return Ok(trf("Wrote {} rows to {}", &[&f.rows(), &written.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")]));
        }
        let text = if what == "python" { r.python() } else { r.to_json().to_pretty() };
        std::fs::write(path, text).map_err(|e| e.to_string())?;
        Ok(trf("Saved {}", &[&path]))
    }

    fn draw_steps(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let (side, main) = r.take_left(330.0);
        let side = side.pad(0.0, 0.0, 14.0, 0.0);
        let mut y = side.y;
        ui.label(Rect::new(side.x, y, side.w, 16.0), &tr("Quick steps"), 12.0, Font::Medium, t.ink2);
        y += 20.0;
        let names = self.hist.as_ref().map(|h| h.current().names()).unwrap_or_default();
        for (k, (label, json)) in QUICK.iter().enumerate() {
            let cell = Rect::new(side.x + (k % 2) as f32 * (side.w / 2.0 + 2.0), y + (k / 2) as f32 * 32.0, side.w / 2.0 - 4.0, 28.0);
            if act::button(ui, "step", cell, &tr(label), ButtonKind::Normal) {
                self.step_text = json.to_string();
                if let Ok(mut j) = Json::parse(json) {
                    // Column-free steps run at once; others wait for the user to fill in.
                    let needs = matches!(ops::s(&j, "op").as_str(), "filter" | "group") || (ops::s(&j, "op") == "encode" && !names.is_empty());
                    let op = ops::s(&j, "op");
                    let cur = self.hist.as_ref().map(|h| h.current());
                    if op == "label_noise" {
                        if let Some(c) = cur.and_then(|f| f.cols.iter().find(|c| matches!(c.data, modeldive_core::datatk::Data::Str(_)) && c.name != "split").map(|c| c.name.clone())) {
                            j.insert("label", c);
                        }
                    }
                    if op == "image_quality" || op == "audio_quality" {
                        match cur.and_then(|f| media_column(f, op == "image_quality")) {
                            Some(c) => j.insert("column", c),
                            None => {
                                self.step_text = j.to_compact();
                                self.error = Some(tr("No column of file paths found; set \"column\" in the step box"));
                                continue;
                            }
                        }
                    }
                    self.step_text = j.to_compact();
                    if ops::s(&j, "op") == "encode" {
                        if let Some(c) = self.hist.as_ref().and_then(|h| h.current().cols.iter().find(|c| matches!(c.data, modeldive_core::datatk::Data::Str(_))).map(|c| c.name.clone())) {
                            j.insert("columns", Json::Array(vec![Json::Str(c)]));
                            self.step_text = j.to_compact();
                        }
                    }
                    if !needs || ops::s(&j, "op") == "encode" {
                        let st = j.clone();
                        if let Err(e) = self.push_step(st) {
                            self.error = Some(e);
                        }
                    }
                }
            }
        }
        y += (QUICK.len().div_ceil(2)) as f32 * 32.0 + 10.0;
        ui.label(Rect::new(side.x, y, side.w, 16.0), &tr("Step (JSON)"), 12.0, Font::Medium, t.ink2);
        y += 20.0;
        let area = Rect::new(side.x, y, side.w, 96.0);
        act::text_area(ui, "step", id("dtk-step"), area, &mut self.step_text, "{\"op\":\"derive\",\"name\":\"total\",\"expr\":\"price * qty\"}");
        y += 102.0;
        if act::button_enabled(ui, "step", Rect::new(side.x, y, side.w, 30.0), &tr("Add step"), ButtonKind::Primary, !self.step_text.trim().is_empty()) {
            match Json::parse(&self.step_text) {
                Ok(j) => {
                    if let Err(e) = self.push_step(j) {
                        self.error = Some(e);
                    } else {
                        self.error = None;
                    }
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        y += 40.0;
        // The recipe so far.
        ui.label(Rect::new(side.x, y, side.w, 16.0), &tr("Recipe"), 12.0, Font::Medium, t.ink2);
        y += 20.0;
        if let Some(h) = &self.hist {
            let mut remove = None;
            for (i, st) in h.recipe.steps.iter().enumerate() {
                if y > side.bottom() - 24.0 {
                    break;
                }
                let on = i < h.cursor;
                let line = Rect::new(side.x, y, side.w, 22.0);
                let rep = h.reports.get(i).map(|r| format!("  {} → {}", r.get("rows_before").and_then(Json::as_i64).unwrap_or(0), r.get("rows_after").and_then(Json::as_i64).unwrap_or(0))).unwrap_or_default();
                let (x_r, text_r) = line.take_right(22.0);
                ui.label(text_r, &format!("{}. {}{}", i + 1, ops::s(st, "op"), rep), 12.0, Font::Mono, if on { t.ink } else { t.muted });
                ui.tooltip(text_r, st.to_compact());
                if ui.button(x_r, "×", ButtonKind::Ghost) {
                    remove = Some(i + 1);
                }
                y += 24.0;
            }
            if let Some(i) = remove {
                self.act(ctx, "remove", &obj! {"index" => i});
            }
        }
        // Data preview.
        let Some(h) = &self.hist else { return };
        let f = h.current();
        let (cap, tab) = main.take_top(24.0);
        ui.label(cap, &trf("{} rows × {} columns", &[&f.rows(), &f.cols.len()]), 12.5, Font::Medium, t.ink2);
        use crate::components::table::{Column, Value};
        let shown = f.cols.len().min(12);
        let cols: Vec<Column> = f.cols.iter().take(shown).map(|c| Column::named(&c.name, 1.0)).collect();
        let rows = f.rows().min(500);
        let cell = |r: usize, c: usize| -> Value {
            let x = f.cols[c].data.cell(r);
            match x {
                modeldive_core::datatk::frame::Cell::Num(v) => Value::Num(v, modeldive_core::datatk::frame::fmt_num((v * 1e6).round() / 1e6)),
                modeldive_core::datatk::frame::Cell::Null => Value::Text("—".into()),
                other => Value::Text(other.text().chars().take(80).collect()),
            }
        };
        self.table.draw(ui, ctx, "dtk-rows", tab, &cols, rows, 26.0, &cell, None);
    }

    fn draw_recipe(&mut self, ui: &mut Ui, _ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let Some(h) = &self.hist else { return };
        let recipe = h.applied();
        let (left, right) = r.take_left(r.w * 0.5);
        let left = left.pad(0.0, 0.0, 10.0, 0.0);
        let right = right.pad(10.0, 0.0, 0.0, 0.0);
        // Buttons.
        let row = Rect::new(left.x, left.y, left.w, 30.0).columns(2, 8.0);
        if act::button(ui, "export", row[0], &tr("Save recipe (JSON)…"), ButtonKind::Normal) {
            self.saving = Some("json");
            modeldive_ui::request_save("recipe.json");
        }
        if act::button(ui, "export", row[1], &tr("Export pandas script…"), ButtonKind::Normal) {
            self.saving = Some("python");
            modeldive_ui::request_save("recipe.py");
        }
        let row = Rect::new(left.x, left.y + 38.0, left.w, 30.0).columns(3, 8.0);
        let stem = Path::new(&self.path).file_stem().and_then(|s| s.to_str()).unwrap_or("data").to_string();
        for (i, (label, what, ext)) in [(mark("Data as Parquet…"), "parquet", "parquet"), (mark("Data as Arrow…"), "arrow", "arrow"), (mark("Data as WebDataset…"), "tar", "tar")].into_iter().enumerate() {
            if act::button(ui, "export", row[i], &tr(label), ButtonKind::Normal) {
                self.saving = Some(what);
                modeldive_ui::request_save(&format!("{stem}.{ext}"));
            }
        }
        let mut y = left.y + 80.0;
        ui.label(Rect::new(left.x, y, left.w, 16.0), &tr("Run on the whole file (.csv, .jsonl, .parquet, .arrow or .tar shards)"), 12.0, Font::Medium, t.ink2);
        y += 20.0;
        let (go, field) = Rect::new(left.x, y, left.w, 30.0).take_right(110.0);
        let placeholder = default_output(&self.path);
        act::text_field(ui, "run", id("dtk-out"), field.pad(0.0, 0.0, 8.0, 0.0), &mut self.run_out, &placeholder);
        let running = self.run_job.is_some();
        if act::button_enabled(ui, "run", go, &tr("Run"), ButtonKind::Primary, !running) {
            let o = self.run_out.clone();
            match self.start_run(&o) {
                Ok(m) => self.notice = Some(m),
                Err(e) => self.error = Some(e),
            }
        }
        y += 38.0;
        let blocked = stream::blockers(&recipe);
        let note = if blocked.is_empty() {
            trf("Streams in {} passes: one per step that learns from the data, then one that writes.", &[&(recipe.steps.iter().filter(|s| ops::mode(s) == "fit").count() + 1)])
        } else {
            trf("Steps {} need every row; the run uses the rows in memory.", &[&blocked.iter().map(|b| format!("{} ({})", b.0 + 1, b.1)).collect::<Vec<_>>().join(", ")])
        };
        y += ui.paragraph(Rect::new(left.x, y, left.w, 40.0), &note, 12.0, Font::Regular, t.muted) + 8.0;
        if let Some(j) = &self.run_job {
            let (k, m) = j.progress.get();
            ui.progress(Rect::new(left.x, y, left.w, 6.0), k);
            ui.label(Rect::new(left.x, y + 10.0, left.w, 16.0), &m, 11.5, Font::Regular, t.muted);
            y += 34.0;
        }
        if let Some(rep) = &self.run_report {
            let items: Vec<(String, String)> = [("rows_in", mark("Rows in")), ("rows_out", mark("Rows out")), ("passes", mark("Passes")), ("seconds", mark("Seconds"))]
                .iter()
                .filter_map(|(k, l)| rep.get(k).map(|v| (tr(l), v.as_f64().map(|x| if x.fract() == 0.0 { format!("{}", x as i64) } else { format!("{x:.2}") }).unwrap_or_else(|| v.to_compact()))))
                .collect();
            y += crate::components::pairs(ui, Rect::new(left.x, y, left.w, 80.0), &items) + 6.0;
            if let Some(o) = rep.get("output").and_then(Json::as_str) {
                ui.label(Rect::new(left.x, y, left.w, 16.0), o, 11.5, Font::Mono, t.muted);
            }
        }
        // Recipe text.
        let json = recipe.to_json().to_pretty();
        let py = recipe.python();
        let (a, b) = right.take_top(right.h * 0.42);
        draw::code_box(ui, a, &tr("Recipe (JSON)"), &json);
        draw::code_box(ui, b.pad(0.0, 10.0, 0.0, 0.0), &tr("pandas script"), &py);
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
            _ => tr("Drag across the chart to select rows; the selection is shared by every chart and the table"),
        };
        let (clear_r, msg_r) = bar.take_right(90.0);
        ui.label(msg_r, &msg, 11.5, Font::Regular, if self.brush.is_some() { t.ink } else { t.muted });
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
                    modeldive_core::datatk::frame::Cell::Null => Value::Text("—".into()),
                    other => Value::Text(other.text().chars().take(60).collect()),
                }
            };
            self.sel_table.draw(ui, ctx, "dtk-sel", table_r.pad(0.0, 8.0, 0.0, 0.0), &cols, idx.len(), 24.0, &cell, None);
        }
        self.frame_ms = t0.elapsed().as_secs_f32() * 1000.0;
    }

    fn draw_checks(&mut self, ui: &mut Ui, _ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let names = self.hist.as_ref().map(|h| h.current().names()).unwrap_or_default();
        if self.check_split == 0 {
            if let Some(i) = names.iter().position(|n| n == "split") {
                self.check_split = i + 1;
            }
        }
        let (controls, body) = r.take_top(40.0);
        let row = controls.pad(0.0, 4.0, 0.0, 6.0).columns(6, 8.0);
        let mut splits = vec![tr("Split column…")];
        splits.extend(names.iter().cloned());
        let mut targets = vec![tr("No target")];
        targets.extend(names.iter().map(|n| trf("target: {}", &[n])));
        if let Some(i) = act::dropdown(ui, "check", id("dtk-split"), row[0], &splits, self.check_split.min(splits.len() - 1)) {
            self.check_split = i;
        }
        if let Some(i) = act::dropdown(ui, "check", id("dtk-target"), row[1], &targets, self.check_target.min(targets.len() - 1)) {
            self.check_target = i;
        }
        let pick = |i: usize| if i == 0 { String::new() } else { names.get(i - 1).cloned().unwrap_or_default() };
        let busy = self.check_job.is_some();
        for (k, (label, kind)) in [(mark("Drift & leakage"), "splits"), (mark("Schema"), "schema"), (mark("Anomalies"), "anomalies")].into_iter().enumerate() {
            if act::button_enabled(ui, "check", row[2 + k], &tr(label), if k == 0 { ButtonKind::Primary } else { ButtonKind::Normal }, !busy) {
                let (sp, tg) = (pick(self.check_split), pick(self.check_target));
                match self.start_check(kind, &sp, &tg, "") {
                    Ok(m) => self.notice = Some(m),
                    Err(e) => self.error = Some(e),
                }
            }
        }
        if act::button_enabled(ui, "split", row[5], &tr("Add a split"), ButtonKind::Normal, !names.iter().any(|n| n == "split")) {
            if let Err(e) = self.push_step(obj! {"op" => "split", "method" => "random", "ratios" => Json::Array(vec![0.8.into(), 0.1.into(), 0.1.into()]), "seed" => 0}) {
                self.error = Some(e);
            }
            self.check_split = 0;
        }
        if let Some(j) = &self.check_job {
            let (k, m) = j.progress.get();
            crate::components::working(ui, body, &m, k);
            ui.state.animating = true;
            return;
        }
        let Some(c) = self.checks.clone() else {
            crate::components::empty(ui, body, &tr("No checks yet"), &tr("Drift compares each split with the training split (PSI, Kolmogorov–Smirnov, χ²); leakage finds rows shared between splits and features that give the target away; schema infers types and ranges and checks every row; anomalies scores rows with an isolation forest."));
            return;
        };
        let body = body.pad(0.0, 8.0, 0.0, 0.0);
        let g = |j: &Json, k: &str| j.get(k).and_then(Json::as_f64).unwrap_or(f64::NAN);
        match c.get("kind").and_then(Json::as_str).unwrap_or("") {
            "schema" => {
                let (a, b) = body.take_left(body.w * 0.5);
                draw::code_box(ui, a.pad(0.0, 0.0, 10.0, 0.0), &tr("Inferred schema (use it in a validate step)"), &c.get("schema").map(Json::to_pretty).unwrap_or_default());
                let mut y = b.y;
                ui.label(Rect::new(b.x + 10.0, y, b.w, 18.0), &trf("{} rows break the schema", &[&g(&c, "invalid_rows")]), 13.0, Font::Medium, t.ink);
                y += 24.0;
                for v in c.get("violations").and_then(Json::as_array).unwrap_or(&[]) {
                    ui.label(Rect::new(b.x + 10.0, y, b.w - 10.0, 16.0), &format!("{} · {} · {}", v.get("column").and_then(Json::as_str).unwrap_or(""), v.get("rule").and_then(Json::as_str).unwrap_or(""), draw::short(g(v, "rows"))), 12.0, Font::Mono, t.ink2);
                    y += 20.0;
                }
            }
            "anomalies" => {
                let mut y = body.y;
                ui.label(Rect::new(body.x, y, body.w, 18.0), &trf("{} rows score above 0.6 (isolation forest, 100 trees)", &[&g(&c, "anomalies")]), 13.0, Font::Medium, t.ink);
                y += 26.0;
                for v in c.get("top").and_then(Json::as_array).unwrap_or(&[]) {
                    let sc = g(v, "score");
                    ui.label(Rect::new(body.x, y, 120.0, 16.0), &trf("row {}", &[&g(v, "row")]), 12.0, Font::Mono, t.ink2);
                    ui.progress(Rect::new(body.x + 120.0, y + 5.0, 240.0, 6.0), sc as f32);
                    ui.label(Rect::new(body.x + 370.0, y, 80.0, 16.0), &format!("{sc:.3}"), 12.0, Font::Mono, if sc > 0.6 { t.critical } else { t.ink2 });
                    y += 22.0;
                }
            }
            _ => {
                let (a, b) = body.take_left(body.w * 0.64);
                let heads = [tr("Column"), tr("Split"), tr("Kind"), "PSI".to_string(), tr("KS / χ²"), "p".to_string(), tr("Drift")];
                let xs = [0.0, 0.22, 0.36, 0.5, 0.62, 0.76, 0.88];
                for (h, x) in heads.iter().zip(xs) {
                    ui.label(Rect::new(a.x + x * a.w, a.y, a.w * 0.14, 16.0), h, 11.0, Font::Medium, t.muted);
                }
                ui.divider_h(a.x, a.right(), a.y + 20.0);
                let mut y = a.y + 26.0;
                for d in c.get("drift").and_then(Json::as_array).unwrap_or(&[]) {
                    if y > a.bottom() - 20.0 {
                        break;
                    }
                    let drift = d.get("drift").and_then(Json::as_bool).unwrap_or(false);
                    let stat = if d.get("ks").is_some() { g(d, "ks") } else { g(d, "chi2") };
                    let kind = d.get("kind").and_then(Json::as_str).unwrap_or("");
                    let cells = [d.get("column").and_then(Json::as_str).unwrap_or("").to_string(), d.get("split").and_then(Json::as_str).unwrap_or("").to_string(), tr_dyn(kind), format!("{:.4}", g(d, "psi")), draw::short(stat), format!("{:.3}", g(d, "p")), if drift { tr("yes") } else { tr("no") }];
                    for (k, (cv, x)) in cells.iter().zip(xs).enumerate() {
                        let col = if k == 6 { if drift { t.critical } else { t.good } } else { t.ink };
                        ui.label(Rect::new(a.x + x * a.w, y, a.w * 0.14, 16.0), cv, 12.0, if k >= 3 { Font::Mono } else { Font::Regular }, col);
                    }
                    y += 22.0;
                }
                let lk = c.get("leakage").cloned().unwrap_or(Json::Null);
                let b = b.pad(14.0, 0.0, 0.0, 0.0);
                let mut items: Vec<(String, String)> = vec![(tr("Rows shared between splits"), draw::short(g(&lk, "duplicate_rows")))];
                for d in lk.get("duplicates").and_then(Json::as_array).unwrap_or(&[]) {
                    items.push((d.get("splits").and_then(Json::as_str).unwrap_or("").to_string(), draw::short(g(d, "rows"))));
                }
                if let Some(l) = lk.get("target_leaks").and_then(Json::as_array) {
                    items.push((tr("Features that give the target away"), if l.is_empty() { tr("none") } else { l.iter().map(|x| format!("{} ({:.2})", x.get("column").and_then(Json::as_str).unwrap_or(""), g(x, "association"))).collect::<Vec<_>>().join(", ") }));
                }
                ui.label(Rect::new(b.x, b.y, b.w, 16.0), &tr("Leakage"), 12.0, Font::Medium, t.ink2);
                crate::components::pairs(ui, Rect::new(b.x, b.y + 22.0, b.w, b.h - 22.0), &items);
            }
        }
    }

    /// The label-fix review queue: rows a label_noise step flagged, each with its suggested
    /// label; accept or keep, then apply the accepted fixes as one recorded relabel step.
    fn draw_review(&mut self, ui: &mut Ui, _ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let Some(h) = &self.hist else { return };
        let f = h.current();
        let names = f.names();
        let has = f.col("label_issue").is_ok();
        if !has {
            let (row, rest) = r.take_top(40.0);
            let cols = row.pad(0.0, 4.0, 0.0, 6.0).columns(4, 8.0);
            let opts: Vec<String> = names.iter().map(|n| trf("label: {}", &[n])).collect();
            if !opts.is_empty() {
                if let Some(i) = act::dropdown(ui, "review", id("dtk-label"), cols[0], &opts, self.review_label.min(opts.len() - 1)) {
                    self.review_label = i;
                }
            }
            let label = names.get(self.review_label).cloned().unwrap_or_default();
            if act::button_enabled(ui, "review", cols[1], &tr("Find label issues"), ButtonKind::Primary, !label.is_empty()) {
                if let Err(e) = self.push_step(obj! {"op" => "label_noise", "label" => label, "action" => "flag"}) {
                    self.error = Some(e);
                }
            }
            crate::components::empty(ui, rest, &tr("No label issues flagged yet"), &tr("Choose the label column and find label issues (confident learning on nearest neighbours). Flagged rows appear here with a suggested label to accept or keep."));
            return;
        }
        let label = h.recipe.steps[..h.cursor].iter().rev().find(|s| ops::s(s, "op") == "label_noise").map(|s| ops::s(s, "label")).unwrap_or_default();
        let queue = datatk::ops2::review_queue(f, &label, 2000);
        let items = queue.as_array().map(<[Json]>::to_vec).unwrap_or_default();
        let (top, rest) = r.take_top(40.0);
        let accepted = self.review.len();
        ui.label(Rect::new(top.x, top.y + 8.0, top.w - 460.0, 18.0), &trf("{} rows to review · {} fixes accepted", &[&items.len(), &accepted]), 13.0, Font::Medium, t.ink);
        let b = Rect::new(top.right() - 450.0, top.y + 4.0, 450.0, 30.0).columns(3, 8.0);
        if act::button_enabled(ui, "review", b[0], &tr("Accept all suggestions"), ButtonKind::Normal, !items.is_empty()) {
            for it in &items {
                if let (Some(row), Some(sg)) = (it.get("row").and_then(Json::as_i64), it.get("suggested").and_then(Json::as_str)) {
                    self.review.insert(row as usize, sg.to_string());
                }
            }
        }
        if act::button_enabled(ui, "review", b[1], &tr("Clear choices"), ButtonKind::Normal, accepted > 0) {
            self.review.clear();
        }
        if act::button_enabled(ui, "review", b[2], &trf("Apply {} fixes", &[&accepted]), ButtonKind::Primary, accepted > 0) {
            let fixes: Vec<Json> = self.review.iter().map(|(r, to)| obj! {"row" => *r, "to" => to.clone()}).collect();
            self.review.clear();
            match self.push_step(obj! {"op" => "relabel", "column" => label.clone(), "fixes" => Json::Array(fixes)}) {
                Ok(_) => self.notice = Some(tr("Fixes recorded as a relabel step")),
                Err(e) => self.error = Some(e),
            }
            return;
        }
        let feats: Vec<String> = f.cols.iter().filter(|c| matches!(c.data, datatk::Data::Num(_))).take(4).map(|c| c.name.clone()).collect();
        let heads: Vec<String> = [tr("Row"), tr("Label"), tr("Suggested")].into_iter().chain(feats.iter().cloned()).chain([tr("Decision")]).collect();
        let n = heads.len() as f32;
        let w = rest.w / (n + 1.0);
        for (i, hd) in heads.iter().enumerate() {
            let x = if i + 1 == heads.len() { rest.x + w * i as f32 } else { rest.x + w * i as f32 };
            ui.label(Rect::new(x, rest.y, w, 16.0), hd, 11.0, Font::Medium, t.muted);
        }
        ui.divider_h(rest.x, rest.right(), rest.y + 20.0);
        let mut y = rest.y + 26.0;
        let mut set: Option<(usize, Option<String>)> = None;
        for (shown, it) in items.iter().enumerate() {
            if y > rest.bottom() - 28.0 {
                ui.label(Rect::new(rest.x, y, rest.w, 16.0), &trf("{} more below; accept these first", &[&(items.len() - shown)]), 11.0, Font::Regular, t.muted);
                break;
            }
            let row = it.get("row").and_then(Json::as_i64).unwrap_or(0) as usize;
            let sg = it.get("suggested").and_then(Json::as_str).unwrap_or("").to_string();
            let decided = self.review.get(&row).cloned();
            let mut cells = vec![row.to_string(), it.get("label").and_then(Json::as_str).unwrap_or("").to_string(), sg.clone()];
            for c in &feats {
                cells.push(f.col(c).map(|x| draw::short(x.data.to_f64()[row])).unwrap_or_default());
            }
            for (i, cv) in cells.iter().enumerate() {
                let col = if i == 2 { t.series_strong } else { t.ink };
                ui.label(Rect::new(rest.x + w * i as f32, y + 4.0, w - 6.0, 16.0), cv, 12.0, if i == 0 || i > 2 { Font::Mono } else { Font::Regular }, col);
            }
            let bx = rest.x + w * cells.len() as f32;
            let bb = Rect::new(bx, y, (rest.right() - bx).min(220.0), 24.0).columns(2, 6.0);
            if act::button(ui, "review", bb[0], &tr("Accept"), if decided.is_some() { ButtonKind::Primary } else { ButtonKind::Normal }) {
                set = Some((row, Some(sg.clone())));
            }
            if act::button(ui, "review", bb[1], &tr("Keep"), if decided.is_none() { ButtonKind::Ghost } else { ButtonKind::Normal }) {
                set = Some((row, None));
            }
            y += 30.0;
        }
        match set {
            Some((r, Some(to))) => {
                self.review.insert(r, to);
            }
            Some((r, None)) => {
                self.review.remove(&r);
            }
            None => {}
        }
    }
}

/// For other views and tests: the recipe JSON of a list of steps.
pub fn recipe_of(steps: Vec<Json>) -> Json {
    recipe::Recipe { source: String::new(), steps }.to_json()
}
