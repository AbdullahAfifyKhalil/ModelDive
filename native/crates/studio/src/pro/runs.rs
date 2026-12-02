//! Training-run viewer (ROADMAP E24): reads the logs trainers leave behind and turns them into
//! runs with scalar curves and hyper-parameters.
//!
//! - TensorBoard event files (`events.out.tfevents.*`): TFRecord framing (length, masked CRC-32C
//!   of the length, payload, masked CRC-32C of the payload) around `tensorflow.Event` protobufs.
//!   Scalars come from `Summary.Value.simple_value` (TF1 / tensorboardX / PyTorch) and from
//!   `Summary.Value.tensor` with one float / double (TF2 `tf.summary.scalar`).
//! - Hugging Face `trainer_state.json`: `log_history` rows (every number but `step`/`epoch` is a
//!   curve, `eval_*` included), the top-level settings as hyper-parameters.
//! - Weights & Biases exports: a run folder's `wandb-history.jsonl` (or `files/` inside it), its
//!   `config.yaml` / `wandb-summary.json`, or a CSV downloaded from the W&B table (a `Step` /
//!   `_step` / `step` column plus one column per metric; `run - metric` column names split runs).
//! - MLflow: `mlruns/<experiment>/<run>/metrics/<key>` files of `timestamp value step` lines,
//!   `params/<key>` files, `meta.yaml` for the run name.

use modeldive_core::{obj, Json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default)]
pub struct Run {
    pub name: String,
    /// tensorboard | trainer_state | wandb | wandb_csv | mlflow
    pub source: String,
    pub path: PathBuf,
    /// Curves by tag: (step, value, wall time in seconds or 0).
    pub scalars: BTreeMap<String, Vec<(f64, f64, f64)>>,
    pub hparams: Vec<(String, String)>,
    /// Records the reader skipped (bad CRC, truncated tail, non-scalar summaries).
    pub skipped: usize,
}

impl Run {
    pub fn tags(&self) -> Vec<String> {
        self.scalars.keys().cloned().collect()
    }
    pub fn last(&self, tag: &str) -> Option<f64> {
        self.scalars.get(tag).and_then(|v| v.last()).map(|p| p.1)
    }
    pub fn best(&self, tag: &str) -> Option<f64> {
        let v = self.scalars.get(tag)?;
        let lower = !(tag.contains("acc") || tag.contains("f1") || tag.contains("bleu") || tag.contains("reward") || tag.contains("score"));
        v.iter().map(|p| p.1).filter(|x| x.is_finite()).reduce(|a, b| if (b < a) == lower { b } else { a })
    }
    fn push(&mut self, tag: &str, step: f64, value: f64, wall: f64) {
        self.scalars.entry(tag.to_string()).or_default().push((step, value, wall));
    }
    fn finish(&mut self) {
        for v in self.scalars.values_mut() {
            v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.total_cmp(&b.2)));
        }
        self.scalars.retain(|_, v| !v.is_empty());
    }
    pub fn to_json(&self, points: bool) -> Json {
        let tags: Vec<Json> = self
            .scalars
            .iter()
            .map(|(k, v)| {
                let mut o = obj! { "tag" => k.as_str(), "points" => v.len() as i64, "first_step" => v.first().map_or(0.0, |p| p.0), "last_step" => v.last().map_or(0.0, |p| p.0), "last" => v.last().map_or(f64::NAN, |p| p.1) };
                if let Some(b) = self.best(k) {
                    o.insert("best", b);
                }
                if points {
                    o.insert("steps", Json::Array(v.iter().map(|p| Json::Float(p.0)).collect()));
                    o.insert("values", Json::Array(v.iter().map(|p| Json::Float(p.1)).collect()));
                }
                o
            })
            .collect();
        let mut hp = Json::object();
        for (k, v) in &self.hparams {
            hp.insert(k, v.as_str());
        }
        obj! { "name" => self.name.as_str(), "source" => self.source.as_str(), "path" => self.path.display().to_string(), "tags" => Json::Array(tags), "hparams" => hp, "skipped" => self.skipped as i64 }
    }
}

// ---------------------------------------------------------------------------------------------
// Finding runs

/// Every run under `path` (a file or a folder, searched four levels deep), sorted by name.
pub fn load(path: &Path) -> Result<Vec<Run>, String> {
    if !path.exists() {
        return Err(format!("{}: not found", path.display()));
    }
    let mut runs = Vec::new();
    if path.is_file() {
        runs.extend(load_file(path)?);
    } else {
        let mut event_dirs: BTreeMap<PathBuf, Vec<PathBuf>> = BTreeMap::new();
        walk(path, 0, &mut |p| {
            let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            if name.contains("tfevents") {
                event_dirs.entry(p.parent().unwrap_or(path).to_path_buf()).or_default().push(p.to_path_buf());
            } else if name == "trainer_state.json" || name == "wandb-history.jsonl" || name.ends_with(".csv") {
                if let Ok(mut r) = load_file(p) {
                    runs.append(&mut r);
                }
            } else if name == "meta.yaml" && p.parent().is_some_and(|d| d.join("metrics").is_dir()) {
                if let Ok(r) = mlflow(p.parent().unwrap()) {
                    runs.push(r);
                }
            }
        });
        for (dir, mut files) in event_dirs {
            files.sort();
            let mut run = Run { source: "tensorboard".into(), path: dir.clone(), name: run_name(path, &dir), ..Default::default() };
            for f in files {
                tensorboard_into(&f, &mut run)?;
            }
            run.finish();
            runs.push(run);
        }
        // trainer_state.json in every checkpoint: keep the newest per run folder.
        let mut seen: BTreeMap<PathBuf, usize> = BTreeMap::new();
        let mut keep = vec![true; runs.len()];
        for (i, r) in runs.iter().enumerate() {
            if r.source != "trainer_state" {
                continue;
            }
            let root = modeldive_analysis::timeline::run_folder(&r.path);
            let n: usize = r.scalars.values().map(Vec::len).sum();
            match seen.get(&root) {
                Some(&j) if runs[j].scalars.values().map(Vec::len).sum::<usize>() >= n => keep[i] = false,
                Some(&j) => {
                    keep[j] = false;
                    seen.insert(root, i);
                }
                None => {
                    seen.insert(root, i);
                }
            }
        }
        let mut k = keep.into_iter();
        runs.retain(|_| k.next().unwrap_or(true));
        for r in runs.iter_mut().filter(|r| r.source == "trainer_state") {
            let root = modeldive_analysis::timeline::run_folder(&r.path);
            r.name = run_name(path, &root);
        }
    }
    runs.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(runs)
}

fn run_name(root: &Path, dir: &Path) -> String {
    let rel = dir.strip_prefix(root).ok().map(|p| p.display().to_string()).unwrap_or_default();
    if rel.is_empty() {
        root.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| root.display().to_string())
    } else {
        rel
    }
}

fn walk(dir: &Path, depth: usize, f: &mut dyn FnMut(&Path)) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut items: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    items.sort();
    for p in items {
        if p.is_dir() {
            let n = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            if depth < 4 && !n.starts_with('.') && n != "node_modules" && n != "artifacts" {
                walk(&p, depth + 1, f);
            }
        } else {
            f(&p);
        }
    }
}

fn load_file(p: &Path) -> Result<Vec<Run>, String> {
    let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let parent = p.parent().unwrap_or(Path::new("."));
    let dir_name = |d: &Path| d.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    if name.contains("tfevents") {
        let mut run = Run { source: "tensorboard".into(), path: parent.to_path_buf(), name: dir_name(parent), ..Default::default() };
        tensorboard_into(p, &mut run)?;
        run.finish();
        return Ok(vec![run]);
    }
    if name == "trainer_state.json" {
        return trainer_state(p).map(|r| vec![r]);
    }
    if name.ends_with(".jsonl") {
        return wandb_history(p).map(|r| vec![r]);
    }
    if name.ends_with(".csv") || name.ends_with(".tsv") {
        return csv_runs(p);
    }
    if name == "meta.yaml" {
        return mlflow(parent).map(|r| vec![r]);
    }
    Err(format!("{name}: not a TensorBoard event file, trainer_state.json, W&B history/CSV or MLflow run"))
}

// ---------------------------------------------------------------------------------------------
// TensorBoard

/// CRC-32C (Castagnoli), bitwise; event files are small enough.
pub fn crc32c(data: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, e) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0x82F6_3B78 ^ (c >> 1) } else { c >> 1 };
            }
            *e = c;
        }
        t
    });
    let mut c = !0u32;
    for &b in data {
        c = t[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

/// TFRecord's masked CRC.
pub fn masked_crc(data: &[u8]) -> u32 {
    let c = crc32c(data);
    (c.rotate_right(15)).wrapping_add(0xa282_ead8)
}

struct Pb<'a> {
    b: &'a [u8],
    i: usize,
}

enum Field<'a> {
    Varint(u64),
    I64(u64),
    Bytes(&'a [u8]),
    I32(u32),
}

impl<'a> Pb<'a> {
    fn new(b: &'a [u8]) -> Self {
        Pb { b, i: 0 }
    }
    fn varint(&mut self) -> Option<u64> {
        let mut v = 0u64;
        for k in 0..10 {
            let byte = *self.b.get(self.i)?;
            self.i += 1;
            v |= ((byte & 0x7f) as u64) << (7 * k);
            if byte & 0x80 == 0 {
                return Some(v);
            }
        }
        None
    }
    fn next(&mut self) -> Option<(u64, Field<'a>)> {
        if self.i >= self.b.len() {
            return None;
        }
        let key = self.varint()?;
        let f = match key & 7 {
            0 => Field::Varint(self.varint()?),
            1 => {
                let s = self.b.get(self.i..self.i + 8)?;
                self.i += 8;
                Field::I64(u64::from_le_bytes(s.try_into().ok()?))
            }
            2 => {
                let n = self.varint()? as usize;
                let s = self.b.get(self.i..self.i.checked_add(n)?)?;
                self.i += n;
                Field::Bytes(s)
            }
            5 => {
                let s = self.b.get(self.i..self.i + 4)?;
                self.i += 4;
                Field::I32(u32::from_le_bytes(s.try_into().ok()?))
            }
            _ => return None,
        };
        Some((key >> 3, f))
    }
}

/// One scalar out of a `TensorProto` (dtype 1 = float, 2 = double, 19 = half).
fn tensor_scalar(b: &[u8]) -> Option<f64> {
    let (mut dtype, mut content, mut fval, mut dval) = (0u64, None, None, None);
    let mut p = Pb::new(b);
    while let Some((n, f)) = p.next() {
        match (n, f) {
            (1, Field::Varint(v)) => dtype = v,
            (4, Field::Bytes(s)) => content = Some(s),
            (5, Field::I32(v)) => fval = Some(f32::from_bits(v) as f64),
            (5, Field::Bytes(s)) if s.len() >= 4 => fval = Some(f32::from_le_bytes(s[..4].try_into().ok()?) as f64),
            (6, Field::I64(v)) => dval = Some(f64::from_bits(v)),
            (6, Field::Bytes(s)) if s.len() >= 8 => dval = Some(f64::from_le_bytes(s[..8].try_into().ok()?)),
            _ => {}
        }
    }
    match (dtype, content) {
        (1, Some(s)) if s.len() == 4 => Some(f32::from_le_bytes(s.try_into().ok()?) as f64),
        (2, Some(s)) if s.len() == 8 => Some(f64::from_le_bytes(s.try_into().ok()?)),
        (19, Some(s)) if s.len() == 2 => Some(modeldive_core::dtype::f16_to_f32(u16::from_le_bytes(s.try_into().ok()?)) as f64),
        _ => fval.or(dval),
    }
}

/// Parse one event file into `run` (scalars; hyper-parameters from the hparams plugin are not
/// decoded, only counted as skipped).
pub fn tensorboard_into(path: &Path, run: &mut Run) -> Result<(), String> {
    let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut i = 0usize;
    while i + 12 <= data.len() {
        let len_b = &data[i..i + 8];
        let len = u64::from_le_bytes(len_b.try_into().unwrap()) as usize;
        let len_crc = u32::from_le_bytes(data[i + 8..i + 12].try_into().unwrap());
        if masked_crc(len_b) != len_crc {
            run.skipped += 1;
            break;
        }
        let Some(end) = (i + 12).checked_add(len).filter(|e| e + 4 <= data.len()) else {
            run.skipped += 1; // truncated tail (the trainer is still writing)
            break;
        };
        let payload = &data[i + 12..end];
        let crc = u32::from_le_bytes(data[end..end + 4].try_into().unwrap());
        i = end + 4;
        if masked_crc(payload) != crc {
            run.skipped += 1;
            continue;
        }
        let (mut wall, mut step, mut summary) = (0f64, 0f64, None);
        let mut p = Pb::new(payload);
        while let Some((n, f)) = p.next() {
            match (n, f) {
                (1, Field::I64(v)) => wall = f64::from_bits(v),
                (2, Field::Varint(v)) => step = v as i64 as f64,
                (5, Field::Bytes(s)) => summary = Some(s),
                _ => {}
            }
        }
        let Some(summary) = summary else { continue };
        let mut sp = Pb::new(summary);
        while let Some((n, f)) = sp.next() {
            let (1, Field::Bytes(v)) = (n, f) else { continue };
            let (mut tag, mut value, mut plugin) = (String::new(), None, String::new());
            let mut vp = Pb::new(v);
            while let Some((n, f)) = vp.next() {
                match (n, f) {
                    (1, Field::Bytes(s)) => tag = String::from_utf8_lossy(s).to_string(),
                    (2, Field::I32(x)) => value = Some(f32::from_bits(x) as f64),
                    (8, Field::Bytes(s)) => {
                        if value.is_none() {
                            value = tensor_scalar(s);
                        }
                    }
                    (9, Field::Bytes(meta)) => {
                        let mut mp = Pb::new(meta);
                        while let Some((n, f)) = mp.next() {
                            if let (1, Field::Bytes(pd)) = (n, f) {
                                let mut pp = Pb::new(pd);
                                while let Some((n, f)) = pp.next() {
                                    if let (1, Field::Bytes(s)) = (n, f) {
                                        plugin = String::from_utf8_lossy(s).to_string();
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            match value {
                Some(v) if plugin.is_empty() || plugin == "scalars" => run.push(&tag, step, v, wall),
                _ => run.skipped += 1,
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Hugging Face trainer_state.json

fn scalar_text(v: &Json) -> Option<String> {
    match v {
        Json::Str(s) => Some(s.clone()),
        Json::Int(i) => Some(i.to_string()),
        Json::Float(f) => Some(format!("{f}")),
        Json::Bool(b) => Some(b.to_string()),
        Json::Null => Some("null".into()),
        _ => None,
    }
}

pub fn trainer_state(p: &Path) -> Result<Run, String> {
    let text = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let j = Json::parse(&text).map_err(|e| format!("{}: {e}", p.display()))?;
    let parent = p.parent().unwrap_or(Path::new("."));
    let mut run = Run { source: "trainer_state".into(), path: parent.to_path_buf(), name: parent.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(), ..Default::default() };
    if let Json::Object(m) = &j {
        for (k, v) in m.iter() {
            if k == "log_history" || k == "stateful_callbacks" {
                continue;
            }
            if let Some(s) = scalar_text(v) {
                run.hparams.push((k.clone(), s));
            }
        }
    }
    for row in j.get("log_history").and_then(Json::as_array).unwrap_or(&[]) {
        let step = row.get("step").and_then(Json::as_f64).unwrap_or(0.0);
        if let Json::Object(m) = row {
            for (k, v) in m.iter() {
                if k == "step" {
                    continue;
                }
                if let Some(x) = v.as_f64() {
                    run.push(k, step, x, 0.0);
                }
            }
        }
    }
    // training_args.json / config.json beside it, when someone saved them as JSON.
    for side in ["training_args.json", "hparams.json"] {
        if let Some(Json::Object(m)) = std::fs::read_to_string(parent.join(side)).ok().and_then(|t| Json::parse(&t).ok()) {
            for (k, v) in m.iter() {
                if let Some(s) = scalar_text(v) {
                    run.hparams.push((k.clone(), s));
                }
            }
        }
    }
    run.finish();
    Ok(run)
}

// ---------------------------------------------------------------------------------------------
// Weights & Biases

/// `config.yaml` as W&B writes it: `key:\n  desc: …\n  value: X` blocks (flat values only).
fn wandb_config(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut key = None::<String>;
    for line in text.lines() {
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        let t = line.trim();
        if indent == 0 {
            if let Some((k, v)) = t.split_once(':') {
                let v = v.trim();
                if v.is_empty() {
                    key = Some(k.trim().to_string());
                } else {
                    key = None;
                    out.push((k.trim().to_string(), v.to_string()));
                }
            }
        } else if let (Some(k), Some(v)) = (&key, t.strip_prefix("value:")) {
            let v = v.trim();
            if !v.is_empty() && !k.starts_with('_') {
                out.push((k.clone(), v.trim_matches('\'').trim_matches('"').to_string()));
            }
        }
    }
    out
}

pub fn wandb_history(p: &Path) -> Result<Run, String> {
    let text = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let mut dir = p.parent().unwrap_or(Path::new(".")).to_path_buf();
    let mut run = Run { source: "wandb".into(), ..Default::default() };
    for (i, line) in text.lines().enumerate() {
        let Ok(row) = Json::parse(line) else {
            run.skipped += usize::from(!line.trim().is_empty());
            continue;
        };
        let step = row.get("_step").or_else(|| row.get("step")).and_then(Json::as_f64).unwrap_or(i as f64);
        let wall = row.get("_timestamp").and_then(Json::as_f64).unwrap_or(0.0);
        if let Json::Object(m) = &row {
            for (k, v) in m.iter() {
                if k.starts_with('_') {
                    continue;
                }
                if let Some(x) = v.as_f64() {
                    run.push(k, step, x, wall);
                }
            }
        }
    }
    if let Ok(t) = std::fs::read_to_string(dir.join("config.yaml")) {
        run.hparams = wandb_config(&t);
    }
    if dir.file_name().is_some_and(|n| n == "files") {
        dir = dir.parent().unwrap_or(&dir).to_path_buf();
    }
    run.name = dir.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    run.path = dir;
    run.finish();
    Ok(run)
}

fn split_csv(line: &str, sep: char) -> Vec<String> {
    let (mut out, mut cur, mut q) = (Vec::new(), String::new(), false);
    let mut it = line.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '"' if q && it.peek() == Some(&'"') => {
                cur.push('"');
                it.next();
            }
            '"' => q = !q,
            c if c == sep && !q => out.push(std::mem::take(&mut cur)),
            c => cur.push(c),
        }
    }
    out.push(cur);
    out
}

/// A CSV of curves (W&B table export, or any `step,metric,…` file). Columns named
/// `RUN - metric` (W&B's chart export) become one run per RUN; `__MIN`/`__MAX` columns are dropped.
pub fn csv_runs(p: &Path) -> Result<Vec<Run>, String> {
    let text = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let sep = if p.extension().is_some_and(|e| e == "tsv") { '\t' } else { ',' };
    let mut lines = text.lines();
    let head = split_csv(lines.next().ok_or("empty file")?, sep);
    let step_col = head.iter().position(|h| matches!(h.trim().to_ascii_lowercase().as_str(), "step" | "_step" | "global_step" | "iteration" | "epoch")).ok_or("no step column (Step, _step, step, global_step, iteration or epoch)")?;
    let stem = p.file_stem().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let mut runs: BTreeMap<String, Run> = BTreeMap::new();
    let cols: Vec<Option<(String, String)>> = head
        .iter()
        .enumerate()
        .map(|(i, h)| {
            let h = h.trim();
            if i == step_col || h.ends_with("__MIN") || h.ends_with("__MAX") || h.starts_with('_') || h.eq_ignore_ascii_case("wall time") {
                return None;
            }
            Some(match h.split_once(" - ") {
                Some((r, m)) => (r.trim().to_string(), m.trim().to_string()),
                None => (stem.clone(), h.to_string()),
            })
        })
        .collect();
    for line in lines {
        let f = split_csv(line, sep);
        let Some(step) = f.get(step_col).and_then(|v| v.trim().parse::<f64>().ok()) else { continue };
        for (i, c) in cols.iter().enumerate() {
            let (Some((r, m)), Some(v)) = (c, f.get(i).and_then(|v| v.trim().parse::<f64>().ok())) else { continue };
            runs.entry(r.clone()).or_insert_with(|| Run { name: r.clone(), source: "wandb_csv".into(), path: p.to_path_buf(), ..Default::default() }).push(m, step, v, 0.0);
        }
    }
    let mut out: Vec<Run> = runs.into_values().collect();
    out.iter_mut().for_each(Run::finish);
    if out.is_empty() {
        return Err(format!("{}: no numeric columns", p.display()));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// MLflow

pub fn mlflow(dir: &Path) -> Result<Run, String> {
    let mut run = Run { source: "mlflow".into(), path: dir.to_path_buf(), name: dir.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(), ..Default::default() };
    if let Ok(meta) = std::fs::read_to_string(dir.join("meta.yaml")) {
        for line in meta.lines() {
            if let Some(v) = line.strip_prefix("run_name:") {
                run.name = v.trim().trim_matches('\'').to_string();
            }
        }
    }
    let mut metric_files = Vec::new();
    walk(&dir.join("metrics"), 0, &mut |p| metric_files.push(p.to_path_buf()));
    for f in metric_files {
        let tag = f.strip_prefix(dir.join("metrics")).map(|r| r.display().to_string()).unwrap_or_default();
        for line in std::fs::read_to_string(&f).unwrap_or_default().lines() {
            let p: Vec<&str> = line.split_whitespace().collect();
            match (p.first().and_then(|v| v.parse::<f64>().ok()), p.get(1).and_then(|v| v.parse::<f64>().ok())) {
                (Some(ts), Some(v)) => run.push(&tag, p.get(2).and_then(|s| s.parse().ok()).unwrap_or(0.0), v, ts / 1000.0),
                _ => run.skipped += usize::from(!line.trim().is_empty()),
            }
        }
    }
    let mut params = Vec::new();
    walk(&dir.join("params"), 0, &mut |p| params.push(p.to_path_buf()));
    for f in params {
        let k = f.strip_prefix(dir.join("params")).map(|r| r.display().to_string()).unwrap_or_default();
        run.hparams.push((k, std::fs::read_to_string(&f).unwrap_or_default().trim().to_string()));
    }
    run.finish();
    Ok(run)
}

// ---------------------------------------------------------------------------------------------
// Curves

/// TensorBoard's smoothing: a debiased exponential moving average (weight 0…0.999).
pub fn smooth(values: &[f64], weight: f64) -> Vec<f64> {
    let (mut last, mut n) = (0.0, 0usize);
    let w = weight.clamp(0.0, 0.999);
    values
        .iter()
        .map(|&v| {
            if !v.is_finite() {
                return v;
            }
            last = last * w + (1.0 - w) * v;
            n += 1;
            let debias = 1.0 - w.powi(n as i32);
            if debias > 0.0 {
                last / debias
            } else {
                v
            }
        })
        .collect()
}

/// Hyper-parameters that differ between the runs (key, value per run), then the shared ones.
pub fn hparam_table(runs: &[&Run]) -> (Vec<(String, Vec<String>)>, Vec<(String, String)>) {
    let mut keys: Vec<String> = Vec::new();
    for r in runs {
        for (k, _) in &r.hparams {
            if !keys.contains(k) {
                keys.push(k.clone());
            }
        }
    }
    let (mut diff, mut same) = (Vec::new(), Vec::new());
    for k in keys {
        let vals: Vec<String> = runs.iter().map(|r| r.hparams.iter().find(|(x, _)| *x == k).map(|x| x.1.clone()).unwrap_or_else(|| "—".into())).collect();
        if vals.iter().all(|v| *v == vals[0]) {
            same.push((k, vals[0].clone()));
        } else {
            diff.push((k, vals));
        }
    }
    (diff, same)
}

/// The tag to show first: a training loss if there is one.
pub fn default_tag(tags: &[String]) -> Option<String> {
    for want in ["loss", "train/loss", "train_loss", "Loss/train", "eval_loss"] {
        if let Some(t) = tags.iter().find(|t| t.eq_ignore_ascii_case(want)) {
            return Some(t.clone());
        }
    }
    tags.iter().find(|t| t.to_ascii_lowercase().contains("loss")).or(tags.first()).cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn varint(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                break;
            }
            out.push(b | 0x80);
        }
    }
    fn record(payload: &[u8], out: &mut Vec<u8>) {
        let len = (payload.len() as u64).to_le_bytes();
        out.extend_from_slice(&len);
        out.extend_from_slice(&masked_crc(&len).to_le_bytes());
        out.extend_from_slice(payload);
        out.extend_from_slice(&masked_crc(payload).to_le_bytes());
    }
    fn event(step: u64, tag: &str, v: f32) -> Vec<u8> {
        let mut val = vec![0x0a];
        varint(tag.len() as u64, &mut val);
        val.extend_from_slice(tag.as_bytes());
        val.push(0x15);
        val.extend_from_slice(&v.to_le_bytes());
        let mut summ = vec![0x0a];
        varint(val.len() as u64, &mut summ);
        summ.extend(val);
        let mut e = vec![0x09];
        e.extend_from_slice(&1.5f64.to_le_bytes());
        e.push(0x10);
        varint(step, &mut e);
        e.push(0x2a);
        varint(summ.len() as u64, &mut e);
        e.extend(summ);
        e
    }

    #[test]
    fn crc32c_known_value() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
    }

    #[test]
    fn reads_scalars_and_skips_a_torn_tail() {
        let dir = std::env::temp_dir().join(format!("md_runs_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut f = Vec::new();
        for s in 0..5 {
            record(&event(s * 10, "loss", 1.0 / (s + 1) as f32), &mut f);
        }
        f.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]);
        let p = dir.join("events.out.tfevents.1.host");
        std::fs::write(&p, &f).unwrap();
        let runs = load(&dir).unwrap();
        assert_eq!(runs.len(), 1);
        let l = &runs[0].scalars["loss"];
        assert_eq!(l.len(), 5);
        assert_eq!(l[4].0, 40.0);
        assert!((l[1].1 - 0.5).abs() < 1e-7);
        assert_eq!(runs[0].skipped, 1);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn smoothing_matches_tensorboard() {
        // TensorBoard: last = last*w + (1-w)*v; debiased by 1 - w^n.
        let s = smooth(&[1.0, 2.0, 3.0], 0.6);
        assert!((s[0] - 1.0).abs() < 1e-12);
        assert!((s[1] - (0.6 * 0.4 + 0.4 * 2.0) / (1.0 - 0.36)).abs() < 1e-12);
    }

    #[test]
    fn wandb_config_values() {
        let c = wandb_config("_wandb:\n  value:\n    cli_version: 0.1\nlr:\n  desc: null\n  value: 0.0003\nepochs:\n  value: 3\n");
        assert_eq!(c, vec![("lr".to_string(), "0.0003".to_string()), ("epochs".to_string(), "3".to_string())]);
    }
}
