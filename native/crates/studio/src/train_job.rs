//! Training runs for the Train view, the CLI and the API: datasets from the Datasets tab turned
//! into tensors (pictures, tables, text through the model's tokenizer), network presets sized
//! to the data, a memory-guarded cancellable job that streams the engine's events, and the
//! record each run leaves in the results store.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use modeldive_core::datasets::{self, parquet::ParquetFile};
use modeldive_core::{bail, obj, Error, Json, Result};
use modeldive_engine::tokenizer::Tokenizer;
use modeldive_engine::train::params::Rng;
use modeldive_engine::train::run::{self, Control, Data, Estimate, Event, Examples, Recipe, Task, Trainer};

/// Text ↔ ids for language runs: the model's tokenizer, or bytes for models built from a config.
#[derive(Clone)]
pub enum Tok {
    Bytes,
    Hf(Arc<Tokenizer>),
}

impl Tok {
    pub fn encode(&self, s: &str) -> Vec<u32> {
        match self {
            Tok::Bytes => s.bytes().map(u32::from).collect(),
            Tok::Hf(t) => t.encode_bare(s),
        }
    }
    pub fn decode(&self, ids: &[u32]) -> String {
        match self {
            Tok::Bytes => String::from_utf8_lossy(&ids.iter().map(|&i| i.min(255) as u8).collect::<Vec<u8>>()).into_owned(),
            Tok::Hf(t) => t.decode(ids, false),
        }
    }
    pub fn vocab(&self) -> usize {
        match self {
            Tok::Bytes => 256,
            Tok::Hf(t) => t.vocab_size(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DataOpts {
    pub path: PathBuf,
    /// Rows to read at most.
    pub rows: usize,
    pub val_fraction: f32,
    pub seed: u64,
    /// Tokens per window for language data.
    pub seq_len: usize,
    /// The column to predict; guessed (`guess_label`) when not given.
    pub label: Option<String>,
    pub text: Option<String>,
}

impl DataOpts {
    pub fn new(path: &Path) -> DataOpts {
        DataOpts { path: path.to_path_buf(), rows: 20_000, val_fraction: 0.1, seed: 0, seq_len: 64, label: None, text: None }
    }
    pub fn from_json(path: &Path, j: &Json) -> DataOpts {
        let mut o = DataOpts::new(path);
        let u = |k: &str| j.get(k).and_then(Json::as_i64).map(|v| v.max(0) as usize);
        if let Some(v) = u("rows") {
            o.rows = v.max(1);
        }
        if let Some(v) = j.get("val_fraction").and_then(Json::as_f64) {
            o.val_fraction = v.clamp(0.0, 0.9) as f32;
        }
        if let Some(v) = u("seed") {
            o.seed = v as u64;
        }
        if let Some(v) = u("seq_len") {
            o.seq_len = v.clamp(4, 4096);
        }
        let word = |k: &str| j.get(k).and_then(Json::as_str).map(str::trim).filter(|s| !s.is_empty()).map(String::from);
        o.label = word("label");
        o.text = word("text");
        o
    }
}

/// All rows of a dataset file up to `limit` (Parquet read group by group; others through the
/// Datasets reader, which samples past its limit).
pub fn read_rows(path: &Path, limit: usize) -> Result<Vec<Json>> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if ext == "parquet" {
        let mut f = ParquetFile::open(path)?;
        let mut rows = Vec::new();
        for g in 0..f.row_groups.len() {
            rows.extend(f.read_row_group(g)?);
            if rows.len() >= limit {
                rows.truncate(limit);
                break;
            }
        }
        return Ok(rows);
    }
    if matches!(ext.as_str(), "txt" | "md" | "markdown" | "rst") {
        return Ok(vec![obj! { "text" => std::fs::read_to_string(path)? }]);
    }
    let ds = datasets::open(path, limit)?;
    Ok(ds.rows)
}

fn pick(cols: &[String], preferred: &[&str], given: &Option<String>) -> Option<String> {
    if let Some(g) = given {
        return Some(g.clone());
    }
    preferred.iter().find_map(|p| cols.iter().find(|c| c.eq_ignore_ascii_case(p)).cloned())
}

fn columns(row: &Json) -> Vec<String> {
    row.as_object().map(|o| o.iter().map(|(k, _)| k.clone()).collect()).unwrap_or_default()
}

/// Names people give to the column with the answer.
const LABEL_NAMES: [&str; 13] = ["label", "labels", "class", "target", "y", "fine_label", "coarse_label", "category", "species", "outcome", "result", "answer", "kind"];
const TEXT_NAMES: [&str; 5] = ["text", "content", "sentence", "document", "body"];

/// Nothing written in the cell.
fn empty(v: Option<&Json>) -> bool {
    v.is_none_or(|v| v.is_null() || v.as_str().is_some_and(|s| s.trim().is_empty()) || v.as_f64().is_some_and(f64::is_nan))
}

/// A cell as the name of a class.
fn class_name(v: &Json) -> String {
    v.as_str().map(|s| s.trim().to_string()).unwrap_or_else(|| v.to_compact())
}

/// Columns whose filled cells are numbers in at least 9 rows of 10 (a word here and there is a
/// mistake in the data, not another kind of column). Row numbers are not facts about the row.
fn number_columns(rows: &[Json], cols: &[String]) -> Vec<String> {
    let counter = |c: &str| matches!(c.to_ascii_lowercase().as_str(), "" | "id" | "index" | "row" | "unnamed: 0");
    cols.iter()
        .filter(|c| {
            let filled = rows.iter().filter(|r| !empty(r.get(c))).count();
            let numbers = rows.iter().filter(|r| r.get(c).and_then(Json::as_f64).is_some_and(f64::is_finite)).count();
            !counter(c) && numbers > 0 && numbers * 10 >= filled * 9
        })
        .cloned()
        .collect()
}

/// The column a table is most likely meant to predict: one with a usual name, else a column of
/// words with few different values (the last one, or the one with the fewest), else a last column
/// of numbers with few different values.
pub fn guess_label(rows: &[Json]) -> Option<String> {
    let cols = columns(rows.first()?);
    if let Some(c) = pick(&cols, &LABEL_NAMES, &None) {
        return Some(c);
    }
    let kinds = |c: &String| rows.iter().filter(|r| !empty(r.get(c))).map(|r| class_name(r.get(c).unwrap_or(&Json::Null))).collect::<std::collections::BTreeSet<_>>().len();
    let few = |n: usize| (2..=20).contains(&n) && n * 2 <= rows.len();
    let numbers = number_columns(rows, &cols);
    let last = cols.last()?;
    if few(kinds(last)) {
        return Some(last.clone());
    }
    cols.iter().filter(|c| !numbers.contains(c) && !rows.iter().take(50).any(|r| r.get(c).is_some_and(is_picture))).map(|c| (kinds(c), c)).filter(|(n, _)| few(*n)).min_by_key(|(n, _)| *n).map(|(_, c)| c.clone())
}

/// What a dataset offers to a run: its columns and the one that would be predicted.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Columns {
    pub names: Vec<String>,
    pub label: Option<String>,
    /// Plain text to continue, with nothing to predict but the next token.
    pub text: bool,
    pub pictures: bool,
    /// Every row was read: the set is small.
    pub small: bool,
}

const LOOK: usize = 1000;

/// Reads the start of a file to fill the label picker.
pub fn look_at(path: &Path) -> Result<Columns> {
    let rows = read_rows(path, LOOK)?;
    let Some(first) = rows.first() else { bail!("{} has no rows", path.display()) };
    let names = columns(first);
    let label = guess_label(&rows);
    let text = label.is_none() && (pick(&names, &TEXT_NAMES, &None).is_some() || names.iter().any(|c| first.get(c).and_then(Json::as_str).is_some_and(|s| s.len() > 20)));
    let pictures = names.iter().any(|c| first.get(c).is_some_and(is_picture));
    Ok(Columns { names, label, text, pictures, small: rows.len() < LOOK })
}

/// Answers of a table as class numbers: the names in a steady order, and each row's number.
/// `fixed` keeps the order an earlier run gave them.
fn classes(values: &[Json], fixed: &[String]) -> (Vec<String>, Vec<Option<i64>>) {
    let mut names: Vec<String> = fixed.to_vec();
    if names.is_empty() {
        names = values.iter().map(class_name).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        if values.iter().all(|v| v.as_f64().is_some()) {
            names.sort_by(|a, b| a.parse::<f64>().unwrap_or(0.0).total_cmp(&b.parse::<f64>().unwrap_or(0.0)));
        }
    }
    let ids = values.iter().map(|v| names.iter().position(|n| *n == class_name(v)).map(|k| k as i64)).collect();
    (names, ids)
}

fn mean_sd(v: impl Iterator<Item = f64> + Clone) -> (f64, f64) {
    let n = v.clone().count().max(1) as f64;
    let m = v.clone().sum::<f64>() / n;
    let sd = (v.map(|x| (x - m).powi(2)).sum::<f64>() / n).sqrt();
    // A column that never changes says nothing: leave it at 0, do not blow it up.
    (m, if sd > 1e-9 * m.abs().max(1.0) { sd } else { 1.0 })
}

fn list_f(v: &[f64]) -> Json {
    Json::Array(v.iter().map(|&x| Json::from(x)).collect())
}
fn list_s(v: &[String]) -> Json {
    Json::Array(v.iter().map(|x| Json::from(x.as_str())).collect())
}
fn floats(j: Option<&Json>, key: &str) -> Vec<f64> {
    j.and_then(|j| j.get(key)).and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_f64).collect()).unwrap_or_default()
}
fn words(j: Option<&Json>, key: &str) -> Vec<String> {
    j.and_then(|j| j.get(key)).and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_str).map(String::from).collect()).unwrap_or_default()
}

fn is_picture(v: &Json) -> bool {
    v.get("bytes").is_some()
}

/// Decodes a PNG picture to channel-major floats in 0..1 (`channels` = 1 or 3).
fn picture(v: &Json) -> Option<(usize, usize, Vec<[f32; 3]>)> {
    let raw = datasets::bytes_of(v)?;
    let (w, h, px) = modeldive_ui::png::decode(&raw)?;
    let rgb = px.iter().map(|&p| [((p >> 16) & 255) as f32 / 255.0, ((p >> 8) & 255) as f32 / 255.0, (p & 255) as f32 / 255.0]).collect();
    Some((w, h, rgb))
}

/// Splits `n` examples into train / validation index lists with a seeded shuffle.
pub(crate) fn split(n: usize, val: f32, seed: u64) -> (Vec<usize>, Vec<usize>) {
    let order = Rng::new(seed ^ 0xda7a).permutation(n);
    let nv = ((n as f32) * val).round() as usize;
    let nv = nv.min(n.saturating_sub(1));
    (order[nv..].to_vec(), order[..nv].to_vec())
}

fn take(x: &[f32], w: usize, idx: &[usize]) -> Vec<f32> {
    let mut out = Vec::with_capacity(idx.len() * w);
    for &i in idx {
        out.extend_from_slice(&x[i * w..(i + 1) * w]);
    }
    out
}

/// Builds training data from a dataset file. Pictures + label → classification of images;
/// numeric columns + label → classification (or regression for a real-valued target);
/// a text column → next-token windows through `tok`.
pub fn load_data(o: &DataOpts, tok: &Tok, progress: &dyn Fn(f32, &str)) -> Result<Data> {
    load_data_as(o, tok, None, progress)
}

/// `load_data`, with what an earlier run did to the numbers (`Data::prep`) instead of working it
/// out again: a resumed network must see its columns and classes as before.
pub fn load_data_as(o: &DataOpts, tok: &Tok, prep: Option<&Json>, progress: &dyn Fn(f32, &str)) -> Result<Data> {
    progress(0.0, "reading rows");
    let rows = read_rows(&o.path, o.rows)?;
    if rows.is_empty() {
        bail!("{} has no rows", o.path.display());
    }
    let name = o.path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let cols = columns(&rows[0]);
    for (what, c) in [("label", &o.label), ("text", &o.text)] {
        if let Some(c) = c.as_ref().filter(|c| !cols.contains(c)) {
            bail!("{name} has no column \"{c}\" for the {what}. Its columns are: {}", cols.join(", "));
        }
    }
    let text_named = pick(&cols, &TEXT_NAMES, &o.text);
    let given = o.label.clone().or_else(|| prep.and_then(|p| p.get("target")).and_then(Json::as_str).map(String::from).filter(|c| cols.contains(c)));
    let label = given.clone().or_else(|| if o.text.is_some() { None } else { guess_label(&rows) });
    let img_col = cols.iter().find(|c| is_picture(rows[0].get(c).unwrap_or(&Json::Null))).cloned();
    if img_col.is_some() && label.is_none() {
        bail!("{name}: no column says what is in each picture. Set the label column; the columns are: {}", cols.join(", "));
    }
    if let (Some(ic), Some(lc)) = (&img_col, &label) {
        // Pictures.
        let first = picture(rows[0].get(ic).unwrap()).ok_or_else(|| Error::new("The pictures are not PNG files; training reads PNG pictures"))?;
        let (w, h) = (first.0, first.1);
        let grey = rows.iter().take(50).filter_map(|r| r.get(ic).and_then(picture)).all(|(_, _, p)| p.iter().all(|c| c[0] == c[1] && c[1] == c[2]));
        let ch = if grey { 1 } else { 3 };
        let mut x = Vec::with_capacity(rows.len() * ch * w * h);
        let mut answers = Vec::with_capacity(rows.len());
        for (k, r) in rows.iter().enumerate() {
            let Some((pw, ph, px)) = r.get(ic).and_then(picture) else { continue };
            if empty(r.get(lc)) || pw != w || ph != h {
                continue;
            }
            for c in 0..ch {
                x.extend(px.iter().map(|p| p[c]));
            }
            answers.push(r.get(lc).cloned().unwrap_or(Json::Null));
            if k % 2000 == 0 {
                progress(k as f32 / rows.len() as f32, "decoding pictures");
            }
        }
        let n = answers.len();
        if n < 2 {
            bail!("{name}: fewer than two pictures of the same size have a value in \"{lc}\"");
        }
        let per = ch * w * h;
        // Numbered classes keep their numbers (a class that is missing here keeps its place).
        let numbered = answers.iter().all(|v| v.as_i64().is_some_and(|i| (0..10_000).contains(&i)));
        let (labels, y): (Vec<String>, Vec<i64>) = if numbered {
            let y: Vec<i64> = answers.iter().filter_map(Json::as_i64).collect();
            let fixed = words(prep, "classes");
            let k = y.iter().copied().max().unwrap_or(0) as usize + 1;
            (if fixed.len() >= k { fixed } else { label_names(k) }, y)
        } else {
            let (names, ids) = classes(&answers, &words(prep, "classes"));
            (names, ids.into_iter().map(|i| i.unwrap_or(-1)).collect())
        };
        let (tr, va) = split(n, o.val_fraction, o.seed);
        // Each colour by its mean and spread over the training pictures only.
        let (mut mean, mut sd) = (floats(prep, "mean"), floats(prep, "sd"));
        if mean.len() != ch || sd.len() != ch {
            (mean, sd) = (0..ch).map(|c| mean_sd(tr.iter().flat_map(|&i| x[i * per + c * w * h..i * per + (c + 1) * w * h].iter().map(|&v| v as f64)))).unzip();
        }
        for i in 0..n {
            for c in 0..ch {
                for v in &mut x[i * per + c * w * h..i * per + (c + 1) * w * h] {
                    *v = ((*v as f64 - mean[c]) / sd[c]) as f32;
                }
            }
        }
        let shape = vec![ch, h, w];
        let mk = |idx: &[usize]| Examples { x: take(&x, per, idx), shape: shape.clone(), y: idx.iter().map(|&i| y[i]).collect(), n: idx.len(), ..Default::default() };
        let prep = obj! { "target" => lc.as_str(), "classes" => list_s(&labels), "mean" => list_f(&mean), "sd" => list_f(&sd) };
        return Ok(Data { task: Some(Task::Classify), train: mk(&tr), val: mk(&va), classes: labels.len(), labels, image: Some((ch, h, w)), name, prep: Some(prep) });
    }
    let text_col = text_named.clone().or_else(|| cols.iter().find(|c| rows[0].get(c).and_then(Json::as_str).is_some_and(|s| s.len() > 20)).cloned());
    let mut numeric = words(prep, "features");
    if numeric.is_empty() {
        numeric = number_columns(&rows, &cols);
        numeric.retain(|c| Some(c) != label.as_ref());
    } else if let Some(c) = numeric.iter().find(|c| !cols.contains(c)) {
        bail!("{name} has no column \"{c}\", which this network learned from. Its columns are: {}", cols.join(", "));
    }
    // A column called "text" is there to be read, unless a label was asked for.
    let read = text_named.is_some() && given.is_none() && !label.as_ref().is_some_and(|l| LABEL_NAMES.contains(&l.to_ascii_lowercase().as_str()));
    if let (Some(lc), false, false) = (&label, numeric.is_empty(), read) {
        // A table.
        let mut x = Vec::new();
        let mut yv: Vec<Json> = Vec::new();
        for r in &rows {
            let vals: Option<Vec<f64>> = numeric.iter().map(|c| r.get(c).and_then(Json::as_f64).filter(|v| v.is_finite())).collect();
            let (Some(vals), false) = (vals, empty(r.get(lc))) else { continue };
            x.extend(vals);
            yv.push(r.get(lc).cloned().unwrap_or(Json::Null));
        }
        let n = yv.len();
        let f = numeric.len();
        if n < 2 {
            bail!("{name}: fewer than two rows have a number in every column ({}) and a value in \"{lc}\". Fill or remove the empty cells first", numeric.join(", "));
        }
        let skipped = rows.len() - n;
        if skipped > 0 {
            progress(0.5, &format!("{skipped} of {} rows left out: a value is missing", rows.len()));
        }
        let (tr, va) = split(n, o.val_fraction, o.seed);
        // Mean and spread of the training rows only: the validation rows stay unseen.
        let (mut mean, mut sd) = (floats(prep, "mean"), floats(prep, "sd"));
        if mean.len() != f || sd.len() != f {
            (mean, sd) = (0..f).map(|c| mean_sd(tr.iter().map(|&i| x[i * f + c]))).unzip();
        }
        let x: Vec<f32> = x.iter().enumerate().map(|(i, v)| ((v - mean[i % f]) / sd[i % f]) as f32).collect();
        let mut kept = obj! { "target" => lc.as_str(), "features" => list_s(&numeric), "mean" => list_f(&mean), "sd" => list_f(&sd) };
        let distinct = yv.iter().map(class_name).collect::<std::collections::BTreeSet<String>>().len();
        let amounts: Vec<f64> = yv.iter().filter_map(Json::as_f64).filter(|v| v.is_finite()).collect();
        let fraction = amounts.iter().any(|v| v.fract() != 0.0);
        let amount = match prep {
            Some(p) if p.get("target").is_some() => p.get("classes").is_none(),
            _ => amounts.len() == n && distinct > 20 && (fraction || distinct * 10 > n),
        };
        if amount {
            // The target in units of its own spread, so any unit (grams or tonnes) trains alike.
            let (tm, ts) = match (floats(prep, "target_mean").first(), floats(prep, "target_sd").first()) {
                (Some(&m), Some(&s)) => (m, s),
                _ => mean_sd(tr.iter().map(|&i| amounts[i])),
            };
            kept.insert("target_mean", list_f(&[tm]));
            kept.insert("target_sd", list_f(&[ts]));
            let mk = |idx: &[usize]| Examples { x: take(&x, f, idx), shape: vec![f], yf: idx.iter().map(|&i| ((amounts[i] - tm) / ts) as f32).collect(), n: idx.len(), ..Default::default() };
            return Ok(Data { task: Some(Task::Regress), train: mk(&tr), val: mk(&va), classes: 1, labels: vec![lc.clone()], image: None, name, prep: Some(kept) });
        }
        if distinct < 2 {
            bail!("{name}: every row has the same value in \"{lc}\", so there is nothing to tell apart. Choose another label column of: {}", cols.join(", "));
        }
        if distinct * 2 > n && distinct > 2 {
            bail!("{name}: \"{lc}\" has {distinct} different values in {n} rows, too many to learn as classes. Choose another label column of: {}", cols.join(", "));
        }
        let (labels, y) = classes(&yv, &words(prep, "classes"));
        let y: Vec<i64> = y.into_iter().map(|i| i.unwrap_or(-1)).collect();
        kept.insert("classes", list_s(&labels));
        let mk = |idx: &[usize]| Examples { x: take(&x, f, idx), shape: vec![f], y: idx.iter().map(|&i| y[i]).collect(), n: idx.len(), ..Default::default() };
        return Ok(Data { task: Some(Task::Classify), train: mk(&tr), val: mk(&va), classes: labels.len(), labels, image: None, name, prep: Some(kept) });
    }
    if given.is_some() && !read && numeric.is_empty() && o.text.is_none() {
        bail!("{name}: only columns of numbers can be learned from, and there is none beside \"{}\". The columns are: {}", given.unwrap_or_default(), cols.join(", "));
    }
    if text_col.is_none() && !numeric.is_empty() {
        bail!("{name}: which column should be predicted? Set the label column; the columns are: {}", cols.join(", "));
    }
    let Some(tc) = text_col else { bail!("{name}: no picture, table or text columns to train on. The columns are: {}", cols.join(", ")) };
    progress(0.2, "tokenising");
    let mut ids: Vec<u32> = Vec::new();
    for r in &rows {
        if let Some(s) = r.get(&tc).and_then(Json::as_str) {
            ids.extend(tok.encode(s));
            ids.extend(tok.encode("\n"));
        }
    }
    let t = o.seq_len;
    let windows = ids.len().saturating_sub(1) / t;
    if windows < 2 {
        bail!("{name}: {} tokens is too little text for windows of {t}", ids.len());
    }
    let mut flat = Vec::with_capacity(windows * (t + 1));
    for k in 0..windows {
        flat.extend_from_slice(&ids[k * t..k * t + t + 1]);
    }
    let (tr, va) = split(windows, o.val_fraction, o.seed);
    let mk = |idx: &[usize]| {
        let mut tokens = Vec::with_capacity(idx.len() * (t + 1));
        for &i in idx {
            tokens.extend_from_slice(&flat[i * (t + 1)..(i + 1) * (t + 1)]);
        }
        Examples { tokens, shape: vec![t], n: idx.len(), ..Default::default() }
    };
    Ok(Data { task: Some(Task::Language), train: mk(&tr), val: mk(&va), classes: tok.vocab(), labels: Vec::new(), image: None, name, prep: None })
}

fn label_names(n: usize) -> Vec<String> {
    (0..n).map(|i| i.to_string()).collect()
}

pub const PRESETS: [&str; 5] = ["mlp", "cnn", "lstm", "gru", "decoder"];

/// A network sized to the data: an MLP or CNN for pictures and tables, an LSTM/GRU language
/// model or a 2-layer decoder transformer (built from a config) for text.
pub fn preset_spec(preset: &str, data: &Data, vocab: usize) -> Result<Json> {
    let classes = data.classes.max(1);
    let l = |t: &str| obj! { "type" => t };
    let lin = |i: usize, o: usize| obj! { "type" => "linear", "in" => i, "out" => o };
    let input: Vec<usize> = data.train.shape.clone();
    let input_json = Json::Array(input.iter().map(|&v| Json::from(v as i64)).collect());
    let out_w = if data.task == Some(Task::Regress) { data.train.yf.len() / data.train.n.max(1) } else { classes };
    Ok(match (preset, data.task) {
        ("decoder", Some(Task::Language)) => obj! { "decoder" => obj! {
            "model_type" => "llama", "vocab_size" => vocab, "hidden_size" => 128, "num_hidden_layers" => 2, "num_attention_heads" => 4,
            "num_key_value_heads" => 2, "intermediate_size" => 344, "max_position_embeddings" => data.train.shape[0].max(64), "rms_norm_eps" => 1e-6, "rope_theta" => 10000.0, "tie_word_embeddings" => true,
        } },
        ("lstm" | "gru", Some(Task::Language)) => obj! { "input" => input_json, "layers" => Json::Array(vec![
            obj! { "type" => "embedding", "vocab" => vocab, "dim" => 64 }, obj! { "type" => preset, "in" => 64, "hidden" => 128 }, lin(128, vocab)]) },
        (_, Some(Task::Language)) => bail!("For text, pick the decoder, LSTM or GRU preset"),
        ("cnn", _) if data.image.is_some() => {
            let (c, h, w) = data.image.unwrap();
            let (h4, w4) = (h / 4, w / 4);
            obj! { "input" => input_json, "layers" => Json::Array(vec![
                obj! { "type" => "conv2d", "in" => c, "out" => 32, "k" => 3, "pad" => 1 }, l("relu"), obj! { "type" => "maxpool", "k" => 2 },
                obj! { "type" => "conv2d", "in" => 32, "out" => 64, "k" => 3, "pad" => 1 }, l("relu"), obj! { "type" => "maxpool", "k" => 2 },
                l("flatten"), lin(64 * h4 * w4, 128), l("relu"), lin(128, out_w)]) }
        }
        ("cnn", _) => bail!("The CNN preset needs pictures"),
        _ => {
            let f: usize = input.iter().product();
            obj! { "input" => input_json, "layers" => Json::Array(vec![l("flatten"), lin(f, 128), l("relu"), lin(128, 64), l("relu"), lin(64, out_w)]) }
        }
    })
}

/// A designed network fitted to the data it meets: a decoder takes the tokenizer's vocabulary
/// and the window length; a stack must take the data's input shape.
pub fn designed_spec(spec: &Json, data: &Data, vocab: usize) -> Result<Json> {
    let mut s = spec.clone();
    if let Some(mut c) = s.get("decoder").cloned() {
        if data.task != Some(Task::Language) {
            bail!("This design is a language model; choose a text dataset");
        }
        c.insert("vocab_size", vocab);
        let ctx = c.get("max_position_embeddings").and_then(Json::as_i64).unwrap_or(0) as usize;
        c.insert("max_position_embeddings", ctx.max(data.train.shape[0]));
        s.insert("decoder", c);
        return Ok(s);
    }
    let want: Vec<usize> = s.get("input").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_i64).map(|v| v as usize).collect()).unwrap_or_default();
    if data.task == Some(Task::Language) {
        // Token windows: the design's first block reads token ids of the window length.
        s.insert("input", Json::Array(data.train.shape.iter().map(|&v| Json::from(v as i64)).collect()));
        return Ok(s);
    }
    if want.iter().product::<usize>() != data.train.shape.iter().product::<usize>() {
        bail!("The design takes input {want:?} but the dataset gives {:?}; change the design's input shape", data.train.shape);
    }
    s.insert("input", Json::Array(data.train.shape.iter().map(|&v| Json::from(v as i64)).collect()));
    Ok(s)
}

/// What a run trains: a preset sized to the data, a model on disk (full fine-tune of a
/// Llama-family checkpoint), or a checkpoint to resume.
#[derive(Debug, Clone)]
pub enum Source {
    Preset(String),
    Weights(PathBuf),
    Resume(PathBuf),
    /// A network designed in Build → Design: a trainer spec (`{"decoder": config}` or
    /// `{"input", "layers"}`). A decoder's vocabulary follows the byte tokenizer.
    Spec(Json),
}

#[derive(Debug, Clone)]
pub struct Plan {
    pub source: Source,
    pub data: DataOpts,
    pub recipe: Json,
    pub out_dir: PathBuf,
    pub prompts: Vec<String>,
    /// Where initial weights are written (parity scripts start PyTorch from them).
    pub dump: bool,
}

impl Plan {
    pub fn label(&self) -> String {
        let m = match &self.source {
            Source::Preset(p) => p.clone(),
            Source::Spec(_) => "design".to_string(),
            Source::Weights(p) | Source::Resume(p) => p.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
        };
        let opt = self.recipe.get("optimizer").and_then(Json::as_str).unwrap_or("adamw");
        let lr = self.recipe.get("lr").and_then(Json::as_f64).unwrap_or(1e-3);
        format!("{m} · {} · {opt} {lr}", self.data.path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default())
    }
}

/// The folder of a Llama-family model for full fine-tuning, with its config.
fn model_folder(p: &Path) -> PathBuf {
    if p.is_dir() {
        p.to_path_buf()
    } else {
        p.parent().map(Path::to_path_buf).unwrap_or_default()
    }
}

/// The files that make up a tokenizer beside a model's weights.
const TOKENIZER_FILES: [&str; 9] = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json", "chat_template.jinja", "tokenizer.model", "generation_config.json"];

/// The folder whose tokenizer a run uses: the one the recipe names (`tokenizer`: a folder or its
/// tokenizer.json), else the model's own. None = plain bytes.
pub fn tokenizer_folder(source: &Source, recipe: &Json) -> Option<PathBuf> {
    if let Some(t) = recipe.get("tokenizer").and_then(Json::as_str).filter(|t| !t.trim().is_empty()) {
        return Some(model_folder(Path::new(t.trim())));
    }
    match source {
        Source::Weights(p) | Source::Resume(p) => Some(model_folder(p)).filter(|f| f.join("tokenizer.json").exists()),
        Source::Preset(_) | Source::Spec(_) => None,
    }
}

pub fn tokenizer_for(source: &Source, recipe: &Json) -> Result<Tok> {
    match tokenizer_folder(source, recipe) {
        Some(f) => Ok(Tok::Hf(Arc::new(Tokenizer::open(&f)?))),
        None => Ok(Tok::Bytes),
    }
}

/// The byte tokenizer as a `tokenizer.json` other programs read too: 256 tokens, one for each
/// byte, the number being the byte itself.
pub fn byte_tokenizer() -> Json {
    let vocab = Json::Object(crate::design::tokenizer::byte_chars().iter().enumerate().map(|(b, c)| (c.to_string(), Json::from(b))).collect());
    obj! {
        "version" => "1.0", "truncation" => Json::Null, "padding" => Json::Null, "added_tokens" => Json::Array(vec![]), "normalizer" => Json::Null,
        "pre_tokenizer" => obj! { "type" => "ByteLevel", "add_prefix_space" => false, "trim_offsets" => true, "use_regex" => false },
        "post_processor" => Json::Null, "decoder" => obj! { "type" => "ByteLevel", "add_prefix_space" => false, "trim_offsets" => true, "use_regex" => false },
        "model" => obj! { "type" => "BPE", "dropout" => Json::Null, "unk_token" => Json::Null, "continuing_subword_prefix" => Json::Null, "end_of_word_suffix" => Json::Null, "fuse_unk" => false, "byte_fallback" => false, "vocab" => vocab, "merges" => Json::Array(vec![]) },
    }
}

/// Puts the tokenizer a language model learns with beside its checkpoints, so that they open in
/// Chat, Generate and Eval and convert to GGUF.
fn write_tokenizer(from: Option<&Path>, out: &Path) -> Result<()> {
    let Some(from) = from else {
        modeldive_core::map::atomic_write(&out.join("tokenizer.json"), byte_tokenizer().to_compact().as_bytes())?;
        let config = obj! { "tokenizer_class" => "PreTrainedTokenizerFast", "add_bos_token" => false, "add_eos_token" => false, "clean_up_tokenization_spaces" => false };
        modeldive_core::map::atomic_write(&out.join("tokenizer_config.json"), config.to_pretty().as_bytes())?;
        return Ok(());
    };
    for f in TOKENIZER_FILES {
        let (a, b) = (from.join(f), out.join(f));
        if a.is_file() && a != b {
            std::fs::copy(&a, &b)?;
        }
    }
    Ok(())
}

/// Builds the trainer and the data for a plan.
pub fn build(plan: &Plan, progress: &dyn Fn(f32, &str)) -> Result<(Trainer, Data, Tok)> {
    // The recipe first: a misspelt key should not wait for the data to be read.
    let mut recipe = Recipe::from_json(&plan.recipe)?;
    if let Source::Resume(p) = &plan.source {
        if !p.is_file() {
            bail!("There is no checkpoint at {}", p.display());
        }
    }
    let tok = tokenizer_for(&plan.source, &plan.recipe)?;
    let mut data_opts = plan.data.clone();
    if let Some(s) = plan.recipe.get("seed").and_then(Json::as_i64) {
        data_opts.seed = s as u64;
    }
    if data_opts.label.is_none() {
        data_opts.label = plan.recipe.get("label").and_then(Json::as_str).filter(|s| !s.trim().is_empty()).map(String::from);
    }
    // A resumed network sees its columns as it did before.
    let earlier = match &plan.source {
        Source::Resume(p) => modeldive_core::readers::open(p)?.metadata().get("prep").and_then(Json::as_str).and_then(|s| Json::parse(s).ok()),
        _ => None,
    };
    let data = load_data_as(&data_opts, &tok, earlier.as_ref(), progress)?;
    let task = data.task.unwrap_or(Task::Classify);
    if data.image.is_none() {
        recipe.augment = false;
    }
    let mut trainer = match &plan.source {
        Source::Resume(p) => {
            let mut t = Trainer::resume(p)?;
            if t.task != task {
                bail!("This checkpoint was trained for another kind of data ({}), not {}", t.task.name(), data.name);
            }
            // A resumed run keeps its recipe except for what is asked again.
            if plan.recipe.get("epochs").is_some() {
                t.recipe.epochs = recipe.epochs;
            }
            t
        }
        Source::Preset(name) => Trainer::new(&preset_spec(name, &data, tok.vocab())?, recipe, task)?,
        Source::Spec(spec) => Trainer::new(&designed_spec(spec, &data, tok.vocab())?, recipe, task)?,
        Source::Weights(p) => {
            let folder = model_folder(p);
            let config = Json::parse(&std::fs::read_to_string(folder.join("config.json")).map_err(|e| Error::new(format!("{}: no config.json ({e})", folder.display())))?)?;
            if task != Task::Language {
                bail!("Full fine-tuning of a language model needs a text dataset");
            }
            let spec = obj! { "decoder" => config };
            let mut t = Trainer::new(&spec, recipe, task)?;
            let file = if p.is_file() { p.clone() } else { folder.clone() };
            let missing = t.load_weights(&file)?;
            let missing: Vec<&String> = missing.iter().filter(|m| m.as_str() != "lm_head.weight").collect();
            if !missing.is_empty() {
                bail!("{} lacks {} tensors the model needs (first: {})", file.display(), missing.len(), missing[0]);
            }
            t
        }
    };
    if task == Task::Language && tok.vocab() > trainer_vocab(&trainer) {
        bail!("The tokenizer has {} tokens but the model only {}", tok.vocab(), trainer_vocab(&trainer));
    }
    trainer.prompts = if task == Task::Language {
        let ps = if plan.prompts.is_empty() { vec!["The model".to_string(), "Training".to_string()] } else { plan.prompts.clone() };
        ps.iter().map(|p| tok.encode(p)).filter(|v| !v.is_empty()).collect()
    } else {
        Vec::new()
    };
    trainer.prep = data.prep.clone();
    trainer.out_dir = Some(plan.out_dir.clone());
    std::fs::create_dir_all(&plan.out_dir)?;
    if plan.dump {
        trainer.save(&plan.out_dir.join("init.safetensors"))?;
        dump_data(&data, &plan.out_dir.join("data.safetensors"))?;
    }
    Ok((trainer, data, tok))
}

fn trainer_vocab(t: &Trainer) -> usize {
    match &t.net {
        run::Net::Decoder(d) => d.cfg.vocab,
        run::Net::Stack(s) => s.layers.iter().find_map(|l| if let modeldive_engine::train::nets::Layer::Embedding { vocab, .. } = l { Some(*vocab) } else { None }).unwrap_or(usize::MAX),
    }
}

/// Writes the data as tensors (train_x, train_y, val_x, val_y or train_tokens, val_tokens) so a
/// PyTorch reference trains on exactly the same numbers.
pub fn dump_data(d: &Data, path: &Path) -> Result<()> {
    let mut t: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    for (name, e) in [("train", &d.train), ("val", &d.val)] {
        if !e.tokens.is_empty() {
            t.push((format!("{name}_tokens"), vec![e.n, e.shape[0] + 1], e.tokens.iter().map(|&v| v as f32).collect()));
            continue;
        }
        let mut s = vec![e.n];
        s.extend_from_slice(&e.shape);
        t.push((format!("{name}_x"), s, e.x.clone()));
        if !e.y.is_empty() {
            t.push((format!("{name}_y"), vec![e.n], e.y.iter().map(|&v| v as f32).collect()));
        }
        if !e.yf.is_empty() {
            t.push((format!("{name}_yf"), vec![e.yf.len()], e.yf.clone()));
        }
    }
    let refs: Vec<(String, Vec<usize>, &[f32])> = t.iter().map(|(a, b, c)| (a.clone(), b.clone(), &c[..])).collect();
    modeldive_engine::interp::write_safetensors(path, &refs, &[("classes", &d.classes.to_string())])
}

/// What the job sends to the view.
#[derive(Debug, Clone)]
pub enum Msg {
    Ready { params: usize, layers: Vec<String>, task: Task, classes: usize, labels: Vec<String>, train: usize, val: usize, total_steps: usize, prompts: Vec<String>, out_dir: PathBuf },
    Estimate(Estimate),
    Event(Event),
    /// Decoded generations at an eval step (text models).
    Samples(usize, Vec<String>),
    Failed(String),
}

/// Memory the machine can give a run (installed RAM minus a margin).
pub fn memory_budget() -> u64 {
    let installed = modeldive_ui::sys::memory_installed().unwrap_or(8 << 30);
    installed / 10 * 6
}

/// Estimates a plan without training (data, model, one probe step).
pub fn estimate(plan: &Plan, progress: &dyn Fn(f32, &str)) -> Result<(Estimate, Data, usize, Vec<String>)> {
    let mut p = plan.clone();
    p.dump = false;
    p.out_dir = std::env::temp_dir().join("modeldive-train-estimate");
    let (mut t, data, _) = build(&p, progress)?;
    progress(0.9, "probing one step");
    let e = run::estimate(&mut t, &data)?;
    Ok((e, data, t.params.count(), t.net.layer_names()))
}

/// Runs a plan to the end on this thread, sending messages; `control` pauses and stops it.
pub fn run_plan(plan: &Plan, control: &Control, send: &dyn Fn(Msg) -> bool, progress: &dyn Fn(f32, &str)) -> Result<Trainer> {
    let (mut t, data, tok) = build(plan, progress)?;
    let est = run::estimate(&mut t, &data)?;
    let budget = memory_budget();
    if est.total() as u64 > budget {
        bail!("This run needs about {} MB (weights, gradients, optimiser state and activations) but the memory guard allows {} MB; lower the batch or the model size", est.total() >> 20, budget >> 20);
    }
    let total = t.recipe.total_steps(data.train.n);
    if t.task == Task::Language {
        write_tokenizer(tokenizer_folder(&plan.source, &plan.recipe).as_deref(), &plan.out_dir)?;
    }
    let mut ended = Ended::new(&plan.out_dir, &plan.recipe);
    let prompts = t.prompts.iter().map(|p| tok.decode(p)).collect();
    send(Msg::Ready { params: t.params.count(), layers: t.net.layer_names(), task: t.task, classes: data.classes, labels: data.labels.clone(), train: data.train.n, val: data.val.n, total_steps: total, prompts, out_dir: plan.out_dir.clone() });
    send(Msg::Estimate(est));
    let mut cb = |e: Event| {
        ended.see(&e);
        if let Event::Eval(ev) = &e {
            if !ev.samples.is_empty() {
                let texts = ev.samples.iter().map(|s| tok.decode(s)).collect();
                send(Msg::Samples(ev.step, texts));
            }
            progress(ev.step as f32 / total.max(1) as f32, &format!("step {} / {total}", ev.step));
        }
        if let Event::Step(s) = &e {
            if s.step % 10 == 0 {
                progress(s.step as f32 / total.max(1) as f32, &format!("step {} / {total} · loss {:.4}", s.step, s.loss));
            }
        }
        if !send(Msg::Event(e)) {
            control.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    };
    t.run(&data, control, &mut cb)?;
    ended.log(true);
    ended.note(t.task.name(), &plan.label(), &plan.out_dir, &plan.data.path);
    Ok(t)
}

/// What the journal keeps of a run (also of a fine-tune).
#[derive(Debug, Default)]
pub struct Ended {
    pub val_loss: Option<f64>,
    pub accuracy: Option<f64>,
    pub steps: usize,
    pub stopped: bool,
    pub checkpoint: String,
    /// The curves, kept beside the run as `trainer_state.json` (the common format of trainers, so
    /// Training runs and other programs read them), rewritten at most every two seconds.
    folder: PathBuf,
    settings: Json,
    history: Vec<Json>,
    /// Log every n-th step; doubles when the history grows long.
    every: usize,
    written: Option<std::time::Instant>,
}

impl Ended {
    pub fn new(folder: &Path, settings: &Json) -> Ended {
        Ended { folder: folder.to_path_buf(), settings: settings.clone(), every: 1, ..Default::default() }
    }
    pub fn step(&mut self, step: usize, loss: f32, lr: f32) {
        self.steps = step;
        if step.is_multiple_of(self.every.max(1)) && loss.is_finite() {
            self.history.push(obj! { "step" => step, "loss" => loss as f64, "learning_rate" => lr as f64 });
            if self.history.len() > 4000 {
                self.every = self.every.max(1) * 2;
                let every = self.every as i64;
                self.history.retain(|h| h.get("eval_loss").is_some() || h.get("step").and_then(Json::as_i64).unwrap_or(0) % every == 0);
            }
        }
        self.log(false);
    }
    pub fn eval(&mut self, step: usize, loss: f32, accuracy: Option<f32>) {
        self.score(loss, accuracy);
        if loss.is_finite() {
            let mut row = obj! { "step" => step, "eval_loss" => loss as f64 };
            if let Some(a) = accuracy {
                row.insert("eval_accuracy", a as f64);
            }
            self.history.push(row);
        }
        self.log(false);
    }
    /// Writes the curves so far. A disk that refuses does not stop the training.
    pub fn log(&mut self, now: bool) {
        if self.history.is_empty() || (!now && self.written.is_some_and(|t| t.elapsed().as_secs() < 2)) {
            return;
        }
        self.written = Some(std::time::Instant::now());
        let mut j = Json::object();
        for (k, v) in self.settings.as_object().unwrap_or(&[]) {
            j.insert(k.clone(), v.clone());
        }
        j.insert("global_step", self.steps);
        j.insert("log_history", Json::Array(self.history.clone()));
        let to = self.folder.join("trainer_state.json");
        let part = self.folder.join(".trainer_state.part");
        if std::fs::create_dir_all(&self.folder).and_then(|()| std::fs::write(&part, j.to_compact())).is_ok() {
            let _ = std::fs::rename(&part, &to);
        }
    }
    fn see(&mut self, e: &Event) {
        match e {
            Event::Eval(v) => self.eval(v.step, v.loss, v.accuracy),
            Event::Checkpoint { path, .. } => self.checkpoint = path.to_string_lossy().to_string(),
            Event::Done { steps, stopped, .. } => (self.steps, self.stopped) = (*steps, *stopped),
            Event::Step(s) => self.step(s.step, s.loss, s.lr),
        }
    }
    /// Keeps the best of each.
    pub fn score(&mut self, loss: f32, accuracy: Option<f32>) {
        if loss.is_finite() {
            self.val_loss = Some(self.val_loss.map_or(loss as f64, |b| b.min(loss as f64)));
        }
        if let Some(a) = accuracy {
            self.accuracy = Some(self.accuracy.map_or(a as f64, |b| b.max(a as f64)));
        }
    }
    pub fn note(&self, task: &str, run: &str, folder: &Path, dataset: &Path) {
        let opt = |v: Option<f64>| v.map_or(Json::Null, Json::from);
        crate::journal::note(crate::journal::TRAINED, obj! {
            "task" => task, "run" => run, "folder" => folder.to_string_lossy().to_string(), "checkpoint" => self.checkpoint.as_str(), "dataset" => dataset.to_string_lossy().to_string(),
            "steps" => self.steps, "stopped" => self.stopped, "val_loss" => opt(self.val_loss), "accuracy" => opt(self.accuracy),
        });
    }
}

/// The run's record for the results store (curves kept, downsampled, in `detail`).
pub fn record(label: &str, model: &str, steps: &[run::StepEvent], evals: &[run::EvalEvent], seconds: f64, recipe: &Json, extra: Json) -> crate::results::Record {
    let mut metrics = Vec::new();
    if let Some(s) = steps.last() {
        metrics.push(("train_loss".to_string(), s.loss as f64));
        metrics.push(("steps".to_string(), s.step as f64));
    }
    if let Some(e) = evals.last() {
        metrics.push(("val_loss".to_string(), e.loss as f64));
        if let Some(a) = e.accuracy {
            metrics.push(("accuracy".to_string(), a as f64));
        }
    }
    metrics.push(("seconds".to_string(), seconds));
    if !steps.is_empty() {
        metrics.push(("step_ms".to_string(), steps.iter().map(|s| s.seconds).sum::<f64>() / steps.len() as f64 * 1000.0));
    }
    let every = steps.len().div_ceil(400).max(1);
    let curve: Vec<Json> = steps.iter().step_by(every).map(|s| Json::Array(vec![Json::from(s.step as i64), Json::from(s.loss as f64)])).collect();
    let val: Vec<Json> = evals.iter().map(|e| Json::Array(vec![Json::from(e.step as i64), Json::from(e.loss as f64), Json::from(e.accuracy.map_or(-1.0, |a| a as f64))])).collect();
    let mut r = crate::results::Record::new("train", model, label, metrics);
    r.detail = obj! { "loss" => Json::Array(curve), "val" => Json::Array(val), "recipe" => recipe.clone(), "extra" => extra };
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("modeldive-chain-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn plan(source: Source, data: &Path, recipe: Json, out: &Path) -> Plan {
        Plan { source, data: DataOpts::from_json(data, &recipe), recipe, out_dir: out.to_path_buf(), prompts: vec!["The ".into()], dump: false }
    }

    fn newest(dir: &Path) -> PathBuf {
        let mut v: Vec<PathBuf> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).filter(|p| { let n = p.file_name().unwrap().to_string_lossy().to_string(); n.starts_with("step-") && n.ends_with(".safetensors") && !n.contains(".optim.") }).collect();
        v.sort();
        v.pop().expect("a checkpoint")
    }

    fn go(p: &Plan) -> Result<(PathBuf, Option<f32>)> {
        let acc = std::cell::Cell::new(None);
        run_plan(p, &Control::default(), &|m| { if let Msg::Event(Event::Eval(e)) = m { acc.set(e.accuracy); } true }, &|_, _| {})?;
        Ok((newest(&p.out_dir), acc.get()))
    }

    #[test]
    fn the_answer_column_is_guessed_or_named() {
        let rows = |s: &str| Json::parse(s).unwrap().as_array().unwrap().to_vec();
        assert_eq!(guess_label(&rows(r#"[{"a":1,"species":"x","b":2}]"#)).as_deref(), Some("species"));
        // No usual name: a word column with few values, wherever it stands.
        let table: Vec<Json> = (0..40).map(|i| obj! { "size" => i as f64 * 1.5, "colour" => if i % 2 == 0 { "red" } else { "blue" }, "price" => i as f64 + 0.25 }).collect();
        assert_eq!(guess_label(&table).as_deref(), Some("colour"));

        let d = folder("label");
        let csv = d.join("t.csv");
        std::fs::write(&csv, "a,b,note\n1,2,x1\n2,3,x2\n3,4,x3\n4,5,x4\n").unwrap();
        let mut o = DataOpts::new(&csv);
        let e = load_data(&o, &Tok::Bytes, &|_, _| {}).unwrap_err().to_string();
        assert!(e.contains("a, b, note"), "{e}");
        o.label = Some("nope".into());
        let e = load_data(&o, &Tok::Bytes, &|_, _| {}).unwrap_err().to_string();
        assert!(e.contains("nope") && e.contains("a, b, note"), "{e}");
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn the_sample_tables_of_the_app_train() {
        let d = folder("samples");
        for (name, text) in [("demo_models_dataset.csv", crate::views::data::DEMO_DATASET_CSV.to_string()), ("sample_models_database.csv", std::fs::read_to_string(crate::views::datatk::ensure_sample_database().unwrap()).unwrap())] {
            let csv = d.join(name);
            std::fs::write(&csv, text).unwrap();
            let c = look_at(&csv).unwrap();
            assert!(c.label.is_some(), "{name}: {c:?}");
            go(&plan(Source::Preset("mlp".into()), &csv, obj! { "epochs" => 2, "batch" => 8 }, &d.join("out"))).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn a_table_network_takes_raw_values_and_answers_with_class_names() {
        let d = folder("table");
        let csv = d.join("flowers.csv");
        std::fs::write(&csv, include_bytes!("../assets/practice/flowers.csv")).unwrap();
        let (file, acc) = go(&plan(Source::Preset("mlp".into()), &csv, obj! { "epochs" => 40, "batch" => 16, "lr" => 0.01, "warmup" => 10 }, &d.join("out"))).unwrap();
        assert!(acc.unwrap() > 0.85, "{acc:?}");

        // Mean and spread come from the training rows alone.
        let data = load_data(&DataOpts::from_json(&csv, &Json::object()), &Tok::Bytes, &|_, _| {}).unwrap();
        let w = data.train.shape[0];
        for c in 0..w {
            let m = (0..data.train.n).map(|i| data.train.x[i * w + c] as f64).sum::<f64>() / data.train.n as f64;
            assert!(m.abs() < 1e-4, "column {c}: {m}");
        }
        assert!((0..w).any(|c| ((0..data.val.n).map(|i| data.val.x[i * w + c] as f64).sum::<f64>() / data.val.n as f64).abs() > 1e-3));

        // The saved file on its own: raw rows in, names out, columns found by name.
        let net = modeldive_engine::graph::Network::open(&file).unwrap();
        let text = std::fs::read_to_string(&csv).unwrap();
        let answers = crate::catalog::runners::predict_table(&net, &text).unwrap();
        let label = guess_label(&read_rows(&csv, 1000).unwrap()).unwrap();
        let truth = read_rows(&csv, 1000).unwrap();
        let said = answers.get("predictions").and_then(Json::as_array).unwrap();
        assert_eq!(said.len(), truth.len());
        let right = said.iter().zip(&truth).filter(|(s, t)| s.get("class").and_then(Json::as_str) == t.get(&label).and_then(Json::as_str)).count();
        assert!(right * 100 >= truth.len() * 85, "{right} of {}", truth.len());

        // The benchmark finds the rows training kept apart, and gives them the same score.
        let prep = modeldive_core::readers::open(&file).unwrap().metadata().get("prep").and_then(Json::as_str).and_then(|s| Json::parse(s).ok());
        let b = crate::bench_net::run(&Arc::new(net), prep.as_ref(), "Labelled table", &csv.to_string_lossy(), 1000, &Default::default(), &|_| {}).unwrap();
        assert_eq!(b.samples.len(), data.val.n);
        assert!((b.metrics[0].value / 100.0 - f64::from(acc.unwrap())).abs() < 1e-6, "{:?} {acc:?}", b.metrics);

        // Its curves are there for Training runs, and it can go on from the checkpoint.
        let runs = crate::pro::runs::load(&d).unwrap();
        assert!(runs.iter().any(|r| r.scalars.contains_key("loss") && r.scalars.contains_key("eval_loss")));
        go(&plan(Source::Resume(file.clone()), &csv, obj! { "epochs" => 41, "batch" => 16, "lr" => 0.01 }, &d.join("again"))).unwrap();
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn a_language_model_from_nothing_opens_writes_and_becomes_gguf() {
        let d = folder("language");
        let txt = d.join("s.txt");
        let all = include_str!("../assets/practice/stories.txt");
        std::fs::write(&txt, &all[..all.char_indices().nth(12_000).unwrap().0]).unwrap();
        let (file, _) = go(&plan(Source::Preset("decoder".into()), &txt, obj! { "max_steps" => 3, "batch" => 2, "seq_len" => 32 }, &d.join("out"))).unwrap();
        let out = d.join("out");
        assert!(file.starts_with(&out));
        let tok = Tokenizer::open(&out).unwrap();
        for s in ["Once upon a time", "été — مرحبا 🙂\n"] {
            let ids = tok.encode(s);
            assert_eq!(ids, s.bytes().map(u32::from).collect::<Vec<_>>());
            assert_eq!(tok.decode(&ids, true), s);
        }
        let m = modeldive_engine::model::Model::load(modeldive_core::open(&out).unwrap().as_ref(), &|_, _| {}).unwrap();
        assert_eq!(m.vocab, 256);
        let gguf = d.join("s.gguf");
        modeldive_engine::weights::ops::run("quantize", &obj! { "input" => out.to_string_lossy().to_string(), "output" => gguf.to_string_lossy().to_string(), "preset" => "F16" }, &|_, _| {}).unwrap();
        assert!(modeldive_engine::gguf::tokenizer(modeldive_core::open(&gguf).unwrap().as_ref()).is_ok(), "the GGUF file has the tokeniser in it");
        let _ = std::fs::remove_dir_all(d);
    }
}
