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
        o.label = j.get("label").and_then(Json::as_str).map(String::from);
        o.text = j.get("text").and_then(Json::as_str).map(String::from);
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
fn split(n: usize, val: f32, seed: u64) -> (Vec<usize>, Vec<usize>) {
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
    progress(0.0, "reading rows");
    let rows = read_rows(&o.path, o.rows)?;
    if rows.is_empty() {
        bail!("{} has no rows", o.path.display());
    }
    let name = o.path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let cols = columns(&rows[0]);
    let label = pick(&cols, &["label", "labels", "class", "target", "y", "fine_label", "coarse_label"], &o.label);
    let img_col = cols.iter().find(|c| is_picture(rows[0].get(c).unwrap_or(&Json::Null))).cloned();
    if let (Some(ic), Some(lc)) = (&img_col, &label) {
        // Pictures.
        let first = picture(rows[0].get(ic).unwrap()).ok_or_else(|| Error::new("The pictures are not PNG files; training reads PNG pictures"))?;
        let (w, h) = (first.0, first.1);
        let grey = rows.iter().take(50).filter_map(|r| r.get(ic).and_then(picture)).all(|(_, _, p)| p.iter().all(|c| c[0] == c[1] && c[1] == c[2]));
        let ch = if grey { 1 } else { 3 };
        let mut x = Vec::with_capacity(rows.len() * ch * w * h);
        let mut y = Vec::with_capacity(rows.len());
        for (k, r) in rows.iter().enumerate() {
            let Some((pw, ph, px)) = r.get(ic).and_then(picture) else { continue };
            let Some(l) = r.get(lc).and_then(Json::as_i64) else { continue };
            if pw != w || ph != h {
                continue;
            }
            for c in 0..ch {
                x.extend(px.iter().map(|p| p[c]));
            }
            y.push(l);
            if k % 2000 == 0 {
                progress(k as f32 / rows.len() as f32, "decoding pictures");
            }
        }
        let n = y.len();
        let per = ch * w * h;
        // Normalise each channel by its mean and spread.
        for c in 0..ch {
            let (mut s, mut s2) = (0f64, 0f64);
            for i in 0..n {
                for v in &x[i * per + c * w * h..i * per + (c + 1) * w * h] {
                    s += *v as f64;
                    s2 += (*v as f64).powi(2);
                }
            }
            let m = s / (n * w * h) as f64;
            let sd = (s2 / (n * w * h) as f64 - m * m).max(1e-12).sqrt();
            for i in 0..n {
                for v in &mut x[i * per + c * w * h..i * per + (c + 1) * w * h] {
                    *v = ((*v as f64 - m) / sd) as f32;
                }
            }
        }
        let classes = y.iter().copied().max().unwrap_or(0) as usize + 1;
        let (tr, va) = split(n, o.val_fraction, o.seed);
        let shape = vec![ch, h, w];
        let mk = |idx: &[usize]| Examples { x: take(&x, per, idx), shape: shape.clone(), y: idx.iter().map(|&i| y[i]).collect(), n: idx.len(), ..Default::default() };
        return Ok(Data { task: Some(Task::Classify), train: mk(&tr), val: mk(&va), classes, labels: label_names(classes), image: Some((ch, h, w)), name });
    }
    let text_col = pick(&cols, &["text", "content", "sentence", "document", "body"], &o.text).or_else(|| cols.iter().find(|c| rows[0].get(c).and_then(Json::as_str).is_some_and(|s| s.len() > 20)).cloned());
    let numeric: Vec<String> = cols.iter().filter(|c| Some(*c) != label.as_ref() && rows[0].get(c).and_then(Json::as_f64).is_some()).cloned().collect();
    if let (Some(lc), false) = (&label, numeric.is_empty()) {
        // A table.
        let mut x = Vec::new();
        let mut yv: Vec<Json> = Vec::new();
        for r in &rows {
            let vals: Option<Vec<f32>> = numeric.iter().map(|c| r.get(c).and_then(Json::as_f64).map(|v| v as f32)).collect();
            let (Some(vals), Some(l)) = (vals, r.get(lc)) else { continue };
            x.extend(vals);
            yv.push(l.clone());
        }
        let n = yv.len();
        let f = numeric.len();
        for c in 0..f {
            let m = (0..n).map(|i| x[i * f + c] as f64).sum::<f64>() / n as f64;
            let sd = ((0..n).map(|i| (x[i * f + c] as f64 - m).powi(2)).sum::<f64>() / n as f64).sqrt().max(1e-9);
            for i in 0..n {
                x[i * f + c] = ((x[i * f + c] as f64 - m) / sd) as f32;
            }
        }
        let ints = yv.iter().all(|v| v.as_i64().is_some() && v.as_f64().is_some_and(|f| f.fract() == 0.0));
        let distinct: std::collections::BTreeSet<String> = yv.iter().map(|v| v.to_compact()).collect();
        let (tr, va) = split(n, o.val_fraction, o.seed);
        if !ints && yv.iter().all(|v| v.as_f64().is_some()) && distinct.len() > 20 {
            let yf: Vec<f32> = yv.iter().map(|v| v.as_f64().unwrap() as f32).collect();
            let mk = |idx: &[usize]| Examples { x: take(&x, f, idx), shape: vec![f], yf: idx.iter().map(|&i| yf[i]).collect(), n: idx.len(), ..Default::default() };
            return Ok(Data { task: Some(Task::Regress), train: mk(&tr), val: mk(&va), classes: 1, labels: vec![lc.clone()], image: None, name });
        }
        let labels: Vec<String> = distinct.into_iter().collect();
        let y: Vec<i64> = yv.iter().map(|v| labels.iter().position(|l| *l == v.to_compact()).unwrap_or(0) as i64).collect();
        let mk = |idx: &[usize]| Examples { x: take(&x, f, idx), shape: vec![f], y: idx.iter().map(|&i| y[i]).collect(), n: idx.len(), ..Default::default() };
        let classes = labels.len();
        return Ok(Data { task: Some(Task::Classify), train: mk(&tr), val: mk(&va), classes, labels: labels.iter().map(|l| l.trim_matches('"').to_string()).collect(), image: None, name });
    }
    let Some(tc) = text_col else { bail!("{name}: no picture, table or text columns to train on") };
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
    Ok(Data { task: Some(Task::Language), train: mk(&tr), val: mk(&va), classes: tok.vocab(), labels: Vec::new(), image: None, name })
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

pub fn tokenizer_for(source: &Source) -> Tok {
    let folder = match source {
        Source::Weights(p) | Source::Resume(p) => model_folder(p),
        Source::Preset(_) | Source::Spec(_) => return Tok::Bytes,
    };
    match Tokenizer::open(&folder) {
        Ok(t) if folder.join("tokenizer.json").exists() => Tok::Hf(Arc::new(t)),
        _ => Tok::Bytes,
    }
}

/// Builds the trainer and the data for a plan.
pub fn build(plan: &Plan, progress: &dyn Fn(f32, &str)) -> Result<(Trainer, Data, Tok)> {
    let tok = tokenizer_for(&plan.source);
    let mut data_opts = plan.data.clone();
    if let Some(s) = plan.recipe.get("seed").and_then(Json::as_i64) {
        data_opts.seed = s as u64;
    }
    let data = load_data(&data_opts, &tok, progress)?;
    let task = data.task.unwrap_or(Task::Classify);
    let mut recipe = Recipe::from_json(&plan.recipe)?;
    if data.image.is_none() {
        recipe.augment = false;
    }
    let mut trainer = match &plan.source {
        Source::Resume(p) => {
            let mut t = Trainer::resume(p)?;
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
    let prompts = t.prompts.iter().map(|p| tok.decode(p)).collect();
    send(Msg::Ready { params: t.params.count(), layers: t.net.layer_names(), task: t.task, classes: data.classes, labels: data.labels.clone(), train: data.train.n, val: data.val.n, total_steps: total, prompts, out_dir: plan.out_dir.clone() });
    send(Msg::Estimate(est));
    let mut cb = |e: Event| {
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
    Ok(t)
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
