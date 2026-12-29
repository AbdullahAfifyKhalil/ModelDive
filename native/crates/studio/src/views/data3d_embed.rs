//! Datasets 3-D, the work behind the picture: read the rows, embed each one (text through an
//! open sentence encoder, pictures through a vision encoder, sound through an audio encoder,
//! tables as standardised features), and keep a map of them that fills in while rows stream —
//! PCA every few rows, then the chosen method (t-SNE / UMAP) with its layout published every
//! few steps, then clusters, near-duplicate groups and outlier scores. All of it lives in one
//! `Shared` the view reads each frame.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use modeldive_analysis::manifold as mf;
use modeldive_core::datasets::{self, stats};
use modeldive_core::Json;

/// Rows kept for the map (the readers sample uniformly beyond this).
pub const MAX_POINTS: usize = 1_000_000;
/// The neighbour-graph methods fit on at most this many rows (k-NN by the HNSW index above
/// `manifold::EXACT_BELOW`) and place the rest by their nearest fitted rows.
pub const FIT_TSNE: usize = 20_000;
pub const FIT_UMAP: usize = 50_000;
/// Dimensions the neighbour methods and clustering work in (PCA first).
const WORK_DIMS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Pca,
    Umap,
    Tsne,
}

impl Method {
    pub fn name(self) -> &'static str {
        match self {
            Method::Pca => "pca",
            Method::Umap => "umap",
            Method::Tsne => "tsne",
        }
    }
    pub fn from(s: &str) -> Option<Method> {
        Some(match s {
            "pca" => Method::Pca,
            "umap" => Method::Umap,
            "tsne" | "t-sne" => Method::Tsne,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clusterer {
    KMeans,
    Hdbscan,
}

/// What kind of rows these are, and so how they are embedded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Modality {
    Text,
    Image,
    Audio,
    Table,
    Graph,
}

impl Modality {
    pub fn name(self) -> &'static str {
        match self {
            Modality::Text => "text",
            Modality::Image => "image",
            Modality::Audio => "audio",
            Modality::Table => "table",
            Modality::Graph => "graph",
        }
    }
}

/// Everything the view draws, filled in by the worker.
#[derive(Default)]
pub struct Shared {
    pub phase: String,
    pub fraction: f32,
    pub error: Option<String>,
    pub done: bool,
    pub modality: Option<Modality>,
    /// What made the vectors ("all-MiniLM-L6-v2 (BERT)", "standardised features"…).
    pub embedder: String,
    pub dim: usize,
    pub total: usize,
    /// One per embedded row: the row, its split, its label (when the dataset has one).
    pub rows: Vec<Json>,
    pub splits: Vec<String>,
    pub labels: Vec<Option<String>>,
    pub lengths: Vec<f32>,
    pub times: Vec<Option<f64>>,
    pub emb: Vec<f32>,
    /// Positions, about unit size, centred; `version` changes when they move.
    pub pos: Vec<[f32; 3]>,
    pub version: u64,
    pub method: Option<Method>,
    pub method_step: (usize, usize),
    pub explained: Vec<f32>,
    pub kept: Option<f32>,
    pub cluster: Vec<i32>,
    pub clusters: usize,
    pub dup: Vec<i32>,
    pub dup_groups: usize,
    /// Outlier colour 0..1 (rank of the LOF) and the local outlier factor itself.
    pub outlier: Vec<f32>,
    pub lof: Vec<f32>,
    /// The `near_k` rows most like each one, closest first (`near_k` per row), in the numbers the
    /// map is made of.
    pub near: Vec<u32>,
    pub near_k: usize,
    /// Rows that are pictures: a small copy (width, height, RGB) of the first `THUMBS`.
    pub thumbs: Vec<Option<Thumb>>,
    /// The model's guess per row (label, confidence) and the loss on the row's own label.
    pub pred: Vec<Option<(String, f32)>>,
    pub loss: Vec<Option<f32>>,
    /// Encoders: attention share per field of the row.
    pub fields: Vec<Option<Vec<(String, f32)>>>,
    /// Graph datasets: node edges (indices into the points).
    pub edges: Vec<(u32, u32)>,
    pub seconds: f64,
    pub rows_per_second: f32,
}

pub type Thumb = (u16, u16, Vec<u8>);
/// Pictures kept small, and the longer side of one.
const THUMBS: usize = 5_000;
const THUMB: usize = 24;

pub type Handle = Arc<Mutex<Shared>>;

/// What to build.
#[derive(Clone)]
pub struct Plan {
    pub path: PathBuf,
    pub model: Option<PathBuf>,
    pub method: Method,
    pub clusterer: Clusterer,
    pub limit: usize,
    pub column: Option<String>,
    pub seed: u64,
    /// Embeddings from an earlier run (the same rows): only the map is made again.
    pub reuse: Option<(Arc<Vec<f32>>, usize)>,
}

pub struct Worker {
    pub shared: Handle,
    pub stop: Arc<AtomicBool>,
}

impl Worker {
    pub fn start(plan: Plan, previous: Option<&Handle>) -> Worker {
        let shared: Handle = Arc::new(Mutex::new(Shared { phase: "Reading the rows".into(), ..Default::default() }));
        if let Some(prev) = previous {
            // Keep the rows (and so the points on screen) while the map is made again.
            if let (Ok(mut s), Ok(p)) = (shared.lock(), prev.lock()) {
                s.rows = p.rows.clone();
                s.pos = p.pos.clone();
                s.labels = p.labels.clone();
                s.splits = p.splits.clone();
                s.lengths = p.lengths.clone();
                s.times = p.times.clone();
                s.pred = p.pred.clone();
                s.loss = p.loss.clone();
                s.fields = p.fields.clone();
                s.edges = p.edges.clone();
                s.thumbs = p.thumbs.clone();
                s.modality = p.modality;
                s.embedder = p.embedder.clone();
                s.total = p.total;
            }
        }
        let stop = Arc::new(AtomicBool::new(false));
        let (sh, st) = (shared.clone(), stop.clone());
        std::thread::Builder::new()
            .name("data3d".into())
            .spawn(move || {
                let t0 = std::time::Instant::now();
                let r = run(&plan, &sh, &st);
                if let Ok(mut s) = sh.lock() {
                    if let Err(e) = r {
                        s.error = Some(e);
                    }
                    s.done = true;
                    s.seconds = t0.elapsed().as_secs_f64();
                    s.fraction = 1.0;
                }
            })
            .ok();
        Worker { shared, stop }
    }
}

fn set(sh: &Handle, phase: &str, fraction: f32) {
    if let Ok(mut s) = sh.lock() {
        s.phase = phase.to_string();
        s.fraction = fraction;
    }
}

/// A Hugging Face dataset named as `hf://datasets/owner/name[/config[/split]]` or a
/// `huggingface.co/datasets/…` link: (dataset, config, split), empty = the first one.
pub fn hf_dataset(text: &str) -> Option<(String, String, String)> {
    let t = text.trim();
    let rest = t.strip_prefix("hf://datasets/").or_else(|| t.split_once("huggingface.co/datasets/").map(|(_, r)| r)).or_else(|| t.split_once("hf.co/datasets/").map(|(_, r)| r))?;
    let parts: Vec<&str> = rest.trim_matches('/').split('/').filter(|p| !p.is_empty()).collect();
    if parts.len() < 2 {
        return None;
    }
    let (mut config, mut split) = (parts.get(2).copied().unwrap_or("").to_string(), parts.get(3).copied().unwrap_or("").to_string());
    // Links like …/viewer/config/split.
    if config == "viewer" {
        config = split.clone();
        split = parts.get(4).copied().unwrap_or("").to_string();
    }
    Some((format!("{}/{}", parts[0], parts[1]), config, split))
}

fn hf_endpoint() -> String {
    std::env::var("MODELDIVE_HF_DATASETS_ENDPOINT").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| "https://datasets-server.huggingface.co".into())
}

fn enc(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

fn get_json(url: &str) -> Result<Json, String> {
    let mut tries = 0;
    loop {
        let (code, body) = crate::net::send(&crate::net::Request::get(url))?;
        tries += 1;
        if code == 200 {
            return Json::parse(&body).map_err(|e| e.to_string());
        }
        if code < 500 || tries > 3 {
            let msg = Json::parse(&body).ok().and_then(|j| j.get("error").and_then(Json::as_str).map(String::from)).unwrap_or_else(|| body.chars().take(200).collect());
            return Err(format!("Hugging Face answered {code}: {msg}"));
        }
        std::thread::sleep(std::time::Duration::from_millis(1200 * tries));
    }
}

/// Rows arriving page by page from the Hugging Face datasets-server (`/rows`, 100 a page): the
/// first page now, the rest from a thread through the channel; also the expected total.
type Pages = std::sync::mpsc::Receiver<Result<Vec<Json>, String>>;

fn hf_stream(ds: &str, config: &str, split: &str, limit: usize) -> Result<(String, Vec<Json>, usize, Pages), String> {
    let base = hf_endpoint();
    let (mut config, mut split) = (config.to_string(), split.to_string());
    if config.is_empty() || split.is_empty() {
        let j = get_json(&format!("{base}/splits?dataset={}", enc(ds)))?;
        let all = j.get("splits").and_then(Json::as_array).map(<[Json]>::to_vec).unwrap_or_default();
        let pick = all.iter().find(|s| (config.is_empty() || s.get("config").and_then(Json::as_str) == Some(config.as_str())) && (split.is_empty() || s.get("split").and_then(Json::as_str) == Some(split.as_str()))).ok_or_else(|| format!("{ds}: no such config or split"))?;
        config = pick.get("config").and_then(Json::as_str).unwrap_or("default").to_string();
        split = pick.get("split").and_then(Json::as_str).unwrap_or("train").to_string();
    }
    let url = format!("{base}/rows?dataset={}&config={}&split={}", enc(ds), enc(&config), enc(&split));
    let page = move |offset: usize, len: usize| -> Result<(Vec<Json>, usize), String> {
        let j = get_json(&format!("{url}&offset={offset}&length={len}"))?;
        let rows: Vec<Json> = j.get("rows").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|r| r.get("row").cloned()).collect();
        Ok((rows, j.get("num_rows_total").and_then(Json::as_i64).unwrap_or(0).max(0) as usize))
    };
    let (first, total) = page(0, 100.min(limit))?;
    let total = if total == 0 { first.len() } else { total.min(limit) };
    let (tx, rx) = std::sync::mpsc::channel();
    let mut at = first.len();
    let pg = page;
    std::thread::Builder::new()
        .name("data3d-hf".into())
        .spawn(move || {
            while at < total {
                match pg(at, 100.min(total - at)) {
                    Ok((rows, _)) if rows.is_empty() => break,
                    Ok((rows, _)) => {
                        at += rows.len();
                        if tx.send(Ok(rows)).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        break;
                    }
                }
            }
        })
        .map_err(|e| e.to_string())?;
    Ok((split, first, total, rx))
}

/// Rows of every split (each up to the limit), tagged with the split's name.
fn read(path: &Path, limit: usize) -> Result<(String, Vec<(String, Json)>), String> {
    let ds = datasets::open(path, limit).map_err(|e| e.to_string())?;
    let mut out: Vec<(String, Json)> = ds.rows.iter().map(|r| (ds.split.clone(), r.clone())).collect();
    for sp in ds.splits.iter().filter(|s| s.name != ds.split).take(4) {
        let mut part = datasets::Dataset { rows: Vec::new(), ..ds.clone() };
        for f in &sp.files {
            if datasets::read_file(f, &ds.format, limit / 4, &|_, _| true, &mut part).is_err() {
                break;
            }
        }
        out.extend(part.rows.into_iter().map(|r| (sp.name.clone(), r)));
    }
    out.truncate(limit);
    Ok((ds.format, out))
}

/// The column that names the class, if any.
pub(super) fn label_column(rows: &[Json]) -> Option<String> {
    let schema = stats::schema(rows);
    let labels = stats::label_columns(&schema);
    let named = ["label", "labels", "class", "category", "target", "y"].iter().find_map(|n| schema.iter().find(|c| c.name == *n)).map(|c| c.name.clone());
    named.or_else(|| labels.into_iter().next())
}

fn time_column(rows: &[Json]) -> Option<String> {
    let first = rows.first()?.as_object()?;
    first.iter().map(|(k, _)| k.clone()).find(|k| matches!(k.to_lowercase().as_str(), "time" | "timestamp" | "date" | "datetime" | "ds" | "step" | "t"))
}

fn time_value(v: &Json) -> Option<f64> {
    if let Some(f) = v.as_f64() {
        return Some(f);
    }
    // "YYYY-MM-DD[ hh:mm[:ss]]" as days.
    let s = v.as_str()?;
    let b = s.as_bytes();
    if b.len() >= 10 && b[..10].is_ascii() && b[4] == b'-' && b[7] == b'-' {
        let y: i64 = s.get(0..4)?.parse().ok()?;
        let m: i64 = s.get(5..7)?.parse().ok()?;
        let d: i64 = s.get(8..10)?.parse().ok()?;
        let (y2, m2) = if m <= 2 { (y - 1, m + 9) } else { (y, m - 3) };
        let days = 365 * y2 + y2 / 4 - y2 / 100 + y2 / 400 + (153 * m2 + 2) / 5 + d;
        let mut frac = 0.0;
        if b.len() >= 16 && b[11..16].is_ascii() {
            let h: f64 = s.get(11..13).and_then(|t| t.parse().ok()).unwrap_or(0.0);
            let mi: f64 = s.get(14..16).and_then(|t| t.parse().ok()).unwrap_or(0.0);
            frac = (h * 60.0 + mi) / 1440.0;
        }
        return Some(days as f64 + frac);
    }
    None
}

/// Edge-list rows (source/target pairs) make a graph dataset.
fn edge_columns(rows: &[Json]) -> Option<(String, String)> {
    let first = rows.first()?.as_object()?;
    let keys: Vec<String> = first.iter().map(|(k, _)| k.clone()).collect();
    for (a, b) in [("source", "target"), ("src", "dst"), ("from", "to"), ("head", "tail"), ("u", "v"), ("node1", "node2")] {
        if keys.iter().any(|k| k == a) && keys.iter().any(|k| k == b) {
            return Some((a.into(), b.into()));
        }
    }
    None
}

fn modality(rows: &[Json], column: Option<&str>) -> (Modality, Option<String>) {
    if edge_columns(rows).is_some() {
        return (Modality::Graph, None);
    }
    let schema = stats::schema(rows);
    let pick = |t: stats::ColumnType| schema.iter().find(|c| c.kind == t && column.is_none_or(|w| w == c.name)).map(|c| c.name.clone());
    if let Some(c) = pick(stats::ColumnType::Image) {
        return (Modality::Image, Some(c));
    }
    if let Some(c) = pick(stats::ColumnType::Audio) {
        return (Modality::Audio, Some(c));
    }
    let label = label_column(rows);
    if let Some(c) = column.map(String::from) {
        if schema.iter().any(|s| s.name == c && matches!(s.kind, stats::ColumnType::Text)) {
            return (Modality::Text, Some(c));
        }
    }
    // The longest text column that is not the label.
    let mut best: Option<(String, f32)> = None;
    for c in schema.iter().filter(|c| matches!(c.kind, stats::ColumnType::Text | stats::ColumnType::List) && Some(&c.name) != label.as_ref()) {
        let len = rows.iter().take(200).map(|r| stats::main_text(r, &c.name).len() as f32).sum::<f32>();
        if len > best.as_ref().map_or(0.0, |b| b.1) && len > 200.0 * 12.0 {
            best = Some((c.name.clone(), len));
        }
    }
    match best {
        Some((c, _)) => (Modality::Text, Some(c)),
        None => (Modality::Table, None),
    }
}

/// The model to embed with: the one asked for, else the open model if it suits the rows.
pub enum Embedder {
    Text(Arc<modeldive_engine::encoder::Encoder>),
    Image(Arc<modeldive_engine::vit::Vit>),
    Audio(Arc<modeldive_engine::speech::Speech>),
    /// A decoder language model: rows embedded by the mean last hidden state, scored by their
    /// per-token loss (perplexity) and the model's next-token guess after the row.
    Lm(Arc<crate::Engine>),
    /// No model: hashed character n-grams (text), a small thumbnail (pictures), band energies
    /// (sound), standardised columns (tables).
    Own,
}

fn open_embedder(m: Modality, path: Option<&Path>) -> (Embedder, String) {
    let Some(p) = path else { return (Embedder::Own, own_name(m)) };
    let folder = p.file_name().and_then(|n| n.to_str()).unwrap_or("model").to_string();
    match m {
        Modality::Text if !modeldive_engine::encoder::supports_path(p) => match open_lm(p) {
            Ok(e) => {
                let n = format!("{folder} (language model, {} layers)", e.model.layers());
                (Embedder::Lm(Arc::new(e)), n)
            }
            Err(e) => (Embedder::Own, format!("{}: {e}", own_name(m))),
        },
        Modality::Text => match modeldive_engine::encoder::open(p) {
            Ok(e) => {
                let n = format!("{folder} ({})", e.model_type);
                (Embedder::Text(Arc::new(e)), n)
            }
            Err(e) => (Embedder::Own, format!("{}: {e}", own_name(m))),
        },
        Modality::Image => match modeldive_engine::vit::open(p) {
            Ok(v) => {
                let n = format!("{folder} ({})", v.describe().lines().next().unwrap_or("ViT"));
                (Embedder::Image(Arc::new(v)), n)
            }
            Err(e) => (Embedder::Own, format!("{}: {e}", own_name(m))),
        },
        Modality::Audio => match modeldive_engine::speech::open(p) {
            Ok(s) => {
                let n = format!("{folder} ({})", s.arch.name());
                (Embedder::Audio(Arc::new(s)), n)
            }
            Err(e) => (Embedder::Own, format!("{}: {e}", own_name(m))),
        },
        _ => (Embedder::Own, own_name(m)),
    }
}

/// A decoder language model by path (GGUF file or safetensors folder).
fn open_lm(p: &Path) -> Result<crate::Engine, String> {
    let src: Arc<dyn modeldive_core::Source> = if p.extension().is_some_and(|e| e == "gguf") {
        Arc::from(modeldive_engine::gguf::open(p).map_err(|e| e.to_string())?)
    } else {
        Arc::from(modeldive_core::open(p).map_err(|e| e.to_string())?)
    };
    crate::load_engine(src.as_ref(), &crate::jobs::Progress::default())
}

/// Tokens a decoder reads per row (the loss is over these).
const LM_TOKENS: usize = 128;

/// One row through a decoder: mean last hidden state, mean next-token loss (nats) over the row,
/// and the model's guess for the token after it with its probability.
fn lm_row(e: &crate::Engine, text: &str) -> Result<One, String> {
    let mut ids = e.tokenizer.with_start(e.tokenizer.encode(text));
    ids.truncate(LM_TOKENS);
    if ids.len() < 2 {
        return Err("too short".into());
    }
    let rec = modeldive_engine::model::Record { states: true, ..Default::default() };
    let p = modeldive_engine::inspect::probe(&e.model, &ids, &Default::default(), rec).map_err(|e| e.to_string())?;
    let (n, h, v) = (ids.len(), p.hidden, e.model.vocab);
    let last = p.states.last().ok_or("no states")?;
    let mut emb = vec![0f32; h];
    for t in 0..n {
        for (o, x) in emb.iter_mut().zip(&last[t * h..(t + 1) * h]) {
            *o += x / n as f32;
        }
    }
    let probs = |t: usize| -> Vec<f32> {
        let row = &p.logits[t * v..(t + 1) * v];
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let ex: Vec<f32> = row.iter().map(|x| (x - m).exp()).collect();
        let s: f32 = ex.iter().sum::<f32>().max(1e-30);
        ex.into_iter().map(|x| x / s).collect()
    };
    let mut loss = 0f64;
    for t in 0..n - 1 {
        loss -= (probs(t)[ids[t + 1] as usize].max(1e-30) as f64).ln();
    }
    let lastp = probs(n - 1);
    let (bi, bp) = lastp.iter().enumerate().fold((0, 0f32), |b, (i, x)| if *x > b.1 { (i, *x) } else { b });
    let guess = e.tokenizer.decode(&[bi as u32], true);
    Ok(One { v: emb, pred: Some((format!("→ {}", guess.trim()), bp)), loss: Some((loss / (n - 1) as f64) as f32), fields: None, thumb: None })
}

/// Encoders on rows with several fields: how much the summary token attends to each field
/// (last layer, mean over heads, from the first token), fields as `name: value` segments.
/// Token spans come from encoding growing prefixes, so a segment border that merges into one
/// token is approximate.
fn field_attention(enc: &modeldive_engine::encoder::Encoder, row: &Json, skip: Option<&str>) -> Option<Vec<(String, f32)>> {
    let o = row.as_object()?;
    let fields: Vec<(String, String)> = o.iter().filter(|(k, _)| Some(k.as_str()) != skip && !k.starts_with('_')).map(|(k, v)| (k.to_string(), stats::brief(v, 200))).filter(|(_, v)| !v.is_empty()).collect();
    if fields.len() < 2 {
        return None;
    }
    let mut text = String::new();
    let mut ends = Vec::new();
    for (k, v) in &fields {
        if !text.is_empty() {
            text.push_str(". ");
        }
        text.push_str(&format!("{k}: {v}"));
        // Tokens up to here, without the closing separator.
        ends.push(enc.tokenizer.encode(&text, None).ids.len().saturating_sub(1));
    }
    let pass = enc.forward(&text, None, true).ok()?;
    let att = pass.attention.last()?;
    let n = pass.encoding.ids.len();
    if n == 0 || att.len() < n * n {
        return None;
    }
    let heads = att.len() / (n * n);
    let mut out = Vec::new();
    let mut start = 1usize;
    let mut total = 0f32;
    for ((k, _), &end) in fields.iter().zip(&ends) {
        let end = end.min(n);
        let mut a = 0f32;
        for hd in 0..heads {
            for t in start..end {
                a += att[hd * n * n + t];
            }
        }
        a /= heads as f32;
        total += a;
        out.push((k.clone(), a));
        start = end.max(start);
    }
    let total = total.max(1e-9);
    out.iter_mut().for_each(|f| f.1 /= total);
    Some(out)
}

fn own_name(m: Modality) -> String {
    match m {
        Modality::Text => "hashed character 3-grams (no model)".into(),
        Modality::Image => "16 × 16 colour thumbnail (no model)".into(),
        Modality::Audio => "log band energies (no model)".into(),
        Modality::Table => "standardised columns".into(),
        Modality::Graph => "3-D force layout".into(),
    }
}

fn hashed_ngrams(text: &str) -> Vec<f32> {
    const D: usize = 512;
    let mut v = vec![0f32; D];
    let chars: Vec<char> = format!("  {}  ", text.to_lowercase()).chars().collect();
    for w in chars.windows(3) {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for c in w {
            h = (h ^ *c as u64).wrapping_mul(0x100_0000_01b3);
        }
        let sign = if h >> 63 == 1 { -1.0 } else { 1.0 };
        v[(h % D as u64) as usize] += sign;
    }
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter_mut().for_each(|x| *x /= n);
    v
}

/// A small copy to look at, its proportions kept.
fn small(img: &modeldive_engine::image::Image) -> Thumb {
    let k = THUMB as f32 / img.width.max(img.height).max(1) as f32;
    let (w, h) = (((img.width as f32 * k).round() as usize).clamp(1, THUMB), ((img.height as f32 * k).round() as usize).clamp(1, THUMB));
    (w as u16, h as u16, img.resize(w, h).rgb.iter().map(|v| v.clamp(0.0, 255.0) as u8).collect())
}

fn thumbnail(img: &modeldive_engine::image::Image) -> Vec<f32> {
    let t = img.resize(16, 16);
    t.rgb.iter().map(|v| v / 255.0).collect()
}

/// Log energy in 32 bands (FFT of 1024-sample frames, averaged), mean and spread over time.
fn band_energies(samples: &[f32]) -> Vec<f32> {
    const N: usize = 1024;
    const B: usize = 32;
    let mut acc = vec![0f64; B];
    let mut acc2 = vec![0f64; B];
    let mut frames = 0;
    let mut re = vec![0f32; N];
    let mut im = vec![0f32; N];
    for chunk in samples.chunks(N / 2).take(400) {
        if chunk.len() < N / 4 {
            break;
        }
        for i in 0..N {
            let w = 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / N as f32).cos();
            re[i] = chunk.get(i).copied().unwrap_or(0.0) * w;
            im[i] = 0.0;
        }
        fft(&mut re, &mut im);
        for b in 0..B {
            let lo = ((b as f32 / B as f32).powi(2) * (N / 2) as f32) as usize + 1;
            let hi = (((b + 1) as f32 / B as f32).powi(2) * (N / 2) as f32) as usize + 1;
            let e: f32 = (lo..hi.max(lo + 1)).map(|k| re[k] * re[k] + im[k] * im[k]).sum();
            let l = ((e + 1e-10) as f64).ln();
            acc[b] += l;
            acc2[b] += l * l;
        }
        frames += 1;
    }
    let f = frames.max(1) as f64;
    let mut out: Vec<f32> = acc.iter().map(|v| (v / f) as f32).collect();
    out.extend(acc.iter().zip(&acc2).map(|(a, b)| ((b / f - (a / f).powi(2)).max(0.0).sqrt()) as f32));
    out
}

fn fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -std::f32::consts::TAU / len as f32;
        for s in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wi, wr) = (ang * k as f32).sin_cos();
                let (a, b) = (s + k, s + k + len / 2);
                let (xr, xi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
        len <<= 1;
    }
}

/// A media cell as a file: a path (relative to the dataset), or bytes written to scratch.
fn media_file(v: &Json, base: &Path) -> Option<(PathBuf, bool)> {
    let s = v.as_str().map(String::from).or_else(|| v.get("path").and_then(Json::as_str).map(String::from));
    if let Some(bytes) = datasets::bytes_of(v) {
        let dir = std::env::temp_dir().join("modeldive-data3d");
        let _ = std::fs::create_dir_all(&dir);
        let ext = s.as_deref().and_then(|p| Path::new(p).extension()).and_then(|e| e.to_str()).unwrap_or("bin").to_string();
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let f = dir.join(format!("{}-{}.{ext}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
        std::fs::write(&f, bytes).ok()?;
        return Some((f, true));
    }
    let p = PathBuf::from(s?);
    let p = if p.is_relative() && !p.exists() { base.join(p) } else { p };
    Some((p, false))
}

fn softmax_top(logits: &[f32], labels: &[String], truth: Option<&str>) -> (Option<(String, f32)>, Option<f32>) {
    if logits.is_empty() {
        return (None, None);
    }
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = logits.iter().map(|v| (v - m).exp()).collect();
    let s: f32 = e.iter().sum::<f32>().max(1e-30);
    let (bi, bv) = e.iter().enumerate().fold((0, 0f32), |b, (i, v)| if *v > b.1 { (i, *v) } else { b });
    let name = labels.get(bi).cloned().unwrap_or_else(|| format!("class {bi}"));
    let loss = truth.and_then(|t| labels.iter().position(|l| l.eq_ignore_ascii_case(t))).map(|i| -(e[i] / s).max(1e-12).ln());
    (Some((name, bv / s)), loss)
}

#[derive(Default)]
struct One {
    v: Vec<f32>,
    pred: Option<(String, f32)>,
    loss: Option<f32>,
    /// Attention share per field (encoders, rows with several fields).
    fields: Option<Vec<(String, f32)>>,
    thumb: Option<Thumb>,
}

fn embed_one(e: &Embedder, m: Modality, row: &Json, column: Option<&str>, base: &Path, label: Option<&str>) -> Result<One, String> {
    let truth = label.and_then(|c| row.get(c)).and_then(Json::as_str);
    let cell = column.and_then(|c| row.get(c)).cloned().unwrap_or(Json::Null);
    match (m, e) {
        (Modality::Text, Embedder::Text(enc)) => {
            let text = stats::main_text(row, column.unwrap_or(""));
            let text: String = text.chars().take(2000).collect();
            let fields = field_attention(enc, row, label);
            if enc.labels.is_empty() || enc.task != modeldive_engine::encoder::Task::Classify {
                return Ok(One { v: enc.embed(&text).map_err(|e| e.to_string())?, pred: None, loss: None, fields, thumb: None });
            }
            let pass = enc.forward(&text, None, false).map_err(|e| e.to_string())?;
            let n = pass.encoding.ids.len();
            let v = enc.pool(pass.states.last().map_or(&[][..], Vec::as_slice), n);
            let logits = enc.head_output(&pass).unwrap_or_default();
            let (pred, loss) = softmax_top(&logits, &enc.labels, truth);
            Ok(One { v, pred, loss, fields, thumb: None })
        }
        (Modality::Text, Embedder::Lm(lm)) => {
            let text: String = stats::main_text(row, column.unwrap_or("")).chars().take(2000).collect();
            lm_row(lm, &text)
        }
        (Modality::Text, _) => Ok(One { v: hashed_ngrams(&stats::main_text(row, column.unwrap_or(""))), pred: None, loss: None, fields: None, thumb: None }),
        (Modality::Image, _) => {
            let (f, temp) = media_file(&cell, base).ok_or("no picture in the row")?;
            let img = modeldive_engine::image::open(&f).map_err(|e| e.to_string());
            if temp {
                let _ = std::fs::remove_file(&f);
            }
            let img = img?;
            let thumb = Some(small(&img));
            match e {
                Embedder::Image(vit) => {
                    let (_, out) = vit.classify(&img, modeldive_engine::vit::Focus::Class, |_| {}).map_err(|e| e.to_string())?;
                    let (pred, loss) = softmax_top(&out.logits, &vit.labels, truth);
                    let v = if out.pooled.is_empty() { out.features.clone() } else { out.pooled.clone() };
                    Ok(One { v, pred, loss, fields: None, thumb })
                }
                _ => Ok(One { v: thumbnail(&img), pred: None, loss: None, fields: None, thumb }),
            }
        }
        (Modality::Audio, _) => {
            let (f, temp) = media_file(&cell, base).ok_or("no sound in the row")?;
            let rate = match e {
                Embedder::Audio(s) => s.sample_rate,
                _ => modeldive_engine::audio::SAMPLE_RATE,
            };
            let samples = modeldive_engine::audio::load_rate(&f, rate).map_err(|e| e.to_string());
            if temp {
                let _ = std::fs::remove_file(&f);
            }
            let samples = samples?;
            match e {
                Embedder::Audio(sp) => {
                    // At most 10 s per clip.
                    let clip = &samples[..samples.len().min(rate as usize * 10)];
                    let out = sp.forward(clip, &[], |_, _| {}).map_err(|e| e.to_string())?;
                    let (pred, loss) = if out.classes > 0 && out.logits.len() == out.classes { softmax_top(&out.logits, sp.labels(), truth) } else { (None, None) };
                    let v = if out.pooled.is_empty() { band_energies(clip) } else { out.pooled.clone() };
                    Ok(One { v, pred, loss, fields: None, thumb: None })
                }
                _ => Ok(One { v: band_energies(&samples), pred: None, loss: None, fields: None, thumb: None }),
            }
        }
        _ => Err("tables are embedded together".into()),
    }
}

/// Tables: numbers standardised, booleans 0/1, short categories one-hot (≤ 24 values).
fn table_features(rows: &[Json], skip: Option<&str>) -> (Vec<f32>, usize) {
    let schema = stats::schema(rows);
    let mut cols: Vec<(String, Option<Vec<String>>)> = Vec::new();
    for c in &schema {
        if Some(c.name.as_str()) == skip {
            continue;
        }
        match c.kind {
            stats::ColumnType::Int | stats::ColumnType::Float | stats::ColumnType::Bool => cols.push((c.name.clone(), None)),
            stats::ColumnType::Text => {
                let mut vals: Vec<String> = Vec::new();
                for r in rows.iter().take(5000) {
                    if let Some(s) = r.get(&c.name).and_then(Json::as_str) {
                        if !vals.iter().any(|v| v == s) {
                            vals.push(s.to_string());
                            if vals.len() > 24 {
                                break;
                            }
                        }
                    }
                }
                if vals.len() <= 24 && vals.len() > 1 {
                    cols.push((c.name.clone(), Some(vals)));
                }
            }
            _ => {}
        }
    }
    let d: usize = cols.iter().map(|(_, v)| v.as_ref().map_or(1, Vec::len)).sum::<usize>().max(1);
    let n = rows.len();
    let mut x = vec![0f32; n * d];
    for (i, r) in rows.iter().enumerate() {
        let mut k = 0;
        for (name, cats) in &cols {
            let v = r.get(name);
            match cats {
                None => {
                    x[i * d + k] = v.and_then(|v| v.as_f64().or_else(|| v.as_bool().map(|b| b as i64 as f64))).unwrap_or(0.0) as f32;
                    k += 1;
                }
                Some(c) => {
                    if let Some(p) = v.and_then(Json::as_str).and_then(|s| c.iter().position(|x| x == s)) {
                        x[i * d + k + p] = 1.0;
                    }
                    k += c.len();
                }
            }
        }
    }
    mf::standardise(&mut x, n, d);
    (x, d)
}

/// Positions scaled into about [-1, 1] around the centre (robust: the 98th percentile radius).
pub fn normalise(y: &[f32], n: usize, dims: usize) -> Vec<[f32; 3]> {
    let mut mean = [0f32; 3];
    for i in 0..n {
        for c in 0..dims.min(3) {
            mean[c] += y[i * dims + c] / n.max(1) as f32;
        }
    }
    let mut r: Vec<f32> = (0..n).map(|i| (0..dims.min(3)).map(|c| (y[i * dims + c] - mean[c]).powi(2)).sum::<f32>().sqrt()).collect();
    r.sort_by(|a, b| a.total_cmp(b));
    let s = r.get((n as f32 * 0.98) as usize).copied().unwrap_or(1.0).max(1e-9);
    (0..n).map(|i| {
        let mut p = [0f32; 3];
        for c in 0..dims.min(3) {
            p[c] = (y[i * dims + c] - mean[c]) / s;
        }
        p
    }).collect()
}

fn publish(sh: &Handle, pos: Vec<[f32; 3]>) {
    if let Ok(mut s) = sh.lock() {
        s.pos = pos;
        s.version += 1;
    }
}

fn run(plan: &Plan, sh: &Handle, stop: &AtomicBool) -> Result<(), String> {
    set(sh, "Reading the rows", 0.0);
    let limit = plan.limit.min(MAX_POINTS);
    let text = plan.path.to_string_lossy().to_string();
    // Hugging Face datasets stream page by page; Kaggle (and Hub files) resolve to a local copy.
    let mut feed: Option<(String, Pages)> = None;
    let mut expected = 0usize;
    let mut local = plan.path.clone();
    let mut rows: Vec<(String, Json)> = if let Some((ds, config, split)) = hf_dataset(&text) {
        set(sh, "Fetching rows from Hugging Face", 0.0);
        let (split, first, total, rx) = hf_stream(&ds, &config, &split, limit)?;
        expected = total;
        let out = first.into_iter().map(|r| (split.clone(), r)).collect();
        feed = Some((split, rx));
        out
    } else {
        if !plan.path.exists() {
            if let Some(r) = modeldive_core::remote::hub::resolve(&text, &|f, m| set(sh, m, f * 0.05)) {
                local = r.map_err(|e| e.to_string())?;
            }
        }
        read(&local, limit)?.1
    };
    let plan = &Plan { path: local, ..plan.clone() };
    // Pull what has arrived (blocking for at least one page when `wait`); false = feed ended.
    let pull = |rows: &mut Vec<(String, Json)>, feed: &mut Option<(String, Pages)>, wait: bool| -> Result<bool, String> {
        let Some((split, rx)) = feed.as_ref() else { return Ok(false) };
        let mut got = false;
        loop {
            let r = if wait && !got { rx.recv().map_err(|_| ()) } else { rx.try_recv().map_err(|_| ()) };
            match r {
                Ok(Ok(page)) => {
                    rows.extend(page.into_iter().map(|r| (split.clone(), r)));
                    got = true;
                }
                Ok(Err(e)) => return Err(e),
                Err(()) => break,
            }
        }
        if !got && wait {
            *feed = None;
            return Ok(false);
        }
        Ok(true)
    };
    if rows.is_empty() {
        return Err("The dataset has no rows".into());
    }
    let plain: Vec<Json> = rows.iter().map(|(_, r)| r.clone()).collect();
    let (m, column) = modality(&plain, plan.column.as_deref());
    let label_col = label_column(&plain);
    let time_col = time_column(&plain);
    let base = if plan.path.is_dir() { plan.path.clone() } else { plan.path.parent().map(Path::to_path_buf).unwrap_or_default() };
    if m == Modality::Table || m == Modality::Graph {
        while feed.is_some() {
            if stop.load(Ordering::Relaxed) {
                return Ok(());
            }
            set(sh, &format!("Fetching rows from Hugging Face ({} of {expected})", rows.len()), 0.0);
            pull(&mut rows, &mut feed, true)?;
        }
    }
    let plain: Vec<Json> = if expected > 0 && matches!(m, Modality::Table | Modality::Graph) { rows.iter().map(|(_, r)| r.clone()).collect() } else { plain };
    if m == Modality::Graph {
        return crate::views::data3d_graph::run(&plain, sh, stop, plan.seed);
    }
    let mut n_all = rows.len().max(expected);
    {
        let mut s = sh.lock().map_err(|_| "lock")?;
        s.modality = Some(m);
        s.total = n_all;
    }
    let (x, d) = if let Some((emb, d)) = plan.reuse.clone() {
        ((*emb).clone(), d)
    } else if m == Modality::Table {
        let (x, d) = table_features(&plain, label_col.as_deref());
        if let Ok(mut s) = sh.lock() {
            s.embedder = own_name(m);
            s.dim = d;
            s.rows = plain.clone();
            s.splits = rows.iter().map(|(sp, _)| sp.clone()).collect();
            s.labels = plain.iter().map(|r| label_col.as_ref().and_then(|c| r.get(c)).map(|v| stats::brief(v, 40))).collect();
            s.lengths = vec![d as f32; n_all];
            s.times = plain.iter().map(|r| time_col.as_ref().and_then(|c| r.get(c)).and_then(time_value)).collect();
            s.pred = vec![None; n_all];
            s.loss = vec![None; n_all];
        }
        (x, d)
    } else {
        set(sh, "Loading the encoder", 0.0);
        let (emb, name) = open_embedder(m, plan.model.as_deref());
        if let Ok(mut s) = sh.lock() {
            s.embedder = name;
            s.rows.clear();
            s.pos.clear();
            s.labels.clear();
            s.splits.clear();
            s.lengths.clear();
            s.times.clear();
            s.pred.clear();
            s.loss.clear();
            s.fields.clear();
            s.thumbs.clear();
        }
        let mut x: Vec<f32> = Vec::new();
        let mut d = 0usize;
        let mut next_map = 16usize;
        let t0 = std::time::Instant::now();
        let mut skipped = 0usize;
        // Rows embed on every core; each batch then joins the map in order.
        let workers = modeldive_analysis::linalg::threads().clamp(1, 8);
        let batch = workers * 4;
        let mut at = 0;
        loop {
            if stop.load(Ordering::Relaxed) {
                return Ok(());
            }
            // Streamed rows: take what arrived, wait when everything so far is embedded.
            if feed.is_some() {
                let wait = at >= rows.len();
                pull(&mut rows, &mut feed, wait)?;
                if feed.is_none() {
                    n_all = rows.len();
                }
            }
            if at >= rows.len() {
                break;
            }
            let end = (at + batch).min(rows.len());
            let chunk = &rows[at..end];
            let results: Vec<Result<One, String>> = std::thread::scope(|s| {
                let per = chunk.len().div_ceil(workers).max(1);
                let hs: Vec<_> = chunk.chunks(per).map(|part| {
                    let (emb, col, base, lc) = (&emb, column.as_deref(), &base, label_col.as_deref());
                    s.spawn(move || part.iter().map(|(_, r)| embed_one(emb, m, r, col, base, lc)).collect::<Vec<_>>())
                }).collect();
                hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
            });
            for (k, res) in results.into_iter().enumerate() {
                let (split, row) = &rows[at + k];
                let one = match res {
                    Ok(o) if !o.v.is_empty() && (d == 0 || o.v.len() == d) => o,
                    Ok(_) | Err(_) => {
                        skipped += 1;
                        continue;
                    }
                };
                d = one.v.len();
                x.extend_from_slice(&one.v);
                let mut s = sh.lock().map_err(|_| "lock")?;
                s.dim = d;
                s.rows.push(row.clone());
                s.splits.push(split.clone());
                s.labels.push(label_col.as_ref().and_then(|c| row.get(c)).map(|v| stats::brief(v, 40)));
                s.lengths.push(match m {
                    Modality::Text => stats::main_text(row, column.as_deref().unwrap_or("")).chars().count() as f32,
                    _ => row.get("size").and_then(Json::as_f64).unwrap_or(0.0) as f32,
                });
                s.times.push(time_col.as_ref().and_then(|c| row.get(c)).and_then(time_value));
                s.pred.push(one.pred);
                s.loss.push(one.loss);
                s.fields.push(one.fields);
                if m == Modality::Image && s.thumbs.len() < THUMBS {
                    s.thumbs.push(one.thumb);
                }
            }
            at = end;
            let have = x.len() / d.max(1);
            if let Ok(mut s) = sh.lock() {
                s.phase = format!("Embedding rows ({have} of {n_all})");
                s.fraction = at as f32 / n_all as f32 * 0.6;
                s.rows_per_second = have as f32 / t0.elapsed().as_secs_f32().max(1e-3);
            }
            // The map so far: PCA of everything embedded, more rarely as it grows.
            if have >= 3 && (have >= next_map || (feed.is_none() && at == rows.len())) {
                let p = mf::pca(&x, have, d, 3);
                publish(sh, normalise(&p.proj, have, 3));
                next_map = (have as f32 * 1.3) as usize + 8;
            }
        }
        if skipped > 0 {
            if let Ok(mut s) = sh.lock() {
                s.phase = format!("{skipped} rows could not be embedded");
            }
        }
        (x, d)
    };
    let n = x.len() / d.max(1);
    if n < 3 {
        return Err("Fewer than three rows could be embedded".into());
    }
    if let Ok(mut s) = sh.lock() {
        s.emb = x.clone();
        s.dim = d;
    }
    // PCA of everything (also the working space for the rest).
    set(sh, "Principal components", 0.62);
    let wd = WORK_DIMS.min(d);
    let p = mf::pca(&x, n, d, wd.max(3));
    let work = p.proj.clone();
    let wd = p.k;
    let pca3: Vec<f32> = (0..n).flat_map(|i| work[i * wd..i * wd + 3.min(wd)].to_vec()).collect();
    if let Ok(mut s) = sh.lock() {
        s.explained = p.ratio.iter().take(3).copied().collect();
    }
    publish(sh, normalise(&pca3, n, 3.min(wd)));
    // Clusters, duplicates and outliers (in the working space).
    set(sh, "Clusters, near-duplicates and outliers", 0.66);
    let fit_n = n.min(match plan.method {
        Method::Tsne => FIT_TSNE,
        _ => FIT_UMAP,
    });
    let mut rng = mf::Rng::new(plan.seed);
    let mut order: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        order.swap(i, rng.below(i + 1));
    }
    let mut fit: Vec<usize> = order[..fit_n].to_vec();
    fit.sort_unstable();
    let fit_x: Vec<f32> = fit.iter().flat_map(|&i| work[i * wd..(i + 1) * wd].to_vec()).collect();
    let kgroups = {
        let labels: std::collections::HashSet<String> = sh.lock().map(|s| s.labels.iter().flatten().cloned().collect()).unwrap_or_default();
        if (2..=24).contains(&labels.len()) { labels.len() } else { ((n as f32 / 2.0).sqrt() as usize).clamp(2, 12) }
    };
    let (cluster, clusters) = match plan.clusterer {
        Clusterer::KMeans => {
            let km = mf::kmeans(&work, n, wd, kgroups, 3, plan.seed);
            (km.labels.iter().map(|v| *v as i32).collect::<Vec<i32>>(), kgroups)
        }
        Clusterer::Hdbscan => {
            let sub = n.min(4000);
            let idx: Vec<usize> = if sub == n { (0..n).collect() } else { fit.iter().copied().take(sub).collect() };
            let sx: Vec<f32> = idx.iter().flat_map(|&i| work[i * wd..(i + 1) * wd].to_vec()).collect();
            let mcs = (idx.len() / 50).clamp(5, 200);
            let l = mf::hdbscan(&sx, idx.len(), wd, mcs, 5);
            let k = l.iter().copied().max().map_or(0, |m| (m + 1) as usize);
            let mut all = vec![-1i32; n];
            for (j, &i) in idx.iter().enumerate() {
                all[i] = l[j];
            }
            if idx.len() < n {
                // The rest take the cluster of their nearest clustered row.
                let mut clustered = vec![false; n];
                idx.iter().for_each(|&i| clustered[i] = true);
                let (near, _) = nearest_in(&sx, idx.len(), wd, &work, n, 1);
                for i in 0..n {
                    if !clustered[i] {
                        all[i] = l[near[i] as usize];
                    }
                }
            }
            (all, k)
        }
    };
    if stop.load(Ordering::Relaxed) {
        return Ok(());
    }
    set(sh, "Near-duplicates and local outlier factors", 0.68);
    let (dup, dup_groups, outlier, lof, near, near_k) = {
        // Tables: every standardised column within 0.01 sd; embeddings: cosine ≥ 0.995.
        let rule = if m == Modality::Table { mf::DupRule::MaxAbs(0.01) } else { mf::DupRule::Cosine(0.995) };
        // Decoder hidden states share a few huge directions (every pair looks alike by cosine):
        // centre them first.
        let lm = sh.lock().map(|s| s.embedder.contains("language model")).unwrap_or(false);
        let dup = if lm {
            let mut c = x.clone();
            let mean: Vec<f32> = (0..d).map(|j| (0..n).map(|i| x[i * d + j]).sum::<f32>() / n as f32).collect();
            c.chunks_exact_mut(d).for_each(|r| r.iter_mut().zip(&mean).for_each(|(v, m)| *v -= m));
            mf::near_duplicates(&c, n, d, rule)
        } else {
            mf::near_duplicates(&x, n, d, rule)
        };
        let groups = dup.iter().copied().max().map_or(0, |m| (m + 1).max(0) as usize);
        // LOF over every row (20 neighbours, as sklearn's default) in the working space.
        let k = 20.min(n - 1);
        let (idx, dist) = mf::knn_auto(&work, n, wd, k);
        let lof = mf::lof(&idx, &dist, n, k);
        let few = k.min(5);
        let near: Vec<u32> = (0..n).flat_map(|i| idx[i * k..i * k + few].to_vec()).collect();
        (dup, groups, mf::ranks01(&lof), lof, near, few)
    };
    if let Ok(mut s) = sh.lock() {
        s.cluster = cluster;
        s.clusters = clusters;
        s.dup = dup;
        s.dup_groups = dup_groups;
        s.outlier = outlier;
        s.lof = lof;
        s.near = near;
        s.near_k = near_k;
    }
    // The chosen map, published while it forms.
    let method = plan.method;
    if let Ok(mut s) = sh.lock() {
        s.method = Some(method);
    }
    if method == Method::Pca || n < 8 {
        let kept = mf::neighbours_kept(&fit_x, wd, &fit.iter().flat_map(|&i| pca3[i * 3..i * 3 + 3].to_vec()).collect::<Vec<_>>(), 3, fit_n.min(2000), 10);
        if let Ok(mut s) = sh.lock() {
            s.kept = Some(kept);
            s.phase = "Done".into();
        }
        return Ok(());
    }
    // Non-fitted rows follow their nearest fitted rows (weights once, positions every step).
    let rest: Vec<usize> = (0..n).filter(|i| fit.binary_search(i).is_err()).collect();
    let rest_x: Vec<f32> = rest.iter().flat_map(|&i| work[i * wd..(i + 1) * wd].to_vec()).collect();
    set(sh, "Linking every row to its nearest fitted rows", 0.7);
    let links = link(&fit_x, fit_n, wd, &rest_x, 5);
    let total_steps = match method {
        Method::Tsne => 1000,
        _ => mf::umap_epochs(fit_n),
    };
    let fill = |y: &[f32]| -> Vec<f32> {
        let mut all = vec![0f32; n * 3];
        for (j, &i) in fit.iter().enumerate() {
            all[i * 3..i * 3 + 3].copy_from_slice(&y[j * 3..j * 3 + 3]);
        }
        for (r, &i) in rest.iter().enumerate() {
            let mut acc = [0f32; 3];
            for &(f, w) in &links[r] {
                for c in 0..3 {
                    acc[c] += w * y[f as usize * 3 + c];
                }
            }
            all[i * 3..i * 3 + 3].copy_from_slice(&acc);
        }
        all
    };
    let mut on_step = |step: usize, y: &[f32]| -> bool {
        if stop.load(Ordering::Relaxed) {
            return false;
        }
        let all = fill(y);
        publish(sh, normalise(&all, n, 3));
        if let Ok(mut s) = sh.lock() {
            s.method_step = (step, total_steps);
            s.phase = format!("{} step {step} of {total_steps}", if method == Method::Tsne { "t-SNE" } else { "UMAP" });
            s.fraction = 0.72 + 0.27 * step as f32 / total_steps as f32;
        }
        true
    };
    let y = match method {
        Method::Tsne => mf::tsne(&fit_x, fit_n, wd, mf::TsneOptions { seed: plan.seed, perplexity: 30f32.min((fit_n as f32 - 1.0) / 3.0).max(2.0), ..Default::default() }, &mut on_step),
        _ => mf::umap(&fit_x, fit_n, wd, mf::UmapOptions { seed: plan.seed, ..Default::default() }, &mut on_step),
    };
    if stop.load(Ordering::Relaxed) {
        return Ok(());
    }
    let all = fill(&y);
    publish(sh, normalise(&all, n, 3));
    let m2 = fit_n.min(2000);
    let kept = mf::neighbours_kept(&fit_x[..m2 * wd], wd, &y[..m2 * 3], 3, m2, 10);
    if let Ok(mut s) = sh.lock() {
        s.kept = Some(kept);
        s.phase = "Done".into();
    }
    Ok(())
}

/// For each row of `q`, its `k` nearest rows of `fit` as (index, weight) with weights summing to 1
/// (inverse distance). Exact scan for small fits, the HNSW index above `EXACT_BELOW` rows.
fn link(fit: &[f32], m: usize, d: usize, q: &[f32], k: usize) -> Vec<Vec<(u32, f32)>> {
    let n = q.len() / d.max(1);
    let k = k.min(m).max(1);
    let (idx, dist) = nearest_in(fit, m, d, q, n, k);
    (0..n)
        .map(|i| {
            let w: Vec<f32> = dist[i * k..(i + 1) * k].iter().map(|dd| 1.0 / (dd + 1e-6)).collect();
            let sum: f32 = w.iter().sum::<f32>().max(1e-12);
            idx[i * k..(i + 1) * k].iter().zip(w).map(|(j, w)| (*j, w / sum)).collect()
        })
        .collect()
}

/// `k` nearest rows of `fit` for every row of `q` (indices, not squared distances).
fn nearest_in(fit: &[f32], m: usize, d: usize, q: &[f32], n: usize, k: usize) -> (Vec<u32>, Vec<f32>) {
    if m > mf::EXACT_BELOW && n > 2000 {
        let h = modeldive_analysis::ann::Hnsw::build(fit, m, d, &Default::default());
        return modeldive_analysis::ann::query_all(&h, q, n, d, k, (k * 3).max(48), false);
    }
    let t = modeldive_analysis::linalg::threads().clamp(1, 16);
    let per = n.div_ceil(t).max(1);
    let parts: Vec<(Vec<u32>, Vec<f32>)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..n).step_by(per).map(|a| {
            let b = (a + per).min(n);
            s.spawn(move || {
                let mut idx = Vec::with_capacity((b - a) * k);
                let mut dist = Vec::with_capacity((b - a) * k);
                for i in a..b {
                    let qi = &q[i * d..(i + 1) * d];
                    let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
                    for j in 0..m {
                        let dd: f32 = qi.iter().zip(&fit[j * d..(j + 1) * d]).map(|(a, b)| (a - b) * (a - b)).sum();
                        if best.len() < k || dd < best[best.len() - 1].0 {
                            let pos = best.partition_point(|p| p.0 <= dd);
                            best.insert(pos, (dd, j as u32));
                            best.truncate(k);
                        }
                    }
                    for c in 0..k {
                        let (dd, j) = best.get(c).or(best.last()).copied().unwrap_or((0.0, 0));
                        idx.push(j);
                        dist.push(dd.sqrt());
                    }
                }
                (idx, dist)
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap_or_default()).collect()
    });
    let (mut idx, mut dist) = (Vec::with_capacity(n * k), Vec::with_capacity(n * k));
    for (a, b) in parts {
        idx.extend(a);
        dist.extend(b);
    }
    (idx, dist)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_and_band_energies() {
        assert_eq!(time_value(&Json::from("2024-01-02")).unwrap() - time_value(&Json::from("2024-01-01")).unwrap(), 1.0);
        let tone: Vec<f32> = (0..16000).map(|i| (i as f32 * 0.3).sin()).collect();
        let e = band_energies(&tone);
        assert_eq!(e.len(), 64);
        let silent = band_energies(&vec![0.0; 16000]);
        assert!(e[..32].iter().sum::<f32>() > silent[..32].iter().sum::<f32>());
        let a = hashed_ngrams("the cat sat");
        let b = hashed_ngrams("the cat sat!");
        let c = hashed_ngrams("quantum chromodynamics");
        let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f32>();
        assert!(dot(&a, &b) > dot(&a, &c));
    }
}
