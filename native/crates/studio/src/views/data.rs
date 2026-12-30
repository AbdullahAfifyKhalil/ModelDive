//! Datasets: open a data file, a folder or a Hugging Face dataset and look at what is in it —
//! its columns, its rows, statistics per column, and a few checks before training on it.

use crate::lang::{mark, tr, tr_dyn, tr_s, trf};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use modeldive_core::datasets::stats::{self, ChatShape, ColumnInfo, ColumnType, NumericStats, TextStats};
use modeldive_core::datasets::{self, catalog, minhash, Dataset, Split};
use modeldive_core::remote::kaggle::{self, DatasetHit};
use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Canvas, Color, Rect};
use modeldive_ui::charts;
use modeldive_ui::{id, id2, ButtonKind, Cursor, Font, Ui};

use super::data_draw::piles as pic_piles;
use super::View;
use crate::jobs::{Job, Progress};
use crate::components::stagecraft;
use crate::{util, Ctx, Engine, ModelKind};

/// Sets on Hugging Face that people often start with.
const READY_HF_DATASETS: [(&str, &str); 5] = [
    ("stanfordnlp/imdb", "https://huggingface.co/datasets/stanfordnlp/imdb"),
    ("openai/gsm8k", "https://huggingface.co/datasets/openai/gsm8k"),
    ("rajpurkar/squad", "https://huggingface.co/datasets/rajpurkar/squad"),
    ("yahma/alpaca-cleaned", "https://huggingface.co/datasets/yahma/alpaca-cleaned"),
    ("scikit-learn/iris", "https://huggingface.co/datasets/scikit-learn/iris"),
];

/// Searches offered on Kaggle.
const READY_KAGGLE_QUERIES: [(&str, &str, &str); 6] = [
    (mark("Iris · UCI"), "iris", "https://www.kaggle.com/datasets/uciml/iris"),
    (mark("Titanic"), "titanic", "https://www.kaggle.com/datasets?search=titanic"),
    (mark("MNIST"), "mnist", "https://www.kaggle.com/datasets?search=mnist"),
    (mark("IMDB Reviews"), "imdb", "https://www.kaggle.com/datasets?search=imdb"),
    (mark("House Prices"), "house prices", "https://www.kaggle.com/datasets?search=house+prices"),
    (mark("Credit Card Fraud"), "credit card fraud", "https://www.kaggle.com/datasets?search=credit+card+fraud"),
];

/// 40-row rich offline AI models & prompts CSV written on demand to `<settings>/demo_models_dataset.csv`.
pub(crate) const DEMO_DATASET_CSV: &str = "\
model,family,params_m,context_k,mmlu,tok_per_sec,license,prompt
google/gemma-3-1b-it,Gemma,1000,32,48.6,184.2,Gemma,\"Explain why rotary positional embeddings extrapolate cleanly to longer context windows.\"
google/gemma-3-4b-it,Gemma,4000,128,63.4,112.5,Gemma,\"Compare grouped-query attention with standard multi-head attention in terms of KV cache bytes.\"
google/gemma-3-12b-it,Gemma,12000,128,74.8,58.1,Gemma,\"Write a concise Rust function that computes softmax with max-subtraction numerical stability.\"
google/gemma-3-27b-it,Gemma,27000,128,79.2,29.4,Gemma,\"Design an ablation study to isolate which attention heads drive factual recall in transformers.\"
google/gemma-2-2b-it,Gemma,2600,8,56.1,134.8,Gemma,\"Summarise the difference between sliding-window local attention and global attention layers.\"
google/gemma-2-9b-it,Gemma,9200,8,71.3,68.7,Gemma,\"Walk through how logit soft-capping prevents attention score overflow during pretraining.\"
google/paligemma2-3b-pt-224,PaliGemma,3000,8,58.4,96.0,Gemma,\"Describe the key structural regions visible in this protein contact map and highlight domains.\"
google/siglip-base-patch16-224,SigLIP,203,1,42.0,420.5,Apache-2.0,\"Explain why pairwise sigmoid contrastive loss scales better than softmax CLIP at smaller batch sizes.\"
google/flan-t5-small,T5,80,1,36.8,310.4,Apache-2.0,\"Translate the following machine learning abstract from English into crisp technical French.\"
google/flan-t5-base,T5,250,1,44.2,215.0,Apache-2.0,\"Classify whether the customer review expresses positive, neutral, or negative product sentiment.\"
Qwen/Qwen2.5-0.5B-Instruct,Qwen,494,32,47.5,245.6,Apache-2.0,\"List three practical checks to verify a fine-tuning dataset before starting a LoRA run.\"
Qwen/Qwen2.5-1.5B-Instruct,Qwen,1540,32,60.9,164.3,Apache-2.0,\"Show how to estimate FP16 and Q4_K_M memory footprints for a 7B transformer with 8k context.\"
Qwen/Qwen2.5-3B-Instruct,Qwen,3090,32,66.7,118.9,Apache-2.0,\"Explain activation patching and how causal mediation identifies critical MLP layers.\"
Qwen/Qwen2.5-7B-Instruct,Qwen,7610,128,74.2,74.5,Apache-2.0,\"Draft a unit test that checks byte-level BPE round-trip encoding across Arabic and Japanese text.\"
Qwen/Qwen2.5-14B-Instruct,Qwen,14700,128,79.7,44.2,Apache-2.0,\"Derive the exact rank-r LoRA parameter count for Q and V projections across 32 transformer layers.\"
Qwen/Qwen2.5-Coder-7B-Instruct,Qwen,7610,128,72.8,76.1,Apache-2.0,\"Refactor a blocking file reader into a streaming memory-mapped parser with zero extra copies.\"
Qwen/Qwen2-VL-2B-Instruct,Qwen,2200,32,57.3,128.4,Apache-2.0,\"Extract the axis labels and peak values from a spectrogram showing formant transitions.\"
HuggingFaceTB/SmolLM2-135M-Instruct,SmolLM,135,8,31.4,485.0,Apache-2.0,\"Write a two-sentence plain-English explanation of cosine similarity between two weight vectors.\"
HuggingFaceTB/SmolLM2-360M-Instruct,SmolLM,362,8,41.2,326.8,Apache-2.0,\"Explain why near-duplicate rows in a pretraining corpus distort validation perplexity.\"
HuggingFaceTB/SmolLM2-1.7B-Instruct,SmolLM,1710,8,54.9,158.0,Apache-2.0,\"Create a five-item evaluation rubric for testing instruction following on edge devices.\"
meta-llama/Llama-3.2-1B-Instruct,Llama,1240,128,49.3,192.4,Llama-3.2,\"Explain how RMSNorm differs from LayerNorm and why it reduces memory bandwidth pressure.\"
meta-llama/Llama-3.2-3B-Instruct,Llama,3210,128,63.4,119.2,Llama-3.2,\"Outline how speculative decoding pairs a small draft model with a larger verifier without loss.\"
meta-llama/Llama-3.1-8B-Instruct,Llama,8030,128,73.0,71.8,Llama-3.1,\"Diagnose why a quantised checkpoint exhibits perplexity spikes on rare numerical tokens.\"
mistralai/Mistral-7B-Instruct-v0.3,Mistral,7250,32,64.8,78.4,Apache-2.0,\"Compare SwiGLU feed-forward blocks against classic GELU MLPs in modern decoder transformers.\"
mistralai/Ministral-8B-Instruct,Mistral,8020,128,69.5,73.1,MRL,\"Explain how KV cache quantisation to INT8 impacts long-context needle-in-a-haystack recall.\"
microsoft/Phi-3.5-mini-instruct,Phi,3820,128,69.0,104.6,MIT,\"Prove why low-rank matrix updates commute differently when merged into quantised weights.\"
microsoft/Phi-4-mini-instruct,Phi,3840,128,71.8,101.2,MIT,\"Generate five synthetic math word problems graded from elementary arithmetic to linear algebra.\"
deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B,DeepSeek,1540,128,59.4,162.0,MIT,\"Trace a step-by-step chain of thought for checking whether a directed graph contains a cycle.\"
deepseek-ai/DeepSeek-R1-Distill-Qwen-7B,DeepSeek,7610,128,73.6,73.8,MIT,\"Explain how multi-head latent attention compresses KV states into a shared low-rank vector.\"
allenai/OLMo-2-7B-Instruct,OLMo,7300,4,66.2,76.5,Apache-2.0,\"List the open training stages from web crawl filtering through mid-training and preference tuning.\"
openai/whisper-tiny,Whisper,39,1,38.0,540.0,MIT,\"Transcribe noisy 16 kHz speech into timestamped segments and inspect encoder cross-attention.\"
openai/whisper-base,Whisper,74,1,43.5,390.0,MIT,\"Measure word error rate differences across clean studio speech and reverberant room audio.\"
openai/whisper-small,Whisper,244,1,51.2,210.5,MIT,\"Inspect log-Mel filterbank activations to see how Whisper separates voiced vowels from fricatives.\"
sentence-transformers/all-MiniLM-L6-v2,Encoder,22,1,45.1,890.0,Apache-2.0,\"Embed product support tickets into 384-dimensional unit vectors for semantic deduplication.\"
BAAI/bge-small-en-v1.5,Encoder,33,1,49.8,760.0,MIT,\"Cluster retrieval queries and compute silhouette scores across candidate UMAP projections.\"
answerdotai/ModernBERT-base,Encoder,149,8,55.6,340.2,Apache-2.0,\"Compare bidirectional masked language modelling representations with causal decoder hidden states.\"
nomic-ai/nomic-embed-text-v1.5,Encoder,137,8,53.9,365.4,Apache-2.0,\"Evaluate Matryoshka embedding truncation from 768 down to 128 dimensions on retrieval recall.\"
facebook/esm2_t6_8M_UR50D,Protein,8,1,41.0,620.0,MIT,\"Predict residue-residue contacts from attention heads on a 76-residue ubiquitin sequence.\"
EleutherAI/pythia-410m,Pythia,405,2,34.7,295.0,Apache-2.0,\"Compare checkpoint weights across training steps to measure induction-head formation.\"
TinyLlama/TinyLlama-1.1B-Chat-v1.0,Llama,1100,2,42.3,205.8,Apache-2.0,\"Benchmark token generation latency with 4-bit versus 8-bit weight quantisation on laptop CPU.\"
";

/// Ensure the 40-row offline sample dataset exists at `<settings>/demo_models_dataset.csv`.
fn ensure_demo_dataset() -> Result<PathBuf, String> {
    let dir = crate::settings::dir();
    let path = dir.join("demo_models_dataset.csv");
    if std::fs::metadata(&path).is_ok_and(|m| m.is_file() && m.len() >= DEMO_DATASET_CSV.len() as u64) {
        return Ok(path);
    }
    std::fs::create_dir_all(&dir).map_err(|e| format!("could not create settings folder: {e}"))?;
    std::fs::write(&path, DEMO_DATASET_CSV).map_err(|e| format!("could not write sample dataset: {e}"))?;
    Ok(path)
}

const TAB_KEYS: [&str; 4] = ["rows", "columns", "statistics", "checks"];

/// Rows shown on one page of the row browser.
const PAGE: usize = 50;
/// Rows fetched from the Hugging Face datasets-server per request (its maximum).
const HUB_ROWS: usize = 100;

/// Where the rows came from on the Hub, so other splits and searches can be fetched.
#[derive(Clone)]
struct Hub {
    id: String,
    config: String,
    split: String,
    /// Every (config, split) pair the dataset has.
    pairs: Vec<(String, String)>,
    query: String,
}

/// A dataset with everything that is cheap to know about it worked out once.
struct Loaded {
    ds: Dataset,
    schema: Vec<ColumnInfo>,
    chat: ChatShape,
    labels: Vec<String>,
    /// Every row's text, lower-cased, for the filter box.
    texts: Vec<String>,
    hub: Option<Hub>,
    /// Rows that repeat an earlier row exactly, empty cells, and columns with one value only.
    repeated: usize,
    empty: usize,
    constant: Vec<String>,
    /// The columns and rows as the picture draws them.
    shapes: super::data_draw::Shapes,
    /// Which rows and cells are at fault.
    flaws: super::data_draw::Flaws,
}

impl Loaded {
    /// The dataset in a sentence or two, and whether nothing needs attention.
    fn reading(&self) -> (String, bool) {
        let mut s = Vec::new();
        if !self.chat.kind.is_empty() {
            s.push(trf("Conversations: {}, with {} messages each on average.", &[&util::thousands(self.chat.rows_with_chat as u64), &format!("{:.1}", self.chat.turns.mean)]));
        } else if let Some(l) = self.labels.first() {
            let b = stats::class_balance(&self.ds.rows, l);
            let even = b.first().zip(b.last()).is_some_and(|(a, z)| a.1 <= z.1 * 3);
            s.push(trf("A table for teaching a model to tell \"{}\": {} classes, {}.", &[l, &b.len(), &if even { tr("in fairly even numbers") } else { tr("in very uneven numbers") }]));
        } else if self.schema.len() == 1 && self.schema[0].kind == ColumnType::Text {
            s.push(tr("Plain text, for teaching a model to write or for searching."));
        } else {
            let n = self.schema.iter().filter(|c| matches!(c.kind, ColumnType::Int | ColumnType::Float)).count();
            s.push(trf("{} of the {} columns hold numbers.", &[&n, &self.schema.len()]));
        }
        let mut wrong = Vec::new();
        if self.empty > 0 {
            wrong.push(trf("{} empty cells", &[&util::thousands(self.empty as u64)]));
        }
        if self.repeated > 0 {
            wrong.push(trf("{} rows that repeat an earlier one", &[&util::thousands(self.repeated as u64)]));
        }
        if !self.constant.is_empty() {
            wrong.push(trf("{} columns with the same value everywhere", &[&self.constant.len()]));
        }
        let fine = wrong.is_empty();
        s.push(if fine { tr("No empty cells and no repeated rows.") } else { trf("To look at before you use it: {}.", &[&wrong.join(", ")]) });
        (s.join(" "), fine)
    }
}

/// Statistics for one column (or for the conversations, when `column` is empty).
#[derive(Default)]
struct ColStats {
    numeric: Option<NumericStats>,
    text: Option<TextStats>,
    longest: String,
    shortest: String,
    balance: Vec<(String, usize)>,
    values: usize,
    /// Histograms with whole-number bins when the values are small whole numbers:
    /// numbers (or list lengths), characters, words, tokens.
    hist: [Option<Hist>; 4],
    /// Conversations by number of turns.
    turns: Vec<(String, usize)>,
}

/// Bin counts over [lo, hi].
#[derive(Clone)]
struct Hist {
    lo: f32,
    hi: f32,
    counts: Vec<f32>,
    /// One bin per whole number, starting at `lo + 0.5`.
    whole: bool,
}

/// A histogram; whole-number bins are labelled with their numbers.
fn draw_hist(ui: &mut Ui, r: Rect, h: &Hist, color: Color) {
    if !h.whole {
        charts::histogram(ui, r, &h.counts, h.lo, h.hi, color);
        return;
    }
    let first = (h.lo + 0.5) as i64;
    let n = h.counts.len();
    let label = |i: usize| (first + i as i64).to_string();
    charts::bar_chart(ui, r, &h.counts, &label, &|_| color);
    // The chart names every bar only when there is room; otherwise name the ends.
    let p = r.pad(46.0, 8.0, 10.0, 24.0);
    if p.w / n.max(1) as f32 >= 28.0 {
        return;
    }
    let t = ui.theme.clone();
    ui.label(Rect::new(p.x, p.bottom() + 4.0, 60.0, 16.0), &label(0), 11.0, Font::Regular, t.muted);
    ui.label_right(Rect::new(p.right() - 60.0, p.bottom() + 4.0, 60.0, 16.0), &label(n - 1), 11.0, Font::Regular, t.muted);
}

/// One bin per value for small whole numbers, else the 24 bins of the summary.
fn hist(values: &[f64], n: &NumericStats) -> Hist {
    let whole = values.iter().all(|v| v.fract() == 0.0);
    if whole && !values.is_empty() && n.max - n.min <= 30.0 {
        let lo = n.min as i64;
        let mut counts = vec![0f32; (n.max as i64 - lo + 1) as usize];
        for v in values {
            counts[(*v as i64 - lo) as usize] += 1.0;
        }
        return Hist { lo: n.min as f32 - 0.5, hi: n.max as f32 + 0.5, counts, whole: true };
    }
    Hist { lo: n.min as f32, hi: n.max as f32, counts: n.histogram.clone(), whole: false }
}

enum Media {
    Image(usize, usize, Vec<u32>),
    Wave(Vec<(f32, f32)>, f32),
}

/// Quick-sample benchmark questions found in the rows: (question, row).
struct Contamination {
    checked: usize,
    found: Vec<(String, usize)>,
}

pub struct Datasets {
    input: String,
    table: crate::components::table::Table,
    choosing: bool,
    load: Option<Job<Loaded>>,
    data: Option<Arc<Loaded>>,
    error: Option<String>,
    tab: usize,
    /// The rows as a plain table in place of the picture.
    raw: bool,
    /// Which data the picture was first drawn for, and when: its lines grow in from there.
    grew: (usize, f64),
    filter: String,
    applied: Option<String>,
    matches: Vec<usize>,
    page: usize,
    selected: Option<usize>,
    /// Column picked in the statistics tab; `usize::MAX` is the conversations.
    column: usize,
    /// Equations mode: which other number column is set beside it.
    eq_other: usize,
    columns: HashMap<(usize, bool), Job<ColStats>>,
    media: HashMap<(usize, String), Job<Media>>,
    contamination: Option<Job<Contamination>>,
    export_csv: bool,
    catalog: bool,
    task: usize,
    autostart: bool,
    /// The practice table was offered (once).
    started: bool,
    kaggle_browse: bool,
    kaggle_query: String,
    kaggle_search: Option<Job<Vec<DatasetHit>>>,
    kaggle_hits: Vec<DatasetHit>,
    kaggle_err: Option<String>,
}

impl Default for Datasets {
    fn default() -> Self {
        let tab = match std::env::var("MODELDIVE_DATA_TAB").unwrap_or_default().as_str() {
            "columns" => 1,
            "stats" => 2,
            "checks" => 3,
            "catalog" => 9,
            _ => 0,
        };
        Datasets {
            table: Default::default(),
            input: std::env::var("MODELDIVE_FILE").unwrap_or_default(),
            choosing: false,
            load: None,
            data: None,
            error: None,
            tab: if tab == 9 { 0 } else { tab },
            raw: false,
            grew: (0, 0.0),
            filter: String::new(),
            applied: None,
            matches: Vec::new(),
            page: 0,
            selected: None,
            column: 0,
            eq_other: 0,
            columns: HashMap::new(),
            media: HashMap::new(),
            contamination: None,
            export_csv: false,
            catalog: tab == 9,
            task: 0,
            autostart: std::env::var_os("MODELDIVE_AUTOSTART").is_some(),
            started: false,
            kaggle_browse: false,
            kaggle_query: String::new(),
            kaggle_search: None,
            kaggle_hits: Vec::new(),
            kaggle_err: None,
        }
    }
}

impl View for Datasets {
    fn name(&self) -> &'static str {
        mark("Datasets")
    }
    fn group(&self) -> &'static str {
        mark("Data")
    }
    fn hint(&self) -> &'static str {
        mark("Open JSONL, CSV, Parquet, Arrow or a Hugging Face dataset: its columns, rows, statistics, duplicates and overlap with benchmarks")
    }
    fn applies(&self, _kind: ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.load.as_ref().is_some_and(|j| j.result.is_none())
            || self.columns.values().any(|j| j.result.is_none())
            || self.media.values().any(|j| j.result.is_none())
            || self.contamination.as_ref().is_some_and(|j| j.result.is_none())
            || self.kaggle_search.as_ref().is_some_and(|j| j.result.is_none())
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
        self.input = path.to_string();
        self.open(path);
    }
    fn save_to(&mut self, ctx: &mut Ctx, path: &str) {
        match self.export_rows(path) {
            Ok(n) => ctx.notify(modeldive_ui::NoticeKind::Success, trf("Saved {} rows to {}", &[&n, &path])),
            Err(e) => ctx.notify(modeldive_ui::NoticeKind::Error, e),
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let Some(d) = &self.data else { return obj! { "open" => false, "loading" => self.load.is_some(), "error" => self.error.clone().map_or(Json::Null, Json::from) } };
        let ds = &d.ds;
        let columns = d.schema.iter().map(|c| obj! { "name" => c.name.clone(), "type" => c.kind.name(), "empty_percent" => c.null_percent(), "distinct" => c.distinct, "example" => c.example.clone() }).collect();
        let classes = d.labels.iter().map(|l| obj! { "column" => l.clone(), "rows" => Json::Object(stats::class_balance(&ds.rows, l).into_iter().take(50).map(|(k, n)| (k, n.into())).collect()) }).collect();
        let numbers = self.columns.iter().filter_map(|((c, _), j)| match &j.result {
            Some(Ok(s)) => {
                let mut o = obj! { "column" => d.schema.get(*c).map_or("conversations".to_string(), |c| c.name.clone()), "values" => s.values };
                if let Some(n) = &s.numeric {
                    o.insert("numbers", obj! { "min" => n.min, "max" => n.max, "mean" => n.mean, "std" => n.std });
                }
                if let Some(x) = &s.text {
                    o.insert("text", obj! { "characters" => x.chars.mean, "words" => x.words.mean, "exact_duplicates" => x.exact_duplicates, "near_duplicates" => x.near_duplicates });
                }
                Some(o)
            }
            _ => None,
        }).collect();
        let overlap = match self.contamination.as_ref().map(|j| &j.result) {
            Some(Some(Ok(c))) => obj! { "questions" => c.checked, "found" => Json::Array(c.found.iter().map(|(q, r)| obj! { "question" => q.clone(), "row" => *r }).collect()) },
            _ => Json::Null,
        };
        let (reading, fine) = d.reading();
        obj! {
            "open" => true, "name" => ds.name.clone(), "source" => ds.source.clone(), "format" => ds.format.clone(), "split" => ds.split.clone(),
            "rows" => ds.rows.len(), "rows_in_all" => ds.total_rows.map_or(Json::Null, |n| Json::Int(n as i64)), "sampled" => ds.sampled,
            "tab" => TAB_KEYS[self.tab.min(3)], "reading" => reading, "fine" => fine, "repeated_rows" => d.repeated, "empty_cells" => d.empty, "columns_with_one_value" => d.constant.clone(),
            "columns" => Json::Array(columns), "classes" => Json::Array(classes), "statistics" => Json::Array(numbers), "benchmark_overlap" => overlap,
            "filter" => self.filter.clone(), "rows_shown" => self.matches.len(), "row" => self.selected.and_then(|i| ds.rows.get(i).cloned()).unwrap_or(Json::Null)
        }
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let Some(d) = &self.data else {
            return "Datasets view. No dataset is open. The user can open a local file or folder (JSONL, JSON, CSV/TSV, Parquet, Arrow, text, images, audio) or a Hugging Face dataset id.".into();
        };
        let ds = &d.ds;
        let mut s = format!("Datasets view. Open: {} ({}), format {}, split {}. ", ds.name, ds.source, ds.format, ds.split);
        s.push_str(&format!("{} rows in memory", ds.rows.len()));
        if let Some(n) = ds.total_rows {
            s.push_str(&format!(" of {n} in the split"));
        }
        if ds.sampled {
            s.push_str(" (a uniform sample)");
        }
        s.push_str(". Columns: ");
        s.push_str(&d.schema.iter().map(|c| format!("{} {} ({:.0}% empty, {} distinct)", c.name, c.kind.name(), c.null_percent(), c.distinct)).collect::<Vec<_>>().join(", "));
        s.push_str(". ");
        if !d.chat.kind.is_empty() {
            s.push_str(&format!("Chat format: {} in column {}: {} conversations, {:.1} turns on average, {} with a system prompt, roles {}. ", d.chat.kind, d.chat.column, d.chat.rows_with_chat, d.chat.turns.mean, d.chat.system_prompts, d.chat.roles.iter().map(|(r, n)| format!("{r} {n}")).collect::<Vec<_>>().join(", ")));
        }
        for l in &d.labels {
            let b = stats::class_balance(&ds.rows, l);
            s.push_str(&format!("Label column {l}: {}. ", b.iter().take(10).map(|(k, n)| format!("{k} {n}")).collect::<Vec<_>>().join(", ")));
        }
        if ds.splits.len() > 1 {
            s.push_str(&format!("Splits: {}. ", ds.splits.iter().map(|sp| format!("{} {}", sp.name, sp.rows.map(|n| n.to_string()).unwrap_or("?".into()))).collect::<Vec<_>>().join(", ")));
        }
        for ((col, _), job) in &self.columns {
            let Some(Ok(st)) = &job.result else { continue };
            let name = if *col == usize::MAX { "conversations".to_string() } else { d.schema.get(*col).map(|c| c.name.clone()).unwrap_or_default() };
            if let Some(n) = &st.numeric {
                s.push_str(&format!("Column {name}: min {} max {} mean {:.3} std {:.3}. ", n.min, n.max, n.mean, n.std));
            }
            if let Some(tx) = &st.text {
                s.push_str(&format!("Column {name} text: {:.0} characters and {:.0} words on average", tx.chars.mean, tx.words.mean));
                if let Some(tk) = &tx.tokens {
                    s.push_str(&format!(", {:.0} tokens", tk.mean));
                }
                s.push_str(&format!("; {} exact and {} near duplicates; languages {}; top words {}. ", tx.exact_duplicates, tx.near_duplicates, tx.languages.iter().take(4).map(|(l, n)| format!("{l} {n}")).collect::<Vec<_>>().join(", "), tx.top_words.iter().take(12).map(|(w, _)| w.as_str()).collect::<Vec<_>>().join(" ")));
            }
        }
        if let Some(Some(Ok(c))) = self.contamination.as_ref().map(|j| &j.result) {
            s.push_str(&format!("Contamination check: {} of {} built-in benchmark questions found in the rows. ", c.found.len(), c.checked));
        }
        if !self.filter.is_empty() {
            s.push_str(&format!("Filter \"{}\" matches {} rows. ", self.filter, self.matches.len()));
        }
        if let Some(i) = self.selected {
            if let Some(r) = ds.rows.get(i) {
                s.push_str(&format!("Selected row {}: {}", i + 1, r.to_compact().chars().take(600).collect::<String>()));
            }
        }
        s
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            super::eqflow::pane::action(),
            A::new("open", mark("Open a dataset"), "Open a dataset file or folder (CSV, JSON lines, Parquet, Arrow…) or a Hugging Face dataset id, and profile it.").path("path", "A local file or folder.").str("hub", "A Hugging Face dataset id such as allenai/ai2_arc.").long(),
            A::new("tab", mark("Show a page"), "Show the rows, the columns, the statistics of one column, or the checks.").choice("name", "Which page.", &TAB_KEYS).req().str("column", "The column whose statistics to show."),
            A::new("row", mark("Read a row"), "Choose one row to read; the pages that take a prompt use it too.").int("index", "The row, from 0.").range(0.0, 1e12).req().returns("data", crate::catalog::spec::object(&[("row", crate::catalog::spec::t("object", "The chosen row."))])),
            A::new("find", mark("Find data"), "Show where to get data: practice sets, common sets on Hugging Face, or a search on Kaggle.").str("kaggle", "Words to search Kaggle for."),
            A::new("filter", mark("Filter the rows"), "Show only rows containing a text.").str("text", "The text (empty shows all)."),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "equations" => {
                self.tab = 2;
                Some(ctx.eq.act(&mut ctx.settings, args))
            }
            "open" => {
                let target = args.get("path").and_then(Json::as_str).map(String::from).or_else(|| args.get("hub").and_then(Json::as_str).map(|h| format!("hf:{h}")))?;
                let display = target
                    .strip_prefix("hf://datasets/")
                    .or_else(|| target.strip_prefix("hf://"))
                    .or_else(|| target.strip_prefix("hf:"))
                    .unwrap_or(&target);
                self.input = display.to_string();
                self.open(&target);
                Some(format!("Opening {}", self.input))
            }
            "tab" => {
                self.tab = TAB_KEYS.iter().position(|k| args.get("name").and_then(Json::as_str) == Some(*k))?;
                self.catalog = false;
                if let (Some(c), Some(d)) = (args.get("column").and_then(Json::as_str), &self.data) {
                    self.column = d.schema.iter().position(|x| x.name == c)?;
                }
                Some(format!("Showing {}", TAB_KEYS[self.tab]))
            }
            "row" => {
                let i = args.get("index").and_then(Json::as_f64)? as usize;
                if i >= self.data.as_ref()?.ds.rows.len() {
                    return None;
                }
                self.selected = Some(i);
                self.page = self.matches.iter().position(|m| *m == i).map_or(self.page, |k| k / PAGE);
                Some(format!("Row {i}"))
            }
            "find" => {
                self.catalog = true;
                if let Some(q) = args.get("kaggle").and_then(Json::as_str) {
                    self.kaggle_browse = true;
                    self.kaggle_query = q.into();
                    self.start_kaggle_search();
                }
                Some("Showing where to get data".into())
            }
            "filter" => {
                self.filter = args.get("text").and_then(Json::as_str).unwrap_or("").to_string();
                Some(format!("Filtering rows by \"{}\"", self.filter))
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump();
        // The page opens on a practice table, so there is something to look at.
        if !self.started {
            self.started = true;
            if self.input.is_empty() && self.data.is_none() && self.load.is_none() && !self.catalog {
                if let Ok(p) = crate::practice_data::path("flowers.csv") {
                    self.open(&p.to_string_lossy());
                }
            }
        }
        if self.autostart && !self.input.is_empty() && self.load.is_none() && self.data.is_none() {
            self.autostart = false;
            let input = self.input.clone();
            self.open(&input);
        }
        let r = super::header(ui, r, &tr("Datasets"), &tr("Look at training or evaluation data before you use it: its columns, its rows, what the text is like, and whether it repeats itself or a benchmark."));
        super::depth_parts::tall(ui, id("ds-whole"), r, if r.w >= 660.0 { 420.0 } else { 620.0 }, |ui, r| self.draw_body(ui, ctx, r));
    }
}

impl Datasets {
    fn draw_body(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();

        // The open bar: on a narrow page the buttons go under the field.
        let loading = self.load.as_ref().is_some_and(|j| j.result.is_none());
        let words = [tr("Choose…"), tr("Folder…"), if loading { tr("Stop") } else { tr("Open") }, tr("Find data")];
        let ws: Vec<f32> = words.iter().map(|w| super::button_width(ui, w, 78.0)).collect();
        let need = ws.iter().sum::<f32>() + 8.0 * ws.len() as f32;
        let two = r.w - need < 260.0;
        let (bar, rest) = r.take_top(if two { 74.0 } else { 36.0 });
        let field_w = if two { bar.w } else { bar.w - need };
        modeldive_ui::audit::bind("open");
        let entered = ui.text_field(id("ds-path"), ui.at(bar, 0.0, field_w, bar.y, 32.0), &mut self.input, &tr("A file or folder, or a Hugging Face dataset id such as allenai/ai2_arc"));
        let (mut x, by) = if two { (0.0, bar.y + 40.0) } else { (field_w + 8.0, bar.y) };
        let mut hit = None;
        for (k, (word, w)) in words.iter().zip(&ws).enumerate() {
            let at = ui.at(bar, x, *w, by, 32.0);
            let on = k != 2 || loading || !self.input.trim().is_empty();
            let kind = if k == 2 && !loading && on { ButtonKind::Primary } else { ButtonKind::Normal };
            if ui.button_enabled(at, word, kind, on) {
                hit = Some(k);
            }
            x += w + 8.0;
        }
        match hit {
            Some(k @ (0 | 1)) => {
                self.choosing = true;
                modeldive_ui::request_open(k == 1);
            }
            Some(2) if loading => {
                if let Some(j) = &self.load {
                    j.progress.cancel();
                }
                self.load = None;
            }
            Some(3) => self.catalog = !self.catalog,
            _ if (hit == Some(2) || entered) && !self.input.trim().is_empty() => {
                let input = self.input.clone();
                self.open(&input);
            }
            _ => {}
        }
        let mut rest = rest.pad(0.0, 12.0, 0.0, 0.0);
        if let Some(job) = &self.load {
            if job.result.is_none() {
                let (k, msg) = job.progress.get();
                super::working(ui, Rect::new(rest.x, rest.y, rest.w, 40.0), &if msg.is_empty() { tr("Reading the rows") } else { tr_dyn(&msg) }, k);
                ui.state.animating = true;
                rest = rest.pad(0.0, 48.0, 0.0, 0.0);
            }
        }
        if let Some(e) = self.error.clone() {
            super::error(ui, rest, &e);
            rest = rest.pad(0.0, 102.0, 0.0, 0.0);
        }
        let Some(data) = self.data.clone().filter(|_| !self.catalog) else {
            if !loading {
                self.draw_finder(ui, rest);
            }
            return;
        };
        // Keep the filtered rows up to date.
        if self.applied.as_deref() != Some(self.filter.as_str()) {
            let words: Vec<String> = self.filter.to_lowercase().split_whitespace().map(String::from).collect();
            self.matches = (0..data.ds.rows.len()).filter(|&i| words.iter().all(|w| data.texts[i].contains(w.as_str()))).collect();
            self.applied = Some(self.filter.clone());
            self.page = 0;
            if self.selected.is_none_or(|s| !self.matches.contains(&s)) {
                self.selected = self.matches.first().copied();
            }
        }

        // What is open, what it is, and where it can go.
        let ds = &data.ds;
        let (export_l, prep_l) = (tr("Export…"), tr("Open in Data prep"));
        let (export_w, prep_w, fmt_w) = (super::button_width(ui, &export_l, 84.0), super::button_width(ui, &prep_l, 120.0), 120.0);
        let ctl_w = export_w + prep_w + fmt_w + 16.0;
        let two = rest.w < ctl_w + 300.0;
        let title_w = if two { rest.w } else { rest.w - ctl_w - 12.0 };
        ui.label(ui.at(rest, 0.0, title_w, rest.y, 22.0), &ds.name, 16.0, Font::Bold, t.ink);
        ui.tooltip(ui.at(rest, 0.0, title_w, rest.y, 22.0), ds.source.clone());
        let mut meta = vec![tr_dyn(&ds.format)];
        meta.push(match ds.total_rows {
            Some(n) if n as usize != ds.rows.len() => trf("{} of {} rows", &[&util::thousands(ds.rows.len() as u64), &util::thousands(n)]),
            _ => trf("{} rows", &[&util::thousands(ds.rows.len() as u64)]),
        });
        meta.push(if data.schema.len() == 1 { tr("1 column") } else { trf("{} columns", &[&data.schema.len()]) });
        if ds.bytes > 0 {
            meta.push(util::bytes(ds.bytes as f64));
        }
        if ds.sampled {
            meta.push(tr("statistics use an even sample"));
        }
        ui.label(ui.at(rest, 0.0, title_w, rest.y + 24.0, 20.0), &meta.join("  ·  "), 12.5, Font::Regular, t.muted);
        let (cx, cy) = if two { (0.0, rest.y + 50.0) } else { (rest.w - ctl_w, rest.y + 4.0) };
        if let Some(k) = super::segmented(ui, ui.at(rest, cx, fmt_w, cy, 28.0), &["JSONL", "CSV"], self.export_csv as usize) {
            self.export_csv = k == 1;
        }
        if ui.button(ui.at(rest, cx + fmt_w + 8.0, export_w, cy, 28.0), &export_l, ButtonKind::Normal) {
            let stem = ds.name.split(['/', '.']).next().unwrap_or("rows").to_string();
            modeldive_ui::request_save(&format!("{stem}-{}.{}", ds.split, if self.export_csv { "csv" } else { "jsonl" }));
        }
        // Hand-off: the same file in Data prep (profile, clean, transform, export).
        if ui.button(ui.at(rest, cx + fmt_w + export_w + 16.0, prep_w, cy, 28.0), &prep_l, ButtonKind::Normal) {
            ctx.open_in(mark("Data prep"), crate::workspace::Target { action: Some(("open".into(), modeldive_core::obj! {"path" => ds.source.clone()})), ..Default::default() });
        }
        let y = if two { cy + 38.0 } else { rest.y + 50.0 };
        let rest = rest.pad(0.0, y - rest.y, 0.0, 0.0);

        // Tabs, and the split picker for the Hub.
        let (tabs_r, body) = rest.take_top(40.0);
        let tabs = [mark("Rows"), mark("Columns"), mark("Statistics"), mark("Checks")];
        let split_w = if data.hub.as_ref().is_some_and(|h| h.pairs.len() > 1) { (tabs_r.w * 0.36).min(260.0) } else { 0.0 };
        modeldive_ui::audit::bind("tab");
        if let Some(k) = super::segmented_strip(ui, "ds-tabs", ui.at(tabs_r, 0.0, tabs_r.w - if split_w > 0.0 { split_w + 10.0 } else { 0.0 }, tabs_r.y, 30.0), &tabs, self.tab) {
            self.tab = k;
        }
        if let Some(hub) = &data.hub {
            if hub.pairs.len() > 1 {
                let options: Vec<String> = hub.pairs.iter().map(|(c, s)| format!("{c} · {s}")).collect();
                let chosen = hub.pairs.iter().position(|(c, s)| *c == hub.config && *s == hub.split).unwrap_or(0);
                let w = split_w;
                if let Some(k) = ui.dropdown(id("ds-split"), ui.at(tabs_r, tabs_r.w - w, w, tabs_r.y, 30.0), &options, chosen) {
                    let (c, s) = hub.pairs[k].clone();
                    self.open_hub(hub.id.clone(), Some(c), Some(s), String::new());
                }
            }
        }
        let mut body = body.pad(0.0, 4.0, 0.0, 0.0);
        // The picture carries this sentence itself. It stands under the tabs, so that they keep
        // their place whichever is chosen.
        if self.tab != 0 || self.raw {
            let (text, fine) = data.reading();
            let w = (body.w - 12.0).min(860.0);
            let h = ui.paragraph_height(w, &text, 13.0, Font::Medium);
            ui.canvas.fill_round_rect(ui.at(body, 0.0, 3.0, body.y + 1.0, h), 1.5, if fine { t.good } else { t.warning });
            ui.paragraph(ui.at(body, 12.0, w, body.y, 20.0), &text, 13.0, Font::Medium, t.ink);
            body = body.pad(0.0, h + 14.0, 0.0, 0.0);
        }
        match self.tab {
            0 => self.draw_rows(ui, ctx, &data, body),
            1 => self.draw_columns(ui, &data, body),
            2 => self.draw_stats(ui, ctx, &data, body),
            _ => self.draw_checks(ui, &data, body),
        }
    }
}

impl Datasets {
    /// Export the currently matched rows to `path` (`.csv`, `.jsonl`, `.parquet`, `.arrow` or `.tar`).
    fn export_rows(&self, path: &str) -> Result<usize, String> {
        let Some(d) = &self.data else {
            return Err(tr("Open a dataset first"));
        };
        let rows: Vec<Json> = if self.applied.is_some() {
            self.matches.iter().filter_map(|&i| d.ds.rows.get(i).cloned()).collect()
        } else {
            d.ds.rows.clone()
        };
        let lower = path.to_lowercase();
        if lower.ends_with(".parquet") || lower.ends_with(".arrow") || lower.ends_with(".tar") {
            let frame = modeldive_core::datatk::Frame::from_rows(&rows);
            modeldive_core::datatk::export::save(&frame, Path::new(path), &[], 1000).map_err(|e| e.to_string())?;
        } else {
            let text = if self.export_csv || lower.ends_with(".csv") { datasets::to_csv(&rows) } else { datasets::to_jsonl(&rows) };
            std::fs::write(path, text).map_err(|e| e.to_string())?;
        }
        crate::journal::cleaned(&d.ds.source, path, rows.len());
        Ok(rows.len())
    }

    fn pump(&mut self) {
        // Collect finished results so `busy` sees them, whichever tab is showing.
        self.columns.values_mut().for_each(|j| {
            j.running();
        });
        self.media.values_mut().for_each(|j| {
            j.running();
        });
        if let Some(j) = &mut self.contamination {
            j.running();
        }
        if let Some(job) = &mut self.kaggle_search {
            if !job.running() {
                let mut job = self.kaggle_search.take().unwrap();
                match job.result.take() {
                    Some(Ok(hits)) => {
                        self.kaggle_hits = hits;
                        self.kaggle_err = None;
                    }
                    Some(Err(e)) => self.kaggle_err = Some(e),
                    None => {}
                }
            }
        }
        if let Some(job) = &mut self.load {
            if !job.running() {
                let mut job = self.load.take().unwrap();
                match job.result.take() {
                    Some(Ok(l)) => {
                        let rows = Arc::new(l);
                        self.data = Some(rows.clone());
                        // The title says what is open; the field is free for the next one.
                        self.input.clear();
                        self.error = None;
                        self.applied = None;
                        self.selected = None;
                        self.columns.clear();
                        self.media.clear();
                        self.catalog = false;
                        self.kaggle_browse = false;
                        self.column = if rows.chat.kind.is_empty() { first_interesting(&rows.schema) } else { usize::MAX };
                        let d = rows.clone();
                        self.contamination = Some(Job::spawn(move |p| Ok(contamination(&d, p))).named(&tr("Datasets")));
                    }
                    Some(Err(e)) => self.error = Some(e),
                    None => {}
                }
            }
        }
    }

    /// Open a path, a Kaggle dataset URI/link, or a Hugging Face id ("owner/name", "hf:owner/name", "hf://datasets/owner/name" or a dataset URL).
    fn open(&mut self, target: &str) {
        let target = target.trim();
        if target.is_empty() {
            return;
        }
        let expanded = if let Some(rest) = target.strip_prefix("~/") { std::env::var("HOME").map(|h| format!("{h}/{rest}")).unwrap_or(target.into()) } else { target.to_string() };
        let path = PathBuf::from(&expanded);
        if path.exists() {
            self.error = None;
            self.load = Some(
                Job::spawn(move |p| {
                    let progress = |k: f32, m: &str| {
                        p.set(k, m.to_string());
                        !p.cancelled()
                    };
                    let ds = datasets::open_with(&path, datasets::SAMPLE_LIMIT, &progress).map_err(|e| e.to_string())?;
                    Ok(finish(ds, None))
                })
                .named(&tr("Datasets")),
            );
            return;
        }
        if let Some(spec) = kaggle::parse(target) {
            self.error = None;
            self.load = Some(
                Job::spawn(move |p| {
                    let progress = |k: f32, m: &str| {
                        p.set(k * 0.6, m.to_string());
                    };
                    let path = kaggle::open_spec(&spec, &progress).map_err(|e| crate::remote::explain(&e))?;
                    let ds_prog = |k: f32, m: &str| {
                        p.set(0.6 + k * 0.4, m.to_string());
                        !p.cancelled()
                    };
                    let ds = datasets::open_with(&path, datasets::SAMPLE_LIMIT, &ds_prog).map_err(|e| e.to_string())?;
                    Ok(finish(ds, None))
                })
                .named(&tr("Datasets")),
            );
            return;
        }
        match hub_id(target) {
            Some(id) => self.open_hub(id, None, None, String::new()),
            None => self.error = Some(trf("There is no file or folder at {}, and it does not look like a Hugging Face id (owner/name).", &[&target])),
        }
    }

    fn open_hub(&mut self, dataset: String, config: Option<String>, split: Option<String>, query: String) {
        self.error = None;
        self.load = Some(Job::spawn(move |p| hub_load(&dataset, config, split, &query, p)).named(&tr("Datasets")));
    }

    fn start_kaggle_search(&mut self) {
        let q = self.kaggle_query.trim().to_string();
        self.kaggle_err = None;
        self.kaggle_search = Some(
            Job::spawn(move |_| {
                kaggle::search_datasets(&q, kaggle::DATASET_SORTS[0], kaggle::FILE_TYPES[0], kaggle::LICENCES[0], None, None, 1)
                    .map_err(|e| crate::remote::explain(&e))
            })
            .named(&tr("Searching Kaggle")),
        );
    }

    /// Where to get data: the sets that come with the app, then Hugging Face or Kaggle.
    fn draw_finder(&mut self, ui: &mut Ui, r: Rect) {
        let (chosen, h) = crate::components::practice::row(ui, Rect::new(r.x, r.y, r.w, 24.0), &["table", "clean", "text", "chat", "eval"]);
        let mut y = r.y + h + 2.0;
        // Forty made-up rows about models, with numbers, classes and prompts.
        let label = tr("Models (made-up scores)");
        let w = crate::components::pill_width(ui, &label).min(r.w);
        let mut open = match chosen {
            Some(Err(e)) => {
                self.error = Some(e);
                None
            }
            Some(Ok(p)) => Some(p),
            None => None,
        };
        if crate::components::small_pill(ui, ui.at(r, 0.0, w, y, 24.0), &label, false, Some(&tr("40 rows with numbers, classes and prompts. The scores are invented."))) {
            match ensure_demo_dataset() {
                Ok(p) => open = Some(p.display().to_string()),
                Err(e) => self.error = Some(e),
            }
        }
        // Sets people often start with, one press away.
        let mut x = w + 14.0;
        for (id, link) in READY_HF_DATASETS {
            let w = crate::components::pill_width(ui, id);
            if x + w > r.w {
                break;
            }
            if crate::components::small_pill(ui, ui.at(r, x, w, y, 24.0), id, false, Some(link)) {
                open = Some(id.into());
            }
            x += w + 6.0;
        }
        y += 38.0;
        let opts = [mark("Hugging Face"), mark("Kaggle")];
        let sw = super::segmented_width(ui, &opts);
        if let Some(k) = super::segmented(ui, ui.at(r, 0.0, sw, y, 28.0), &opts, usize::from(self.kaggle_browse)) {
            self.kaggle_browse = k == 1;
            if self.kaggle_browse && self.kaggle_hits.is_empty() && self.kaggle_search.is_none() {
                if self.kaggle_query.trim().is_empty() {
                    self.kaggle_query = "iris".into();
                }
                self.start_kaggle_search();
            }
        }
        y += 40.0;
        if let Some(p) = open {
            self.input = p.clone();
            self.open(&p);
            return;
        }
        let body = Rect::new(r.x, y, r.w, (r.bottom() - y).max(60.0));
        if self.kaggle_browse {
            self.draw_kaggle_browse(ui, body);
        } else {
            self.draw_catalog(ui, body);
        }
    }

    fn draw_kaggle_browse(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let kg_col = if t.dark { Color::hex(0x20beff) } else { Color::hex(0x0c9ee0) };
        let arrow = if ui.state.rtl { "←" } else { "→" };
        let mut y = r.y;
        let go_l = tr_s("Search");
        let gw = (ui.button_width(go_l) + 6.0).min(r.w * 0.35);
        let field_w = (r.w - gw - 8.0).max(120.0);
        let enter = ui.text_field(id("ds-kaggle-q"), ui.at(r, 0.0, field_w, y, 30.0), &mut self.kaggle_query, tr_s("Search Kaggle, for example iris, titanic or mnist"));
        if enter || ui.button(ui.at(r, field_w + 8.0, gw, y, 30.0), go_l, ButtonKind::Primary) {
            self.start_kaggle_search();
        }
        y += 38.0;

        // Single-line scrollable Kaggle quick query pills with Kaggle "k" icons.
        let q_ws: Vec<(&str, f32)> = READY_KAGGLE_QUERIES
            .iter()
            .map(|&(raw_lbl, _, _)| {
                let lbl = tr_s(raw_lbl);
                (lbl, ui.text_width(lbl, 11.5, Font::Medium) + 34.0)
            })
            .collect();
        let q_tot: f32 = q_ws.iter().map(|(_, w)| *w).sum::<f32>() + (q_ws.len().saturating_sub(1)) as f32 * 7.0;
        let mut quick_q: Option<&'static str> = None;
        crate::components::hstrip(ui, id("ds-kaggle-quick"), Rect::new(r.x, y, r.w, 28.0), q_tot, t.page, |ui, sr, sx| {
            let mut ox = 0.0f32;
            for (&(_, q, tip), &(lbl, pw)) in READY_KAGGLE_QUERIES.iter().zip(&q_ws) {
                let pr = ui.at(sr, ox - sx, pw, sr.y + 1.0, 26.0);
                let hov = ui.hover(pr);
                ui.canvas.fill_round_rect(pr, 7.0, if hov { kg_col.with_alpha(if t.dark { 0.22 } else { 0.12 }) } else { t.surface });
                ui.canvas.stroke_round_rect(pr, 7.0, 1.0, if hov { kg_col.with_alpha(0.70) } else { t.border.with_alpha(0.65) });
                let ic = ui.at(pr, 8.0, 13.0, pr.y + 6.5, 13.0);
                crate::shell::welcome::draw_kaggle_brand_icon(ui.canvas, ic, t.dark);
                ui.label(ui.at(pr, 25.0, (pr.w - 30.0).max(20.0), pr.y + 4.0, 18.0), lbl, 11.5, Font::Medium, if hov { kg_col } else { t.ink2 });
                if hov {
                    ui.set_cursor(Cursor::Hand);
                    ui.tooltip(pr, tip);
                }
                if ui.clicked(pr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, pr, lbl, false) {
                    quick_q = Some(q);
                }
                ox += pw + 7.0;
            }
        });
        if let Some(q) = quick_q {
            self.kaggle_query = q.to_string();
            self.start_kaggle_search();
        }
        let area = Rect::new(r.x, y + 36.0, r.w, (r.bottom() - (y + 36.0)).max(60.0));
        if self.kaggle_search.as_ref().is_some_and(|j| j.result.is_none()) {
            super::working(ui, Rect::new(area.x, area.y, area.w, 40.0), tr_s("Searching Kaggle"), 0.35);
            ui.state.animating = true;
            return;
        }
        if let Some(e) = self.kaggle_err.clone() {
            super::error(ui, area, &e);
            return;
        }
        if self.kaggle_hits.is_empty() {
            super::empty(ui, area, tr_s("Nothing found on Kaggle"), tr_s("Pick one of the searches above, or type another word."));
            return;
        }
        let mut chosen_handle: Option<String> = None;
        let hits = self.kaggle_hits.clone();
        ui.scroll(id("ds-kaggle-hits"), area, |ui, a| {
            let mut ry = a.y;
            for hit in &hits {
                let row = Rect::new(a.x, ry, (a.w - 8.0).max(120.0), 54.0);
                if row.bottom() < area.y || row.y > area.bottom() {
                    ry += 62.0;
                    continue;
                }
                let hov = ui.hover(row) && ui.hover(area);
                ui.canvas.fill_round_rect(
                    row,
                    9.0,
                    if hov { t.surface.mix(kg_col, if t.dark { 0.14 } else { 0.06 }) } else { t.surface },
                );
                ui.canvas.stroke_round_rect(
                    row,
                    9.0,
                    if hov { 1.3 } else { 1.0 },
                    if hov { kg_col.with_alpha(0.75) } else { t.border.with_alpha(0.68) },
                );
                let ic = ui.at(row, 11.0, 32.0, row.y + 11.0, 32.0);
                ui.canvas.fill_round_rect(ic, 8.0, kg_col.with_alpha(if t.dark { 0.22 } else { 0.11 }));
                crate::shell::welcome::draw_kaggle_brand_icon(ui.canvas, ic.inset(7.0), t.dark);

                let open_lbl = format!("{} {arrow}", tr("Open"));
                let open_w = ui.text_width(&open_lbl, 11.0, Font::Bold) + 20.0;
                let meta = format!("{} · {} {}", util::bytes(hit.size as f64), util::count(hit.votes as f64), tr_s("votes"));
                let mw = ui.text_width(&meta, 10.5, Font::Mono) + 14.0;
                let title = if hit.title.is_empty() { hit.handle.clone() } else { hit.title.clone() };
                let tw = (row.w - 54.0 - mw - open_w - 22.0).max(60.0);
                ui.label(ui.at(row, 52.0, tw, row.y + 9.0, 18.0), &title, 12.5, Font::Bold, if hov { kg_col } else { t.ink });
                ui.label(ui.at(row, 52.0, tw, row.y + 29.0, 15.0), &hit.handle, 10.5, Font::Mono, t.muted);

                let mr = ui.at(row, row.w - open_w - mw - 18.0, mw, row.y + 17.0, 20.0);
                ui.canvas.fill_round_rect(mr, 5.5, t.wash);
                ui.label_center(mr, &meta, 10.0, Font::Mono, t.ink2);

                let or = ui.at(row, row.w - open_w - 10.0, open_w, row.y + 15.0, 24.0);
                ui.canvas.fill_round_rect(or, 6.5, if hov { kg_col } else { kg_col.with_alpha(if t.dark { 0.20 } else { 0.11 }) });
                ui.label_center(or, &open_lbl, 11.0, Font::Bold, if hov { Color::WHITE } else { kg_col });

                if hov {
                    ui.set_cursor(Cursor::Hand);
                    ui.tooltip(row, format!("https://www.kaggle.com/datasets/{}", hit.handle));
                }
                if hov && ui.clicked(row) {
                    chosen_handle = Some(hit.handle.clone());
                }
                ry += 62.0;
            }
            (ry - a.y).max(0.0)
        });
        if let Some(handle) = chosen_handle {
            let uri = format!("kaggle://datasets/{handle}");
            self.input = uri.clone();
            self.catalog = false;
            self.kaggle_browse = false;
            self.open(&uri);
        }
    }

    fn draw_catalog(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let arrow = if ui.state.rtl { "←" } else { "→" };
        let tasks = catalog::tasks();
        let (list, main) = ui.lead(r, if r.w >= 760.0 { 220.0 } else { 172.0 });
        let list = if ui.state.rtl { list.pad(14.0, 0.0, 0.0, 0.0) } else { list.pad(0.0, 0.0, 14.0, 0.0) };

        // Left: Scrollable icon-equipped COMMON DATASETS category rail with count pills.
        ui.label(ui.at(list, 4.0, list.w - 8.0, list.y, 16.0), &tr("Common datasets"), 11.5, Font::Medium, t.muted);
        let rail_area = Rect::new(list.x, list.y + 22.0, list.w, (list.h - 22.0).max(80.0));
        let mut pick_task = None;
        ui.scroll(id("ds-cat-rail"), rail_area, |ui, a| {
            let mut cy = a.y;
            let rw = (a.w - 6.0).max(120.0);
            for (i, task) in tasks.iter().enumerate() {
                let row = Rect::new(a.x, cy, rw, 30.0);
                let on = self.task == i;
                let hov = ui.hover(row) && ui.hover(rail_area);
                let col = ds_task_color(task, t.dark);
                if on {
                    ui.canvas.fill_round_rect(row, 7.5, col.with_alpha(if t.dark { 0.22 } else { 0.12 }));
                    ui.canvas.stroke_round_rect(row, 7.5, 1.1, col.with_alpha(0.55));
                    let bar = ui.at(row, 2.0, 3.0, row.y + 6.0, row.h - 12.0);
                    ui.canvas.fill_round_rect(bar, 1.5, col);
                } else if hov {
                    ui.canvas.fill_round_rect(row, 7.5, t.wash);
                }
                let ic = ui.at(row, 10.0, 15.0, row.y + 7.5, 15.0);
                draw_ds_task_icon(ui.canvas, ic, task, if on || hov { col } else { t.muted });

                let cnt = catalog::by_task(task).len();
                let cnt_s = cnt.to_string();
                let cnt_w = (ui.text_width(&cnt_s, 9.5, Font::Bold) + 10.0).max(20.0);
                let cr = ui.at(row, row.w - cnt_w - 6.0, cnt_w, row.y + 6.0, 18.0);
                ui.canvas.fill_round_rect(cr, 5.0, if on { col.with_alpha(if t.dark { 0.30 } else { 0.18 }) } else { t.wash });
                ui.label_center(cr, &cnt_s, 9.5, Font::Bold, if on { col } else { t.muted });

                let tw = (row.w - 32.0 - cnt_w - 10.0).max(40.0);
                ui.label(ui.at(row, 30.0, tw, row.y + 6.0, 18.0), &tr_dyn(task), 11.5, if on { Font::Bold } else { Font::Medium }, if on { col } else if hov { t.ink } else { t.ink2 });
                if hov {
                    ui.set_cursor(Cursor::Hand);
                }
                if hov && ui.clicked(row) {
                    pick_task = Some(i);
                }
                cy += 33.0;
            }
            (cy - a.y).max(0.0)
        });
        if let Some(i) = pick_task {
            self.task = i;
        }

        // Right: Category Hero Header + Pro 3-Zone Dataset Cards.
        let main = if ui.state.rtl { main.pad(0.0, 0.0, 10.0, 0.0) } else { main.pad(10.0, 0.0, 0.0, 0.0) };
        let task = tasks.get(self.task).copied().unwrap_or("");
        let entries = catalog::by_task(task);
        let cat_col = ds_task_color(task, t.dark);

        let hdr = Rect::new(main.x, main.y, main.w, 46.0);
        let hic = ui.at(hdr, 0.0, 36.0, hdr.y + 4.0, 36.0);
        ui.canvas.fill_round_rect(hic, 9.0, cat_col.with_alpha(if t.dark { 0.24 } else { 0.13 }));
        ui.canvas.stroke_round_rect(hic, 9.0, 1.0, cat_col.with_alpha(0.38));
        draw_ds_task_icon(ui.canvas, hic.inset(8.0), task, cat_col);

        let title_str = tr_dyn(task);
        let title_w = ui.text_width(&title_str, 15.5, Font::Bold);
        ui.label(ui.at(hdr, 46.0, (hdr.w - 150.0).max(80.0), hdr.y + 2.0, 21.0), &title_str, 15.5, Font::Bold, t.ink);
        let badge_s = trf("{} datasets", &[&entries.len()]);
        let badge_w = ui.text_width(&badge_s, 10.0, Font::Bold) + 14.0;
        if 46.0 + title_w + 10.0 + badge_w <= hdr.w {
            let br = ui.at(hdr, 46.0 + title_w + 10.0, badge_w, hdr.y + 4.0, 18.0);
            ui.canvas.fill_round_rect(br, 5.5, cat_col.with_alpha(if t.dark { 0.24 } else { 0.13 }));
            ui.label_center(br, &badge_s, 10.0, Font::Bold, cat_col);
        }
        ui.label(
            ui.at(hdr, 46.0, (hdr.w - 52.0).max(80.0), hdr.y + 24.0, 18.0),
            &tr("A click reads the first rows from Hugging Face. Check the licence there before you use it."),
            11.5,
            Font::Regular,
            t.muted,
        );

        let area = main.pad(0.0, 56.0, 0.0, 0.0);
        let mut pick = None;
        let load_lbl = format!("{} {arrow}", tr("Load"));
        let load_w = (ui.text_width(&load_lbl, 11.0, Font::Bold) + 22.0).clamp(68.0, 96.0);

        ui.scroll(id2("ds-catalog", self.task), area, |ui, a| {
            let mut y = a.y;
            let cw = (a.w - 8.0).max(180.0);
            for e in &entries {
                let card = Rect::new(a.x, y, cw, 92.0);
                if card.bottom() < area.y || card.y > area.bottom() {
                    y += card.h + 10.0;
                    continue;
                }
                let hover = ui.hover(card) && ui.hover(area);
                // Ambient subtle card elevation shadow.
                ui.canvas.fill_round_rect(
                    Rect::new(card.x + 0.5, card.y + 1.5, card.w - 1.0, card.h),
                    10.0,
                    Color::BLACK.with_alpha(if t.dark { 0.26 } else { 0.045 }),
                );
                ui.canvas.fill_round_rect(
                    card,
                    10.0,
                    if hover { t.surface.mix(cat_col, if t.dark { 0.13 } else { 0.045 }) } else { t.surface },
                );
                ui.canvas.stroke_round_rect(
                    card,
                    10.0,
                    if hover { 1.35 } else { 1.0 },
                    if hover { cat_col.with_alpha(0.75) } else { t.border.with_alpha(0.68) },
                );
                if hover {
                    let rail = ui.at(card, 2.5, 3.2, card.y + 10.0, card.h - 20.0);
                    ui.canvas.fill_round_rect(rail, 1.6, cat_col);
                    ui.set_cursor(Cursor::Hand);
                }

                // 1) Leading machined 38x38 category icon badge.
                let ic = ui.at(card, 13.0, 38.0, card.y + 14.0, 38.0);
                ui.canvas.fill_round_rect(ic, 9.5, cat_col.with_alpha(if hover { if t.dark { 0.28 } else { 0.16 } } else if t.dark { 0.16 } else { 0.09 }));
                ui.canvas.stroke_round_rect(ic, 9.5, 1.0, cat_col.with_alpha(if hover { 0.55 } else { 0.25 }));
                draw_ds_task_icon(ui.canvas, ic.inset(9.0), task, cat_col);

                // 2) Top row: Org / Bold Dataset Name + Trailing Load → pill button.
                let tx = 62.0;
                let title_avail = (card.w - tx - load_w - 24.0).max(80.0);
                if !ui.state.rtl {
                    if let Some((org, repo)) = e.id.split_once('/') {
                        let org_s = format!("{org} / ");
                        let org_w = ui.text_width(&org_s, 12.0, Font::Medium).min(title_avail * 0.48);
                        ui.label(ui.at(card, tx, org_w + 2.0, card.y + 11.0, 19.0), &org_s, 12.0, Font::Medium, t.muted);
                        ui.label(ui.at(card, tx + org_w, (title_avail - org_w).max(40.0), card.y + 10.0, 20.0), repo, 13.5, Font::Bold, if hover { cat_col } else { t.ink });
                    } else {
                        ui.label(ui.at(card, tx, title_avail, card.y + 10.0, 20.0), e.id, 13.5, Font::Bold, if hover { cat_col } else { t.ink });
                    }
                } else {
                    ui.label(ui.at(card, tx, title_avail, card.y + 10.0, 20.0), e.id, 13.5, Font::Bold, if hover { cat_col } else { t.ink });
                }

                let btn_r = ui.at(card, card.w - load_w - 12.0, load_w, card.y + 10.0, 26.0);
                ui.canvas.fill_round_rect(btn_r, 7.0, if hover { cat_col } else { cat_col.with_alpha(if t.dark { 0.18 } else { 0.10 }) });
                ui.label_center(btn_r, &load_lbl, 11.0, Font::Bold, if hover { Color::WHITE } else { cat_col });

                // 3) Middle metadata pill strip: Size pill + Semantically colored Licence pill + HF Hub badge.
                let mut mx = tx;
                let my = card.y + 34.0;
                let max_meta_x = card.w - 14.0;

                // Size pill.
                let sz_w = (ui.text_width(e.size, 10.5, Font::Mono) + 16.0).min((max_meta_x - mx).max(60.0));
                let sz_r = ui.at(card, mx, sz_w, my, 19.0);
                ui.canvas.fill_round_rect(sz_r, 5.0, cat_col.with_alpha(if t.dark { 0.18 } else { 0.09 }));
                ui.label_center(sz_r, e.size, 10.5, Font::Mono, cat_col);
                mx += sz_w + 7.0;

                // Licence pill (emerald for open permissive, blue for CC, amber for mixed/gated/unknown).
                let lic_col = ds_licence_color(e.licence, t.dark);
                let lic_w = (ui.text_width(e.licence, 10.5, Font::Medium) + 16.0).min((max_meta_x - mx).max(40.0));
                if mx + 40.0 <= max_meta_x {
                    let lr = ui.at(card, mx, lic_w, my, 19.0);
                    ui.canvas.fill_round_rect(lr, 5.0, lic_col.with_alpha(if t.dark { 0.20 } else { 0.11 }));
                    ui.label_center(lr, e.licence, 10.5, Font::Medium, lic_col);
                    mx += lic_w + 7.0;
                }

                // Mini Hugging Face Hub badge if space permits.
                let hf_tag = "Hugging Face";
                let hf_w = ui.text_width(hf_tag, 10.0, Font::Medium) + 26.0;
                if mx + hf_w <= max_meta_x {
                    let hr = ui.at(card, mx, hf_w, my, 19.0);
                    ui.canvas.fill_round_rect(hr, 5.0, t.wash.with_alpha(if t.dark { 0.65 } else { 0.85 }));
                    let hic_m = ui.at(hr, 5.0, 12.0, hr.y + 3.5, 12.0);
                    crate::shell::welcome::draw_hf_brand_icon(ui.canvas, hic_m);
                    ui.label(ui.at(hr, 20.0, hr.w - 24.0, hr.y + 2.0, 15.0), hf_tag, 10.0, Font::Medium, t.muted);
                }

                // 4) Bottom schema column chips strip (hairline divider + structured monospace field chips).
                ui.canvas.line(card.x + 13.0, card.y + 59.0, card.right() - 13.0, card.y + 59.0, 1.0, t.border.with_alpha(0.42));
                let cols_vec = split_schema_columns(e.columns);
                let mut cx = 13.0f32;
                let cy_row = card.y + 65.0;
                let cols_lbl = tr("Columns:");
                let clw = ui.text_width(&cols_lbl, 10.0, Font::Bold) + 6.0;
                ui.label(ui.at(card, cx, clw, cy_row + 2.0, 15.0), &cols_lbl, 10.0, Font::Bold, t.muted);
                cx += clw + 4.0;
                let max_cx = card.w - 14.0;
                let total_cols = cols_vec.len();
                for (ci, col_txt) in cols_vec.iter().enumerate() {
                    let remaining = total_cols - ci;
                    let more_reserve = if remaining > 1 { 38.0 } else { 0.0 };
                    let chip_w = (ui.text_width(col_txt, 10.0, Font::Mono) + 12.0).min(190.0);
                    if cx + chip_w + more_reserve > max_cx {
                        let more_s = format!("+{remaining}");
                        let mw = ui.text_width(&more_s, 10.0, Font::Bold) + 10.0;
                        if cx + mw <= max_cx {
                            let mr = ui.at(card, cx, mw, cy_row, 19.0);
                            ui.canvas.fill_round_rect(mr, 4.5, cat_col.with_alpha(if t.dark { 0.20 } else { 0.10 }));
                            ui.label_center(mr, &more_s, 10.0, Font::Bold, cat_col);
                        }
                        break;
                    }
                    let cr = ui.at(card, cx, chip_w, cy_row, 19.0);
                    ui.canvas.fill_round_rect(cr, 4.5, t.wash.with_alpha(if t.dark { 0.55 } else { 0.78 }));
                    ui.canvas.stroke_round_rect(cr, 4.5, 0.8, t.border.with_alpha(0.45));
                    ui.label_center(cr, col_txt, 10.0, Font::Mono, t.ink2);
                    cx += chip_w + 5.0;
                }

                if hover && ui.clicked(card) {
                    pick = Some(e.id.to_string());
                }
                y += card.h + 10.0;
            }
            (y - a.y).max(0.0)
        });
        if let Some(p) = pick {
            self.input = p.clone();
            self.catalog = false;
            self.open_hub(p, None, None, String::new());
        }
    }

    fn draw_rows(&mut self, ui: &mut Ui, ctx: &mut Ctx, data: &Arc<Loaded>, r: Rect) {
        let t = ui.theme.clone();
        let ds = &data.ds;
        // The picture, or the rows as they are.
        let names = [tr("The picture"), tr("Table")];
        let ws: Vec<f32> = names.iter().map(|n| stagecraft::pill_width(ui, n)).collect();
        let back = ui.at(r, r.w - ws[0] - ws[1] - 6.0, ws[0] + ws[1] + 6.0, r.y, 32.0);
        ui.canvas.fill_round_rect(back, 16.0, t.surface);
        if stagecraft::pill(ui, ui.at(back, 3.0, ws[0], back.y + 2.0, 28.0), &names[0], !self.raw) {
            self.raw = false;
        }
        if stagecraft::pill(ui, ui.at(back, 3.0 + ws[0], ws[1], back.y + 2.0, 28.0), &names[1], self.raw) {
            self.raw = true;
        }
        if !self.raw {
            self.draw_picture(ui, ctx, data, r, r.w - back.w - 10.0);
            return;
        }
        // The table beside the chosen row, or above it on a narrow page. A row of short values
        // needs little room beside it.
        let short = data.chat.kind.is_empty() && data.schema.iter().all(|c| !matches!(c.kind, ColumnType::Text) || c.distinct <= 40);
        let (table_r, viewer_r) = if r.w >= 680.0 {
            let (a, b) = ui.lead(r, r.w * if short { 0.76 } else if data.schema.len() > 4 { 0.62 } else { 0.55 });
            let b = b.pad(0.0, 40.0, 0.0, 0.0);
            (if ui.state.rtl { a.pad(12.0, 0.0, 0.0, 0.0) } else { a.pad(0.0, 0.0, 12.0, 0.0) }, b)
        } else {
            let (a, b) = r.take_top(r.h * 0.56);
            (a.pad(0.0, 0.0, 0.0, 10.0), b)
        };
        // Filter and pages.
        let (ctl, list) = table_r.take_top(40.0);
        let pages = self.matches.len().div_ceil(PAGE).max(1);
        self.page = self.page.min(pages - 1);
        let nav_w = 34.0;
        let count = if self.matches.is_empty() { tr("no rows") } else { trf("{}–{} of {}", &[&(self.page * PAGE + 1), &((self.page + 1) * PAGE).min(self.matches.len()), &util::thousands(self.matches.len() as u64)]) };
        let count_w = ui.text_width(&count, 12.0, Font::Regular) + 12.0;
        let field_w = (ctl.w - count_w - nav_w * 2.0 - 16.0).max(140.0);
        let placeholder = if data.hub.is_some() { tr("Filter these rows; press Enter to search the whole split") } else { tr("Filter rows by any text in them") };
        let entered = ui.text_field(id("ds-filter"), ui.at(ctl, 0.0, field_w, ctl.y, 32.0), &mut self.filter, &placeholder);
        if entered {
            if let Some(hub) = &data.hub {
                if self.filter.trim() != hub.query {
                    self.open_hub(hub.id.clone(), Some(hub.config.clone()), Some(hub.split.clone()), self.filter.trim().to_string());
                }
            }
        }
        ui.label_center(ui.at(ctl, field_w + 4.0, count_w, ctl.y, 32.0), &count, 12.0, Font::Regular, t.ink2);
        let (prev, next) = if ui.state.rtl { ("›", "‹") } else { ("‹", "›") };
        if ui.button_enabled(ui.at(ctl, field_w + count_w + 8.0, nav_w, ctl.y, 32.0), prev, ButtonKind::Normal, self.page > 0) {
            self.page -= 1;
            ui.scroll_to_top(id("ds-rows"));
        }
        if ui.button_enabled(ui.at(ctl, field_w + count_w + 12.0 + nav_w, nav_w, ctl.y, 32.0), next, ButtonKind::Normal, self.page + 1 < pages) {
            self.page += 1;
            ui.scroll_to_top(id("ds-rows"));
        }
        if let Some(hub) = &data.hub {
            if !hub.query.is_empty() {
                let note = trf("Search results on Hugging Face for “{}”", &[&hub.query]);
                ui.label(Rect::new(list.x, list.y, list.w, 18.0), &note, 11.5, Font::Regular, t.muted);
            }
        }
        let list = if data.hub.as_ref().is_some_and(|h| !h.query.is_empty()) { list.pad(0.0, 22.0, 0.0, 0.0) } else { list };
        ui.card(list);
        let inner = list.inset(1.0);
        // Columns: a row number, then as many columns as fit (resizable, sortable on this page).
        use crate::components::table::{Column, Value};
        let button = (crate::components::open_in_width(ui) + 18.0) / inner.w.max(1.0);
        let room = inner.w * (1.0 - button) - 52.0;
        let wide: Vec<f32> = data.schema.iter().map(|c| (ui.text_width(&c.name, 12.0, Font::Medium) + 20.0).max(ui.text_width(&c.example, 12.0, Font::Regular).min(150.0) + 14.0).clamp(48.0, 180.0)).collect();
        let mut used = 0.0;
        let ncols = wide.iter().take_while(|w| { used += **w; used <= room }).count().max(1).min(data.schema.len());
        let mut which: Vec<usize> = (0..ncols).collect();
        // The label is always among the columns shown: it is what the others are read for.
        if let (Some(l), Some(last)) = (data.labels.first().and_then(|l| data.schema.iter().position(|c| c.name == *l)), which.last_mut()) {
            *last = l.max(*last);
        }
        let total: f32 = which.iter().map(|&k| wide[k]).sum::<f32>().max(1.0);
        let mut cols = vec![Column::new("#", 52.0 / inner.w.max(1.0)).mono()];
        cols.extend(which.iter().map(|&k| Column::named(&data.schema[k].name, (1.0 - 52.0 / inner.w.max(1.0)) * wide[k] / total)));
        // Room at the end of the row for its "Open in" button, so it covers no cell.
        cols.iter_mut().for_each(|c| c.share *= 1.0 - button);
        cols.push(Column::named("", button));
        let shown: Vec<usize> = self.matches.iter().skip(self.page * PAGE).take(PAGE).copied().collect();
        let cell = |r: usize, c: usize| {
            let i = shown[r];
            if c == 0 {
                return Value::Num(i as f64, (i + 1).to_string());
            }
            if c > which.len() {
                return Value::Text(String::new());
            }
            let v = ds.rows[i].get(&data.schema[which[c - 1]].name).unwrap_or(&Json::Null);
            match v {
                Json::Null => Value::Text(String::new()),
                Json::Int(n) => Value::Num(*n as f64, stats::brief(v, 60)),
                Json::Float(x) => Value::Num(*x, stats::brief(v, 60)),
                // A conversation is known by what was asked first.
                _ if stats::is_messages(v) => {
                    let m = v.as_array().unwrap_or(&[]);
                    let first = m.iter().find(|m| stats::message_role(m) != Some("system")).or(m.first()).map(stats::message_text).unwrap_or_default();
                    Value::Text(clip(&first.replace('\n', " "), 160))
                }
                _ => Value::Text(stats::brief(v, 60)),
            }
        };
        // A row's prompt can go to the views that take one.
        let choices = |r: usize| {
            let i = shown[r];
            let prompt = row_prompt(&ds.rows[i], &data.chat);
            let target = crate::workspace::Target::new().prompt(&prompt).row(&ds.source, i);
            [mark("Chat"), mark("Text to text"), mark("Generate"), mark("Live"), mark("Attribution"), mark("Benchmark")].into_iter().map(|v| (v, target.clone())).collect()
        };
        self.table.selected = self.selected.and_then(|s| shown.iter().position(|&i| i == s));
        let ev = self.table.draw(ui, ctx, "ds-rows", inner, &cols, shown.len(), 30.0, &cell, Some(&choices));
        if let Some(r) = ev.clicked {
            self.selected = shown.get(r).copied();
        }
        let rows_r = inner;
        if shown.is_empty() {
            ui.label_center(rows_r, &tr("No row matches"), 13.0, Font::Regular, t.muted);
        }

        // The selected row, drawn for reading.
        let Some(i) = self.selected.filter(|&i| i < ds.rows.len()) else {
            super::empty(ui, viewer_r, &tr("Pick a row"), &tr("Click a row to read it here, with conversations as messages and pictures and sound shown."));
            return;
        };
        self.draw_sample(ui, ctx, data, i, viewer_r);
    }

    /// The dataset as a picture: a table as lines through its columns, texts as a field of
    /// strips with the chosen one beside it. `room` is how wide the filter's row may be.
    fn draw_picture(&mut self, ui: &mut Ui, ctx: &mut Ctx, data: &Arc<Loaded>, r: Rect, room: f32) {
        use super::data_draw as pic;
        let t = ui.theme.clone();
        let count = trf("{} rows", &[&util::thousands(self.matches.len() as u64)]);
        let count_w = ui.text_width(&count, 12.0, Font::Regular) + 14.0;
        let placeholder = if data.hub.is_some() { tr("Filter these rows; press Enter to search the whole split") } else { tr("Filter rows by any text in them") };
        let field_w = (room - count_w).clamp(100.0, 420.0);
        if ui.text_field(id("ds-filter"), ui.at(r, 0.0, field_w, r.y, 32.0), &mut self.filter, &placeholder) {
            if let Some(hub) = &data.hub {
                if self.filter.trim() != hub.query {
                    self.open_hub(hub.id.clone(), Some(hub.config.clone()), Some(hub.split.clone()), self.filter.trim().to_string());
                }
            }
        }
        if room - field_w >= count_w {
            ui.label(ui.at(r, field_w + 12.0, count_w, r.y + 6.0, 20.0), &count, 12.0, Font::Regular, t.ink2);
        }
        let area = r.pad(0.0, 42.0, 0.0, 0.0);
        let is_table = pic::is_table(&data.shapes, &data.chat);
        // Texts are read beside the field; a table's row is written on its line.
        let wide = r.w >= 680.0;
        let (stage, beside) = if is_table {
            (area, None)
        } else if wide {
            (ui.at(area, 0.0, area.w * 0.6 - 6.0, area.y, area.h), Some(ui.at(area, area.w * 0.6 + 6.0, area.w * 0.4 - 6.0, area.y, area.h)))
        } else {
            let (a, b) = area.take_top(area.h * 0.5);
            (a.pad(0.0, 0.0, 0.0, 10.0), Some(b))
        };
        stagecraft::ground(ui, stage);
        let now = ui.input.time;
        let key = Arc::as_ptr(data) as usize;
        if self.grew.0 != key {
            self.grew = (key, now);
        }
        let grown = if now <= 0.0 || ui.state.reduced_motion { 1.0 } else { ((now - self.grew.1) / 1.4).clamp(0.0, 1.0) as f32 };
        if grown < 1.0 {
            ui.state.animating = true;
        }
        let look = pic::Look { matches: &self.matches, selected: self.selected, row: self.selected.and_then(|i| data.ds.rows.get(i)), grown };
        let (text, _) = data.reading();
        let scale = ui.canvas.scale;
        let lines = ui.text.wrap(&text, (stage.w - 40.0).clamp(120.0, 760.0) - 28.0, 13.5, Font::Medium, scale).len().clamp(1, 3);
        let inner = stage.pad(12.0, 46.0, 12.0, 34.0 + 19.0 * lines as f32 + if is_table { 8.0 } else { 0.0 });
        let hit = if self.matches.is_empty() {
            ui.label_center(inner, &tr("No row matches"), 14.0, Font::Regular, t.muted);
            None
        } else if is_table {
            pic::table(ui, inner, &data.shapes, data.labels.first().map(String::as_str), &look)
        } else {
            pic::field(ui, inner, &data.shapes, &look)
        };
        if hit.is_some() {
            self.selected = hit;
        }
        // Which row is read, where it can go, and what the colours are.
        let mut chips: Vec<(String, Option<Color>, String)> = Vec::new();
        if let Some(i) = self.selected {
            chips.push((trf("Row {}", &[&(i + 1)]), Some(t.ink), tr("Click a row to read it here, with conversations as messages and pictures and sound shown.")));
        }
        if is_table {
            chips.extend(data.shapes.classes.iter().enumerate().map(|(k, c)| (c.clone(), Some(t.palette[k]), String::new())));
        } else {
            chips.extend(data.chat.roles.iter().take(3).map(|(role, n)| {
                let c = match role.as_str() {
                    "system" => t.muted,
                    "user" | "human" | "prompter" => t.series,
                    _ => t.palette[2],
                };
                (role.clone(), Some(c), util::thousands(*n as u64))
            }));
        }
        let ow = crate::components::open_in_width(ui);
        stagecraft::chips(ui, ui.at(stage, 0.0, stage.w - ow - 12.0, stage.y, stage.h), 12.0, &chips);
        stagecraft::caption(ui, stage, &text, &text, 8.0);
        let Some(i) = self.selected.filter(|&i| i < data.ds.rows.len()) else { return };
        ctx.ws.dataset = Some(data.ds.source.clone());
        ctx.ws.row = Some(i);
        match beside {
            Some(b) => self.draw_sample(ui, ctx, data, i, b),
            None => row_menu(ui, ctx, data, i, ui.at(stage, stage.w - ow - 10.0, ow, stage.y + 11.0, 22.0)),
        }
    }

    fn draw_sample(&mut self, ui: &mut Ui, ctx: &mut Ctx, data: &Arc<Loaded>, i: usize, r: Rect) {
        let t = ui.theme.clone();
        ui.card(r);
        let inner = r.inset(14.0);
        ctx.ws.dataset = Some(data.ds.source.clone());
        ctx.ws.row = Some(i);
        ui.label(ui.at(inner, 0.0, inner.w - 120.0, inner.y, 20.0), &trf("Row {}", &[&(i + 1)]), 14.0, Font::Bold, t.ink);
        let ow = crate::components::open_in_width(ui);
        row_menu(ui, ctx, data, i, ui.at(inner, inner.w - ow, ow, inner.y - 1.0, 22.0));
        let area = inner.pad(0.0, 28.0, 0.0, 0.0);
        let row = data.ds.rows[i].clone();
        let fields: Vec<(String, Json)> = match &row {
            Json::Object(o) => o.clone(),
            other => vec![(String::new(), other.clone())],
        };
        let base = Path::new(&data.ds.source).parent().map(Path::to_path_buf);
        let base = if Path::new(&data.ds.source).is_dir() { Some(PathBuf::from(&data.ds.source)) } else { base };
        // Media are decoded in the background, once per cell.
        for (k, v) in &fields {
            if let Some(kind) = media_of(v) {
                let key = (i, k.clone());
                self.media.entry(key).or_insert_with(|| {
                    let (v, base) = (v.clone(), base.clone());
                    Job::spawn(move |_| load_media(&v, base.as_deref(), kind))
                });
            }
        }
        let media = &mut self.media;
        ui.scroll(id2("ds-sample", i), area, |ui, a| {
            let w = a.w - 10.0;
            let mut y = a.y;
            for (k, v) in &fields {
                if !k.is_empty() {
                    ui.label(ui.at(a, 0.0, w, y, 16.0), k, 11.0, Font::Bold, t.muted);
                    y += 20.0;
                }
                if stats::is_messages(v) {
                    for m in v.as_array().unwrap_or(&[]) {
                        let role = stats::message_role(m).unwrap_or("?").to_string();
                        let text = clip(&stats::message_text(m), 6000);
                        let user = matches!(role.as_str(), "user" | "human" | "prompter");
                        let system = role == "system";
                        let bw = w * 0.86;
                        let dx = if user { w - bw } else { 0.0 };
                        let th = ui.paragraph_height(bw - 24.0, &text, 12.5, Font::Regular).max(18.0);
                        let bubble = ui.at(a, dx, bw, y, th + 34.0);
                        let fill = if user { t.series.with_alpha(0.14) } else if system { t.wash.mix(t.muted, 0.1) } else { t.wash };
                        ui.canvas.fill_round_rect(bubble, 10.0, fill);
                        ui.label(ui.at(bubble, 12.0, bw - 24.0, bubble.y + 6.0, 16.0), &role, 10.5, Font::Bold, if user { t.series_strong } else { t.ink2 });
                        ui.paragraph(ui.at(bubble, 12.0, bw - 24.0, bubble.y + 24.0, th), &text, 12.5, Font::Regular, if system { t.ink2 } else { t.ink });
                        y += bubble.h + 8.0;
                    }
                } else if media_of(v).is_some() {
                    let job = media.get_mut(&(i, k.clone()));
                    match job.map(|j| j.done()) {
                        Some(Some(Ok(Media::Image(iw, ih, px)))) => {
                            let max_h = 280.0f32;
                            let mut dw = w.min(*iw as f32 * 2.0);
                            let mut dh = dw * *ih as f32 / *iw as f32;
                            if dh > max_h {
                                dh = max_h;
                                dw = dh * *iw as f32 / *ih as f32;
                            }
                            let img = ui.at(a, 0.0, dw, y, dh);
                            ui.canvas.draw_image(px, *iw, *ih, img, true);
                            y += dh + 4.0;
                            ui.label(ui.at(a, 0.0, w, y, 16.0), &format!("{iw} × {ih}  ·  {}", stats::brief(v, 60)), 11.0, Font::Regular, t.muted);
                            y += 22.0;
                        }
                        Some(Some(Ok(Media::Wave(env, secs)))) => {
                            let wave = ui.at(a, 0.0, w, y, 64.0);
                            ui.canvas.fill_round_rect(wave, 6.0, t.wash);
                            let n = env.len().max(1);
                            let mid = wave.y + wave.h / 2.0;
                            for (c, (lo, hi)) in env.iter().enumerate() {
                                let x = wave.x + 4.0 + c as f32 / n as f32 * (wave.w - 8.0);
                                let top = mid - hi.clamp(-1.0, 1.0) * (wave.h / 2.0 - 4.0);
                                let bottom = mid - lo.clamp(-1.0, 1.0) * (wave.h / 2.0 - 4.0);
                                ui.canvas.fill_rect(Rect::new(x, top, ((wave.w - 8.0) / n as f32).max(1.0), (bottom - top).max(1.0)), t.series);
                            }
                            y += 68.0;
                            ui.label(ui.at(a, 0.0, w, y, 16.0), &format!("{secs:.2} s  ·  {}", stats::brief(v, 60)), 11.0, Font::Regular, t.muted);
                            y += 22.0;
                        }
                        Some(Some(Err(e))) => {
                            let e = e.clone();
                            y += ui.paragraph(ui.at(a, 0.0, w, y, 40.0), &format!("{}: {e}", stats::brief(v, 80)), 12.0, Font::Regular, t.muted) + 6.0;
                        }
                        _ => {
                            super::working(ui, ui.at(a, 0.0, w, y, 30.0), &tr("Decoding"), 0.0);
                            ui.state.animating = true;
                            y += 34.0;
                        }
                    }
                } else {
                    let (s, font, color) = match v {
                        Json::Str(s) => (clip(s, 8000), Font::Regular, t.ink),
                        Json::Null => (tr("(empty)"), Font::Regular, t.muted),
                        Json::Int(_) | Json::Float(_) | Json::Bool(_) => (v.to_compact(), Font::Mono, t.ink),
                        other => (clip(&other.to_pretty(), 4000), Font::Mono, t.ink2),
                    };
                    let size = if font == Font::Mono { 11.5 } else { 12.5 };
                    y += ui.paragraph(ui.at(a, 0.0, w, y, 20.0), &s, size, font, color).max(18.0) + 4.0;
                }
                y += 12.0;
            }
            y - a.y
        });
    }

    fn draw_columns(&mut self, ui: &mut Ui, data: &Arc<Loaded>, r: Rect) {
        let t = ui.theme.clone();
        let mut r = r;
        if !data.chat.kind.is_empty() {
            let c = &data.chat;
            let line = trf("Conversations found in “{}”: {} rows, {} turns on average, {} with a system prompt.", &[&c.column, &util::thousands(c.rows_with_chat as u64), &format!("{:.1}", c.turns.mean), &util::thousands(c.system_prompts as u64)]);
            ui.label(Rect::new(r.x, r.y, r.w, 20.0), &line, 12.5, Font::Regular, t.ink2);
            r = r.pad(0.0, 28.0, 0.0, 0.0);
        }
        // Every column's shape, then the same columns as a list.
        let list_h = 32.0 + data.schema.len() as f32 * 32.0;
        let per = (((r.w - 4.0) / 222.0).floor() as usize).clamp(1, data.schema.len().max(1));
        // Where there is room to spare the shapes take it.
        let down = data.schema.len().div_ceil(per).max(1) as f32;
        let card = ((r.h - list_h - 14.0) / down).max(132.0);
        let cards_h = down * card;
        ui.scroll(id("ds-columns"), r, |ui, a| {
            let a = ui.at(a, 0.0, a.w - 8.0, a.y, a.h);
            let cw = (a.w + 8.0) / per as f32 - 8.0;
            for (i, c) in data.shapes.columns.iter().enumerate() {
                super::datatk_draw::column_card(ui, ui.at(a, (i % per) as f32 * (cw + 8.0), cw, a.y + (i / per) as f32 * card, card - 8.0), &c.card, i);
            }
            self.columns_list(ui, data, Rect::new(a.x, a.y + cards_h + 6.0, a.w, list_h));
            cards_h + list_h + 12.0
        });
    }

    fn columns_list(&self, ui: &mut Ui, data: &Arc<Loaded>, r: Rect) {
        let t = ui.theme.clone();
        ui.card(r);
        let inner = r.inset(1.0);
        let heads = [mark("Column"), mark("Type"), mark("Stored as"), mark("Empty"), mark("Distinct"), mark("Example")];
        // How the file stores a column is left out when it does not say, or when room is short.
        let stored = r.w >= 640.0 && !data.ds.declared.is_empty();
        let widths = if stored { [0.20, 0.13, 0.13, 0.09, 0.10, 0.35] } else if r.w >= 640.0 { [0.24, 0.15, 0.0, 0.10, 0.11, 0.40] } else { [0.30, 0.20, 0.0, 0.13, 0.15, 0.22] };
        let xs: Vec<f32> = widths.iter().scan(0.0, |acc, w| {
            let x = *acc;
            *acc += w;
            Some(x)
        }).collect();
        let (head, rows_r) = inner.take_top(30.0);
        ui.canvas.fill_rect(head, t.wash);
        for (k, h) in heads.iter().enumerate().filter(|(k, _)| stored || *k != 2) {
            ui.label(ui.at(head, 12.0 + xs[k] * head.w, widths[k] * head.w - 14.0, head.y + 5.0, 20.0), &tr(h), 11.5, Font::Bold, t.ink2);
        }
        let declared: HashMap<&str, &str> = data.ds.declared.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        let row_h = 32.0;
        {
            let a = rows_r;
            for (n, c) in data.schema.iter().enumerate() {
                let row = Rect::new(a.x, a.y + n as f32 * row_h, a.w, row_h);
                let labels = data.labels.first() == Some(&c.name);
                let kind = if labels { format!("{} · {}", super::datatk_draw::kind_word(c.kind.name()), tr("label")) } else { super::datatk_draw::kind_word(c.kind.name()) };
                let cells = [c.name.clone(), kind, declared.get(c.name.as_str()).map(|s| s.to_string()).unwrap_or_default(), format!("{:.1}%", c.null_percent()), util::thousands(c.distinct as u64), c.example.clone()];
                for (k, s) in cells.iter().enumerate().filter(|(k, _)| stored || *k != 2) {
                    let font = if k == 0 || k == 2 { Font::Mono } else { Font::Regular };
                    let color = if k == 3 && c.null_percent() > 20.0 { t.warning } else if k == 5 { t.ink2 } else { t.ink };
                    ui.label(ui.at(row, 12.0 + xs[k] * row.w, widths[k] * row.w - 14.0, row.y + 6.0, 20.0), s, 12.0, font, color);
                }
                ui.canvas.fill_rect(Rect::new(row.x, row.bottom() - 1.0, row.w, 1.0), t.grid);
            }
        }
    }

    /// The statistics of a column as equations on its rows. The row looked at is the one chosen
    /// in the Rows tab; a number column can be set beside a second one.
    fn draw_column_equations(&mut self, ui: &mut Ui, ctx: &mut Ctx, data: &Arc<Loaded>, r: Rect, col: usize, label: bool) {
        use super::eqflow::{Event, Knob, Opts};
        let row = self.selected.unwrap_or(0);
        let number = |c: &ColumnInfo| matches!(c.kind, ColumnType::Int | ColumnType::Float | ColumnType::Bool);
        let mut others: Vec<usize> = Vec::new();
        let mut knobs = Vec::new();
        if !label && number(&data.schema[col]) {
            others = (0..data.schema.len()).filter(|k| *k != col && number(&data.schema[*k])).collect();
            if !others.is_empty() {
                self.eq_other = self.eq_other.min(others.len() - 1);
                knobs.push(Knob { name: tr("Compare with"), options: others.iter().map(|k| data.schema[*k].name.clone()).collect(), value: self.eq_other });
            }
        }
        let other = others.get(self.eq_other).copied();
        let o = Opts { view: "Datasets", knobs, status: String::new(), live: false, action: "equations" };
        let key = format!("{:p}:{col}:{other:?}:{row}:{label}", Arc::as_ptr(data));
        let d = data.clone();
        for e in ctx.eq.show(ui, r, "datasets", key, &o, || Box::new(move || {
            let v = column_cards(&d, col, other, row, label);
            if v.is_empty() { Err(tr("This column has no values to work with.")) } else { Ok(v) }
        })) {
            let Event::Knob(_, k) = e;
            self.eq_other = k;
        }
    }

    fn draw_stats(&mut self, ui: &mut Ui, ctx: &mut Ctx, data: &Arc<Loaded>, r: Rect) {
        let t = ui.theme.clone();
        let (list, main) = ui.lead(r, if r.w >= 760.0 { 220.0 } else { 160.0 });
        let list = if ui.state.rtl { list.pad(14.0, 0.0, 0.0, 0.0) } else { list.pad(0.0, 0.0, 14.0, 0.0) };
        let mut items: Vec<(usize, String, String)> = Vec::new();
        if !data.chat.kind.is_empty() {
            items.push((usize::MAX, tr("Conversations"), tr_dyn(&data.chat.kind)));
        }
        for (k, c) in data.schema.iter().enumerate() {
            let kind = if data.labels.first() == Some(&c.name) { tr("label") } else { super::datatk_draw::kind_word(c.kind.name()) };
            items.push((k, c.name.clone(), kind));
        }
        let mut pick = None;
        let column = self.column;
        ui.scroll(id("ds-stat-cols"), list, |ui, a| {
            for (n, (k, name, kind)) in items.iter().enumerate() {
                let row = Rect::new(a.x, a.y + n as f32 * 30.0, a.w - 6.0, 28.0);
                let on = column == *k;
                if on {
                    ui.canvas.fill_round_rect(row, 6.0, t.series.with_alpha(0.15));
                } else if ui.hover(row) {
                    ui.canvas.fill_round_rect(row, 6.0, t.wash);
                }
                ui.label(ui.at(row, 10.0, row.w - 80.0, row.y + 4.0, 20.0), name, 12.5, if on { Font::Medium } else { Font::Regular }, t.ink);
                ui.label_right(row.pad(10.0, 4.0, 10.0, 4.0), kind, 11.0, Font::Regular, t.muted);
                if ui.clicked(row) && ui.hover(list) {
                    pick = Some(*k);
                }
            }
            items.len() as f32 * 30.0
        });
        if let Some(p) = pick {
            self.column = p;
        }
        let main = if ui.state.rtl { main.pad(0.0, 0.0, 6.0, 0.0) } else { main.pad(6.0, 0.0, 0.0, 0.0) };
        let col = self.column;
        let info = data.schema.get(col).cloned();
        if col != usize::MAX && info.is_none() {
            return;
        }
        // A text model's tokenizer counts tokens, when one is open.
        let is_text = col == usize::MAX || info.as_ref().is_some_and(|c| c.kind == ColumnType::Text);
        let engine: Option<Arc<Engine>> = if is_text { ctx.model.as_mut().filter(|m| matches!(m.kind, ModelKind::TextGeneration | ModelKind::Unknown)).and_then(|m| m.engine()) } else { None };
        let key = (col, engine.is_some());
        self.columns.entry(key).or_insert_with(|| {
            let d = data.clone();
            let label = info.as_ref().is_some_and(|c| data.labels.contains(&c.name));
            let name = info.as_ref().map(|c| c.name.clone());
            let kind = info.as_ref().map(|c| c.kind.clone());
            Job::spawn(move |p| Ok(column_stats(&d, name.as_deref(), kind, label, engine, p))).named(&tr("Datasets"))
        });
        let title = if col == usize::MAX { tr("Conversations") } else { info.as_ref().map(|c| c.name.clone()).unwrap_or_default() };
        ui.label(Rect::new(main.x, main.y, main.w, 22.0), &title, 15.0, Font::Bold, t.ink);
        let mut area = main.pad(0.0, 30.0, 0.0, 0.0);
        let listed = info.as_ref().is_some_and(|c| data.labels.contains(&c.name));
        let kind = info.as_ref().map(|c| c.kind.clone());
        if col != usize::MAX && (listed || matches!(kind, Some(ColumnType::Int | ColumnType::Float | ColumnType::Bool | ColumnType::Text | ColumnType::List))) {
            let sw = super::eqflow::pane::Pane::switch_width(ui);
            if main.w >= sw + 160.0 {
                ctx.eq.switch(ui, ui.at(main, main.w - sw, sw, main.y - 4.0, 30.0), &mut ctx.settings);
            } else {
                ctx.eq.switch(ui, ui.at(main, 0.0, main.w, main.y + 28.0, 30.0), &mut ctx.settings);
                area = main.pad(0.0, 66.0, 0.0, 0.0);
            }
            if ctx.settings.equations {
                self.draw_column_equations(ui, ctx, data, area, col, listed);
                return;
            }
        }
        let job = self.columns.get_mut(&key).unwrap();
        let st = match job.done() {
            None => {
                let (k, msg) = job.progress.get();
                super::working(ui, area, &if msg.is_empty() { tr("Counting") } else { msg }, k);
                ui.state.animating = true;
                return;
            }
            Some(Err(e)) => {
                let e = e.clone();
                super::error(ui, area, &e);
                return;
            }
            Some(Ok(s)) => s,
        };
        let chat = if col == usize::MAX { Some(data.chat.clone()) } else { None };
        let has_tokenizer = key.1;
        ui.scroll(id2("ds-stat", col), area, |ui, a| {
            let w = a.w - 10.0;
            let mut y = a.y;
            if let Some(c) = &chat {
                let cards = [(tr("Conversations"), util::thousands(c.rows_with_chat as u64)), (tr("Messages on average"), format!("{:.1}", c.turns.mean)), (tr("Most messages"), format!("{:.0}", c.turns.max)), (tr("With a system prompt"), util::thousands(c.system_prompts as u64))];
                y += stat_row(ui, a, y, w, &cards);
                y += section(ui, a, y, w, &tr("Messages by role"));
                let total: usize = c.roles.iter().map(|r| r.1).sum();
                y += bars(ui, ui.at(a, 0.0, w, y, 0.0), &c.roles, total, t.palette[1]) + 14.0;
                if st.turns.len() > 1 {
                    y += section(ui, a, y, w, &tr("Messages in each conversation"));
                    let shown: Vec<(String, usize)> = st.turns.iter().take(20).cloned().collect();
                    y += bars(ui, ui.at(a, 0.0, w, y, 0.0), &shown, c.rows_with_chat, t.series) + 14.0;
                }
            }
            if let Some(n) = &st.numeric {
                let cards = [(tr("Values"), util::thousands(n.count as u64)), (tr("Lowest"), charts::fmt(n.min as f32)), (tr("Highest"), charts::fmt(n.max as f32)), (tr("Average"), charts::fmt(n.mean as f32)), (tr("Spread"), charts::fmt(n.std as f32))];
                y += stat_row(ui, a, y, w, &cards);
                y += section(ui, a, y, w, &tr("How the values spread"));
                let h = st.hist[0].clone().unwrap_or(Hist { lo: n.min as f32, hi: n.max as f32, counts: n.histogram.clone(), whole: false });
                draw_hist(ui, ui.at(a, 0.0, w.min(720.0), y, 200.0), &h, t.series);
                y += 224.0;
            }
            if !st.balance.is_empty() {
                y += section(ui, a, y, w, &tr("Rows in each class"));
                let total: usize = st.balance.iter().map(|b| b.1).sum();
                let shown: Vec<(String, usize)> = st.balance.iter().take(30).cloned().collect();
                y += if shown.len() <= 8 && w >= shown.len() as f32 * 90.0 {
                    pic_piles(ui, ui.at(a, 0.0, w, y, (area.h - (y - a.y) - 50.0).clamp(200.0, 460.0)), &shown) + 12.0
                } else {
                    bars(ui, ui.at(a, 0.0, w, y, 0.0), &shown, total, t.palette[2]) + 8.0
                };
                if let (Some(most), Some(least)) = (st.balance.first(), st.balance.last()) {
                    let ratio = most.1 as f32 / least.1.max(1) as f32;
                    let note = if ratio > 3.0 { trf("The largest class has {}× the rows of the smallest: a model may learn to ignore the small ones.", &[&format!("{ratio:.1}")]) } else { tr("The classes are fairly even.") };
                    y += ui.paragraph(ui.at(a, 0.0, w, y, 20.0), &note, 12.0, Font::Regular, if ratio > 3.0 { t.warning } else { t.ink2 }) + 14.0;
                }
            }
            if let Some(tx) = &st.text {
                let tokens = tx.tokens.as_ref().map(|k| format!("{:.0}", k.mean)).unwrap_or_else(|| tr("not counted"));
                let cards = [(tr("Characters on average"), format!("{:.0}", tx.chars.mean)), (tr("Words on average"), format!("{:.0}", tx.words.mean)), (tr("Tokens on average"), tokens), (tr("Repeated exactly"), util::thousands(tx.exact_duplicates as u64)), (tr("Nearly the same"), util::thousands(tx.near_duplicates as u64)), (tr("Empty"), util::thousands(tx.empty as u64))];
                y += stat_row(ui, a, y, w, &cards);
                if !has_tokenizer {
                    ui.label(ui.at(a, 0.0, w, y - 6.0, 16.0), &tr("Open a text model to count tokens with its tokenizer."), 11.5, Font::Regular, t.muted);
                    y += 18.0;
                }
                let mut hists: Vec<(String, &Hist)> = Vec::new();
                for (label, h) in [(tr("Length in characters"), &st.hist[1]), (tr("Length in words"), &st.hist[2]), (tr("Length in tokens"), &st.hist[3])] {
                    if let Some(h) = h {
                        hists.push((label, h));
                    }
                }
                if !hists.is_empty() {
                    let gap = 16.0;
                    let hw = (w - gap * (hists.len() - 1) as f32) / hists.len() as f32;
                    for (k, (label, n)) in hists.iter().enumerate() {
                        let x = k as f32 * (hw + gap);
                        ui.label(ui.at(a, x, hw, y, 18.0), label, 13.0, Font::Bold, t.ink);
                        draw_hist(ui, ui.at(a, x, hw, y + 20.0, 150.0), n, t.palette[k % 8]);
                    }
                    y += 194.0;
                }
                let half = (w - 20.0) / 2.0;
                ui.label(ui.at(a, 0.0, half, y, 16.0), &tr("Commonest words"), 13.0, Font::Bold, t.ink);
                ui.label(ui.at(a, half + 20.0, half, y, 16.0), &tr("Language"), 13.0, Font::Bold, t.ink);
                y += 22.0;
                let top: Vec<(String, usize)> = tx.top_words.iter().take(15).cloned().collect();
                let h1 = bars(ui, ui.at(a, 0.0, half, y, 0.0), &top, 0, t.palette[0]);
                let langs: Vec<(String, usize)> = tx.languages.iter().take(8).map(|(l, n)| (tr_dyn(l), *n)).collect();
                let h2 = bars(ui, ui.at(a, half + 20.0, half, y, 0.0), &langs, st.values.max(1), t.palette[3]);
                y += h1.max(h2) + 16.0;
                for (label, s) in [(tr("The longest"), &st.longest), (tr("The shortest"), &st.shortest)] {
                    y += section(ui, a, y, w, &label);
                    let shown = clip(s, 600);
                    let shown = if shown.trim().is_empty() { tr("(empty)") } else { shown };
                    y += ui.paragraph(ui.at(a, 0.0, w, y, 20.0), &shown, 12.0, Font::Regular, t.ink2) + 14.0;
                }
            }
            if st.numeric.is_none() && st.text.is_none() && st.balance.is_empty() && chat.is_none() {
                ui.label(ui.at(a, 0.0, w, y, 20.0), &trf("{} values; nothing more to count for this kind of column.", &[&util::thousands(st.values as u64)]), 12.5, Font::Regular, t.ink2);
                y += 24.0;
            }
            y - a.y + 10.0
        });
    }

    fn draw_checks(&mut self, ui: &mut Ui, data: &Arc<Loaded>, r: Rect) {
        let t = ui.theme.clone();
        let ds = &data.ds;
        // What is found, as chips: a colour that is lit in the picture, or green for nothing wrong.
        let (again, gap) = super::data_draw::flaw_colors(ui);
        let most_empty = data.schema.iter().max_by(|a, b| a.null_percent().total_cmp(&b.null_percent())).filter(|c| c.null_percent() > 0.0);
        let good = |s: String| (s.clone(), t.good, s);
        let mut found: Vec<(String, Color, String)> = vec![
            if data.repeated == 0 { good(tr("No row repeats another.")) } else {
                let n = util::thousands(data.repeated as u64);
                (trf("{} rows that repeat an earlier one", &[&n]), again, trf("{} rows repeat an earlier one exactly. A model learns repeated rows too well.", &[&n]))
            },
            if data.empty == 0 { good(tr("No cell is empty.")) } else {
                let n = util::thousands(data.empty as u64);
                let more = match most_empty {
                    Some(c) => trf("{} cells are empty. The emptiest column is \"{}\" ({}).", &[&n, &c.name, &format!("{:.1}%", c.null_percent())]),
                    None => trf("{} cells are empty.", &[&n]),
                };
                (trf("{} empty cells", &[&n]), gap, more)
            },
            if data.constant.is_empty() { good(tr("Every column has more than one value.")) } else {
                (trf("{} columns with the same value everywhere", &[&data.constant.len()]), t.muted, trf("The same value everywhere, so of no use to a model: {}.", &[&data.constant.join(", ")]))
            },
        ];
        // The classes, or who speaks in the conversations, stand beside as piles.
        let mut piles: Vec<(String, usize)> = Vec::new();
        let mut piles_say = String::new();
        if let Some(l) = data.labels.first() {
            let b = stats::class_balance(&ds.rows, l);
            if let (Some(a), Some(z)) = (b.first(), b.last()) {
                let k = a.1 as f64 / z.1.max(1) as f64;
                piles_say = if k <= 3.0 { trf("The classes of \"{}\" have fairly even numbers of rows.", &[l]) } else { trf("In \"{}\", \"{}\" has {} times the rows of \"{}\".", &[l, &a.0, &format!("{k:.1}"), &z.0]) };
                if b.len() > 8 {
                    // Too many for piles: said as the others are.
                    found.push((piles_say.clone(), if k <= 3.0 { t.good } else { t.warning }, piles_say.clone()));
                } else {
                    piles = b;
                }
            }
        }

        // The splits along the foot, with the reader's notes under them.
        let mut notes: Vec<String> = ds.notes.iter().filter(|n| n.as_str() != "separator: ,").map(|n| tr_dyn(n)).collect();
        if ds.sampled {
            notes.push(trf("Only {} rows are kept in memory; they are an even sample of the split, so the counts here are estimates.", &[&util::thousands(ds.rows.len() as u64)]));
        }
        if data.hub.is_some() && ds.total_rows.is_some_and(|n| n as usize > ds.rows.len()) {
            notes.push(trf("These are the first {} rows the Hugging Face datasets-server gives; statistics describe them only.", &[&ds.rows.len()]));
        }
        let wide = r.w >= 680.0;
        let per = ((r.w / 96.0) as usize).max(1);
        let notes_h: f32 = notes.iter().map(|n| ui.paragraph_height(r.w - 12.0, &format!("• {n}"), 12.0, Font::Regular) + 4.0).sum();
        let foot_h = 24.0 + ds.splits.len().div_ceil(per) as f32 * 50.0 + notes_h;
        let hits = match self.contamination.as_ref().map(|j| &j.result) {
            Some(Some(Ok(c))) => c.found.len().min(12),
            _ => 0,
        };
        let overlap_h = 116.0 + hits as f32 * 44.0;
        // Beside the field where there is room, else one after another; a low page scrolls.
        let least = if wide { 270.0f32.max(if piles.is_empty() { 0.0 } else { overlap_h.min(260.0) + 220.0 }) + foot_h } else { 280.0 + if piles.is_empty() { 0.0 } else { 250.0 } + overlap_h + 24.0 + foot_h };
        let (mut open, mut go) = (None, None);
        super::depth_parts::tall(ui, id("ds-checks"), r, least, |ui, r| {
            let main_h = r.h - foot_h - 10.0;
            let (field, side, overlap) = if !wide {
                let ph = if piles.is_empty() { 0.0 } else { 250.0 };
                let fh = main_h - ph - overlap_h - 20.0;
                (Rect::new(r.x, r.y, r.w, fh), Rect::new(r.x, r.y + fh + 10.0, r.w, (ph - 10.0).max(0.0)), Rect::new(r.x, r.y + main_h - overlap_h, r.w, overlap_h))
            } else if piles.is_empty() {
                let sw = (r.w * 0.34).clamp(240.0, 420.0);
                let oh = if hits == 0 { overlap_h } else { main_h };
                if hits == 0 {
                    (Rect::new(r.x, r.y, r.w, main_h - oh - 10.0), Rect::default(), Rect::new(r.x, r.y + main_h - oh, r.w, oh))
                } else {
                    (ui.at(r, 0.0, r.w - sw - 10.0, r.y, main_h), Rect::default(), ui.at(r, r.w - sw, sw, r.y, main_h))
                }
            } else {
                let sw = (r.w * 0.4).clamp(280.0, 520.0);
                let oh = overlap_h.min(main_h * 0.5);
                (ui.at(r, 0.0, r.w - sw - 10.0, r.y, main_h), ui.at(r, r.w - sw, sw, r.y, main_h - oh - 10.0), ui.at(r, r.w - sw, sw, r.y + main_h - oh, oh))
            };

            // Every row, what is wrong lit.
            stagecraft::ground(ui, field);
            let (mut x, mut y) = (12.0, field.y + 10.0);
            for (text, tint, tip) in &found {
                let w = stagecraft::chip_width(ui, text).min(field.w - 24.0);
                if x + w > field.w - 12.0 && x > 12.0 {
                    x = 12.0;
                    y += 29.0;
                }
                let b = ui.at(field, x, w, y, 24.0);
                stagecraft::chip(ui, b, text, Some(*tint));
                ui.tooltip(b, tip.clone());
                x += w + 6.0;
            }
            let rows = Rect::new(field.x + 16.0, y + 36.0, field.w - 32.0, field.bottom() - y - 56.0);
            if let Some(i) = super::data_draw::flaws(ui, rows, data.schema.len(), &data.flaws) {
                go = Some(i);
            }

            if !piles.is_empty() {
                stagecraft::ground(ui, side);
                let a = side.pad(14.0, 10.0, 14.0, 10.0);
                ui.label(ui.at(a, 0.0, a.w, a.y, 20.0), &tr("Rows in each class"), 13.0, Font::Bold, t.ink);
                let say_h = ui.paragraph_height(a.w, &piles_say, 12.0, Font::Regular);
                ui.paragraph(Rect::new(a.x, a.y + 22.0, a.w, say_h), &piles_say, 12.0, Font::Regular, t.ink2);
                super::data_draw::piles(ui, a.pad(0.0, 32.0 + say_h, 0.0, 0.0), &piles);
            }
            self.draw_overlap(ui, overlap);

            // The splits, each as long as its share of the rows.
            let foot = Rect::new(r.x, r.y + main_h + 10.0, r.w, foot_h);
            ui.label(ui.at(foot, 0.0, foot.w, foot.y, 18.0), &tr("Splits"), 12.5, Font::Bold, t.ink);
            let total: u64 = ds.splits.iter().filter_map(|s| s.rows).sum();
            let mut y = foot.y + 22.0;
            for line in ds.splits.chunks(per) {
                let share = |s: &datasets::Split| if total > 0 { s.rows.unwrap_or(0) as f32 / total as f32 } else { 0.0 };
                let sum: f32 = line.iter().map(share).sum::<f32>().max(1e-6);
                let spare = (foot.w - 92.0 * line.len() as f32).max(0.0);
                let even = if total > 0 { 0.0 } else { 1.0 / line.len() as f32 };
                let mut x = 0.0;
                for (k, s) in line.iter().enumerate() {
                    let w = (92.0 + spare * if total > 0 { share(s) / sum } else { even }).min(foot.w - x);
                    let b = ui.at(foot, x, w - 3.0, y, 44.0);
                    x += w;
                    let on = s.name == ds.split;
                    let c = t.palette[k % 7];
                    let over = ui.hover(b) && !on;
                    ui.canvas.fill_round_rect(b, 8.0, t.surface.mix(c, if on { 0.3 } else if over { 0.22 } else { 0.12 }));
                    if on {
                        ui.canvas.stroke_round_rect(b, 8.0, 1.6, c);
                    }
                    let rows = s.rows.map(|n| trf("{} rows", &[&util::thousands(n)])).unwrap_or_else(|| tr("rows not counted"));
                    let part = match s.rows {
                        Some(n) if total > 0 => format!(" · {}", super::depth_parts::pct(n as f64 / total as f64)),
                        _ => String::new(),
                    };
                    let size = if s.bytes > 0 { format!(" · {}", util::bytes(s.bytes as f64)) } else { String::new() };
                    ui.label(ui.at(b, 10.0, b.w - 16.0, b.y + 4.0, 18.0), &s.name, 12.5, Font::Bold, t.ink);
                    ui.label(ui.at(b, 10.0, b.w - 16.0, b.y + 23.0, 16.0), &format!("{rows}{part}{size}"), 11.5, Font::Regular, t.ink2);
                    ui.tooltip(b, format!("{}\n{rows}{part}{size}", s.name));
                    if over {
                        ui.set_cursor(Cursor::Hand);
                    }
                    if (ui.clicked(b) | ui.a11y_control(modeldive_ui::a11y::Role::Button, b, &s.name, on)) && !on {
                        open = Some(s.clone());
                    }
                }
                y += 50.0;
            }
            for n in &notes {
                y += ui.paragraph(ui.at(foot, 0.0, foot.w - 12.0, y, 20.0), &format!("• {n}"), 12.0, Font::Regular, t.ink2) + 4.0;
            }
        });
        if let Some(i) = go {
            // The row itself, where its values are read.
            self.tab = 0;
            self.selected = Some(i);
            if !self.matches.contains(&i) {
                self.filter.clear();
            }
        }
        if let Some(s) = open {
            if let Some(hub) = &data.hub {
                self.open_hub(hub.id.clone(), Some(hub.config.clone()), Some(s.name.clone()), String::new());
            } else if let Some(f) = s.files.first() {
                let f = f.display().to_string();
                self.input = f.clone();
                self.open(&f);
            }
        }
    }

    /// The questions of the benchmark that were looked for in the rows: a dot for each, lit where
    /// it was found.
    fn draw_overlap(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        stagecraft::ground(ui, r);
        let p = r.pad(14.0, 10.0, 14.0, 8.0);
        let head = ui.at(p, 0.0, p.w, p.y, 20.0);
        ui.label(head, &tr("Overlap with benchmark questions"), 13.0, Font::Bold, t.ink);
        ui.tooltip(r, tr("If a model learned from rows that hold the questions of a test, its score on that test means nothing. The sample questions of Benchmark are looked for here, by any eight words in a row. Dataset link does the same with your own test."));
        let mut y = p.y + 28.0;
        match self.contamination.as_mut().map(|j| j.done()) {
            Some(Some(Ok(c))) => {
                let time = super::build_parts::clock(ui);
                let step = (p.w / c.checked.max(1) as f32).min(24.0);
                for k in 0..c.checked {
                    let b = ui.at(p, k as f32 * step, step, y, 22.0);
                    let (x, cy) = (b.x + b.w / 2.0, b.y + 11.0);
                    let near = (1.0 - ((time * 0.35).fract() * (c.checked as f32 + 2.0) - k as f32).abs()).max(0.0);
                    let color = if k < c.found.len() { t.warning } else { t.good };
                    ui.canvas.fill_circle(x, cy, (step * 0.34).min(8.0) + near * 1.5, color.with_alpha(0.85));
                }
                y += 28.0;
                let (msg, color) = if c.found.is_empty() { (trf("None of the {} questions appear in the rows.", &[&c.checked]), t.good) } else { (trf("{} of {} questions appear in the rows.", &[&c.found.len(), &c.checked]), t.warning) };
                y += ui.paragraph(ui.at(p, 0.0, p.w, y, 20.0), &msg, 13.0, Font::Bold, color) + 6.0;
                if !c.found.is_empty() {
                    ui.scroll(id("ds-overlap"), Rect::new(p.x, y, p.w, (p.bottom() - y).max(20.0)), |ui, a| {
                        let mut y = a.y;
                        for (q, row) in c.found.iter().take(12) {
                            let line = trf("row {}: {}", &[&(row + 1), &clip(q, 160)]);
                            y += ui.paragraph(ui.at(a, 0.0, a.w - 10.0, y, 20.0), &line, 12.0, Font::Regular, t.ink) + 6.0;
                        }
                        y - a.y
                    });
                }
            }
            Some(Some(Err(e))) => {
                let e = e.clone();
                ui.paragraph(ui.at(p, 0.0, p.w, y, 40.0), &e, 12.0, Font::Regular, t.critical);
            }
            _ => {
                super::working(ui, ui.at(p, 0.0, p.w, y, 30.0), &tr("Looking for the questions"), 0.0);
                ui.state.animating = true;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Drawing helpers

/// The views a row's prompt can be run in.
fn row_menu(ui: &mut Ui, ctx: &mut Ctx, data: &Arc<Loaded>, i: usize, r: Rect) {
    let prompt = row_prompt(&data.ds.rows[i], &data.chat);
    if prompt.trim().is_empty() {
        return;
    }
    let target = crate::workspace::Target::new().prompt(&prompt).row(&data.ds.source, i);
    let choices: Vec<crate::components::OpenIn> = [mark("Chat"), mark("Text to text"), mark("Generate"), mark("Live"), mark("Attribution"), mark("Benchmark")].into_iter().map(|v| (v, target.clone())).collect();
    crate::components::open_in_menu(ui, ctx, r, None, id("ds-open-in"), &choices);
}

/// A row of small number cards; returns the height used.
fn stat_row(ui: &mut Ui, a: Rect, y: f32, w: f32, cards: &[(String, String)]) -> f32 {
    // Wide enough for the longest name.
    let name = cards.iter().map(|c| ui.text_width(&c.0, 11.5, Font::Regular)).fold(0.0, f32::max) + 28.0;
    let across = (((w + 10.0) / (name.max(90.0) + 10.0)).floor() as usize).clamp(1, cards.len().max(1));
    let per = (w + 10.0) / across as f32 - 10.0;
    let fit = (((w + 10.0) / (per + 10.0)).floor() as usize).max(1);
    let lines = cards.len().div_ceil(fit);
    for (k, (label, value)) in cards.iter().enumerate() {
        let (col, line) = (k % fit, k / fit);
        super::stat(ui, ui.at(a, col as f32 * (per + 10.0), per, y + line as f32 * 70.0, 62.0), label, value);
    }
    lines as f32 * 70.0 + 10.0
}

/// A small heading; returns the height used.
fn section(ui: &mut Ui, a: Rect, y: f32, w: f32, title: &str) -> f32 {
    let t = ui.theme.clone();
    ui.label(ui.at(a, 0.0, w, y, 18.0), title, 13.0, Font::Bold, t.ink);
    24.0
}

/// A name, a point as far out as its count, the count and its share of `total`; returns the height
/// used.
fn bars(ui: &mut Ui, r: Rect, items: &[(String, usize)], total: usize, color: Color) -> f32 {
    let t = ui.theme.clone();
    let most = items.iter().map(|i| i.1).max().unwrap_or(1).max(1);
    let name_w = (r.w * 0.34).min(180.0);
    let num_w = 92.0;
    let track = (r.w - name_w - num_w - 12.0).max(40.0);
    for (k, (name, n)) in items.iter().enumerate() {
        let y = r.y + k as f32 * 22.0;
        ui.label(ui.at(r, 0.0, name_w - 8.0, y, 20.0), name, 12.0, Font::Regular, t.ink);
        let bar_w = track * *n as f32 / most as f32;
        let bar_x = if ui.state.rtl { r.right() - name_w - bar_w } else { r.x + name_w };
        let (from, to) = if ui.state.rtl { (bar_x + bar_w, bar_x + 5.0) } else { (bar_x, bar_x + bar_w - 5.0) };
        ui.canvas.line(from, y + 10.5, to, y + 10.5, 1.6, color.with_alpha(0.4));
        ui.canvas.fill_circle(to, y + 10.5, if k == 0 { 6.0 } else { 4.5 }, if k == 0 { color } else { color.with_alpha(0.75) });
        let share = if total > 0 { format!("{}  {:.0}%", util::thousands(*n as u64), 100.0 * *n as f32 / total as f32) } else { util::thousands(*n as u64) };
        ui.label_right(ui.at(r, r.w - num_w, num_w, y, 20.0), &share, 11.5, Font::Mono, t.ink2);
    }
    items.len() as f32 * 22.0
}

fn clip(s: &str, max: usize) -> String {
    if s.chars().count() > max {
        let cut: String = s.chars().take(max).collect();
        format!("{cut}…")
    } else {
        s.to_string()
    }
}

/// The first column worth showing statistics for: text, then numbers, then anything.
fn first_interesting(schema: &[ColumnInfo]) -> usize {
    schema.iter().position(|c| c.kind == ColumnType::Text && c.distinct > 1).or_else(|| schema.iter().position(|c| matches!(c.kind, ColumnType::Int | ColumnType::Float))).unwrap_or(0)
}

// ---------------------------------------------------------------------------------------------
// Work in the background

fn finish(ds: Dataset, hub: Option<Hub>) -> Loaded {
    crate::journal::note(crate::journal::DATASET_OPENED, obj! { "path" => ds.source.clone(), "rows" => ds.rows.len() });
    let mut schema = stats::schema(&ds.rows);
    // Declared Image and Audio features (the Hub's) are media even when they arrive as links.
    for c in schema.iter_mut() {
        if let Some((_, ty)) = ds.declared.iter().find(|(n, _)| *n == c.name) {
            if ty.contains("Image") {
                c.kind = ColumnType::Image;
            } else if ty.contains("Audio") {
                c.kind = ColumnType::Audio;
            }
        }
    }
    let chat = stats::chat_shape(&ds.rows, &schema);
    let labels = stats::label_columns(&schema);
    let texts = ds
        .rows
        .iter()
        .map(|r| {
            let mut s = String::new();
            stats::row_text(r, &mut s);
            for (_, v) in r.as_object().unwrap_or(&[]) {
                if matches!(v, Json::Int(_) | Json::Float(_) | Json::Bool(_)) {
                    s.push_str(&v.to_compact());
                    s.push(' ');
                }
            }
            s.to_lowercase()
        })
        .collect();
    let mut seen = std::collections::HashSet::new();
    let twice: Vec<bool> = ds.rows.iter().map(|r| !seen.insert(r.to_compact())).collect();
    let repeated = twice.iter().filter(|x| **x).count();
    let gaps: Vec<Vec<u16>> = ds.rows.iter().map(|r| schema.iter().enumerate().filter(|(_, c)| r.get(&c.name).is_none_or(|v| v.is_null() || v.as_str().is_some_and(|s| s.trim().is_empty()))).map(|(k, _)| k.min(65_535) as u16).collect()).collect();
    let empty = gaps.iter().map(Vec::len).sum();
    let constant: Vec<String> = if ds.rows.len() > 1 { schema.iter().filter(|c| c.distinct == 1 && c.null_percent() == 0.0).map(|c| c.name.clone()).collect() } else { Vec::new() };
    let shapes = super::data_draw::shapes(&ds.rows, &schema, &chat, &labels);
    let flat = schema.iter().enumerate().filter(|(_, c)| constant.contains(&c.name)).map(|(k, _)| k.min(65_535) as u16).collect();
    let flaws = super::data_draw::Flaws { twice, gaps, flat };
    Loaded { ds, schema, chat, labels, texts, hub, repeated, empty, constant, shapes, flaws }
}

fn column_cards(d: &Loaded, col: usize, other: Option<usize>, row: usize, label: bool) -> Vec<super::eqflow::Stage> {
    use super::eqflow::stats as cards;
    let Some(info) = d.schema.get(col) else { return Vec::new() };
    let rows = &d.ds.rows;
    if label {
        let b = stats::class_balance(rows, &info.name);
        let own = rows.get(row).and_then(|r| r.get(&info.name)).map(|v| v.as_str().map(String::from).unwrap_or_else(|| v.to_compact()));
        let at = own.and_then(|o| b.iter().position(|x| x.0 == o)).unwrap_or(0);
        return cards::classes(&info.name, &b, at);
    }
    // Text and lists are measured by their length, as in the charts of this tab.
    let value = |r: &Json, name: &str| -> Option<f64> {
        let v = r.get(name)?;
        v.as_f64().or_else(|| v.as_bool().map(|b| b as u8 as f64)).or_else(|| v.as_str().map(|s| s.chars().count() as f64)).or_else(|| v.as_array().map(|a| a.len() as f64)).filter(|v| v.is_finite())
    };
    let second = other.and_then(|o| d.schema.get(o)).map(|c| c.name.as_str());
    let (mut x, mut at) = (Vec::new(), Vec::new());
    for (i, r) in rows.iter().enumerate() {
        if let Some(v) = value(r, &info.name) {
            x.push(v);
            at.push(i);
        }
    }
    if x.is_empty() {
        return Vec::new();
    }
    let k = at.iter().position(|i| *i >= row).unwrap_or(0);
    let all = stats::numeric(x.iter().copied());
    let h = hist(&x, &all);
    let half = if h.whole { 0.5 } else { 0.0 };
    // The second column over the rows that have both.
    let (mut px, mut py) = (Vec::new(), Vec::new());
    if let Some(o) = second {
        for r in rows {
            if let (Some(a), Some(b)) = (value(r, &info.name), value(r, o)) {
                px.push(a);
                py.push(b);
            }
        }
    }
    let name = match info.kind {
        ColumnType::Text => trf("{}, length in characters", &[&info.name]),
        ColumnType::List => trf("{}, length of the list", &[&info.name]),
        _ => info.name.clone(),
    };
    let mut v = cards::numbers(&name, &x, k, at[k], (all.min - half, all.max + half, &h.counts));
    if let Some(o) = second {
        v.extend(cards::together(&name, o, &px, &py));
    }
    v
}

fn column_stats(d: &Loaded, column: Option<&str>, kind: Option<ColumnType>, label: bool, engine: Option<Arc<Engine>>, p: &Progress) -> ColStats {
    let rows = &d.ds.rows;
    let mut st = ColStats::default();
    p.set(0.1, tr("Counting"));
    let Some(name) = column else {
        // The conversations: statistics over their whole text.
        let texts: Vec<String> = rows.iter().filter(|r| r.get(&d.chat.column).is_some()).map(|r| conversation_text(r, &d.chat)).collect();
        fill_text(&mut st, texts, engine, p);
        if d.chat.kind == "messages" {
            let mut by: std::collections::BTreeMap<usize, usize> = Default::default();
            for r in rows {
                if let Some(a) = r.get(&d.chat.column).and_then(Json::as_array) {
                    *by.entry(a.len()).or_default() += 1;
                }
            }
            st.turns = by.into_iter().map(|(k, n)| (k.to_string(), n)).collect();
        }
        return st;
    };
    st.values = rows.iter().filter(|r| r.get(name).is_some_and(|v| !v.is_null())).count();
    if label {
        st.balance = stats::class_balance(rows, name);
    }
    match kind {
        Some(ColumnType::Int) | Some(ColumnType::Float) | Some(ColumnType::Bool) if !label || kind != Some(ColumnType::Bool) => {
            let values: Vec<f64> = rows.iter().filter_map(|r| r.get(name)).filter_map(|v| v.as_f64().or_else(|| v.as_bool().map(|b| b as i32 as f64))).collect();
            let n = stats::numeric(values.iter().copied());
            st.hist[0] = Some(hist(&values, &n));
            st.numeric = Some(n);
        }
        Some(ColumnType::Text) if !label => {
            let texts: Vec<String> = rows.iter().filter_map(|r| r.get(name).and_then(Json::as_str)).map(String::from).collect();
            fill_text(&mut st, texts, engine, p);
        }
        Some(ColumnType::List) => {
            // Lists: their lengths, and messages as text.
            let values: Vec<f64> = rows.iter().filter_map(|r| r.get(name).and_then(Json::as_array)).map(|a| a.len() as f64).collect();
            let n = stats::numeric(values.iter().copied());
            st.hist[0] = Some(hist(&values, &n));
            st.numeric = Some(n);
        }
        _ => {}
    }
    st
}

/// What to send a model from a row: the first user message of a conversation, else the prompt
/// column, else the row's main text.
fn row_prompt(row: &Json, chat: &ChatShape) -> String {
    if chat.kind == "messages" {
        if let Some(m) = row.get(&chat.column).and_then(Json::as_array).and_then(|ms| ms.iter().find(|m| matches!(stats::message_role(m), Some("user" | "human" | "prompter")))) {
            return stats::message_text(m);
        }
    }
    if let Some(v) = row.get(&chat.column).and_then(Json::as_str) {
        return v.to_string();
    }
    stats::main_text(row, &chat.column)
}

fn conversation_text(row: &Json, chat: &ChatShape) -> String {
    if chat.kind == "messages" {
        return stats::main_text(row, &chat.column);
    }
    let mut s = String::new();
    for c in [&chat.column, &chat.response_column] {
        if let Some(v) = row.get(c).and_then(Json::as_str) {
            s.push_str(v);
            s.push('\n');
        }
    }
    s
}

fn fill_text(st: &mut ColStats, texts: Vec<String>, engine: Option<Arc<Engine>>, p: &Progress) {
    st.values = texts.len();
    p.set(0.3, tr("Looking for duplicates"));
    let mut tx = stats::text(&texts);
    let chars: Vec<f64> = texts.iter().map(|t| t.chars().count() as f64).collect();
    let words: Vec<f64> = texts.iter().map(|t| t.split_whitespace().count() as f64).collect();
    st.hist[1] = Some(hist(&chars, &tx.chars));
    st.hist[2] = Some(hist(&words, &tx.words));
    if let Some(e) = engine {
        p.set(0.7, tr("Counting tokens"));
        // Up to 4000 texts, each cut at 20 000 characters, keep it to a few seconds.
        let counts: Vec<f64> = texts.iter().take(4000).map(|s| {
            let cut: String = s.chars().take(20_000).collect();
            e.tokenizer.encode(&cut).len() as f64
        }).collect();
        let n = stats::numeric(counts.iter().copied());
        st.hist[3] = Some(hist(&counts, &n));
        tx.tokens = Some(n);
    }
    st.longest = texts.get(tx.longest).cloned().unwrap_or_default();
    st.shortest = texts.get(tx.shortest).cloned().unwrap_or_default();
    st.text = Some(tx);
}

/// Look for the built-in benchmark questions in the rows by 8-word runs.
fn contamination(d: &Loaded, p: &Progress) -> Contamination {
    let items = crate::bench::builtin_items();
    let n = 8;
    let hash = |ws: &[String]| {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        ws.hash(&mut h);
        h.finish()
    };
    // Every 8-word run of every question, pointing back at the question.
    let mut grams: HashMap<u64, usize> = HashMap::new();
    for (q, item) in items.iter().enumerate() {
        let ws = minhash::words(&item.question);
        if ws.len() < n {
            if !ws.is_empty() {
                grams.insert(hash(&ws), q);
            }
            continue;
        }
        for w in ws.windows(n) {
            grams.insert(hash(w), q);
        }
    }
    // Window lengths to try: eight, and the length of each shorter question.
    let mut lengths: Vec<usize> = items.iter().map(|it| minhash::words(&it.question).len().min(n)).filter(|&l| l > 0).collect();
    lengths.sort_unstable();
    lengths.dedup();
    let mut found: Vec<Option<usize>> = vec![None; items.len()];
    for (i, text) in d.texts.iter().enumerate() {
        if i % 500 == 0 {
            p.set(i as f32 / d.texts.len().max(1) as f32, tr("Looking for the questions"));
            if p.cancelled() {
                break;
            }
        }
        let ws = minhash::words(text);
        for &len in &lengths {
            for w in ws.windows(len) {
                if let Some(&q) = grams.get(&hash(w)) {
                    found[q].get_or_insert(i);
                }
            }
        }
    }
    Contamination { checked: items.len(), found: found.iter().enumerate().filter_map(|(q, r)| r.map(|r| (items[q].question.clone(), r))).collect() }
}

#[derive(Clone, Copy)]
enum MediaKind {
    Image,
    Audio,
}

/// Is this value a picture or a sound: a local one (path or bytes) or a Hub link?
fn media_of(v: &Json) -> Option<MediaKind> {
    match stats::media_kind(v) {
        Some(ColumnType::Image) => return Some(MediaKind::Image),
        Some(ColumnType::Audio) => return Some(MediaKind::Audio),
        _ => {}
    }
    let first = v.as_array().and_then(|a| a.first()).unwrap_or(v);
    let src = first.get("src").and_then(Json::as_str)?;
    if !src.starts_with("http") {
        return None;
    }
    let ty = first.get("type").and_then(Json::as_str).unwrap_or("");
    if ty.starts_with("audio") || [".wav", ".mp3", ".flac", ".ogg"].iter().any(|e| src.split('?').next().unwrap_or("").ends_with(e)) {
        Some(MediaKind::Audio)
    } else {
        Some(MediaKind::Image)
    }
}

fn scratch_file(ext: &str) -> PathBuf {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static N: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join("modeldive-datasets");
    let _ = std::fs::create_dir_all(&dir);
    dir.join(format!("{}-{}.{ext}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)))
}

/// A picture or sound from a cell as something to draw.
fn load_media(v: &Json, base: Option<&Path>, kind: MediaKind) -> Result<Media, String> {
    let first = v.as_array().and_then(|a| a.first()).unwrap_or(v);
    let path_str = first.get("path").and_then(Json::as_str).or_else(|| first.as_str()).unwrap_or("");
    let ext = path_str.rsplit('.').next().filter(|e| e.len() <= 5 && !e.contains('/')).unwrap_or(match kind {
        MediaKind::Image => "png",
        MediaKind::Audio => "wav",
    });
    let mut temp = None;
    let file: PathBuf = if let Some(src) = first.get("src").and_then(Json::as_str) {
        let url_ext = src
            .split('?')
            .next()
            .unwrap_or("")
            .rsplit('.')
            .next()
            .filter(|e| e.len() <= 5 && e.chars().all(|c| c.is_ascii_alphanumeric()))
            .unwrap_or(match kind {
                MediaKind::Image => "png",
                MediaKind::Audio => "wav",
            });
        let out = scratch_file(url_ext);
        let code = crate::net::download(&crate::net::Request::get(src).timeout(30), &out)?;
        if !(200..300).contains(&code) {
            let _ = std::fs::remove_file(&out);
            return Err(tr("Could not download it"));
        }
        temp = Some(out.clone());
        out
    } else if let Some(bytes) = v.get("bytes").and_then(datasets::bytes_of).filter(|b| !b.is_empty()) {
        if matches!(kind, MediaKind::Audio) && bytes.starts_with(b"RIFF") {
            let (samples, rate) = modeldive_engine::audio::read_wav(&bytes).map_err(|e| e.to_string())?;
            return Ok(wave(&samples, rate));
        }
        let out = scratch_file(ext);
        std::fs::write(&out, &bytes).map_err(|e| e.to_string())?;
        temp = Some(out.clone());
        out
    } else if !path_str.is_empty() {
        let p = PathBuf::from(path_str);
        match base {
            Some(b) if p.is_relative() && !p.exists() => b.join(p),
            _ => p,
        }
    } else {
        return Err(tr("No picture or sound in this cell"));
    };
    let result = match kind {
        MediaKind::Image => modeldive_engine::image::open(&file).map_err(|e| e.to_string()).map(|img| {
            let scale = (480.0 / img.width.max(img.height) as f32).min(1.0);
            let img = if scale < 1.0 { img.resize(((img.width as f32 * scale) as usize).max(1), ((img.height as f32 * scale) as usize).max(1)) } else { img };
            let px = img.rgb.chunks(3).map(|c| 0xFF00_0000 | ((c[0].clamp(0.0, 255.0) as u32) << 16) | ((c[1].clamp(0.0, 255.0) as u32) << 8) | c[2].clamp(0.0, 255.0) as u32).collect();
            Media::Image(img.width, img.height, px)
        }),
        MediaKind::Audio => modeldive_engine::audio::load(&file).map_err(|e| e.to_string()).map(|s| wave(&s, modeldive_engine::audio::SAMPLE_RATE)),
    };
    if let Some(t) = temp {
        let _ = std::fs::remove_file(t);
    }
    result
}

fn wave(samples: &[f32], rate: u32) -> Media {
    let cols = 400;
    let per = samples.len().div_ceil(cols).max(1);
    let env = samples.chunks(per).map(|c| (c.iter().cloned().fold(0.0, f32::min), c.iter().cloned().fold(0.0, f32::max))).collect();
    Media::Wave(env, samples.len() as f32 / rate.max(1) as f32)
}

// ---------------------------------------------------------------------------------------------
// Hugging Face datasets-server

/// "owner/name", "hf:owner/name", "hf://datasets/owner/name" or a huggingface.co/datasets URL as a dataset id.
fn hub_id(s: &str) -> Option<String> {
    let s = s.trim().trim_end_matches('/');
    let s = s
        .strip_prefix("hf://datasets/")
        .or_else(|| s.strip_prefix("hf://"))
        .or_else(|| s.strip_prefix("hf:"))
        .or_else(|| s.strip_prefix("https://huggingface.co/datasets/"))
        .or_else(|| s.strip_prefix("huggingface.co/datasets/"))
        .unwrap_or(s);
    let parts: Vec<&str> = s.split('/').collect();
    let ok = |p: &str| !p.is_empty() && p.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c));
    if s.starts_with('.') || s.starts_with('~') || parts.len() > 2 || !parts.iter().all(|p| ok(p)) {
        return None;
    }
    Some(s.to_string())
}

fn encode(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

fn hub_base() -> String {
    match std::env::var("MODELDIVE_DATASETS_SERVER") {
        Ok(s) if !s.trim().is_empty() => s.trim().trim_end_matches('/').to_string(),
        _ => "https://datasets-server.huggingface.co".to_string(),
    }
}

fn hub_get_from(base: &str, query: &str) -> Result<Json, String> {
    let url = format!("{}/{query}", base.trim_end_matches('/'));
    let (code, body) = crate::net::send(&crate::net::Request::get(&url))?;
    if code != 200 {
        let msg = Json::parse(&body).ok().and_then(|j| j.get("error").and_then(Json::as_str).map(String::from)).unwrap_or_else(|| body.chars().take(200).collect());
        return Err(trf("Hugging Face answered {}: {}", &[&code, &msg]));
    }
    Json::parse(&body).map_err(|e| e.to_string())
}

fn hub_load(dataset: &str, config: Option<String>, split: Option<String>, query: &str, p: &Progress) -> Result<Loaded, String> {
    hub_load_from(&hub_base(), dataset, config, split, query, p)
}

fn hub_load_from(base: &str, dataset: &str, config: Option<String>, split: Option<String>, query: &str, p: &Progress) -> Result<Loaded, String> {
    p.set(0.1, trf("Asking Hugging Face about {}", &[&dataset]));
    let j = hub_get_from(base, &format!("splits?dataset={}", encode(dataset)))?;
    let pairs: Vec<(String, String)> = j.get("splits").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|s| Some((s.get("config")?.as_str()?.to_string(), s.get("split")?.as_str()?.to_string()))).collect();
    if pairs.is_empty() {
        return Err(tr("Hugging Face lists no splits for this dataset."));
    }
    let config = config.filter(|c| pairs.iter().any(|p| p.0 == *c)).unwrap_or_else(|| pairs.iter().find(|p| p.0 == "default").unwrap_or(&pairs[0]).0.clone());
    let in_config: Vec<&(String, String)> = pairs.iter().filter(|p| p.0 == config).collect();
    let split = split.filter(|s| in_config.iter().any(|p| p.1 == *s)).unwrap_or_else(|| in_config.iter().find(|p| p.1 == "train").unwrap_or(&in_config[0]).1.clone());
    if p.cancelled() {
        return Err(tr("Stopped"));
    }
    // Split sizes (best effort: not every dataset has them).
    let mut splits: Vec<Split> = in_config.iter().map(|(_, s)| Split { name: s.clone(), rows: None, files: Vec::new(), bytes: 0 }).collect();
    if let Ok(size) = hub_get_from(base, &format!("size?dataset={}", encode(dataset))) {
        for s in size.at(&["size", "splits"]).and_then(Json::as_array).unwrap_or(&[]) {
            if s.get("config").and_then(Json::as_str) != Some(config.as_str()) {
                continue;
            }
            let name = s.get("split").and_then(Json::as_str).unwrap_or("");
            if let Some(sp) = splits.iter_mut().find(|x| x.name == name) {
                sp.rows = s.get("num_rows").and_then(Json::as_i64).map(|n| n as u64);
                sp.bytes = s.get("num_bytes_parquet_files").and_then(Json::as_i64).unwrap_or(0) as u64;
            }
        }
    }
    p.set(0.5, trf("Fetching the first rows of {}", &[&split]));
    let page = if query.is_empty() {
        hub_get_from(base, &format!("rows?dataset={}&config={}&split={}&offset=0&length={HUB_ROWS}", encode(dataset), encode(&config), encode(&split)))?
    } else {
        hub_get_from(base, &format!("search?dataset={}&config={}&split={}&query={}&offset=0&length={HUB_ROWS}", encode(dataset), encode(&config), encode(&split), encode(query)))?
    };
    let rows: Vec<Json> = page.get("rows").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|r| r.get("row").cloned()).collect();
    let declared: Vec<(String, String)> = page
        .get("features")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter_map(|f| {
            let name = f.get("name")?.as_str()?.to_string();
            let ty = f.get("type")?;
            let s = ty.get("dtype").and_then(Json::as_str).map(String::from).or_else(|| ty.get("_type").and_then(Json::as_str).map(String::from)).or_else(|| ty.as_array().map(|_| "list".to_string())).unwrap_or_else(|| "struct".into());
            let s = if ty.get("_type").and_then(Json::as_str) == Some("ClassLabel") { "ClassLabel".into() } else { s };
            Some((name, s))
        })
        .collect();
    let split_rows = splits.iter().find(|s| s.name == split).and_then(|s| s.rows);
    let total = if query.is_empty() { page.get("num_rows_total").and_then(Json::as_i64).map(|n| n as u64).or(split_rows) } else { page.get("num_rows_total").and_then(Json::as_i64).map(|n| n as u64) };
    let bytes = splits.iter().map(|s| s.bytes).sum();
    let ds = Dataset {
        name: dataset.to_string(),
        source: format!("https://huggingface.co/datasets/{dataset}"),
        format: mark("Hugging Face").into(),
        split: split.clone(),
        splits,
        sampled: false,
        rows,
        total_rows: total,
        bytes,
        declared,
        notes: Vec::new(),
    };
    Ok(finish(ds, Some(Hub { id: dataset.to_string(), config, split, pairs, query: query.to_string() })))
}

/// Semantic accent color per dataset task category.
fn ds_task_color(task: &str, dark: bool) -> Color {
    match task {
        "Text pretraining" | "Summarisation" => if dark { Color::hex(0x60a5fa) } else { Color::hex(0x2563eb) },
        "Instruction / chat" | "Classification" => if dark { Color::hex(0x818cf8) } else { Color::hex(0x4f46e5) },
        "Preference / DPO" | "Math" | "Named entities" => if dark { Color::hex(0xa78bfa) } else { Color::hex(0x7c3aed) },
        "Question answering" | "Code" | "Embeddings / retrieval" => if dark { Color::hex(0x22d3ee) } else { Color::hex(0x0891b2) },
        "Translation" | "Object detection" => if dark { Color::hex(0x2dd4bf) } else { Color::hex(0x0d9488) },
        "Image classification" | "Captioning" | "RL trajectories" => if dark { Color::hex(0x34d399) } else { Color::hex(0x059669) },
        "Speech" | "Text-to-image" | "Video" => if dark { Color::hex(0xfb7185) } else { Color::hex(0xe11d48) },
        _ => if dark { Color::hex(0xfbbf24) } else { Color::hex(0xd97706) }, // Tabular, Time series
    }
}

/// Semantic color for dataset licence pills (open permissive vs CC vs mixed/custom).
fn ds_licence_color(lic: &str, dark: bool) -> Color {
    let low = lic.to_lowercase();
    if low.starts_with("mit") || low.starts_with("apache") || low.starts_with("cc0") || low.starts_with("odc-by") {
        if dark { Color::hex(0x34d399) } else { Color::hex(0x059669) }
    } else if low.starts_with("cc by") {
        if dark { Color::hex(0x60a5fa) } else { Color::hex(0x2563eb) }
    } else {
        if dark { Color::hex(0xfbbf24) } else { Color::hex(0xb45309) }
    }
}

/// Bespoke pure-vector icon covering all 20 dataset task categories.
fn draw_ds_task_icon(c: &mut Canvas, r: Rect, task: &str, col: Color) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let k = (r.w.min(r.h) / 16.0).max(0.75);
    let sw = 1.3;
    match task {
        "Text pretraining" | "Summarisation" => {
            c.stroke_round_rect(Rect::new(cx - 4.8 * k, cy - 5.2 * k, 9.6 * k, 10.4 * k), 1.6, 1.2, col);
            c.line(cx - 2.6 * k, cy - 2.2 * k, cx + 2.6 * k, cy - 2.2 * k, 1.2, col);
            c.line(cx - 2.6 * k, cy + 0.4 * k, cx + 2.6 * k, cy + 0.4 * k, 1.2, col.with_alpha(0.75));
            c.line(cx - 2.6 * k, cy + 2.8 * k, cx + 0.8 * k, cy + 2.8 * k, 1.2, col.with_alpha(0.55));
        }
        "Instruction / chat" => {
            c.stroke_round_rect(Rect::new(cx - 5.2 * k, cy - 4.6 * k, 10.4 * k, 7.6 * k), 2.2, 1.25, col);
            c.polyline(&[(cx - 2.4 * k, cy + 3.0 * k), (cx - 4.0 * k, cy + 5.2 * k), (cx + 0.2 * k, cy + 3.0 * k)], 1.2, col);
            c.fill_circle(cx - 2.2 * k, cy - 0.8 * k, 0.9 * k, col);
            c.fill_circle(cx, cy - 0.8 * k, 0.9 * k, col);
            c.fill_circle(cx + 2.2 * k, cy - 0.8 * k, 0.9 * k, col);
        }
        "Preference / DPO" => {
            c.line(cx - 4.8 * k, cy - 1.6 * k, cx + 4.8 * k, cy - 1.6 * k, sw, col);
            c.line(cx, cy - 4.4 * k, cx, cy + 4.8 * k, sw, col);
            c.fill_circle(cx - 4.2 * k, cy + 1.8 * k, 1.8 * k, col);
            c.fill_circle(cx + 4.2 * k, cy + 0.2 * k, 1.8 * k, col.with_alpha(0.55));
        }
        "Question answering" => {
            c.stroke_circle(cx, cy, 5.2 * k, 1.25, col);
            c.polyline(&[(cx - 1.6 * k, cy - 1.8 * k), (cx - 0.2 * k, cy - 2.8 * k), (cx + 1.4 * k, cy - 1.8 * k), (cx + 0.2 * k, cy + 0.4 * k)], 1.3, col);
            c.fill_circle(cx + 0.1 * k, cy + 2.7 * k, 1.0 * k, col);
        }
        "Math" => {
            c.polyline(&[(cx + 3.8 * k, cy - 4.4 * k), (cx - 3.6 * k, cy - 4.4 * k), (cx + 0.8 * k, cy), (cx - 3.6 * k, cy + 4.4 * k), (cx + 3.8 * k, cy + 4.4 * k)], 1.4, col);
        }
        "Code" => {
            c.polyline(&[(cx - 2.4 * k, cy - 3.4 * k), (cx - 5.4 * k, cy), (cx - 2.4 * k, cy + 3.4 * k)], 1.35, col);
            c.polyline(&[(cx + 2.4 * k, cy - 3.4 * k), (cx + 5.4 * k, cy), (cx + 2.4 * k, cy + 3.4 * k)], 1.35, col);
            c.line(cx + 0.8 * k, cy - 4.0 * k, cx - 0.8 * k, cy + 4.0 * k, 1.2, col.with_alpha(0.75));
        }
        "Translation" => {
            c.stroke_circle(cx, cy, 5.0 * k, 1.2, col);
            c.line(cx - 4.8 * k, cy, cx + 4.8 * k, cy, 1.0, col.with_alpha(0.7));
            c.line(cx, cy - 5.0 * k, cx, cy + 5.0 * k, 1.0, col.with_alpha(0.7));
        }
        "Classification" => {
            c.polyline(&[(cx - 4.8 * k, cy - 4.8 * k), (cx + 0.4 * k, cy - 4.8 * k), (cx + 5.0 * k, cy - 0.2 * k), (cx + 0.2 * k, cy + 4.8 * k), (cx - 4.8 * k, cy - 0.2 * k), (cx - 4.8 * k, cy - 4.8 * k)], 1.25, col);
            c.fill_circle(cx - 2.0 * k, cy - 2.0 * k, 1.2 * k, col);
        }
        "Named entities" => {
            c.fill_round_rect(Rect::new(cx - 5.2 * k, cy - 3.6 * k, 5.4 * k, 3.0 * k), 1.0, col);
            c.fill_round_rect(Rect::new(cx + 1.2 * k, cy - 3.6 * k, 4.0 * k, 3.0 * k), 1.0, col.with_alpha(0.45));
            c.fill_round_rect(Rect::new(cx - 5.2 * k, cy + 0.8 * k, 3.4 * k, 3.0 * k), 1.0, col.with_alpha(0.45));
            c.fill_round_rect(Rect::new(cx - 0.8 * k, cy + 0.8 * k, 6.0 * k, 3.0 * k), 1.0, col.with_alpha(0.85));
        }
        "Embeddings / retrieval" => {
            let pts = [(cx - 3.8 * k, cy - 2.6 * k), (cx + 3.4 * k, cy - 3.2 * k), (cx + 0.6 * k, cy + 3.4 * k)];
            c.line(pts[0].0, pts[0].1, pts[1].0, pts[1].1, 1.1, col.with_alpha(0.6));
            c.line(pts[1].0, pts[1].1, pts[2].0, pts[2].1, 1.1, col.with_alpha(0.6));
            c.line(pts[0].0, pts[0].1, pts[2].0, pts[2].1, 1.1, col.with_alpha(0.6));
            for &(px, py) in &pts {
                c.fill_circle(px, py, 1.9 * k, col);
            }
        }
        "Speech" => {
            for (i, h) in [3.0f32, 7.2, 10.0, 6.4, 3.6].iter().enumerate() {
                let x = cx - 4.8 * k + i as f32 * 2.4 * k;
                c.line(x, cy - h * 0.5 * k, x, cy + h * 0.5 * k, 1.5, col);
            }
        }
        "Image classification" | "Captioning" => {
            c.stroke_round_rect(Rect::new(cx - 5.2 * k, cy - 4.4 * k, 10.4 * k, 8.8 * k), 1.6, 1.2, col);
            c.polyline(&[(cx - 4.2 * k, cy + 3.2 * k), (cx - 1.2 * k, cy - 0.6 * k), (cx + 1.2 * k, cy + 1.6 * k), (cx + 3.0 * k, cy - 0.2 * k), (cx + 4.4 * k, cy + 3.2 * k)], 1.2, col);
            c.fill_circle(cx - 2.4 * k, cy - 1.8 * k, 1.1 * k, col);
        }
        "Object detection" => {
            // Corner brackets + inner target box.
            let o = 5.0 * k;
            let l = 2.4 * k;
            c.polyline(&[(cx - o, cy - o + l), (cx - o, cy - o), (cx - o + l, cy - o)], sw, col);
            c.polyline(&[(cx + o - l, cy - o), (cx + o, cy - o), (cx + o, cy - o + l)], sw, col);
            c.polyline(&[(cx - o, cy + o - l), (cx - o, cy + o), (cx - o + l, cy + o)], sw, col);
            c.polyline(&[(cx + o - l, cy + o), (cx + o, cy + o), (cx + o, cy + o - l)], sw, col);
            c.fill_round_rect(Rect::new(cx - 2.0 * k, cy - 2.0 * k, 4.0 * k, 4.0 * k), 0.9, col.with_alpha(0.75));
        }
        "Text-to-image" => {
            c.line(cx, cy - 5.2 * k, cx, cy + 5.2 * k, 1.35, col);
            c.line(cx - 5.2 * k, cy, cx + 5.2 * k, cy, 1.35, col);
            c.line(cx - 3.2 * k, cy - 3.2 * k, cx + 3.2 * k, cy + 3.2 * k, 1.1, col.with_alpha(0.65));
            c.line(cx + 3.2 * k, cy - 3.2 * k, cx - 3.2 * k, cy + 3.2 * k, 1.1, col.with_alpha(0.65));
            c.fill_circle(cx, cy, 1.8 * k, col);
        }
        "Video" => {
            c.stroke_round_rect(Rect::new(cx - 5.2 * k, cy - 4.2 * k, 10.4 * k, 8.4 * k), 1.6, 1.2, col);
            c.fill_triangle([(cx - 1.6 * k, cy - 2.4 * k), (cx - 1.6 * k, cy + 2.4 * k), (cx + 2.8 * k, cy)], col);
        }
        "Time series" => {
            c.polyline(&[(cx - 5.2 * k, cy + 3.0 * k), (cx - 2.2 * k, cy - 1.0 * k), (cx + 0.6 * k, cy + 1.2 * k), (cx + 4.8 * k, cy - 3.8 * k)], 1.45, col);
            c.fill_circle(cx + 4.8 * k, cy - 3.8 * k, 1.6 * k, col);
        }
        "RL trajectories" => {
            c.fill_circle(cx - 4.4 * k, cy + 2.2 * k, 1.7 * k, col);
            c.polyline(&[(cx - 3.0 * k, cy + 1.6 * k), (cx, cy - 2.2 * k), (cx + 4.4 * k, cy - 2.2 * k)], 1.3, col);
            c.polyline(&[(cx, cy - 2.2 * k), (cx + 4.0 * k, cy + 3.0 * k)], 1.15, col.with_alpha(0.55));
            c.fill_circle(cx + 4.4 * k, cy - 2.2 * k, 1.7 * k, col);
            c.fill_circle(cx + 4.0 * k, cy + 3.0 * k, 1.4 * k, col.with_alpha(0.55));
        }
        _ => {
            // Tabular 2x2 data grid.
            c.stroke_round_rect(Rect::new(cx - 5.0 * k, cy - 4.6 * k, 10.0 * k, 9.2 * k), 1.4, 1.2, col);
            c.line(cx - 5.0 * k, cy - 1.0 * k, cx + 5.0 * k, cy - 1.0 * k, 1.1, col);
            c.line(cx - 0.6 * k, cy - 4.6 * k, cx - 0.6 * k, cy + 4.6 * k, 1.1, col.with_alpha(0.7));
        }
    }
}

/// Split a dataset's schema columns string at top-level commas (preserving nested `(...)`, `[...]`, `{...}`).
fn split_schema_columns(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    for ch in raw.chars() {
        match ch {
            '(' | '[' | '{' => {
                depth += 1;
                cur.push(ch);
            }
            ')' | ']' | '}' => {
                depth = (depth - 1).max(0);
                cur.push(ch);
            }
            ',' if depth == 0 => {
                let s = cur.trim();
                if !s.is_empty() {
                    out.push(s.to_string());
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    let s = cur.trim();
    if !s.is_empty() {
        out.push(s.to_string());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_core::obj;

    #[test]
    fn a_dataset_is_read_in_a_sentence() {
        let load = |n: &str| finish(datasets::open_with(&crate::practice_data::path(n).unwrap(), datasets::SAMPLE_LIMIT, &|_, _| true).unwrap(), None);
        // Counted by hand from the files: the flowers are clean, the messy ones are not.
        let d = load("flowers.csv");
        assert_eq!((d.repeated, d.empty, d.constant.len()), (0, 0, 0));
        // The label is the kind of flower (three), not the whole-number count of its leaves.
        assert_eq!(d.labels.first().map(String::as_str), Some("flower"));
        assert!(d.reading().1 && d.reading().0.contains("\"flower\": 3 classes"), "{}", d.reading().0);
        assert_eq!(super::super::data3d_embed::label_column(&d.ds.rows).as_deref(), Some("flower"));
        let m = load("messy.csv");
        assert!(m.empty > 0 && m.repeated > 0 && !m.reading().1, "{} {}", m.empty, m.repeated);
        assert!(load("chat.jsonl").reading().0.contains("120"));
    }

    #[test]
    fn hub_ids() {
        assert_eq!(hub_id("allenai/ai2_arc").as_deref(), Some("allenai/ai2_arc"));
        assert_eq!(hub_id("hf:squad").as_deref(), Some("squad"));
        assert_eq!(hub_id("https://huggingface.co/datasets/openai/gsm8k/").as_deref(), Some("openai/gsm8k"));
        assert_eq!(hub_id("/Users/me/data.jsonl"), None);
        assert_eq!(hub_id("a/b/c"), None);
        assert_eq!(encode("a b/c"), "a%20b%2Fc");
    }

    #[test]
    fn finds_benchmark_questions() {
        let q = crate::bench::builtin_items()[0].question.clone();
        let rows = vec![obj! { "text" => format!("Some intro words. {q} And more after it.") }, obj! { "text" => "nothing to see here" }];
        let ds = Dataset { name: "t".into(), source: String::new(), format: "jsonl".into(), split: "train".into(), splits: Vec::new(), rows, total_rows: None, sampled: false, bytes: 0, declared: Vec::new(), notes: Vec::new() };
        let d = finish(ds, None);
        let c = contamination(&d, &Progress::default());
        assert_eq!(c.found.first().map(|f| f.1), Some(0));
        assert!(c.found.iter().all(|f| f.1 == 0));
    }

    #[test]
    fn hub_media_links() {
        assert!(matches!(media_of(&obj! { "src" => "https://x/y.jpg", "height" => 3i64, "width" => 4i64 }), Some(MediaKind::Image)));
        let audio = Json::Array(vec![obj! { "src" => "https://x/y.wav", "type" => "audio/wav" }]);
        assert!(matches!(media_of(&audio), Some(MediaKind::Audio)));
        assert!(media_of(&Json::Str("hello".into())).is_none());
    }

    #[test]
    fn datasets_export_csv_jsonl_parquet_arrow_and_notices() {
        let dir = std::env::temp_dir().join(format!("modeldive-ds-export-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let rows = vec![
            obj! { "id" => 1i64, "label" => "cat", "score" => 0.92f64, "text" => "hello, world" },
            obj! { "id" => 2i64, "label" => "dog", "score" => 0.41f64, "text" => "second row" },
            obj! { "id" => 3i64, "label" => "bird", "score" => 0.85f64, "text" => "third row" },
        ];
        let ds = Dataset { name: "sample".into(), source: String::new(), format: "jsonl".into(), split: "train".into(), splits: Vec::new(), rows, total_rows: Some(3), sampled: false, bytes: 0, declared: Vec::new(), notes: Vec::new() };
        let mut view = Datasets { data: Some(Arc::new(finish(ds, None))), matches: vec![0, 2], applied: Some("".into()), ..Default::default() };
        let mut ctx = Ctx::new(crate::settings::Settings::default(), Vec::new());

        // Export CSV via save_to (only filtered matches: rows 0 and 2) and verify Success notice + read-back.
        let csv_path = dir.join("out.csv");
        view.save_to(&mut ctx, &csv_path.display().to_string());
        assert_eq!(ctx.notice_kind.as_ref().map(|(k, _)| *k), Some(modeldive_ui::NoticeKind::Success));
        let back_csv = datasets::open(&csv_path, 100).expect("read exported csv");
        assert_eq!(back_csv.rows.len(), 2);
        assert_eq!(back_csv.rows[0].get("label").and_then(Json::as_str), Some("cat"));
        assert_eq!(back_csv.rows[0].get("text").and_then(Json::as_str), Some("hello, world"));
        assert_eq!(back_csv.rows[1].get("label").and_then(Json::as_str), Some("bird"));

        // Export JSONL and read back.
        let jsonl_path = dir.join("out.jsonl");
        view.save_to(&mut ctx, &jsonl_path.display().to_string());
        assert_eq!(ctx.notice_kind.as_ref().map(|(k, _)| *k), Some(modeldive_ui::NoticeKind::Success));
        let back_jsonl = datasets::open(&jsonl_path, 100).expect("read exported jsonl");
        assert_eq!(back_jsonl.rows.len(), 2);
        assert_eq!(back_jsonl.rows[1].get("id").and_then(Json::as_i64), Some(3));

        // Export Parquet and Arrow IPC and read both back cleanly via core::datasets::open.
        let parquet_path = dir.join("out.parquet");
        view.save_to(&mut ctx, &parquet_path.display().to_string());
        assert_eq!(ctx.notice_kind.as_ref().map(|(k, _)| *k), Some(modeldive_ui::NoticeKind::Success));
        let back_pq = datasets::open(&parquet_path, 100).expect("read exported parquet");
        assert_eq!(back_pq.rows.len(), 2);
        assert_eq!(back_pq.rows[0].get("label").and_then(Json::as_str), Some("cat"));
        assert_eq!(back_pq.rows[1].get("label").and_then(Json::as_str), Some("bird"));

        let arrow_path = dir.join("out.arrow");
        view.save_to(&mut ctx, &arrow_path.display().to_string());
        assert_eq!(ctx.notice_kind.as_ref().map(|(k, _)| *k), Some(modeldive_ui::NoticeKind::Success));
        let back_arrow = datasets::open(&arrow_path, 100).expect("read exported arrow");
        assert_eq!(back_arrow.rows.len(), 2);
        assert_eq!(back_arrow.rows[0].get("label").and_then(Json::as_str), Some("cat"));

        // Export WebDataset .tar shard and verify non-empty tar output.
        let tar_path = dir.join("out.tar");
        view.save_to(&mut ctx, &tar_path.display().to_string());
        assert_eq!(ctx.notice_kind.as_ref().map(|(k, _)| *k), Some(modeldive_ui::NoticeKind::Success));
        let shard0 = dir.join("out-000000.tar");
        let tar_bytes = std::fs::read(if shard0.exists() { &shard0 } else { &tar_path }).expect("read tar shard");
        assert!(tar_bytes.len() >= 1024);

        // Unwritable destination produces NoticeKind::Error (never silently ignored).
        let bad_path = dir.join("no-such-dir").join("fail.jsonl");
        view.save_to(&mut ctx, &bad_path.display().to_string());
        assert_eq!(ctx.notice_kind.as_ref().map(|(k, _)| *k), Some(modeldive_ui::NoticeKind::Error));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hub_media_preview_end_to_end_via_loopback_server() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        // Build a tiny valid 4×4 red PNG and a valid 0.1 s 440 Hz 16-bit PCM WAV.
        let mut c = modeldive_ui::Canvas::new(4, 4, 1.0);
        c.clear(modeldive_ui::Color::rgb(220, 40, 60));
        let png_bytes = modeldive_ui::png::encode(&c.px, 4, 4);

        let sr = 16000u32;
        let samples = 1600usize;
        let data_bytes = (samples * 2) as u32;
        let mut wav_bytes = Vec::with_capacity(44 + data_bytes as usize);
        wav_bytes.extend_from_slice(b"RIFF");
        wav_bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav_bytes.extend_from_slice(b"WAVEfmt ");
        wav_bytes.extend_from_slice(&16u32.to_le_bytes());
        wav_bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav_bytes.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav_bytes.extend_from_slice(&sr.to_le_bytes());
        wav_bytes.extend_from_slice(&(sr * 2).to_le_bytes());
        wav_bytes.extend_from_slice(&2u16.to_le_bytes());
        wav_bytes.extend_from_slice(&16u16.to_le_bytes());
        wav_bytes.extend_from_slice(b"data");
        wav_bytes.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..samples {
            let v = ((i as f32 * 440.0 * std::f32::consts::TAU / sr as f32).sin() * 20000.0) as i16;
            wav_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let base_srv = base.clone();
        let handle = std::thread::spawn(move || {
            for _ in 0..10 {
                let Ok((mut stream, _)) = listener.accept() else { break };
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let path = req.lines().next().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("/");
                let (status, ctype, body): (&str, &str, Vec<u8>) = if path.starts_with("/splits?dataset=acme%2Fmissing") {
                    ("404 Not Found", "application/json", br#"{"error":"Dataset not found"}"#.to_vec())
                } else if path.starts_with("/splits?") {
                    ("200 OK", "application/json", br#"{"splits":[{"config":"default","split":"train"},{"config":"default","split":"test"}]}"#.to_vec())
                } else if path.starts_with("/size?") {
                    ("200 OK", "application/json", br#"{"size":{"splits":[{"config":"default","split":"train","num_rows":2,"num_bytes_parquet_files":2048}]}}"#.to_vec())
                } else if path.starts_with("/rows?") {
                    let j = format!(
                        r#"{{"num_rows_total":2,"features":[{{"name":"image","type":{{"_type":"Image"}}}},{{"name":"audio","type":{{"_type":"Audio"}}}},{{"name":"caption","type":{{"dtype":"string"}}}}],"rows":[{{"row":{{"image":{{"src":"{base_srv}/assets/sample.png","width":4,"height":4}},"audio":[{{"src":"{base_srv}/assets/tone.wav","type":"audio/wav"}}],"caption":"red square cat"}}}},{{"row":{{"image":{{"src":"{base_srv}/assets/missing.png","width":4,"height":4}},"caption":"broken link"}}}}]}}"#
                    );
                    ("200 OK", "application/json", j.into_bytes())
                } else if path.starts_with("/search?") {
                    let j = r#"{"num_rows_total":1,"features":[{"name":"caption","type":{"dtype":"string"}}],"rows":[{"row":{"caption":"red square cat"}}]}"#.to_string();
                    ("200 OK", "application/json", j.into_bytes())
                } else if path == "/assets/sample.png" {
                    ("200 OK", "image/png", png_bytes.clone())
                } else if path == "/assets/tone.wav" {
                    ("200 OK", "audio/wav", wav_bytes.clone())
                } else {
                    ("404 Not Found", "text/plain", b"not found".to_vec())
                };
                let head = format!("HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(&body);
            }
        });

        let p = Progress::default();
        let loaded = hub_load_from(&base, "acme/media-demo", None, None, "", &p).expect("hub_load_from");
        assert_eq!(loaded.ds.rows.len(), 2);
        assert_eq!(loaded.ds.total_rows, Some(2));
        assert_eq!(loaded.ds.splits.len(), 2);
        assert_eq!(loaded.ds.bytes, 2048);

        // Image preview downloads and decodes the 4×4 PNG from the loopback server.
        let img_cell = loaded.ds.rows[0].get("image").unwrap();
        assert!(matches!(media_of(img_cell), Some(MediaKind::Image)));
        match load_media(img_cell, None, MediaKind::Image).expect("load image media") {
            Media::Image(w, h, px) => {
                assert_eq!((w, h), (4, 4));
                assert_eq!(px.len(), 16);
                let r = (px[0] >> 16) & 255;
                let g = (px[0] >> 8) & 255;
                let b = px[0] & 255;
                assert!(r > 200 && g < 60 && b < 80, "unexpected pixel ({r},{g},{b})");
            }
            _ => panic!("expected Media::Image"),
        }

        // Audio preview downloads and decodes the 440 Hz WAV into a waveform envelope.
        let aud_cell = loaded.ds.rows[0].get("audio").unwrap();
        assert!(matches!(media_of(aud_cell), Some(MediaKind::Audio)));
        match load_media(aud_cell, None, MediaKind::Audio).expect("load audio media") {
            Media::Wave(env, secs) => {
                assert!(!env.is_empty());
                assert!((secs - 0.1).abs() < 0.02, "unexpected duration {secs}");
                let peak = env.iter().map(|(_, hi)| *hi).fold(0.0f32, f32::max);
                assert!(peak > 0.3, "expected audible wave peak, got {peak}");
            }
            _ => panic!("expected Media::Wave"),
        }

        // HTTP 404 on broken media URL returns an error cleanly instead of trying to decode HTML.
        let missing_cell = loaded.ds.rows[1].get("image").unwrap();
        assert!(load_media(missing_cell, None, MediaKind::Image).is_err());

        // Hub search endpoint works end-to-end.
        let searched = hub_load_from(&base, "acme/media-demo", None, None, "cat", &p).expect("hub search");
        assert_eq!(searched.ds.rows.len(), 1);
        assert_eq!(searched.ds.rows[0].get("caption").and_then(Json::as_str), Some("red square cat"));

        // Missing Hub dataset surfaces a clear error with HTTP 404 detail.
        let err = hub_load_from(&base, "acme/missing", None, None, "", &p).err().expect("expected 404");
        assert!(err.contains("404") && err.contains("Dataset not found"), "got: {err}");

        let _ = handle.join();
    }

    #[test]
    fn demo_dataset_csv_and_hub_id_parse_cleanly() {
        assert_eq!(hub_id("hf://datasets/openai/gsm8k").as_deref(), Some("openai/gsm8k"));
        assert_eq!(hub_id("hf://stanfordnlp/imdb").as_deref(), Some("stanfordnlp/imdb"));
        assert_eq!(hub_id("https://huggingface.co/datasets/scikit-learn/iris").as_deref(), Some("scikit-learn/iris"));

        let dir = std::env::temp_dir().join(format!("modeldive-demo-ds-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let csv_path = dir.join("demo_models_dataset.csv");
        std::fs::write(&csv_path, DEMO_DATASET_CSV).unwrap();
        let ds = datasets::open(&csv_path, 100).expect("open demo_models_dataset.csv");
        assert_eq!(ds.rows.len(), 40, "expected exactly 40 demo rows");
        for col in ["model", "family", "params_m", "context_k", "mmlu", "tok_per_sec", "license", "prompt"] {
            assert!(ds.rows[0].get(col).is_some(), "missing column {col}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
