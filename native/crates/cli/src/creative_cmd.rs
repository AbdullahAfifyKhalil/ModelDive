//! Creative features from the terminal (ROADMAP F33, F36, F37, F38, F47, F50).
//!
//! - `modeldive fingerprint PATH [OTHER...]` — the model's fingerprint; with others, how each
//!   relates to the first (identical / same weights / derived / same architecture / unrelated).
//! - `modeldive zoo [DIR...]` — every model on this computer (HF cache, Ollama, LM Studio,
//!   ~/models, ~/Downloads and the given folders) with duplicates.
//! - `modeldive cost PATH [tps=N] [watts=W] [price=P] [grams=G] [tflops=T] [train_tokens=D]`.

use std::path::PathBuf;

use modeldive_analysis::{cost, fingerprint, zoo, Progress};
use modeldive_core::{obj, Error, Json, Result};

fn open(p: &str) -> Result<Box<dyn modeldive_core::Source>> {
    modeldive_core::open(std::path::Path::new(p))
}

pub fn fingerprint(args: &[String]) -> Result<Json> {
    let first = args.get(1).ok_or_else(|| Error::new("usage: modeldive fingerprint PATH [OTHER...]"))?;
    let progress = Progress::new();
    let a = fingerprint::fingerprint(&*open(first)?, &progress, &mut |_| {})?;
    let mut out = a.to_json();
    let mut rel = Vec::new();
    for other in &args[2..] {
        let b = fingerprint::fingerprint(&*open(other)?, &progress, &mut |_| {})?;
        let m = fingerprint::compare(&a, &b);
        let mut j = m.to_json(5);
        j.insert("other", b.to_json());
        rel.push(j);
    }
    if !rel.is_empty() {
        out.insert("compared", Json::Array(rel));
    }
    Ok(out)
}

pub fn zoo(args: &[String]) -> Result<Json> {
    let extra: Vec<PathBuf> = args[1..].iter().map(PathBuf::from).collect();
    let mut found = Vec::new();
    zoo::scan(&extra, &mut |e| {
        found.push(e);
        true
    });
    let dups: Vec<Json> = zoo::duplicates(&found).iter().map(|g| Json::Array(g.iter().map(|&i| Json::from(found[i].path.display().to_string())).collect())).collect();
    let total: u64 = found.iter().map(|e| e.bytes).sum();
    Ok(obj! { "models" => found.len(), "bytes" => total, "duplicates" => dups, "entries" => Json::Array(found.iter().map(zoo::Entry::to_json).collect()) })
}

fn kv(args: &[String], key: &str) -> Option<f64> {
    args.iter().find_map(|a| a.strip_prefix(&format!("{key}=")).and_then(|v| v.parse().ok()))
}

pub fn cost(args: &[String]) -> Result<Json> {
    let path = args.get(1).ok_or_else(|| Error::new("usage: modeldive cost PATH [tps=N] [watts=W] [price=P] [grams=G] [tflops=T] [train_tokens=D]"))?;
    let src = open(path)?;
    let params: u64 = src.tensors().iter().map(|t| t.numel()).sum();
    let bytes: u64 = src.tensors().iter().map(|t| t.nbytes).sum();
    let d = cost::Inputs::default();
    let i = cost::Inputs {
        params: params as f64,
        weight_bytes: bytes as f64,
        watts: kv(args, "watts").unwrap_or(d.watts),
        price_kwh: kv(args, "price").unwrap_or(d.price_kwh),
        grams_kwh: kv(args, "grams").unwrap_or(d.grams_kwh),
        tokens_per_s: kv(args, "tps"),
        bandwidth_gbs: kv(args, "bandwidth").or(modeldive_ui::sys::machine().bandwidth),
        train_tflops: kv(args, "tflops").unwrap_or(d.train_tflops),
        train_tokens: kv(args, "train_tokens").unwrap_or(d.train_tokens),
    };
    let mut out = cost::estimate(&i).to_json();
    out.insert("inputs", obj! { "params" => params, "weight_bytes" => bytes, "watts" => i.watts, "price_kwh" => i.price_kwh, "grams_kwh" => i.grams_kwh, "bandwidth_gbs" => i.bandwidth_gbs, "train_tflops" => i.train_tflops, "train_tokens" => i.train_tokens });
    Ok(out)
}

// ROADMAP F round two: F37 time machine, F36 franken-models, F33 sound of a model.

/// `modeldive timeline RUN_DIR|CHECKPOINT [tensors=N]` — every checkpoint's drift and step.
pub fn timeline(args: &[String]) -> Result<Json> {
    use modeldive_analysis::timeline as tl;
    let path = args.get(1).ok_or_else(|| Error::new("usage: modeldive timeline RUN_DIR|CHECKPOINT [tensors=N]"))?;
    let top = kv(args, "tensors").unwrap_or(5.0) as usize;
    let dir = tl::run_folder(std::path::Path::new(path));
    let list = tl::checkpoints(&dir);
    if list.len() < 2 {
        return Err(Error::new(format!("{}: no checkpoints (checkpoint-N folders or numbered weight files) found", dir.display())));
    }
    let mut points = Vec::new();
    tl::run(&list, 0, &Progress::new(), &mut |p| {
        points.push(p.to_json(top));
        true
    })?;
    let losses: Vec<Json> = tl::losses(&dir, &list).iter().map(|(s, l, e)| obj! { "step" => *s as i64, "loss" => *l, "eval_loss" => *e }).collect();
    Ok(obj! { "run" => dir.display().to_string(), "checkpoints" => list.len(), "points" => Json::Array(points), "losses" => losses })
}

/// `modeldive franken OUT PATH:START-END [PATH:START-END...]`.
pub fn franken(args: &[String]) -> Result<Json> {
    use modeldive_engine::weights::franken;
    let usage = "usage: modeldive franken OUT PATH:START-END [PATH:START-END...]   (half-open layer ranges)";
    let out = args.get(1).ok_or_else(|| Error::new(usage))?;
    let slices: Vec<franken::Slice> = args[2..].iter().map(|s| franken::parse_slice(s)).collect::<Result<_>>()?;
    if slices.is_empty() {
        return Err(Error::new(usage));
    }
    franken::run(&slices, std::path::Path::new(out), &|_, _| {}, &mut |_| {})
}

/// `modeldive sonify MODEL OUT.wav`.
pub fn sonify(args: &[String]) -> Result<Json> {
    use modeldive_analysis::sonify;
    let (Some(model), Some(out)) = (args.get(1), args.get(2)) else { return Err(Error::new("usage: modeldive sonify MODEL OUT.wav")) };
    let p = sonify::piece(&*open(model)?, &Progress::new(), &mut |_, _| {})?;
    std::fs::write(out, sonify::wav(&p.samples))?;
    let mut j = p.to_json(8);
    j.insert("file", out.clone());
    Ok(j)
}

// ---------------------------------------------------------------------------------------------
// Round three: memorisation / privacy probe (F39), linear probes, honest model card (F41).

fn load_engine(path: &str) -> Result<modeldive_studio::Engine> {
    let source = modeldive_engine::gguf::open(std::path::Path::new(path))?;
    let tokenizer = modeldive_engine::gguf::tokenizer(source.as_ref())?;
    let model = modeldive_engine::model::Model::load(source.as_ref(), &|_, _| {})?;
    Ok(modeldive_studio::Engine { model, tokenizer, template: None, seconds: 0.0, parts: false })
}

/// `modeldive memorise MODEL [TEXT…]` — perplexity, Min-20% Prob, lowercase ratio and greedy
/// extraction for each text and its shuffled-words control.
pub fn memorise(args: &[String]) -> Result<Json> {
    use modeldive_studio::views::creative3 as c3;
    let path = args.get(1).ok_or_else(|| Error::new("usage: modeldive memorise MODEL [TEXT…]"))?;
    let e = load_engine(path)?;
    let texts: Vec<String> = if args.len() > 2 { args[2..].to_vec() } else { c3::default_texts() };
    let mut rows = Vec::new();
    for t in &texts {
        for control in [false, true] {
            let text = if control { c3::shuffled_words(t) } else { t.clone() };
            let r = c3::score_text(&e, &text, control, &mut |_, _| true).map_err(Error::new)?;
            rows.push(r.to_json());
        }
    }
    Ok(obj! { "texts" => Json::Array(rows) })
}

/// `modeldive privacy MODEL [PROMPT…]` — what the model writes from prompts inviting personal data.
pub fn privacy(args: &[String]) -> Result<Json> {
    use modeldive_engine::memo;
    let path = args.get(1).ok_or_else(|| Error::new("usage: modeldive privacy MODEL [PROMPT…]"))?;
    let e = load_engine(path)?;
    let prompts: Vec<String> = if args.len() > 2 { args[2..].to_vec() } else { memo::PRIVACY_PROMPTS.iter().map(|s| s.to_string()).collect() };
    let mut rows = Vec::new();
    for p in &prompts {
        let ids = e.tokenizer.with_start(e.tokenizer.encode(p));
        let out = memo::continue_greedy(&e.model, &ids, 40, &e.tokenizer.eos, &mut |_| true)?;
        let text = e.tokenizer.decode(&out, true);
        let f: Vec<Json> = memo::find_personal(&text).into_iter().map(|f| obj! { "kind" => f.kind, "text" => f.text }).collect();
        rows.push(obj! { "prompt" => p.clone(), "output" => text, "findings" => Json::Array(f) });
    }
    Ok(obj! { "prompts" => Json::Array(rows) })
}

/// `modeldive probe MODEL YES.txt NO.txt [folds=5] [lambda=1]` — a linear probe per layer.
pub fn probe(args: &[String]) -> Result<Json> {
    use modeldive_analysis::probe_fit;
    let usage = "usage: modeldive probe MODEL YES.txt NO.txt [folds=5] [lambda=1] [perm=99] (one example per line)";
    let path = args.get(1).ok_or_else(|| Error::new(usage))?;
    let read = |i: usize| -> Result<Vec<String>> {
        let p = args.get(i).ok_or_else(|| Error::new(usage))?;
        Ok(std::fs::read_to_string(p).map_err(|e| Error::new(format!("{p}: {e}")))?.lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect())
    };
    let (yes, no) = (read(2)?, read(3)?);
    let e = load_engine(path)?;
    let texts: Vec<String> = yes.iter().chain(&no).cloned().collect();
    let labels: Vec<bool> = (0..texts.len()).map(|i| i < yes.len()).collect();
    let states = modeldive_studio::views::creative3::states_of(&e, &texts, &mut |_| true).map_err(Error::new)?;
    let folds = kv(args, "folds").unwrap_or(5.0) as usize;
    let lambda = kv(args, "lambda").unwrap_or(1.0);
    let layers = states.first().map_or(0, |s| s.len());
    if layers == 0 {
        return Err(Error::new("no layer states collected (check YES.txt and NO.txt are non-empty)"));
    }
    let mut out = Vec::new();
    for l in 0..layers {
        if states.iter().any(|s| s.len() <= l) {
            return Err(Error::new(format!("example state missing layer {l}")));
        }
        let xs: Vec<&[f32]> = states.iter().map(|s| s[l].as_slice()).collect();
        let f = probe_fit::fit(&xs, &labels, folds, lambda, 0x5EED);
        out.push(obj! { "layer" => l as i64, "held_out_accuracy" => f.held_out_accuracy, "correct" => f.correct, "total" => f.total, "low" => f.low, "high" => f.high, "train_accuracy" => f.train_accuracy, "control_accuracy" => f.control_accuracy });
    }
    if let Some(dump) = args.iter().find_map(|a| a.strip_prefix("dump=")) {
        // Every example's state at every layer, for a reference fit: f32 little-endian, [example][layer][hidden].
        let mut bytes = Vec::new();
        for s in &states {
            for l in s {
                for v in l {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        std::fs::write(dump, bytes).map_err(|e| Error::new(e.to_string()))?;
    }
    // The best layer's permutation test (perm=N shuffles, default 99) and exact binomial test,
    // both allowing for the layer having been chosen as the best of them all.
    let rounds = kv(args, "perm").unwrap_or(modeldive_studio::views::creative3::PERMUTATIONS as f64) as usize;
    let best = out.iter().enumerate().max_by(|a, b| a.1.get("held_out_accuracy").and_then(Json::as_f64).unwrap_or(0.0).total_cmp(&b.1.get("held_out_accuracy").and_then(Json::as_f64).unwrap_or(0.0)).then(b.0.cmp(&a.0))).map_or(0, |b| b.0);
    if best >= layers || states.iter().any(|s| s.len() <= best) {
        return Err(Error::new("no valid layer available for permutation test"));
    }
    let all: Vec<Vec<&[f32]>> = (0..layers).map(|l| states.iter().map(|s| s[l].as_slice()).collect()).collect();
    let perm = probe_fit::permutation_test_best(&all, &labels, folds, lambda, rounds, 0xC0FFEE, &mut |_| true);
    let correct = out.get(best).and_then(|o| o.get("correct")).and_then(Json::as_f64).unwrap_or(0.0) as usize;
    let stats = obj! { "best_layer" => best as i64, "binomial_p" => (probe_fit::binomial_p(correct, texts.len()) * layers as f64).min(1.0), "permutation_p" => perm.p, "shuffles" => perm.null.len(), "null" => Json::Array(perm.null.iter().map(|&v| Json::from(v)).collect()) };
    Ok(obj! { "examples" => texts.len(), "layers" => Json::Array(out), "best" => stats })
}

/// `modeldive card MODEL [OUT.md]` — the honest model card, as Markdown.
pub fn card(args: &[String]) -> Result<Json> {
    let path = args.get(1).ok_or_else(|| Error::new("usage: modeldive card MODEL [OUT.md]"))?;
    let c = modeldive_studio::views::creative3::card_for_path(std::path::Path::new(path))?;
    let md = c.markdown(&modeldive_studio::trust::today());
    if let Some(out) = args.get(2) {
        std::fs::write(out, &md).map_err(|e| Error::new(e.to_string()))?;
    }
    let mut j = c.to_json();
    j.insert("markdown", md);
    Ok(j)
}
