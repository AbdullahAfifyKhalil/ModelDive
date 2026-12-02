//! Benchmarks for image models: zero-shot classification for CLIP / SigLIP (CIFAR-10 with
//! OpenAI's 18 prompts, Imagenette with the 7-prompt ImageNet set), top-1 for ImageNet-1k
//! classifiers (Imagenette, whose ten classes map to ImageNet ids) and speed (pictures and texts
//! per second). Rows come from the Hugging Face datasets-server; the pictures are fetched from
//! the links in the rows. When the server cannot be reached, a tiny generated sample is used and
//! the run is labelled "not a real score".

use std::sync::Arc;

use modeldive_core::Json;
use modeldive_engine::clip::{Clip, CIFAR_TEMPLATES, TEMPLATES};
use modeldive_engine::image::Image;
use modeldive_engine::vit::{Focus, Vit};

use crate::bench::{fetch_rows, now_string, Metric, Run, Sample};
use crate::jobs::Progress;
use crate::lang::{tr, trf};

/// Suites for two-tower models.
pub const CLIP_SUITES: &[&str] = &["CIFAR-10 zero-shot", "Imagenette zero-shot", "image speed"];
/// Suites for image classifiers.
pub const VIT_SUITES: &[&str] = &["Imagenette top-1", "image speed"];

pub const CIFAR: [&str; 10] = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"];
/// Imagenette's classes, in its label order, with their ImageNet-1k ids.
pub const IMAGENETTE: [(&str, usize); 10] = [("tench", 0), ("English springer", 217), ("cassette player", 482), ("chain saw", 491), ("church", 497), ("French horn", 566), ("garbage truck", 569), ("gas pump", 571), ("golf ball", 574), ("parachute", 701)];
const IMAGENETTE_ROWS: usize = 9469;

/// What a suite reads: dataset, config, split, picture column.
fn source(suite: &str) -> (&'static str, &'static str, &'static str, &'static str) {
    if suite.starts_with("CIFAR") {
        ("uoft-cs/cifar10", "plain_text", "test", "img")
    } else {
        ("johnowhitaker/imagenette2-320", "default", "train", "image")
    }
}

fn label_names(suite: &str) -> Vec<String> {
    if suite.starts_with("CIFAR") {
        CIFAR.iter().map(|s| s.to_string()).collect()
    } else {
        IMAGENETTE.iter().map(|s| s.0.to_string()).collect()
    }
}

/// Labelled pictures: from the server, or the generated fallback (`real` false).
struct Labelled {
    items: Vec<(Image, usize)>,
    real: bool,
    note: String,
}

/// A few rows at a time from spread-out offsets (Imagenette's rows are sorted by class).
fn rows_spread(suite: &str, n: usize, p: &Progress) -> Result<Vec<Json>, String> {
    let (dataset, config, split, _) = source(suite);
    if suite.starts_with("CIFAR") {
        return fetch_rows(dataset, config, split, n, p);
    }
    let chunks = n.div_ceil(5).max(1);
    let mut out = Vec::new();
    for c in 0..chunks {
        let offset = c * IMAGENETTE_ROWS / chunks;
        let url = format!("https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}&split={split}&offset={offset}&length=5");
        let mut got = None;
        for attempt in 0..4 {
            if p.cancelled() {
                return Err("stopped".into());
            }
            p.set(c as f32 / chunks as f32, trf("Fetching {} rows {}–{}", &[&dataset, &offset, &(offset + 5)]));
            if let Ok((200, body)) = crate::net::send(&crate::net::Request::get(&url).timeout(60)) {
                got = Json::parse(&body).ok();
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1000 * (attempt + 1)));
        }
        // A page the server keeps refusing is skipped; the run says how many rows it got.
        let Some(j) = got else { continue };
        out.extend(j.get("rows").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|r| r.get("row").cloned()));
    }
    out.truncate(n);
    if out.is_empty() {
        return Err(trf("The datasets server did not answer for {}", &[&dataset]));
    }
    Ok(out)
}

pub(crate) fn picture(url: &str, dir: &std::path::Path, i: usize) -> Option<Image> {
    let file = dir.join(format!("p{i}.img"));
    for attempt in 0..3 {
        if let Ok(200) = crate::net::download(&crate::net::Request::get(url).timeout(60), &file) {
            let img = modeldive_engine::image::open(&file).ok();
            let _ = std::fs::remove_file(&file);
            return img;
        }
        std::thread::sleep(std::time::Duration::from_millis(800 * (attempt + 1)));
    }
    None
}

/// Generated stand-ins (a flat sky over a flat ground, colours from the label) so the suite
/// still runs offline; the score means nothing.
fn generated(labels: usize, n: usize) -> Vec<(Image, usize)> {
    (0..n.clamp(4, 20))
        .map(|i| {
            let label = i % labels.max(1);
            let side = 64;
            let hue = label as f32 / labels.max(1) as f32;
            let mut rgb = Vec::with_capacity(side * side * 3);
            for y in 0..side {
                for _ in 0..side {
                    let top = y < side / 2;
                    let (r, g, b) = if top { (120.0 + 100.0 * hue, 170.0, 230.0 - 80.0 * hue) } else { (90.0 + 120.0 * (1.0 - hue), 140.0 * hue + 60.0, 70.0) };
                    rgb.extend([r, g, b]);
                }
            }
            (Image { width: side, height: side, rgb }, label)
        })
        .collect()
}

fn labelled(suite: &str, n: usize, p: &Progress) -> Result<Labelled, String> {
    let names = label_names(suite);
    let (dataset, config, split, column) = source(suite);
    let fallback = |why: String| Labelled { items: generated(names.len(), n), real: false, note: trf("not a real score: generated pictures ({})", &[&why]) };
    let rows = match rows_spread(suite, n, p) {
        Ok(r) if !r.is_empty() => r,
        Ok(_) => return Ok(fallback(tr("no rows"))),
        Err(e) if e == "stopped" => return Err(e),
        Err(e) => return Ok(fallback(e.chars().take(80).collect())),
    };
    let dir = crate::settings::dir().join("tmp").join(format!("bench-img-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let mut items = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        if p.cancelled() {
            let _ = std::fs::remove_dir_all(&dir);
            return Err("stopped".into());
        }
        p.set(i as f32 / rows.len().max(1) as f32, trf("Fetching picture {} of {}", &[&(i + 1), &rows.len()]));
        let label = r.get("label").and_then(Json::as_i64).unwrap_or(-1);
        let Some(url) = r.at(&[column, "src"]).and_then(Json::as_str) else { continue };
        if label < 0 || label as usize >= names.len() {
            continue;
        }
        if let Some(img) = picture(url, &dir, i) {
            items.push((img, label as usize));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    if items.is_empty() {
        return Ok(fallback(tr("no picture could be fetched")));
    }
    Ok(Labelled { items, real: true, note: format!("{dataset}/{config}/{split} n={}", rows.len()) })
}

fn name_of(folder: &std::path::Path) -> String {
    folder.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

pub fn accuracy(right: usize, total: usize) -> Metric {
    let t = total.max(1) as f64;
    let a = right as f64 / t;
    Metric::new("accuracy", a * 100.0, Some((a * (1.0 - a) / t).sqrt() * 100.0), "%")
}

/// Zero-shot classification and speed for a CLIP / SigLIP model.
pub fn run_clip(clip: &Arc<Clip>, suite: &str, n: usize, p: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    let started = std::time::Instant::now();
    let model = name_of(&clip.folder);
    let finish = |metrics, samples, config| Run { suite: suite.into(), task: "zero-shot image classification".into(), model: model.clone(), when: now_string(), config, metrics, samples, seconds: started.elapsed().as_secs_f64() };
    if suite == "image speed" {
        let img = Image { width: 320, height: 240, rgb: (0..320 * 240 * 3).map(|i| (i % 251) as f32).collect() };
        let texts = ["a photo of a cat", "a diagram of a transformer", "a red car parked on a quiet street at night"];
        let (mut ni, mut nt) = (0usize, 0usize);
        let t0 = std::time::Instant::now();
        while t0.elapsed().as_secs_f64() < 2.0 && ni < n.max(5) {
            if p.cancelled() {
                return Err("stopped".into());
            }
            clip.image_embeds(&img).map_err(|e| e.to_string())?;
            ni += 1;
        }
        let si = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        while t1.elapsed().as_secs_f64() < 2.0 && nt < n.max(5) * 10 {
            if p.cancelled() {
                return Err("stopped".into());
            }
            clip.text_embeds(texts[nt % 3]).map_err(|e| e.to_string())?;
            nt += 1;
        }
        let st = t1.elapsed().as_secs_f64();
        return Ok(finish(vec![Metric::new("images/s", ni as f64 / si, None, "/s"), Metric::new("texts/s", nt as f64 / st, None, "/s")], Vec::new(), format!("threads={}", modeldive_engine::pool::size())));
    }
    if !CLIP_SUITES.contains(&suite) {
        return Err(trf("Unknown image benchmark {}", &[&suite]));
    }
    let names = label_names(suite);
    let templates: &[&str] = if suite.starts_with("CIFAR") { &CIFAR_TEMPLATES } else { &TEMPLATES };
    p.set(0.0, tr("Embedding the label prompts"));
    let mut classes = Vec::new();
    for l in &names {
        classes.push(clip.label_embedding(l, templates).map_err(|e| e.to_string())?);
    }
    let data = labelled(suite, n, p)?;
    let mut samples = Vec::new();
    let mut right = 0;
    for (i, (img, label)) in data.items.iter().enumerate() {
        if p.cancelled() {
            return Err("stopped".into());
        }
        p.set(i as f32 / data.items.len().max(1) as f32, trf("Classifying picture {} of {}", &[&(i + 1), &data.items.len()]));
        let e = modeldive_engine::clip::normalized(&clip.image_embeds(img).map_err(|e| e.to_string())?);
        let scores: Vec<f32> = classes.iter().map(|c| modeldive_engine::clip::dot(&e, c)).collect();
        let probs = clip.probabilities(&scores.iter().map(|s| s * clip.logit_scale.exp() + clip.logit_bias.unwrap_or(0.0)).collect::<Vec<_>>());
        let best = scores.iter().enumerate().fold((0, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0;
        right += (best == *label) as usize;
        let s = Sample { prompt: format!("#{i}"), expected: names[*label].clone(), got: names[best].clone(), correct: best == *label, score: probs[best] as f64 };
        each(&s);
        samples.push(s);
    }
    let config = format!("{}; {} prompts{}", data.note, templates.len(), if data.real { "" } else { "; NOT A REAL SCORE" });
    Ok(finish(vec![accuracy(right, samples.len())], samples, config))
}

/// Top-1 accuracy of an ImageNet-1k classifier on Imagenette, and speed.
pub fn run_vit(vit: &Arc<Vit>, suite: &str, n: usize, p: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    let started = std::time::Instant::now();
    let model = name_of(&vit.folder);
    let finish = |metrics, samples, config| Run { suite: suite.into(), task: "image classification".into(), model: model.clone(), when: now_string(), config, metrics, samples, seconds: started.elapsed().as_secs_f64() };
    if suite == "image speed" {
        let img = Image { width: 320, height: 240, rgb: (0..320 * 240 * 3).map(|i| (i % 251) as f32).collect() };
        let mut count = 0usize;
        let t0 = std::time::Instant::now();
        while t0.elapsed().as_secs_f64() < 2.0 && count < n.max(5) {
            if p.cancelled() {
                return Err("stopped".into());
            }
            vit.classify(&img, Focus::Class, |_| {}).map_err(|e| e.to_string())?;
            count += 1;
        }
        return Ok(finish(vec![Metric::new("images/s", count as f64 / t0.elapsed().as_secs_f64(), None, "/s")], Vec::new(), format!("threads={}", modeldive_engine::pool::size())));
    }
    if suite != "Imagenette top-1" {
        return Err(trf("Unknown image benchmark {}", &[&suite]));
    }
    if vit.labels.len() != 1000 {
        return Err(trf("Imagenette top-1 needs an ImageNet-1k classifier (1000 labels); this model has {}", &[&vit.labels.len()]));
    }
    let data = labelled(suite, n, p)?;
    let mut samples = Vec::new();
    let mut right = 0;
    for (i, (img, label)) in data.items.iter().enumerate() {
        if p.cancelled() {
            return Err("stopped".into());
        }
        p.set(i as f32 / data.items.len().max(1) as f32, trf("Classifying picture {} of {}", &[&(i + 1), &data.items.len()]));
        let (_, out) = vit.classify(img, Focus::Class, |_| {}).map_err(|e| e.to_string())?;
        let top = out.top(&vit.labels, 1);
        let (best, got, prob) = top.first().cloned().unwrap_or((usize::MAX, String::new(), 0.0));
        let want = IMAGENETTE[*label].1;
        right += (best == want) as usize;
        let s = Sample { prompt: format!("#{i}"), expected: IMAGENETTE[*label].0.to_string(), got, correct: best == want, score: prob as f64 };
        each(&s);
        samples.push(s);
    }
    let config = format!("{}; top-1 of 1000 ImageNet classes{}", data.note, if data.real { "" } else { "; NOT A REAL SCORE" });
    Ok(finish(vec![accuracy(right, samples.len())], samples, config))
}
