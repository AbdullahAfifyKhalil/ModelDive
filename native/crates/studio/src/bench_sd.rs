//! Benchmarks for image generation (Stable Diffusion pipelines): speed (seconds per step, first
//! and steady, and seconds per picture at 256, 384 and 512 px) and CLIP score (how well each
//! picture matches its prompt, by a companion CLIP model the user picks, run with our own CLIP
//! runner). Prompts come from PartiPrompts through the Hugging Face datasets-server when it
//! answers, otherwise from a bundled set of 20 original prompts; the run says which.
//!
//! CLIP score here is torchmetrics' definition: 100 · max(cos(image, text), 0), averaged. FID is
//! not offered: it compares Inception-v3 feature statistics of thousands of generated pictures
//! with a reference set, which a local run of a few dozen pictures cannot estimate.

use std::sync::Arc;

use modeldive_core::Json;
use modeldive_engine::image::Image;
use modeldive_engine::sd_pipe::{Pipeline, Preview, Request};
use modeldive_engine::sd_sched::Kind;

use crate::bench::{now_string, Metric, Run, Sample};
use crate::jobs::Progress;
use crate::lang::{tr, trf};

pub const SUITES: &[&str] = &["diffusion speed", "CLIP score"];

/// Original prompts for when PartiPrompts cannot be fetched (written for ModelDive).
pub const PROMPTS: [&str; 20] = [
    "a red bicycle leaning against a stone wall",
    "a bowl of oranges on a wooden table, morning light",
    "a lighthouse on a cliff at sunset, oil painting",
    "a small cabin in a snowy forest at night",
    "a cat sleeping on a pile of books",
    "a city street in the rain with neon signs",
    "a sailboat on a calm blue lake",
    "a cup of coffee next to an open notebook",
    "a field of sunflowers under a cloudy sky",
    "a robot watering plants in a greenhouse",
    "an old steam train crossing a bridge",
    "a watercolor painting of a fox in autumn leaves",
    "a desert road with mountains in the distance",
    "a plate of pancakes with strawberries",
    "a hot air balloon over green hills",
    "a wooden rowing boat on a river bank",
    "a pencil sketch of an owl on a branch",
    "a bright yellow taxi in front of a brick building",
    "a mug of tea on a windowsill with rain outside",
    "a castle on a hill surrounded by fog",
];

/// What a run is set to (kept in its config line, so runs compare across settings).
#[derive(Clone, Debug)]
pub struct Settings {
    pub steps: usize,
    pub guidance: f32,
    pub size: usize,
    pub sampler: Kind,
    pub clip: String,
    pub loras: Vec<(String, f32)>,
}

impl Settings {
    fn line(&self) -> String {
        let lora = if self.loras.is_empty() {
            "none".to_string()
        } else {
            self.loras.iter().map(|(f, s)| format!("{}@{s:.2}", std::path::Path::new(f).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default())).collect::<Vec<_>>().join("+")
        };
        format!("sampler={} steps={} guidance={:.1} size={} lora={lora}", self.sampler.label(), self.steps, self.guidance, self.size)
    }
}

/// PartiPrompts rows (retried), or the bundled prompts; the label says which.
fn prompts(n: usize, p: &Progress) -> (Vec<String>, String, bool) {
    for attempt in 0..3 {
        if p.cancelled() {
            break;
        }
        p.set(0.0, tr("Fetching PartiPrompts"));
        if let Ok(rows) = crate::bench::fetch_rows("nateraw/parti-prompts", "default", "train", n, p) {
            let got: Vec<String> = rows.iter().filter_map(|r| r.get("Prompt").and_then(Json::as_str).map(String::from)).filter(|s| !s.trim().is_empty()).collect();
            if !got.is_empty() {
                return (got, format!("nateraw/parti-prompts/default/train n={n}"), true);
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(800 * (attempt + 1)));
    }
    (PROMPTS.iter().cycle().take(n.min(PROMPTS.len())).map(|s| s.to_string()).collect(), "bundled ModelDive prompts (PartiPrompts unreachable)".into(), false)
}

/// Whether `bytes` more fit in free memory (unknown counts as yes).
fn memory_ok(bytes: u64) -> bool {
    modeldive_ui::sys::memory_available().is_none_or(|free| free > bytes)
}

fn request(s: &Settings, prompt: &str, size: usize, steps: usize, seed: u64) -> Request {
    Request { prompt: prompt.into(), negative: String::new(), steps, guidance: s.guidance, width: size, height: size, seed, scheduler: Some(s.sampler), karras: (s.sampler == Kind::DpmPP2M).then_some(true), preview: Preview::None, tile: Some(64), ..Request::default() }
}

/// Run a suite on the pipeline; `each` sees every picture's row as it is scored.
pub fn run(pipe: &Arc<Pipeline>, suite: &str, n: usize, s: &Settings, p: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    let started = std::time::Instant::now();
    let model = pipe.folder.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let finish = |metrics, samples, config| Run { suite: suite.into(), task: "image generation".into(), model: model.clone(), when: now_string(), config, metrics, samples, seconds: started.elapsed().as_secs_f64() };
    let step = pipe.size_step();
    match suite {
        "diffusion speed" => {
            let steps = s.steps.clamp(2, 50);
            let mut metrics = Vec::new();
            let sizes: Vec<usize> = [256usize, 384, 512].into_iter().map(|z| (z / step).max(1) * step).filter(|&z| z <= pipe.native_size().max(512)).collect();
            for (k, &size) in sizes.iter().enumerate() {
                if !memory_ok(pipe.work_bytes(size, size, Some(64)) as u64) {
                    metrics.push(Metric::new(&format!("s/image {size}"), f64::NAN, None, "s"));
                    continue;
                }
                p.set(k as f32 / sizes.len() as f32, trf("Timing {} px pictures", &[&size]));
                let mut times: Vec<f32> = Vec::new();
                let t0 = std::time::Instant::now();
                let out = pipe
                    .generate(
                        &request(s, PROMPTS[0], size, steps, 42),
                        &mut |st| {
                            times.push(st.seconds);
                            if p.cancelled() {
                                times.clear();
                            }
                        },
                        &mut |_, _| {},
                    )
                    .map_err(|e| e.to_string())?;
                if p.cancelled() {
                    return Err("stopped".into());
                }
                let total = t0.elapsed().as_secs_f64();
                let first = times.first().copied().unwrap_or(0.0) as f64;
                let rest: Vec<f64> = times.iter().skip(1).map(|&t| t as f64).collect();
                let steady = if rest.is_empty() { first } else { rest.iter().sum::<f64>() / rest.len() as f64 };
                let sd = if rest.len() > 1 { (rest.iter().map(|t| (t - steady).powi(2)).sum::<f64>() / (rest.len() - 1) as f64).sqrt() } else { 0.0 };
                metrics.push(Metric::new(&format!("s/step first {size}"), first, None, "s"));
                metrics.push(Metric::new(&format!("s/step steady {size}"), steady, Some(sd), "s"));
                metrics.push(Metric::new(&format!("s/image {size}"), total, None, "s"));
                let _ = out;
            }
            Ok(finish(metrics, Vec::new(), format!("{}; threads={}", s.line(), modeldive_engine::pool::size())))
        }
        "CLIP score" => {
            if s.clip.trim().is_empty() {
                return Err(tr("Choose a CLIP model for the CLIP score (a CLIP or SigLIP folder)"));
            }
            let (list, note, real) = prompts(n.max(1), p);
            let size = (s.size / step).max(1) * step;
            if !memory_ok(pipe.work_bytes(size, size, Some(64)) as u64) {
                return Err(tr("Not enough free memory for this picture size"));
            }
            // Generate every picture first, then load the CLIP model: one model job at a time.
            let mut pictures = Vec::new();
            for (i, prompt) in list.iter().enumerate() {
                if p.cancelled() {
                    return Err("stopped".into());
                }
                p.set(i as f32 / (list.len() as f32 + 1.0), trf("Generating picture {} of {}", &[&(i + 1), &list.len()]));
                let out = pipe.generate(&request(s, prompt, size, s.steps.max(1), 1000 + i as u64), &mut |_| {}, &mut |_, _| {}).map_err(|e| e.to_string())?;
                pictures.push(Image { width: out.width, height: out.height, rgb: out.rgb.iter().map(|&v| v as f32).collect() });
            }
            p.set(0.95, tr("Scoring the pictures with CLIP"));
            let clip = modeldive_engine::clip::open(std::path::Path::new(&s.clip)).map_err(|e| e.to_string())?;
            let mut samples = Vec::new();
            let mut scores = Vec::new();
            for (prompt, img) in list.iter().zip(&pictures) {
                let ie = modeldive_engine::clip::normalized(&clip.image_embeds(img).map_err(|e| e.to_string())?);
                let te = modeldive_engine::clip::normalized(&clip.text_embeds(prompt).map_err(|e| e.to_string())?);
                let score = 100.0 * modeldive_engine::clip::dot(&ie, &te).max(0.0) as f64;
                scores.push(score);
                let smp = Sample { prompt: prompt.clone(), expected: String::new(), got: format!("{score:.2}"), correct: true, score };
                each(&smp);
                samples.push(smp);
            }
            let mean = scores.iter().sum::<f64>() / scores.len().max(1) as f64;
            let se = if scores.len() > 1 { (scores.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (scores.len() - 1) as f64).sqrt() / (scores.len() as f64).sqrt() } else { 0.0 };
            let clip_name = std::path::Path::new(&s.clip).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let config = format!("{}; clip={clip_name}; {note}{}", s.line(), if real { "" } else { "; bundled prompts" });
            Ok(finish(vec![Metric::new("CLIP score", mean, Some(se), "")], samples, config))
        }
        _ => Err(trf("Unknown image generation benchmark {}", &[&suite])),
    }
}
