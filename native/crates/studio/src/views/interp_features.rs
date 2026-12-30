//! Features: corpus scans (max-activating examples of a residual dimension, an MLP output
//! dimension, a head or an SAE feature), sparse autoencoders (load SAELens / Gemma Scope files,
//! active features per token, a feature's dashboard, steering with it), an SAE trainer with its
//! curves, and representation metrics (CKA between layers, drift between checkpoints, per-class
//! statistics for encoders).

use std::sync::{Arc, Mutex};

use modeldive_core::{obj, Json};
use modeldive_engine::interp::{self, Example, Probe as ScanProbe, TopExamples};
use modeldive_engine::model::{softmax_vec, Controls, Trace};
use modeldive_engine::sae::{self, Activation, Hook, Point, Sae};
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{id, ButtonKind, Color, Font, Ui};

use super::interp_tokens::{chips, pieces};
use super::{empty, error, header, working, View};
use crate::components::{layer_slider, prompt_box};
use crate::components::stagecraft;
use crate::jobs::Job;
use crate::lang::{mark, tr, trf};
use crate::util;
use crate::workspace::PromptSync;
use crate::{Ctx, Engine};

const TABS: [&str; 4] = [mark("Corpus scan"), mark("Sparse autoencoder"), mark("Train an SAE"), mark("Metrics")];
const KINDS: [&str; 4] = [mark("Residual"), mark("MLP output"), mark("Head"), mark("SAE feature")];

/// A small built-in corpus for scans and training when no dataset is chosen.
pub const SAMPLE_CORPUS: &str = "The lighthouse stood at the end of a narrow spit of rock, where the river met the sea. For most of the year the keeper lived there alone.

In 1969 two astronauts walked on the Moon while a third circled above them in the command module. The landing was watched by hundreds of millions of people.

To make bread, mix flour, water, salt and yeast, knead the dough for ten minutes, let it rise for two hours, then bake it in a hot oven until the crust is brown.

The function returns the sum of the list. If the list is empty it returns zero; otherwise it adds each number to a running total and returns the total at the end.

Paris is the capital of France, Berlin is the capital of Germany, Madrid is the capital of Spain and Rome is the capital of Italy.

She opened the letter slowly, read it twice, and then laughed out loud: after three years of waiting, the answer was finally yes.

Photosynthesis turns light, water and carbon dioxide into sugar and oxygen. It happens in the chloroplasts of plant cells.

The match ended two all after a late goal in the ninetieth minute. The home fans sang until the stadium lights went out.

Prices rose by three percent in March, the central bank said on Tuesday, and interest rates are expected to stay at four percent until the summer.

Dear Sir or Madam, I am writing to ask about the apartment advertised on your website. Is it still available, and may I visit it next week?

The old man fed the pigeons every morning at seven. On Sundays he brought his granddaughter, who named each bird after a famous scientist.

Water boils at one hundred degrees Celsius at sea level, but at the top of a high mountain it boils at a lower temperature because the air pressure is lower.";

/// The corpus for scans and training: the Workspace dataset (or a text file) when chosen, else
/// the built-in sample. Returns (where it came from, (text, label) pairs).
pub fn corpus_texts(ctx: &Ctx) -> (String, Vec<(String, Option<String>)>) {
    for p in [ctx.ws.dataset.clone(), ctx.ws.file.clone().filter(|f| f.ends_with(".txt") || f.ends_with(".md") || f.ends_with(".jsonl") || f.ends_with(".csv"))].into_iter().flatten() {
        if let Ok(t) = interp::corpus(std::path::Path::new(&p), 2000) {
            if !t.is_empty() {
                return (p, t);
            }
        }
    }
    (tr("the built-in sample text"), SAMPLE_CORPUS.split("\n\n").map(|p| (p.trim().to_string(), None)).collect())
}

pub fn interp_dir() -> std::path::PathBuf {
    crate::settings::dir().join("interp")
}

/// A running or finished scan: the examples so far (shared with the worker) and its pieces.
pub struct ScanState {
    pub best: Arc<Mutex<(TopExamples, usize, usize)>>,
    pub job: Job<String>,
    pub label: String,
    /// Example tokens as text (filled on the UI side for the shown examples).
    pub pieces: Vec<Vec<String>>,
}

pub struct SaeRun {
    pub tokens: Vec<String>,
    /// Per token: (feature, activation) of the strongest features.
    pub active: Vec<Vec<(usize, f32)>>,
    pub mse: f32,
    pub l0: f32,
    pub explained: f32,
}

pub struct Features {
    tab: usize,
    kind: usize,
    unit: String,
    feature: String,
    text: String,
    sync: PromptSync,
    scan: Option<ScanState>,
    sae: Option<Arc<Sae>>,
    sae_load: Option<Job<Arc<Sae>>>,
    sae_autoloaded: Option<String>,
    sae_note: String,
    sae_run: Option<Job<Arc<SaeRun>>>,
    sae_token: Option<usize>,
    /// Cached `(sae_name, feature_idx, promoted, suppressed)` for the right-hand feature dashboard
    /// so we don't recompute `final_norm + unembed` on every frame.
    sae_dir_cache: Option<(String, usize, Vec<(u32, f32)>, Vec<(u32, f32)>)>,
    steer: f32,
    steer_job: Option<Job<(String, String)>>,
    train: Option<(Job<String>, Arc<Mutex<Vec<Point>>>)>,
    train_features: usize,
    train_k: String,
    train_relu: bool,
    train_steps: usize,
    metrics: Option<Job<Arc<MetricsRes>>>,
    other: Option<String>,
    picking: Option<&'static str>,
    run: bool,
}

pub struct MetricsRes {
    pub states: usize,
    pub cka: Vec<f32>,
    pub drift: Vec<(f32, f32, f32)>,
    pub classes: Option<Json>,
    pub tokens: usize,
}

impl Default for Features {
    fn default() -> Self {
        Features {
            tab: 0,
            kind: 0,
            unit: "0".into(),
            feature: "0".into(),
            text: "The capital of France is Paris, and the capital of Spain is Madrid.".into(),
            sync: PromptSync::default(),
            scan: None,
            sae: None,
            sae_load: None,
            sae_autoloaded: None,
            sae_note: String::new(),
            sae_run: None,
            sae_token: None,
            sae_dir_cache: None,
            steer: 8.0,
            steer_job: None,
            train: None,
            train_features: 2048,
            train_k: "32".into(),
            train_relu: false,
            train_steps: 600,
            metrics: None,
            other: None,
            picking: None,
            run: false,
        }
    }
}

fn model_name(ctx: &Ctx) -> String {
    ctx.model.as_ref().and_then(|m| m.path.file_name()).map(|n| n.to_string_lossy().replace([' ', '/', '\\'], "_")).unwrap_or_else(|| "model".into())
}

impl Features {
    fn load_sae(&mut self, path: &str) {
        let p = path.to_string();
        self.sae_note = tr("Loading SAE…");
        self.sae_load = Some(
            Job::spawn(move |_| Sae::open(std::path::Path::new(&p)).map(Arc::new).map_err(|e| e.to_string()))
                .named(&tr("Loading SAE")),
        );
    }

    fn poll_sae_load(&mut self) -> bool {
        let Some(job) = self.sae_load.as_mut() else { return false };
        match job.done().cloned() {
            None => true,
            Some(Ok(s)) => {
                self.sae_note = format!("{} · {} · {} {}", s.name, s.hook.name(), s.d_sae, tr("features"));
                self.sae = Some(s);
                self.sae_run = None;
                self.sae_dir_cache = None;
                self.sae_load = None;
                false
            }
            Some(Err(e)) => {
                self.sae_note = e;
                self.sae_load = None;
                false
            }
        }
    }

    fn start_scan(&mut self, ctx: &Ctx) {
        let (from, texts) = corpus_texts(ctx);
        let layer = ctx.ws.layer.unwrap_or(0);
        let unit: usize = self.unit.trim().parse().unwrap_or(0);
        let head = ctx.ws.head.unwrap_or(0);
        let best = Arc::new(Mutex::new((TopExamples::new(12), 0usize, 0usize)));
        let shared = best.clone();
        let encoder = super::probe::is_encoder(ctx);
        let label;
        let job = if encoder {
            let Some(runner) = ctx.model.as_ref().and_then(|m| m.encoder.as_ref()).and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).cloned() else { return };
            label = trf("Residual unit {} after layer {}", &[&unit, &layer]);
            Job::spawn_model(move |p| {
                let total = texts.len();
                for (i, (t, _)) in texts.iter().enumerate() {
                    let pass = runner.forward(t, None, true).map_err(|x| x.to_string())?;
                    let s = &pass.states[(layer + 1).min(pass.states.len() - 1)];
                    let d = runner.hidden;
                    let n = pass.encoding.ids.len();
                    let acts: Vec<f32> = (0..n).map(|k| s[k * d + unit.min(d - 1)]).collect();
                    if let Ok(mut g) = shared.lock() {
                        g.0.offer(i, &pass.encoding.ids, &acts, 16);
                        g.1 = i + 1;
                        g.2 = total;
                    }
                    p.set((i + 1) as f32 / total as f32, tr("Scanning the corpus"));
                    if p.cancelled() {
                        break;
                    }
                }
                Ok(from)
            })
        } else {
            let Some(e) = ctx.model.as_ref().and_then(|m| m.engine.as_ref()).and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).cloned() else { return };
            let sae = self.sae.clone();
            let feature: usize = self.feature.trim().parse().unwrap_or(0);
            let kind = self.kind;
            label = match kind {
                0 => trf("Residual unit {} after layer {}", &[&unit, &layer]),
                1 => trf("MLP output unit {} of layer {}", &[&unit, &layer]),
                2 => trf("Head {} of layer {} (size of its output)", &[&head, &layer]),
                _ => trf("SAE feature {}", &[&feature]),
            };
            if kind == 3 && sae.is_none() {
                return;
            }
            Job::spawn_model(move |p| {
                let docs: Vec<Vec<u32>> = texts.iter().map(|(t, _)| e.tokenizer.with_start(e.tokenizer.encode(t))).collect();
                let wins = interp::windows(&docs, 64);
                let total = wins.len();
                let each = |b: &TopExamples, k: usize| -> bool {
                    if let Ok(mut g) = shared.lock() {
                        g.0 = b.clone();
                        g.1 = k;
                        g.2 = total;
                    }
                    // Numbers on the message become the live recording's curves.
                    let fired = if b.tokens > 0 { b.active as f64 / b.tokens as f64 } else { 0.0 };
                    let mean = if b.tokens > 0 { b.sum / b.tokens as f64 } else { 0.0 };
                    p.set(k as f32 / total.max(1) as f32, format!("{} · window {k} of {total} · fired={fired:.4} · mean={mean:.5} · examples={}", tr("Scanning the corpus"), b.examples.len()));
                    !p.cancelled()
                };
                let result = match (kind, sae) {
                    (3, Some(s)) => {
                        if s.d_in != e.model.hidden {
                            return Err(trf("This SAE reads {} values; this model's stream has {}.", &[&s.d_in, &e.model.hidden]));
                        }
                        if s.d_sae == 0 {
                            return Err(tr("This SAE has no features."));
                        }
                        let f = feature.min(s.d_sae - 1);
                        let measure = |t: &Trace, n: usize| -> Vec<f32> {
                            let x = s.hook.read(t).unwrap_or_default();
                            if x.is_empty() || x.len() < n * s.d_in {
                                return vec![0.0; n];
                            }
                            let feats = s.encode(&x, n);
                            (0..n).map(|i| feats[i * s.d_sae + f]).collect()
                        };
                        interp::scan(&e.model, &wins, s.hook.record(), &measure, 12, each)
                    }
                    _ => {
                        let probe = match kind {
                            0 => ScanProbe::Resid(Some(layer), unit),
                            1 => ScanProbe::Mlp(layer, unit),
                            _ => ScanProbe::Head(layer, head),
                        };
                        let measure = |t: &Trace, n: usize| probe.measure(&e.model, t, n);
                        interp::scan(&e.model, &wins, probe.record(), &measure, 12, each)
                    }
                };
                let best = result.map_err(|x| x.to_string())?;
                // Stored with the settings, one JSON per scan.
                let dir = interp_dir().join("scans");
                std::fs::create_dir_all(&dir).ok();
                let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
                let file = dir.join(format!("scan-{stamp}.json"));
                let j = obj! { "corpus" => from.clone(), "tokens" => best.tokens as i64, "mean" => best.mean(),
                    "examples" => Json::Array(best.examples.iter().map(|x| obj! { "doc" => x.doc as i64, "max" => x.max, "text" => e.tokenizer.decode(&x.tokens, true), "ids" => x.tokens.clone(), "acts" => x.acts.clone() }).collect()) };
                std::fs::write(&file, j.to_pretty()).ok();
                Ok(file.display().to_string())
            })
        };
        self.scan = Some(ScanState { best, job: job.named(&tr("Corpus scan")), label, pieces: Vec::new() });
    }

    fn run_sae(&mut self, e: Arc<Engine>) {
        let Some(s) = self.sae.clone() else { return };
        let text = self.text.clone();
        self.sae_token = None;
        self.sae_run = Some(
            Job::spawn_model(move |_| {
                if s.d_in != e.model.hidden {
                    return Err(trf("This SAE reads {} values; this model's stream has {}.", &[&s.d_in, &e.model.hidden]));
                }
                if s.d_sae == 0 {
                    return Err(tr("This SAE has no features."));
                }
                let ids = e.tokenizer.with_start(e.tokenizer.encode(&text));
                if ids.is_empty() {
                    return Err(tr("The prompt is empty."));
                }
                let mut trace = Trace::default();
                e.model.forward(&ids, &mut e.model.new_cache(), &Controls::default(), s.hook.record(), &mut trace).map_err(|x| x.to_string())?;
                let x = s.hook.read(&trace).ok_or_else(|| tr("The model has no such hook point."))?;
                let n = ids.len();
                if x.is_empty() || x.len() < n * s.d_in {
                    return Err(tr("The model has no such hook point."));
                }
                let f = s.encode(&x, n);
                let (mse, l0, explained) = sae::quality(&s, &x, n);
                let active = (0..n).map(|i| modeldive_engine::inspect::top_k(&f[i * s.d_sae..(i + 1) * s.d_sae], 8).into_iter().filter(|x| x.1 > 0.0).map(|(k, v)| (k as usize, v)).collect()).collect();
                Ok(Arc::new(SaeRun { tokens: pieces(&e, &ids), active, mse, l0, explained }))
            })
            .named(&tr("Sparse autoencoder")),
        );
    }

    fn start_train(&mut self, ctx: &Ctx, e: Arc<Engine>) {
        let (_, texts) = corpus_texts(ctx);
        let layer = ctx.ws.layer.unwrap_or(e.model.layers() / 2).min(e.model.layers().saturating_sub(1));
        let hook = Hook::ResidPost(layer);
        let mut cfg = sae::TrainConfig { d_sae: self.train_features, steps: self.train_steps, batch: 256, ..Default::default() };
        cfg.activation = if self.train_relu { Activation::Relu } else { Activation::TopK(self.train_k.trim().parse().unwrap_or(32).max(1)) };
        let curves = Arc::new(Mutex::new(Vec::new()));
        let shared = curves.clone();
        let dir = interp_dir().join("sae").join(format!("{}-L{layer}-{}{}", model_name(ctx), cfg.d_sae, if self.train_relu { "-relu".to_string() } else { format!("-k{}", self.train_k.trim()) }));
        let job = Job::spawn_model(move |p| {
            let docs: Vec<Vec<u32>> = texts.iter().map(|(t, _)| e.tokenizer.with_start(e.tokenizer.encode(t))).collect();
            let x = sae::collect(&e.model, &docs, hook, 20_000, 1, &|f| p.set(0.2 * f as f32, tr("Collecting activations"))).map_err(|x| x.to_string())?;
            let d = e.model.hidden;
            let n = x.len() / d;
            let cfg = sae::TrainConfig { batch: cfg.batch.min(n.max(2) / 2).max(2), ..cfg };
            let steps = cfg.steps;
            let (s, points) = sae::train(&x, n, d, hook, &cfg, |pt| {
                if let Ok(mut c) = shared.lock() {
                    c.push(*pt);
                }
                p.set(0.2 + 0.8 * pt.step as f32 / steps as f32, format!("{} · mse={:.6} · l0={:.2} · explained={:.4} · dead={}", tr("Training"), pt.mse, pt.l0, pt.explained, pt.dead));
                !p.cancelled()
            })
            .map_err(|x| x.to_string())?;
            let curves = Json::Array(points.iter().map(|q| obj! { "step" => q.step as i64, "mse" => q.mse, "l0" => q.l0, "explained" => q.explained, "dead" => q.dead }).collect());
            s.save(&dir, obj! { "tokens" => n as i64, "curves" => curves }).map_err(|x| x.to_string())?;
            Ok(dir.display().to_string())
        })
        .named(&tr("Training an SAE"));
        self.train = Some((job, curves));
    }

    fn start_metrics(&mut self, ctx: &Ctx) {
        let (_, texts) = corpus_texts(ctx);
        let other = self.other.clone();
        if super::probe::is_encoder(ctx) {
            let Some(enc) = ctx.model.as_ref().and_then(|m| m.encoder.as_ref()).and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).cloned() else { return };
            self.metrics = Some(Job::spawn_model(move |_| {
                let d = enc.hidden;
                let mut states: Vec<Vec<f32>> = Vec::new();
                for (t, _) in texts.iter().take(200) {
                    let p = enc.forward(t, None, true).map_err(|x| x.to_string())?;
                    let n = p.encoding.ids.len();
                    if states.is_empty() {
                        states = vec![Vec::new(); p.states.len()];
                    }
                    for (dst, s) in states.iter_mut().zip(&p.states) {
                        let mut m = vec![0f32; d];
                        for row in s.chunks(d).take(n) {
                            m.iter_mut().zip(row).for_each(|(a, b)| *a += b / n as f32);
                        }
                        dst.extend(m);
                    }
                }
                let n = texts.len().min(200);
                let classes = interp::class_stats(&enc, &texts[..n]).ok();
                Ok(Arc::new(MetricsRes { states: states.len(), cka: interp::cka_matrix(&states, d, &states, d, n), drift: Vec::new(), classes, tokens: n }))
            }));
            return;
        }
        let Some(e) = ctx.model.as_ref().and_then(|m| m.engine.as_ref()).and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).cloned() else { return };
        self.metrics = Some(
            Job::spawn_model(move |p| {
                let docs: Vec<Vec<u32>> = texts.iter().map(|(t, _)| e.tokenizer.with_start(e.tokenizer.encode(t))).collect();
                let d = e.model.hidden;
                let a = interp::collect_states(&e.model, &docs, 256, &|f| p.set(0.5 * f as f32, tr("Reading the corpus"))).map_err(|x| x.to_string())?;
                let n = a[0].len() / d;
                let cka = interp::cka_matrix(&a, d, &a, d, n);
                let mut drift = Vec::new();
                if let Some(o) = other {
                    p.set(0.5, tr("Loading the other checkpoint"));
                    let src = modeldive_engine::gguf::open(std::path::Path::new(&o)).map_err(|x| x.to_string())?;
                    let m2 = modeldive_engine::model::Model::load(src.as_ref(), &|_, _| {}).map_err(|x| x.to_string())?;
                    if m2.hidden != d || m2.layers() != e.model.layers() {
                        return Err(tr("Drift needs two checkpoints of the same shape."));
                    }
                    let b = interp::collect_states(&m2, &docs, 256, &|f| p.set(0.6 + 0.4 * f as f32, tr("Reading the corpus"))).map_err(|x| x.to_string())?;
                    drift = interp::drift(&a, &b, d, n);
                }
                Ok(Arc::new(MetricsRes { states: a.len(), cka, drift, classes: None, tokens: n }))
            })
            .named(&tr("Representation metrics")),
        );
    }
}

/// Examples as rows of token chips, each token shaded by its activation relative to the strongest.
fn draw_examples(ui: &mut Ui, wid: u64, r: Rect, examples: &[Example], pieces: &[Vec<String>]) {
    let t = ui.theme.clone();
    let top = examples.first().map_or(1.0, |e| e.max.abs().max(1e-9));
    // The same words with the same strength are one example, said how often.
    let mut kinds: Vec<(&Example, &Vec<String>, usize)> = Vec::new();
    for (e, p) in examples.iter().zip(pieces) {
        match kinds.iter_mut().find(|k| k.0.tokens == e.tokens && (k.0.max - e.max).abs() < 1e-3 * e.max.abs().max(1e-6)) {
            Some(k) => k.2 += 1,
            None => kinds.push((e, p, 1)),
        }
    }
    ui.scroll(wid, r, |ui, a| {
        let mut y = a.y;
        for (e, p, times) in kinds {
            let said = if times > 1 { format!("{:.2} ×{times}", e.max) } else { format!("{:.2}", e.max) };
            ui.label(Rect::new(a.x, y + 4.0, 74.0, 18.0), &said, 12.0, Font::Mono, t.ink2);
            let fill = |i: usize| -> Color { let v = e.acts.get(i).copied().unwrap_or(0.0) / top; if v > 0.0 { t.diverging(v.min(1.0)) } else { t.wash } };
            let tip = |i: usize| trf("“{}”: {}", &[&crate::components::tokens::plain(&p[i]), &format!("{:.3}", e.acts.get(i).copied().unwrap_or(0.0))]);
            // The passage keeps its own direction, whatever that of the interface.
            let own = p.iter().any(|s| s.chars().any(|c| ('\u{590}'..='\u{8ff}').contains(&c)));
            let rtl = std::mem::replace(&mut ui.state.rtl, own);
            let (_, h) = chips(ui, Rect::new(a.x + 76.0, y, a.w - 88.0, 400.0), p, &fill, Some(e.at), None, &tip);
            ui.state.rtl = rtl;
            y += h + 10.0;
        }
        y - a.y
    });
}

/// How a unit's activations are spread, as one shape over its range instead of a bar for every
/// bin; the mean is marked, and pointing reads a bin.
fn spread(ui: &mut Ui, r: Rect, counts: &[f32], (lo, hi): (f32, f32), mean: f32, color: Color, grown: f32) {
    let t = ui.theme.clone();
    let plot = r.pad(4.0, 8.0, 4.0, 22.0);
    let n = counts.len();
    if n < 2 || plot.w < 20.0 {
        return;
    }
    let top = counts.iter().cloned().fold(1e-9f32, f32::max);
    let pts: Vec<(f32, f32)> = counts.iter().enumerate().map(|(i, c)| (plot.x + (i as f32 + 0.5) / n as f32 * plot.w, plot.bottom() - c / top * (plot.h - 34.0).max(8.0) * grown)).collect();
    ui.canvas.line(plot.x, plot.bottom(), plot.right(), plot.bottom(), 1.0, t.border);
    ui.canvas.fill_under(&pts, plot.bottom(), color.with_alpha(0.2));
    ui.canvas.polyline(&pts, 1.8, color);
    if hi > lo && mean.is_finite() {
        let x = plot.x + ((mean - lo) / (hi - lo)).clamp(0.0, 1.0) * plot.w;
        ui.canvas.line(x, plot.y, x, plot.bottom(), 1.4, t.warning);
        ui.canvas.fill_circle(x, plot.y + 2.0, 3.2, t.warning);
    }
    let w = (hi - lo) / n as f32;
    for (i, p) in pts.iter().enumerate() {
        let hit = Rect::new(plot.x + i as f32 / n as f32 * plot.w, plot.y, plot.w / n as f32, plot.h);
        if ui.hover(hit) {
            ui.canvas.line(p.0, p.1, p.0, plot.bottom(), 1.0, color.with_alpha(0.6));
            ui.canvas.fill_circle(p.0, p.1, 3.5, color);
        }
        ui.tooltip(hit, format!("{} … {}", charts::fmt(lo + i as f32 * w), charts::fmt(lo + (i + 1) as f32 * w)));
    }
    ui.label(Rect::new(plot.x, plot.bottom() + 4.0, 80.0, 16.0), &charts::fmt(lo), 11.0, Font::Regular, t.muted);
    ui.label_right(Rect::new(plot.right() - 80.0, plot.bottom() + 4.0, 80.0, 16.0), &charts::fmt(hi), 11.0, Font::Regular, t.muted);
}

fn mini_chart(ui: &mut Ui, r: Rect, title: &str, values: &[f32], steps: &[usize], color: Color) {
    let t = ui.theme.clone();
    ui.label(Rect::new(r.x, r.y, r.w, 18.0), title, 12.0, Font::Bold, t.ink2);
    let last = values.last().map(|v| format!("{v:.4}")).unwrap_or_default();
    ui.label_right(Rect::new(r.x, r.y, r.w, 18.0), &last, 12.0, Font::Mono, t.ink);
    charts::line_chart(ui, Rect::new(r.x, r.y + 20.0, r.w, r.h - 20.0), &[Series { name: title, values, color }], &|i| steps.get(i).map(|s| s.to_string()).unwrap_or_default());
}

impl View for Features {
    fn name(&self) -> &'static str {
        mark("Features")
    }
    fn group(&self) -> &'static str {
        mark("Look inside")
    }
    fn hint(&self) -> &'static str {
        mark("What a neuron, head or SAE feature responds to across a corpus; sparse autoencoders; CKA and drift")
    }
    fn applies(&self, kind: crate::ModelKind) -> bool {
        use crate::ModelKind::*;
        matches!(kind, TextGeneration | Unknown | Encoder)
    }
    fn reset(&mut self) {
        self.scan = None;
        self.sae = None;
        self.sae_note.clear();
        self.sae_run = None;
        self.sae_token = None;
        self.sae_dir_cache = None;
        self.train = None;
        self.metrics = None;
        self.steer_job = None;
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.scan.as_ref().is_some_and(|s| s.job.result.is_none()) || self.sae_run.as_ref().is_some_and(|j| j.result.is_none()) || self.train.as_ref().is_some_and(|j| j.0.result.is_none()) || self.metrics.as_ref().is_some_and(|j| j.result.is_none()) || self.steer_job.as_ref().is_some_and(|j| j.result.is_none())
    }
    fn wants_path(&self) -> bool {
        self.picking.is_some()
    }
    fn cancel_path(&mut self) {
        self.picking = None;
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        match self.picking.take() {
            Some("sae") => self.load_sae(path),
            Some("other") => {
                self.other = Some(path.to_string());
                self.metrics = None;
            }
            _ => {}
        }
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let mut s = format!("Features, tab {}. ", TABS[self.tab]);
        if let Some(sc) = &self.scan {
            if let Ok(g) = sc.best.lock() {
                s.push_str(&format!("Scan of {}: {} windows of {} read, {} examples, strongest {:.3}. ", sc.label, g.1, g.2, g.0.examples.len(), g.0.examples.first().map_or(0.0, |e| e.max)));
            }
        }
        if self.sae.is_some() {
            s.push_str(&format!("SAE loaded: {}. ", self.sae_note));
        }
        s
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let mut out = obj! { "tab" => TABS[self.tab] };
        if let Some(sc) = &self.scan {
            if let Ok(g) = sc.best.lock() {
                out.insert("scan", obj! { "probe" => sc.label.clone(), "windows_read" => g.1 as i64, "windows" => g.2 as i64, "tokens" => g.0.tokens as i64, "mean" => g.0.mean(),
                    "examples" => Json::Array(g.0.examples.iter().zip(&sc.pieces).map(|(e, p)| obj! { "max" => e.max, "text" => p.concat(), "at" => e.at as i64 }).collect()),
                    "stored" => sc.job.result.as_ref().and_then(|r| r.as_ref().ok()).cloned().map(Json::from).unwrap_or(Json::Null) });
            }
        }
        if let Some(s) = &self.sae {
            out.insert("sae", obj! { "hook" => s.hook.name(), "d_in" => s.d_in as i64, "d_sae" => s.d_sae as i64, "activation" => format!("{:?}", s.activation) });
        }
        if let Some((_, c)) = &self.train {
            if let Ok(c) = c.lock() {
                if let Some(p) = c.last() {
                    out.insert("training", obj! { "step" => p.step as i64, "mse" => p.mse, "l0" => p.l0, "explained_variance" => p.explained, "dead_fraction" => p.dead });
                }
            }
        }
        out
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("scan", mark("Scan the corpus for max-activating examples"), "Run a residual-stream unit, an MLP output unit, a head (size of its output) or a loaded SAE feature over the corpus (the Workspace dataset or text file, else a built-in sample) and list the 12 windows where it is strongest, each token shaded by its activation. Streams; results are stored as JSON in the settings folder.").choice("probe", "What to measure.", &["residual", "mlp", "head", "sae"]).int("layer", "Layer, from 0 (default: the Workspace layer).").range(0.0, 4096.0).int("unit", "Unit (dimension) for residual / mlp, head for head, feature for sae.").range(0.0, 1_000_000.0),
            A::new("stop", mark("Stop the corpus scan"), "Stop a running corpus scan; the examples found so far stay."),
            A::new("load_sae", mark("Load a sparse autoencoder"), "Load an SAE: a SAELens folder (cfg.json + sae_weights.safetensors), a Gemma Scope params.npz, or one trained here. Its hook point (e.g. blocks.12.hook_resid_post) says where it reads the model.").path("path", "The SAE folder or file.").req(),
            A::new("sae_run", mark("Show active SAE features per token"), "Run the loaded SAE on a prompt: the strongest features at each token, and the reconstruction's MSE, L0 and explained variance.").str("prompt", "The text (default: the shown one).").long(),
            A::new("feature", mark("Open a feature's dashboard"), "Show an SAE feature: the tokens its decoder direction promotes and suppresses, and scan the corpus for its max-activating examples.").int("feature", "Feature index, from 0.").range(0.0, 10_000_000.0).req(),
            A::new("steer", mark("Generate with a feature added"), "Generate 24 tokens greedily with and without the chosen feature's decoder direction added to the residual stream at the SAE's hook (strength × direction at every position).").num("strength", "How much of the direction to add (default 8; negative removes it).").range(-200.0, 200.0),
            A::new("train_sae", mark("Train a sparse autoencoder"), "Collect up to 20,000 residual-stream activations after the Workspace layer from the corpus and train an SAE (TopK, or ReLU with an L1 penalty) with Adam and dead-feature resampling; the MSE, L0, explained-variance and dead-feature curves stream in, and the SAE is saved in SAELens's layout and loaded.").int("features", "Number of features (default 2048).").range(16.0, 65536.0).int("k", "TopK's k (default 32); ignored with relu.").range(1.0, 4096.0).bool("relu", "ReLU with an L1 penalty instead of TopK.").int("steps", "Training steps (default 600).").range(10.0, 100_000.0),
            A::new("metrics", mark("Compute CKA, drift and class statistics"), "Linear CKA between every pair of layers on the corpus; with another checkpoint of the same shape, representation drift per layer (CKA, cosine and norm change); for encoders, per-class statistics (separation of the classes per layer).").path("other", "Another checkpoint to compare with (optional)."),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let n = |k: &str| args.get(k).and_then(Json::as_i64).map(|v| v.max(0) as usize);
        match action {
            "scan" => {
                self.tab = 0;
                self.kind = match args.get("probe").and_then(Json::as_str) {
                    Some("mlp") => 1,
                    Some("head") => 2,
                    Some("sae") => 3,
                    _ => 0,
                };
                if let Some(l) = n("layer") {
                    ctx.ws.layer = Some(l);
                }
                if let Some(u) = n("unit") {
                    match self.kind {
                        2 => ctx.ws.head = Some(u),
                        3 => self.feature = u.to_string(),
                        _ => self.unit = u.to_string(),
                    }
                }
                self.start_scan(ctx);
                Some(self.scan.as_ref().map(|s| format!("scanning: {}", s.label)).unwrap_or_else(|| "the model is not ready".into()))
            }
            "stop" => {
                self.scan.as_ref()?.job.cancel();
                Some("stopping".into())
            }
            "load_sae" => {
                self.tab = 1;
                let p = args.get("path").and_then(Json::as_str)?.to_string();
                self.load_sae(&p);
                Some(self.sae_note.clone())
            }
            "sae_run" => {
                self.tab = 1;
                if let Some(p) = args.get("prompt").and_then(Json::as_str) {
                    self.text = p.to_string();
                }
                let e = ctx.model.as_mut()?.engine()?;
                self.run_sae(e);
                Some("running the SAE".into())
            }
            "feature" => {
                self.tab = 1;
                self.feature = n("feature")?.to_string();
                Some(format!("feature {}", self.feature))
            }
            "steer" => {
                self.tab = 1;
                if let Some(s) = args.get("strength").and_then(Json::as_f64) {
                    self.steer = s as f32;
                }
                let e = ctx.model.as_mut()?.engine()?;
                self.start_steer(e);
                Some(format!("steering with feature {}", self.feature))
            }
            "train_sae" => {
                self.tab = 2;
                if let Some(f) = n("features") {
                    self.train_features = f.max(16);
                }
                if let Some(k) = n("k") {
                    self.train_k = k.to_string();
                }
                if let Some(r) = args.get("relu").and_then(Json::as_bool) {
                    self.train_relu = r;
                }
                if let Some(s) = n("steps") {
                    self.train_steps = s.max(10);
                }
                let e = ctx.model.as_mut()?.engine()?;
                self.start_train(ctx, e);
                Some("training an SAE".into())
            }
            "metrics" => {
                self.tab = 3;
                if let Some(o) = args.get("other").and_then(Json::as_str) {
                    self.other = Some(o.to_string());
                }
                self.start_metrics(ctx);
                Some("computing metrics".into())
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let body = header(ui, r, &tr("Features"), &tr("What single directions inside the model respond to: scan a corpus for the text that excites a unit, a head or a sparse-autoencoder feature, train an SAE, and compare layers and checkpoints."));
        let encoder = super::probe::is_encoder(ctx);
        let probe = super::probe::need_probe(ui, ctx, body);
        let Some(probe) = probe else { return };
        let engine = match &probe {
            super::probe::Probe::Llm(e) => Some(e.clone()),
            super::probe::Probe::Enc(_) => None,
            super::probe::Probe::S2s(_) => return empty(ui, body, &tr("Not for translation models"), &tr("Features need a decoder language model or an encoder.")),
        };
        let (tabs_r, rest) = body.take_top(40.0);
        if let Some(i) = crate::components::segmented(ui, Rect::new(tabs_r.x, tabs_r.y, tabs_r.w.min(600.0), 30.0), &TABS, self.tab) {
            self.tab = i;
        }
        if encoder && matches!(self.tab, 1 | 2) {
            return empty(ui, rest, &tr("For language models"), &tr("Sparse autoencoders here read a decoder language model's residual stream; encoders have the corpus scan and the metrics."));
        }
        if self.run {
            self.run = false;
            match self.tab {
                0 => self.start_scan(ctx),
                3 => self.start_metrics(ctx),
                _ => {}
            }
        }
        match self.tab {
            0 => self.draw_scan(ui, ctx, rest, encoder),
            1 => self.draw_sae(ui, ctx, rest, engine),
            2 => self.draw_train(ui, ctx, rest, engine),
            _ => self.draw_metrics(ui, ctx, rest, encoder),
        }
    }
}

impl Features {
    fn start_steer(&mut self, e: Arc<Engine>) {
        let Some(s) = self.sae.clone() else { return };
        let f: usize = self.feature.trim().parse().unwrap_or(0);
        let (text, strength) = (self.text.clone(), self.steer);
        self.steer_job = Some(Job::spawn_model(move |_| {
            let layer = s.hook.steer_layer().ok_or_else(|| tr("This SAE reads the embeddings; steering needs a later hook."))?;
            let ids = e.tokenizer.with_start(e.tokenizer.encode(&text));
            let g = modeldive_engine::inspect::Sampling::greedy();
            let mut plain = modeldive_engine::inspect::Session::new(&e.model);
            let a: Vec<u32> = plain.generate(&ids, &g, 24, &e.tokenizer.eos, |_| modeldive_engine::inspect::Flow::Continue).map_err(|x| x.to_string())?.iter().map(|x| x.token).collect();
            let mut steered = modeldive_engine::inspect::Session::new(&e.model);
            steered.controls.steering = vec![(layer, s.direction(f.min(s.d_sae - 1)).to_vec(), strength)];
            let b: Vec<u32> = steered.generate(&ids, &g, 24, &e.tokenizer.eos, |_| modeldive_engine::inspect::Flow::Continue).map_err(|x| x.to_string())?.iter().map(|x| x.token).collect();
            Ok((e.tokenizer.decode(&a, true), e.tokenizer.decode(&b, true)))
        }));
    }

    fn draw_scan(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect, encoder: bool) {
        let t = ui.theme.clone();
        let (row, rest) = area.take_top(40.0);
        if !encoder {
            let kinds: Vec<&'static str> = if self.sae.is_some() { KINDS.to_vec() } else { KINDS[..3].to_vec() };
            if let Some(i) = crate::components::segmented(ui, Rect::new(row.x, row.y, 420.0f32.min(row.w * 0.5), 30.0), &kinds, self.kind.min(kinds.len() - 1)) {
                self.kind = i;
            }
        }
        let x0 = if encoder { row.x } else { row.x + 430.0f32.min(row.w * 0.5) + 8.0 };
        let layers = ctx.model.as_ref().and_then(|m| m.engine.as_ref()).and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).map(|e| e.model.layers()).or_else(|| ctx.model.as_ref().and_then(|m| m.encoder.as_ref()).and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).map(|e| e.layers())).unwrap_or(1);
        let (row2, rest) = rest.take_top(40.0);
        let field_w = 90.0;
        let (label, field) = match self.kind {
            2 => (tr("Head"), None),
            3 => (tr("Feature"), Some(&mut self.feature)),
            _ => (tr("Unit"), Some(&mut self.unit)),
        };
        ui.label(Rect::new(x0, row.y + 7.0, 50.0, 18.0), &label, 12.0, Font::Regular, t.ink2);
        match field {
            Some(f) => {
                ui.text_field(id("features-unit"), Rect::new(x0 + 54.0, row.y, field_w, 30.0), f, "0");
            }
            None => {
                let heads = ctx.model.as_ref().and_then(|m| m.engine.as_ref()).and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).map(|e| e.model.heads()).unwrap_or(1);
                crate::components::head_picker(ui, Rect::new(x0 + 54.0, row.y, (row.right() - x0 - 180.0).max(120.0), 30.0), "features-head", &mut ctx.ws, heads.max(1));
            }
        }
        if self.kind != 3 {
            let l = layer_slider(ui, Rect::new(row2.x, row2.y, row2.w - 240.0, 30.0), "features-layer", &mut ctx.ws, layers, layers / 2);
            ctx.ws.layer = Some(l);
        }
        let running = self.scan.as_mut().is_some_and(|s| s.job.running());
        let (from, _) = corpus_texts(ctx);
        let go = Rect::new(row2.right() - 230.0, row2.y, 110.0, 30.0);
        if running {
            if ui.button(go, &tr("Stop"), ButtonKind::Normal) {
                if let Some(s) = &self.scan {
                    s.job.cancel();
                }
            }
        } else if ui.button(go, &tr("Scan"), ButtonKind::Primary) {
            self.start_scan(ctx);
        }
        let (info, rest) = rest.take_top(24.0);
        ui.label(info, &trf("Corpus: {} (choose a dataset in Datasets to scan another)", &[&from]), 11.5, Font::Regular, t.muted);
        // A small model reads the sample text in a moment: open with a result.
        let small = ctx.model.as_ref().and_then(|m| m.engine.as_ref()).and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).is_some_and(|e| e.model.hidden <= 512);
        if self.scan.is_none() && small && !encoder && self.kind != 3 {
            self.start_scan(ctx);
        }
        let Some(sc) = self.scan.as_mut() else {
            // The range of hills to come, pale and without figures.
            let stage = Rect::new(rest.x, rest.y, rest.w, (rest.h - 4.0).max(160.0));
            stagecraft::ground(ui, stage);
            let foot = stagecraft::caption(ui, stage, &tr("Pick what to measure and press Scan: the strongest examples appear as the corpus is read."), "", 14.0).y - 26.0;
            ui.label_center(Rect::new(stage.x, stage.y + 18.0, stage.w, 24.0), &tr("No scan yet"), 16.0, Font::Bold, t.ink);
            let high = (foot - stage.y - 70.0).max(20.0);
            for (k, c) in [(0.6f32, t.track.with_alpha(0.5)), (1.0, t.track)] {
                let pts: Vec<(f32, f32)> = (0..=160).map(|i| {
                    let u = i as f32 / 160.0;
                    let peak = |at: f32, w: f32, h: f32| h * (-((u - at) / w).powi(2)).exp();
                    let v = if k < 1.0 { peak(0.3, 0.09, 0.9) + peak(0.62, 0.06, 0.5) + peak(0.86, 0.08, 0.75) } else { peak(0.14, 0.04, 0.4) + peak(0.46, 0.05, 0.62) + peak(0.74, 0.035, 0.5) };
                    (stage.x + 30.0 + u * (stage.w - 60.0), foot - v * high)
                }).collect();
                ui.canvas.fill_under(&pts, foot, c);
            }
            return;
        };
        let (best, read, total) = sc.best.lock().map(|g| (g.0.clone(), g.1, g.2)).unwrap_or_default();
        // Pieces for the examples (decoded on this side; cheap).
        let e = ctx.model.as_ref().and_then(|m| m.engine.as_ref()).and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).cloned();
        let enc = ctx.model.as_ref().and_then(|m| m.encoder.as_ref()).and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).cloned();
        sc.pieces = best.examples.iter().map(|x| match (&e, &enc) {
            (Some(e), _) => pieces(e, &x.tokens),
            (None, Some(enc)) => x.tokens.iter().map(|&i| util::visible(&enc.tokenizer.display(i))).collect(),
            _ => Vec::new(),
        }).collect();
        let status = match sc.job.done() {
            None => {
                ui.state.animating = true;
                trf("{}: {} of {} windows read…", &[&sc.label, &read, &total])
            }
            Some(Ok(_)) => trf("{}: {} tokens, mean {}, {}% above zero", &[&sc.label, &best.tokens, &format!("{:.3}", best.mean()), &format!("{:.0}", 100.0 * best.active as f64 / best.tokens.max(1) as f64)]),
            Some(Err(err)) => trf("{}: stopped ({}) after {} of {} windows", &[&sc.label, err, &read, &total]),
        };
        // Every token of the corpus as one range of hills by how strongly it excites the unit;
        // the strongest passages stand under it, each pinned to where it lies.
        let stage = Rect::new(rest.x, rest.y, rest.w, rest.h.max(260.0));
        stagecraft::ground(ui, stage);
        stagecraft::chips(ui, stage, 12.0, &[(status.clone(), Some(t.series), status)]);
        let passages = (stage.h * 0.36).clamp(84.0, 230.0);
        let hills = Rect::new(stage.x + 14.0, stage.y + 44.0, stage.w - 28.0, stage.h - passages - 58.0);
        if !best.hist.is_empty() && best.tokens > 0 {
            let counts: Vec<f32> = best.hist.iter().map(|&c| (c as f32 + 1.0).ln()).collect();
            let grown = super::depth_parts::grow(ui, id("features-grow"), id(&sc.label), 1.2);
            spread(ui, hills, &counts, best.hist_range, best.mean() as f32, t.series, grown);
            ui.label(ui.at(hills, 6.0, hills.w - 12.0, hills.y - 2.0, 16.0), &format!("{} {}", tr("Activations over every token"), tr("(log count)")), 11.5, Font::Medium, t.muted);
            let (lo, hi) = best.hist_range;
            if let Some(e) = best.examples.first().filter(|_| hi > lo) {
                let x = hills.x + 4.0 + ((e.max - lo) / (hi - lo)).clamp(0.0, 1.0) * (hills.w - 8.0);
                let foot = hills.bottom() - 22.0;
                let say = sc.pieces.first().and_then(|p| p.get(e.at)).map(|p| format!("“{}” {:.2}", crate::components::tokens::plain(p), e.max)).unwrap_or_default();
                ui.canvas.line(x, foot, x, hills.y + 34.0, 1.4, t.diverging(0.9));
                ui.canvas.fill_circle(x, hills.y + 34.0, 5.0, t.diverging(0.9));
                let w = ui.text_width(&say, 12.5, Font::Bold) + 8.0;
                ui.label_center(Rect::new((x - w / 2.0).clamp(hills.x, (hills.right() - w).max(hills.x)), hills.y + 12.0, w, 16.0), &say, 12.5, Font::Bold, t.ink);
            }
        }
        draw_examples(ui, id("features-examples"), Rect::new(stage.x + 18.0, stage.bottom() - passages - 6.0, stage.w - 36.0, passages), &best.examples, &sc.pieces);
    }

    fn draw_sae(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect, engine: Option<Arc<Engine>>) {
        let t = ui.theme.clone();
        let Some(e) = engine else { return };
        let (row, rest) = area.take_top(40.0);
        if ui.button(Rect::new(row.x, row.y, 110.0, 30.0), &tr("Load SAE…"), ButtonKind::Normal) {
            self.picking = Some("sae");
            modeldive_ui::request_open(true);
        }
        let note = if self.sae.is_some() { self.sae_note.clone() } else if self.sae_note.is_empty() { tr("No SAE loaded: load a SAELens folder or a Gemma Scope params.npz, or train one in the next tab.") } else { self.sae_note.clone() };
        ui.label(Rect::new(row.x + 120.0, row.y + 7.0, row.w - 120.0, 18.0), &note, 12.0, Font::Regular, t.ink2);
        if self.poll_sae_load() {
            ui.state.animating = true;
            working(ui, rest, &tr("Loading SAE…"), 0.3);
            return;
        }
        if self.sae.is_none() {
            let mname = model_name(ctx);
            if self.sae_autoloaded.as_deref() != Some(mname.as_str()) {
                self.sae_autoloaded = Some(mname.clone());
                // Auto-discover the latest SAE trained for this model once (never repeat per frame).
                if let Some(dir) = std::fs::read_dir(interp_dir().join("sae"))
                    .ok()
                    .and_then(|it| it.flatten().map(|d| d.path()).filter(|p| p.join("cfg.json").is_file() && p.file_name().is_some_and(|n| n.to_string_lossy().starts_with(&mname))).max())
                {
                    self.load_sae(&dir.display().to_string());
                    ui.state.animating = true;
                    return;
                }
            }
            return;
        }
        let running = self.sae_run.as_mut().is_some_and(|j| j.running());
        let (prow, rest) = rest.take_top(42.0);
        if prompt_box(ui, Rect::new(prow.x, prow.y, prow.w, 34.0), ("features-sae-text", &tr("Run")), &mut ctx.ws, &mut self.sync, &mut self.text, running) || self.sae_run.is_none() {
            self.run_sae(e.clone());
        }
        let (left, right) = ui.lead(rest, rest.w * 0.5);
        let right = if ui.state.rtl { right.pad(0.0, 0.0, 14.0, 0.0) } else { right.pad(14.0, 0.0, 0.0, 0.0) };
        // Left: tokens and the features active on the chosen one.
        if let Some(job) = self.sae_run.as_mut() {
            match job.done() {
                None => working(ui, left, &tr("Encoding the residual stream"), 0.0),
                Some(Err(err)) => error(ui, left, &err.clone()),
                Some(Ok(run)) => {
                    let run = run.clone();
                    ui.label(Rect::new(left.x, left.y, left.w, 18.0), &trf("Reconstruction: MSE {}, L0 {}, explained variance {}%", &[&format!("{:.4}", run.mse), &format!("{:.1}", run.l0), &format!("{:.1}", run.explained * 100.0)]), 12.0, Font::Bold, t.ink);
                    let maxn = run.active.iter().map(|a| a.first().map_or(0.0, |x| x.1)).fold(1e-9f32, f32::max);
                    let fill = |i: usize| t.sequential((run.active[i].first().map_or(0.0, |x| x.1) / maxn).clamp(0.0, 1.0) * 0.8);
                    let tip = |i: usize| run.active[i].iter().take(5).map(|(f, v)| format!("#{f} {v:.2}")).collect::<Vec<_>>().join("  ");
                    let (c, h) = chips(ui, Rect::new(left.x, left.y + 24.0, left.w, 200.0), &run.tokens, &fill, self.sae_token, None, &tip);
                    if c.is_some() {
                        self.sae_token = c;
                    }
                    let tok = self.sae_token.unwrap_or(run.tokens.len().saturating_sub(1));
                    let mut y = left.y + 34.0 + h;
                    ui.label(Rect::new(left.x, y, left.w, 18.0), &trf("Features active on “{}” (click one for its dashboard)", &[&crate::components::tokens::plain(&run.tokens[tok])]), 12.0, Font::Bold, t.ink2);
                    y += 22.0;
                    let m = run.active[tok].first().map_or(1.0, |x| x.1.max(1e-9));
                    for (f, v) in &run.active[tok] {
                        let rr = Rect::new(left.x, y, left.w, 22.0);
                        ui.canvas.fill_round_rect(Rect::new(left.x + 80.0, y + 4.0, (left.w - 150.0) * v / m, 14.0), 3.0, t.series.with_alpha(0.7));
                        ui.label(Rect::new(left.x, y + 2.0, 76.0, 18.0), &format!("#{f}"), 12.0, Font::Mono, t.ink);
                        ui.label_right(Rect::new(left.x, y + 2.0, left.w, 18.0), &format!("{v:.2}"), 11.5, Font::Mono, t.muted);
                        if ui.clicked(rr) {
                            self.feature = f.to_string();
                        }
                        y += 24.0;
                    }
                }
            }
        }
        // Right: the chosen feature's dashboard.
        let Some(s) = self.sae.clone() else { return };
        if s.d_sae == 0 {
            return;
        }
        let f: usize = self.feature.trim().parse::<usize>().unwrap_or(0).min(s.d_sae - 1);
        ui.label(Rect::new(right.x, right.y, 80.0, 20.0), &tr("Feature"), 14.0, Font::Bold, t.ink);
        ui.text_field(id("features-feature"), Rect::new(right.x + 70.0, right.y - 4.0, 90.0, 28.0), &mut self.feature, "0");
        if s.d_in != e.model.hidden {
            ui.label(Rect::new(right.x, right.y + 34.0, right.w, 24.0), &trf("This SAE reads {} values; this model's stream has {}.", &[&s.d_in, &e.model.hidden]), 12.0, Font::Regular, t.warning);
            return;
        }
        // What the decoder direction writes: its product through final_norm gain and the output head (cached per feature).
        if !self.sae_dir_cache.as_ref().is_some_and(|(n, idx, _, _)| n == &s.name && *idx == f) {
            let logits = super::f3d_bio::direct_logit_effect(&e.model, s.direction(f));
            let up = modeldive_engine::inspect::top_k(&logits, 8);
            let neg: Vec<f32> = logits.iter().map(|v| -v).collect();
            let down = modeldive_engine::inspect::top_k(&neg, 8);
            self.sae_dir_cache = Some((s.name.clone(), f, up, down));
        }
        let (_, _, up, down) = self.sae_dir_cache.as_ref().unwrap();
        let mut y = right.y + 30.0;
        ui.label(Rect::new(right.x, y, right.w, 18.0), &tr("Tokens it promotes (decoder direction · output head)"), 12.0, Font::Bold, t.ink2);
        y += 20.0;
        let row_items = |ui: &mut Ui, y: f32, items: &[(u32, f32)], positive: bool| {
            let w = right.w / 4.0;
            for (k, (id, v)) in items.iter().enumerate() {
                let c = Rect::new(right.x + (k % 4) as f32 * w, y + (k / 4) as f32 * 26.0, w - 4.0, 22.0);
                ui.canvas.fill_round_rect(c, 3.0, if positive { t.diverging(0.8) } else { t.diverging(-0.8) });
                ui.label_center(c, &format!("{} {:+.2}", util::visible(&e.tokenizer.decode(&[*id], false)), if positive { *v } else { -*v }), 11.0, Font::Mono, Color::WHITE);
            }
        };
        row_items(ui, y, up, true);
        y += 56.0;
        ui.label(Rect::new(right.x, y, right.w, 18.0), &tr("Tokens it suppresses"), 12.0, Font::Bold, t.ink2);
        y += 20.0;
        row_items(ui, y, down, false);
        y += 60.0;
        // Steering.
        ui.label(Rect::new(right.x, y, 140.0, 20.0), &trf("Steer: strength {}", &[&format!("{:.1}", self.steer)]), 12.0, Font::Bold, t.ink2);
        let mut v = self.steer;
        if ui.slider(id("features-steer"), Rect::new(right.x + 150.0, y, right.w - 270.0, 20.0), &mut v, -40.0, 40.0) {
            self.steer = v;
        }
        let steering = self.steer_job.as_mut().is_some_and(|j| j.running());
        if ui.button_enabled(Rect::new(right.right() - 110.0, y - 4.0, 110.0, 28.0), &tr("Generate"), ButtonKind::Primary, !steering) {
            self.start_steer(e.clone());
        }
        y += 30.0;
        if let Some(job) = self.steer_job.as_mut() {
            match job.done() {
                None => working(ui, Rect::new(right.x, y, right.w, 60.0), &tr("Writing with and without the feature"), 0.0),
                Some(Err(err)) => error(ui, Rect::new(right.x, y, right.w, 60.0), &err.clone()),
                Some(Ok((a, b))) => {
                    let (a, b) = (a.clone(), b.clone());
                    let h = ui.paragraph(Rect::new(right.x, y, right.w, 60.0), &trf("Without: {}", &[&a]), 12.0, Font::Regular, t.ink2);
                    ui.paragraph(Rect::new(right.x, y + h + 6.0, right.w, 60.0), &trf("With feature {}: {}", &[&f, &b]), 12.0, Font::Regular, t.ink);
                    y += h + 50.0;
                }
            }
        }
        // Max-activating examples from a scan of this feature.
        let y = y + 10.0;
        let scanned = self.scan.as_ref().is_some_and(|sc| sc.label == trf("SAE feature {}", &[&f]));
        if !scanned {
            if ui.button(Rect::new(right.x, y, 220.0, 28.0), &tr("Find examples in the corpus"), ButtonKind::Normal) {
                self.kind = 3;
                self.feature = f.to_string();
                self.start_scan(ctx);
            }
            return;
        }
        let sc = self.scan.as_mut().expect("scan");
        let running = sc.job.running();
        let (best, read, total) = sc.best.lock().map(|g| (g.0.clone(), g.1, g.2)).unwrap_or_default();
        sc.pieces = best.examples.iter().map(|x| pieces(&e, &x.tokens)).collect();
        let label = if running { trf("Max-activating examples ({} of {} windows read…)", &[&read, &total]) } else { trf("Max-activating examples ({} tokens; active on {}%)", &[&best.tokens, &format!("{:.1}", 100.0 * best.active as f64 / best.tokens.max(1) as f64)]) };
        if running {
            ui.state.animating = true;
        }
        ui.label(Rect::new(right.x, y, right.w, 18.0), &label, 12.0, Font::Bold, t.ink2);
        let pcs = sc.pieces.clone();
        draw_examples(ui, id("features-sae-examples"), Rect::new(right.x, y + 22.0, right.w, right.bottom() - y - 22.0), &best.examples, &pcs);
    }

    fn draw_train(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect, engine: Option<Arc<Engine>>) {
        let t = ui.theme.clone();
        let Some(e) = engine else { return };
        let (row, rest) = area.take_top(40.0);
        let l = layer_slider(ui, Rect::new(row.x, row.y, row.w, 30.0), "features-train-layer", &mut ctx.ws, e.model.layers(), e.model.layers() / 2);
        ctx.ws.layer = Some(l);
        let (row2, rest) = rest.take_top(44.0);
        let sizes = [512usize, 1024, 2048, 4096, 8192];
        let names: Vec<String> = sizes.iter().map(|s| trf("{} features", &[s])).collect();
        let chosen = sizes.iter().position(|&s| s == self.train_features).unwrap_or(2);
        if let Some(i) = ui.dropdown(id("features-train-size"), Rect::new(row2.x, row2.y, 150.0, 30.0), &names, chosen) {
            self.train_features = sizes[i];
        }
        let arch = [mark("TopK"), mark("ReLU + L1")];
        if let Some(i) = crate::components::segmented(ui, Rect::new(row2.x + 160.0, row2.y, 200.0, 30.0), &arch, usize::from(self.train_relu)) {
            self.train_relu = i == 1;
        }
        if !self.train_relu {
            ui.label(Rect::new(row2.x + 370.0, row2.y + 7.0, 20.0, 18.0), "k", 12.0, Font::Regular, t.ink2);
            ui.text_field(id("features-train-k"), Rect::new(row2.x + 386.0, row2.y, 60.0, 30.0), &mut self.train_k, "32");
        }
        let steps = [200usize, 600, 1500, 4000];
        let snames: Vec<String> = steps.iter().map(|s| trf("{} steps", &[s])).collect();
        let sc = steps.iter().position(|&s| s == self.train_steps).unwrap_or(1);
        if let Some(i) = ui.dropdown(id("features-train-steps"), Rect::new(row2.x + 456.0, row2.y, 130.0, 30.0), &snames, sc) {
            self.train_steps = steps[i];
        }
        let running = self.train.as_mut().is_some_and(|j| j.0.running());
        let b = Rect::new(row2.right() - 120.0, row2.y, 120.0, 30.0);
        if running {
            if ui.button(b, &tr("Stop"), ButtonKind::Normal) {
                if let Some((j, _)) = &self.train {
                    j.cancel();
                }
            }
        } else if ui.button(b, &tr("Train"), ButtonKind::Primary) {
            self.start_train(ctx, e.clone());
        }
        let (from, _) = corpus_texts(ctx);
        let (info, rest) = rest.take_top(26.0);
        let Some((job, curves)) = self.train.as_mut() else {
            ui.label(info, &trf("Collects up to 20,000 activations after the chosen layer from {}, then trains with Adam, resampling dead features.", &[&from]), 12.0, Font::Regular, t.muted);
            return;
        };
        let (f, msg) = job.progress.get();
        let curves = curves.clone();
        let done = job.done().cloned();
        let status = match done {
            None => {
                ui.state.animating = true;
                format!("{msg} · {:.0}%", f * 100.0)
            }
            Some(Ok(dir)) => {
                if self.sae.as_ref().and_then(|s| s.source.as_ref()).map(|p| p.display().to_string()) != Some(dir.clone()) && self.sae_note != dir {
                    self.load_sae(&dir);
                    if self.sae.is_none() {
                        self.sae_note = dir.clone();
                    }
                }
                trf("Saved in {} (SAELens layout) and loaded", &[&dir])
            }
            Some(Err(err)) => err,
        };
        ui.label(info, &status, 12.0, Font::Bold, t.ink);
        let pts = curves.lock().map(|c| c.clone()).unwrap_or_default();
        if pts.is_empty() {
            return working(ui, rest, &msg, f);
        }
        let steps: Vec<usize> = pts.iter().map(|p| p.step).collect();
        let grid = rest.pad(0.0, 6.0, 0.0, 0.0);
        let cells: Vec<Rect> = grid.rows(2, 16.0).into_iter().flat_map(|r| r.columns(2, 16.0)).collect();
        let mse: Vec<f32> = pts.iter().map(|p| p.mse).collect();
        let l0: Vec<f32> = pts.iter().map(|p| p.l0).collect();
        let ev: Vec<f32> = pts.iter().map(|p| p.explained).collect();
        let dead: Vec<f32> = pts.iter().map(|p| p.dead).collect();
        mini_chart(ui, cells[0], &tr("Reconstruction MSE"), &mse, &steps, t.series);
        mini_chart(ui, cells[1], &tr("L0 (active features per token)"), &l0, &steps, t.diverging(-0.75));
        mini_chart(ui, cells[2], &tr("Explained variance"), &ev, &steps, t.diverging(0.85));
        mini_chart(ui, cells[3], &tr("Dead features (fraction)"), &dead, &steps, t.muted);
    }

    fn draw_metrics(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect, encoder: bool) {
        let t = ui.theme.clone();
        let (row, rest) = area.take_top(40.0);
        let running = self.metrics.as_mut().is_some_and(|j| j.running());
        if ui.button_enabled(Rect::new(row.x, row.y, 120.0, 30.0), &tr("Compute"), ButtonKind::Primary, !running) {
            self.start_metrics(ctx);
        }
        if !encoder {
            if ui.button(Rect::new(row.x + 128.0, row.y, 190.0, 30.0), &tr("Compare with checkpoint…"), ButtonKind::Normal) {
                self.picking = Some("other");
                modeldive_ui::request_open(true);
            }
            let o = self.other.clone().map(|o| trf("Drift against {}", &[&o])).unwrap_or_else(|| tr("Pick another checkpoint of the same model (a fine-tune) to measure drift per layer."));
            ui.label(Rect::new(row.x + 328.0, row.y + 7.0, row.w - 328.0, 18.0), &o, 12.0, Font::Regular, t.ink2);
        }
        let Some(job) = self.metrics.as_mut() else {
            return empty(ui, rest, &tr("Representation metrics"), &tr("Linear CKA compares what two layers (or two models) represent on the same inputs: 1 means the same up to a rotation and scale."));
        };
        let res = match job.done() {
            None => {
                let (f, m) = job.progress.get();
                return working(ui, rest, &if m.is_empty() { tr("Reading the corpus") } else { m.clone() }, f);
            }
            Some(Err(err)) => return error(ui, rest, &err.clone()),
            Some(Ok(r)) => r.clone(),
        };
        let (left, right) = ui.lead(rest.pad(0.0, 6.0, 0.0, 0.0), (rest.w * 0.5).min(rest.h + 40.0));
        let right = if ui.state.rtl { right.pad(0.0, 0.0, 16.0, 0.0) } else { right.pad(16.0, 0.0, 0.0, 0.0) };
        ui.label(Rect::new(left.x, left.y, left.w, 18.0), &trf("Linear CKA between layers ({} {})", &[&res.tokens, &if encoder { tr("texts, mean-pooled") } else { tr("tokens") }]), 12.0, Font::Bold, t.ink2);
        let side = (left.w - 20.0).min(left.h - 40.0).max(80.0);
        let n = res.states;
        charts::heatmap_dir(ui, Rect::new(left.x, left.y + 22.0, side, side), &res.cka, n, n, false, ui.state.rtl, &|a, b, v| trf("{} vs {}: CKA {}", &[&if a == 0 { tr("embed") } else { trf("layer {}", &[&(a - 1)]) }, &if b == 0 { tr("embed") } else { trf("layer {}", &[&(b - 1)]) }, &format!("{v:.3}")]));
        if !res.drift.is_empty() {
            let cka: Vec<f32> = res.drift.iter().map(|d| d.0).collect();
            let cos: Vec<f32> = res.drift.iter().map(|d| d.1).collect();
            ui.label(Rect::new(right.x, right.y, right.w, 18.0), &tr("Drift per layer against the other checkpoint (same tokens)"), 12.0, Font::Bold, t.ink2);
            let (a, b) = (tr("CKA"), tr("mean cosine"));
            charts::line_chart(ui, Rect::new(right.x, right.y + 22.0, right.w, 240.0), &[Series { name: &a, values: &cka, color: t.series }, Series { name: &b, values: &cos, color: t.diverging(-0.75) }], &|i| if i == 0 { tr("embed") } else { format!("{}", i - 1) });
        }
        if let Some(c) = &res.classes {
            let sep: Vec<f32> = c.get("separation").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_f64).map(|v| v as f32).collect()).unwrap_or_default();
            ui.label(Rect::new(right.x, right.y, right.w, 18.0), &tr("Class separation per layer (between- / within-class variance of pooled states)"), 12.0, Font::Bold, t.ink2);
            let name = tr("separation");
            charts::line_chart(ui, Rect::new(right.x, right.y + 22.0, right.w, 200.0), &[Series { name: &name, values: &sep, color: t.series }], &|i| if i == 0 { tr("embed") } else { format!("{}", i - 1) });
            let mut y = right.y + 232.0;
            for cl in c.get("classes").and_then(Json::as_array).unwrap_or(&[]) {
                let name = cl.get("class").and_then(Json::as_str).unwrap_or("");
                let count = cl.get("count").and_then(Json::as_i64).unwrap_or(0);
                let last = cl.get("mean_norm").and_then(Json::as_array).and_then(|a| a.last()).and_then(Json::as_f64).unwrap_or(0.0);
                ui.label(Rect::new(right.x, y, right.w, 18.0), &trf("{}: {} examples, mean norm at the last layer {}", &[&name, &count, &format!("{last:.2}")]), 12.0, Font::Regular, t.ink2);
                y += 20.0;
            }
        }
        let _ = softmax_vec;
    }
}
