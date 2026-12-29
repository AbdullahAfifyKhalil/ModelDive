//! Live: watch the model think while it writes.
//!
//! Every token the model writes is recorded with a summary of its insides: where its attention
//! went, what each layer would have said, how sharp every head was, which experts it used. The
//! stage plays those steps back as they arrive, or slower, and shows them four ways:
//!
//! - Galaxy: the vocabulary flattened onto the embedding table's two main directions; each token
//!   lights up where it lives, with links to what it attended to and a trail of the answer.
//! - 3D: the same space on three directions, turning slowly; drag to orbit.
//! - Text: the prompt and answer as text, coloured by confidence, with arcs to what each token
//!   looked at.
//! - Layers: one row per layer for the current token: its guess so far, what it attended to,
//!   how sharp its heads were and how large the residual stream has grown.
//!
//! Panels below follow the same step: the token log, layer guesses, the choices it weighed,
//! every head's focus, its confidence, and its experts or residual stream.

use crate::lang::{mark, tr, trf};
use std::sync::Arc;

use modeldive_engine::inspect::{Flow, Live, Sampling, Session};
use modeldive_engine::template::Message;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Key, Ui};

use super::{error, need_engine, working, View};

mod equations;
mod galaxy;
#[path = "../live_neurons.rs"]
mod neurons;
mod panels;

use panels::*;
use crate::jobs::{Job, Stream};
use crate::util;
use crate::{Ctx, Engine};

// A fixed night palette: this view is a picture of the inside, not a page.
const BG: u32 = 0x07080b;
const PANEL: u32 = 0x0d0f13;
const INK: u32 = 0xe9e7e0;
const MUTED: u32 = 0x7b7a74;
const ACCENTS: [u32; 6] = [0xf08a4b, 0x2fd0b0, 0x5aa0ff, 0xe0558a, 0xf2d14b, 0x9b7cf0];
const ORANGE: u32 = ACCENTS[0];
const TEAL: u32 = ACCENTS[1];
const BLUE: u32 = ACCENTS[2];
const PINK: u32 = ACCENTS[3];
const GOLD: u32 = ACCENTS[4];

fn c(v: u32) -> Color {
    modeldive_ui::scene::hex(v)
}

fn white(a: f32) -> Color {
    modeldive_ui::scene::glow(a)
}

/// Playback speeds in tokens per second; 0 shows each token the moment it is written.
const PACES: [(&str, f32); 7] = [(mark("live"), 0.0), ("16/s", 16.0), ("8/s", 8.0), ("4/s", 4.0), ("2/s", 2.0), ("1/s", 1.0), ("½/s", 0.5)];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Galaxy,
    Space,
    Text,
    Layers,
    /// Recurrent models: tokens on a belt, one persistent state lane per layer.
    Conveyor,
    /// The neurons firing on the token on stage, direct logit attribution per head and neuron,
    /// raw K/V, gradients, quantisation error and the interventions with their effect.
    Neurons,
    /// The real-data scene (the headset's) drawn on the desktop: shaded, walkable, editable.
    Scene,
    /// The running calculation as living equations with its real numbers (`eqflow`).
    Equations,
    /// Google DeepMind CellGemma single-cell perturbation mode (Context + Perturbation → Residual Response).
    Cell,
}

const MODES: [(&str, Mode); 7] = [(mark("Galaxy"), Mode::Galaxy), ("3D", Mode::Space), (mark("Text"), Mode::Text), (mark("Layers"), Mode::Layers), (mark("Neurons"), Mode::Neurons), (mark("Scene"), Mode::Scene), (mark("Equations"), Mode::Equations)];
const MODES_CELL: [(&str, Mode); 8] = [(mark("Galaxy"), Mode::Galaxy), ("3D", Mode::Space), (mark("Text"), Mode::Text), (mark("Layers"), Mode::Layers), (mark("Neurons"), Mode::Neurons), (mark("Scene"), Mode::Scene), (mark("Equations"), Mode::Equations), (mark("Cell"), Mode::Cell)];
/// The styles for attention-free models (no look-back to draw).
const RECUR_MODES: [(&str, Mode); 4] = [(mark("Conveyor"), Mode::Conveyor), (mark("Text"), Mode::Text), (mark("Layers"), Mode::Layers), (mark("Equations"), Mode::Equations)];
/// What the headset scene colours its parts by (`options colour=`).
pub(crate) const COLOUR_BY: [&str; 6] = ["default", "activation", "dla", "gradient", "quant", "kv"];

/// How many layers the logit lens reads at every step.
const GUESSES: [&str; 3] = [mark("off"), mark("some"), mark("every layer")];

// ---------------------------------------------------------------------------------------------
// The galaxy

struct Star {
    p: [f32; 3],
    bright: f32,
    color: Color,
}

/// The vocabulary on the embedding table's three main directions.
pub struct Galaxy {
    mean: Vec<f32>,
    axes: Vec<Vec<f32>>,
    scale: Vec<f32>,
    stars: Vec<Star>,
    /// Every token id's place (three coordinates each; at most `CLOUD_MAX` ids), for the
    /// headset's embedding space.
    cloud: Vec<f32>,
}

/// Token ids placed in the embedding cloud.
const CLOUD_MAX: usize = 200_000;

impl Galaxy {
    fn build(engine: &Engine) -> Galaxy {
        let embed = &engine.model.embed;
        let (rows, d) = (embed.rows, embed.cols);
        let sample = rows.min(12000);
        let mut x = vec![0f32; sample * d];
        for i in 0..sample {
            embed.row(i * rows / sample, &mut x[i * d..(i + 1) * d]);
        }
        let mut mean = vec![0f32; d];
        for row in x.chunks(d) {
            for (m, v) in mean.iter_mut().zip(row) {
                *m += v / sample as f32;
            }
        }
        for row in x.chunks_mut(d) {
            for (v, m) in row.iter_mut().zip(&mean) {
                *v -= m;
            }
        }
        // Main directions by power iteration on XᵀX, each kept orthogonal to the ones before.
        let mut axes: Vec<Vec<f32>> = Vec::new();
        for k in 0..3 {
            let mut v: Vec<f32> = (0..d).map(|i| ((i * 7919 + k * 104729) % 1000) as f32 / 1000.0 - 0.5).collect();
            for _ in 0..20 {
                let mut next = vec![0f32; d];
                for row in x.chunks(d) {
                    let s: f32 = row.iter().zip(&v).map(|(a, b)| a * b).sum();
                    for (n, a) in next.iter_mut().zip(row) {
                        *n += a * s;
                    }
                }
                for prev in &axes {
                    let dot: f32 = next.iter().zip(prev).map(|(a, b)| a * b).sum();
                    for (n, a) in next.iter_mut().zip(prev) {
                        *n -= dot * a;
                    }
                }
                let norm = next.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                v = next.iter().map(|a| a / norm).collect();
            }
            axes.push(v);
        }
        let pts: Vec<[f32; 3]> = x.chunks(d).map(|row| [0, 1, 2].map(|k| row.iter().zip(&axes[k]).map(|(a, b)| a * b).sum())).collect();
        let scale: Vec<f32> = (0..3).map(|k| 1.0 / (pts.iter().map(|p| p[k] * p[k]).sum::<f32>() / pts.len().max(1) as f32).sqrt().max(1e-9)).collect();
        let stars = pts
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let q = [squash(p[0] * scale[0]), squash(p[1] * scale[1]), squash(p[2] * scale[2])];
                // Colour by direction from the centre gives the nebulae their hues.
                let angle = q[1].atan2(q[0]) + std::f32::consts::PI;
                let group = ((angle / std::f32::consts::TAU * 6.0) as usize).min(5);
                let bright = 0.25 + (((i * 2654435761) % 1000) as f32 / 1000.0).powi(3) * 0.75;
                Star { p: q, bright, color: c(ACCENTS[group]).mix(Color::WHITE, 0.35) }
            })
            .collect();
        let mut g = Galaxy { mean, axes, scale, stars, cloud: Vec::new() };
        let mut cloud = Vec::with_capacity(rows.min(CLOUD_MAX) * 3);
        for i in 0..rows.min(CLOUD_MAX) {
            cloud.extend_from_slice(&g.place(engine, i as u32));
        }
        g.cloud = cloud;
        g
    }

    fn place(&self, engine: &Engine, token: u32) -> [f32; 3] {
        let d = engine.model.embed.cols;
        let mut row = vec![0f32; d];
        engine.model.embed.row((token as usize).min(engine.model.embed.rows - 1), &mut row);
        [0, 1, 2].map(|k| squash(row.iter().zip(&self.mean).zip(&self.axes[k]).map(|((v, m), x)| (v - m) * x).sum::<f32>() * self.scale[k]))
    }
}

/// Keep the crowded middle readable and pull far outliers in.
fn squash(v: f32) -> f32 {
    v.signum() * (1.0 + v.abs()).ln() * 1.6
}

// ---------------------------------------------------------------------------------------------
// What is kept of each step

/// One token, read or written, with a compact summary of the step that wrote it.
pub(crate) struct Token {
    pub(crate) id: u32,
    pub(crate) text: String,
    at: [f32; 3],
    pub(crate) prompt: bool,
    /// Template markers like <|im_start|>: shown dimmed, never labelled in space.
    pub(crate) special: bool,
    pub(crate) p: f32,
    entropy: f32,
    alternatives: Vec<(String, f32)>,
    time: f64,
    pub(crate) look: Option<Box<Look>>,
}

/// Tokens whose full residual and MLP vectors stay in memory (≈ 350 KB each for a 1.5B model).
const KEEP_VECTORS: usize = 48;

/// The inside of one step, reduced to what the screens show (a few KB, not the full trace).
pub(crate) struct Look {
    /// Where the token looked: over every earlier position, averaged over the heads of the
    /// last third of the attention layers.
    focus: Vec<f32>,
    /// Per attention layer: (layer, each head's largest weight).
    heads: Vec<(usize, Vec<f32>)>,
    /// Per attention layer: (layer, the four positions it looked at most, averaged over heads).
    layer_top: Vec<(usize, Vec<(usize, f32)>)>,
    /// Logit lens: (state index, 0 = embedding; guess; probability).
    lens: Vec<(usize, String, f32)>,
    /// Per MoE layer: the experts chosen and their weights.
    experts: Vec<(usize, Vec<(usize, f32)>)>,
    /// Size of the residual stream after the embedding and each layer.
    norms: Vec<f32>,
    seconds: f64,
    /// Recurrent layers: their state at this token.
    memory: Vec<modeldive_engine::inspect::LayerMemory>,
    /// Per attention layer, per head: its three strongest positions (position, weight).
    head_top: Vec<(usize, Vec<Vec<(usize, f32)>>)>,
    /// Per attention layer: each head's output size (what it wrote).
    head_out: Vec<Vec<f32>>,
    /// Residual stream per layer (embedding first) and MLP output per layer, full hidden size.
    residual: Vec<Vec<f32>>,
    ffn: Vec<Vec<f32>>,
    /// Logit lens top five per state (state index, [(guess, p)]).
    lens_top: Vec<(usize, Vec<(String, f32)>)>,
    /// KV cache: per attention layer, each cached key's size.
    kv: Vec<Vec<f32>>,
    /// Round four: the strongest MLP intermediate neurons per dense layer (with DLA), raw K/V of
    /// this token per layer, each head's direct logit attribution, and what capturing them cost.
    pub(crate) neurons: Vec<modeldive_engine::inspect::LiveNeurons>,
    pub(crate) kv_raw: Vec<(Vec<f32>, Vec<f32>)>,
    pub(crate) head_dla: Vec<Vec<f32>>,
    pub(crate) capture_seconds: f64,
    pub(crate) capture_bytes: usize,
}

impl Look {
    fn of(live: &Live, decode: &dyn Fn(u32) -> String) -> Look {
        let total = live.position + 1;
        let layers: Vec<(usize, &Vec<f32>)> = live.attention.iter().enumerate().filter(|(_, a)| !a.is_empty()).collect();
        let mut focus = vec![0f32; total];
        let mut count = 0.0;
        let mut heads = Vec::new();
        let mut layer_top = Vec::new();
        let mut head_top = Vec::new();
        let late = layers.len() * 2 / 3;
        for (k, (layer, a)) in layers.iter().enumerate() {
            let n = a.len() / total.max(1);
            let mut mean = vec![0f32; total];
            let mut sharp = Vec::with_capacity(n);
            let mut tops = Vec::with_capacity(n);
            for h in 0..n {
                let row = &a[h * total..(h + 1) * total];
                sharp.push(row.iter().cloned().fold(0.0, f32::max));
                let mut o: Vec<usize> = (0..row.len()).collect();
                o.sort_by(|x, y| row[*y].total_cmp(&row[*x]));
                tops.push(o.into_iter().take(3).map(|i| (i, row[i])).collect());
                for (m, w) in mean.iter_mut().zip(row) {
                    *m += w / n as f32;
                }
            }
            if k >= late {
                for (f, m) in focus.iter_mut().zip(&mean) {
                    *f += m;
                }
                count += 1.0;
            }
            let mut order: Vec<usize> = (0..total).collect();
            order.sort_by(|x, y| mean[*y].total_cmp(&mean[*x]));
            layer_top.push((*layer, order.iter().take(4).map(|&i| (i, mean[i])).collect()));
            heads.push((*layer, sharp));
            head_top.push((*layer, tops));
        }
        if count > 0.0 {
            focus.iter_mut().for_each(|f| *f /= count);
        }
        let lens = live.lens.iter().enumerate().filter(|(_, (t, _))| *t != u32::MAX).map(|(i, (t, p))| (i, decode(*t), *p)).collect();
        let experts = live
            .routing
            .iter()
            .enumerate()
            .filter(|(_, r)| !r.is_empty())
            .map(|(layer, r)| {
                let mut order: Vec<usize> = (0..r.len()).collect();
                order.sort_by(|x, y| r[*y].total_cmp(&r[*x]));
                (layer, order.iter().take(8).filter(|&&e| r[e] > 0.0).map(|&e| (e, r[e])).collect())
            })
            .collect();
        let lens_top = live.lens_top.iter().enumerate().filter(|(_, t)| !t.is_empty()).map(|(i, t)| (i, t.iter().map(|(k, p)| (decode(*k), *p)).collect())).collect();
        Look { focus, heads, layer_top, lens, experts, norms: live.norms.clone(), seconds: live.seconds, memory: live.memory.clone(), head_top, head_out: live.head_out.clone(), residual: live.residual.clone(), ffn: live.ffn.clone(), lens_top, kv: live.kv.clone(), neurons: live.neurons.clone(), kv_raw: live.kv_raw.clone(), head_dla: live.head_dla.clone(), capture_seconds: live.capture_seconds, capture_bytes: live.capture_bytes }
    }
}

fn is_special(s: &str) -> bool {
    let t = s.trim();
    t.len() > 2 && ((t.starts_with('<') && t.ends_with('>')) || (t.starts_with('[') && t.ends_with(']') && t.chars().all(|c| !c.is_lowercase())))
}

enum Event {
    Prompt(Vec<Token>),
    Token(Box<Token>),
    Failed(String),
    /// With interventions on: the answer the unchanged model writes (same sampling), to compare.
    Baseline(String),
    /// The interventions as this run applies them (patches read from the other prompt).
    Setup(Box<modeldive_engine::model::Controls>),
    /// The prompt's own columns: (token index, the inside of the pass that led to it).
    Prefill(Vec<(usize, Look)>),
}

// ---------------------------------------------------------------------------------------------
// The view

pub struct LiveView {
    prompt: String,
    sync: crate::workspace::PromptSync,
    galaxy: Option<Job<Arc<Galaxy>>>,
    /// For the headset's tokenization and embedding spaces: the engine of the last run, and the
    /// neighbours last looked up (token id → nearest rows by cosine).
    xr_engine: Option<Arc<Engine>>,
    xr_near: std::sync::Mutex<Option<(u32, Vec<(usize, f32)>)>>,
    /// The vocabulary's cloud, made once per model: (engine, points, length) and its node.
    xr_cloud: std::sync::Mutex<Option<((usize, usize, usize), crate::xr::scene::Node)>>,
    /// Headset scene: the guess after every layer for the token on stage, worked out after the
    /// fact from its kept residual stream (round eight; see `xr_lens`).
    xr_lens: std::sync::Mutex<XrLens>,
    stream: Option<Stream<Event>>,
    tokens: Vec<Token>,
    prompt_len: usize,
    failure: Option<String>,
    // Playback.
    shown: usize,
    changed_at: f64,
    budget: f32,
    pace: usize,
    playing: bool,
    scrubbing: bool,
    // What to show.
    mode: Mode,
    stars: bool,
    trail: bool,
    links: bool,
    labels: bool,
    panels: bool,
    panels_user_toggled: bool,
    // Camera.
    follow: bool,
    camera: (f32, f32),
    zoom: f32,
    zoom_target: f32,
    anchor: Option<(f32, f32)>,
    yaw: f32,
    pitch: f32,
    dragging: Option<(f32, f32)>,
    text_scroll: f32,
    text_target: f32,
    // Time.
    clock: std::time::Instant,
    last: f64,
    dt: f32,
    t: f64,
    started: f64,
    draw_ms: f32,
    // Recording.
    #[cfg(target_os = "macos")]
    recorder: Option<modeldive_ui::mac::video::Recorder>,
    rec_request: bool,
    rec_started: f64,
    /// The assistant asked for a run.
    autorun: bool,
    /// The model that wrote the last run (for the results history).
    model_name: String,
    /// A token position handed over by another view, to put on stage once it exists.
    seek: Option<usize>,
    /// The app-wide clock (`Workspace::clock`): the revision last seen and the position last sent.
    clock_rev: u64,
    last_tick: Option<usize>,
    ws_token_seen: Option<usize>,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    last_recording: Option<String>,
    /// Last synced `(live_pace, live_guesses, temperature, max_tokens, advanced)` from `Settings`.
    synced_settings: Option<(usize, usize, f32, usize, bool)>,
    // Settings.
    temperature: f32,
    max_tokens: usize,
    guesses: usize,
    chat: bool,
    /// The text-to-text style, for encoder–decoder models.
    t2t: super::live_t2t::LiveT2t,
    /// Diffusion style (Stable Diffusion pipelines).
    sd: super::live_sd::LiveSd,
    clip: super::live_clip::LiveClip,
    vlm: super::live_vlm::LiveVlm,
    audio: super::live_audio::LiveAudio,
    speak: super::live_speak::LiveSpeak,
    rl: super::live_rl::LiveRl,
    ts: super::live_ts::LiveTs,
    gnn: super::live_gnn::LiveGnn,
    rec: super::live_rec::LiveRec,
    gen: super::live_gen::LiveGen,
    /// The model mixes tokens without attention (Mamba, RWKV): conveyor style.
    recurrent: bool,
    /// The engine last drawn with (the headset reads its weights) and the weight terrains made
    /// from it, per layer.
    engine_seen: Option<Arc<crate::Engine>>,
    /// Interventions applied to the next runs (action `intervene`).
    controls: modeldive_engine::model::Controls,
    terrain: std::sync::Mutex<std::collections::HashMap<usize, Arc<Vec<crate::xr::families::WeightMap>>>>,
    /// Token colours from a PCA of the residual stream per state (key, colours per token × state).
    pca: std::sync::Mutex<(u64, Arc<Vec<Vec<[u8; 3]>>>)>,
    // Round four.
    /// Strongest MLP neurons kept per token and layer (0 = no neuron/KV/DLA capture).
    neurons_k: usize,
    /// What the headset scene colours by (one of `COLOUR_BY`).
    colour_by: &'static str,
    /// Activation patching from another run: (source prompt, layer); the source's residual at
    /// its last prompt position replaces this run's at its last prompt position after the layer.
    patch_source: Option<(String, usize)>,
    /// The interventions in effect, in words.
    intervention_log: Vec<String>,
    /// The unchanged model's answer to the same prompt when interventions are on.
    baseline: Option<String>,
    /// One backward pass for the token on stage; per-layer quantisation error.
    pub(crate) grad: Option<Job<Arc<neurons::GradResult>>>,
    pub(crate) quant: Option<Job<Arc<Vec<(f32, String)>>>>,
    /// The desktop 3-D scene (Scene style).
    pub(crate) scene3d: super::live_scene3d::Scene3d,
    /// Google DeepMind CellGemma live single-cell perturbation stage (`Mode::Cell`).
    cell: super::live_cell::LiveCell,
    /// The Equations style, whether another family's Live shows it, and what it last followed.
    eq: equations::Equations,
    eq_on: bool,
    eq_synced: bool,
    eq_layer_seen: Option<usize>,
    /// Counts runs: the style's own pass starts over with each.
    run_no: usize,
    /// True when the currently open model is a detected CellGemma model (shows the `Cell` mode tab).
    has_cellgemma: bool,
}

impl Default for LiveView {
    fn default() -> Self {
        let mode = match std::env::var("MODELDIVE_LIVE_MODE").as_deref() {
            Ok("3d") => Mode::Space,
            Ok("text") => Mode::Text,
            Ok("layers") => Mode::Layers,
            Ok("conveyor") => Mode::Conveyor,
            Ok("neurons") => Mode::Neurons,
            Ok("scene") => Mode::Scene,
            Ok("equations") => Mode::Equations,
            Ok("cell") | Ok("cellgemma") => Mode::Cell,
            _ => Mode::Galaxy,
        };
        LiveView {
            prompt: std::env::var("MODELDIVE_LIVE_PROMPT").unwrap_or_else(|_| "Explain in three sentences how a transformer decides the next word.".into()),
            sync: Default::default(),
            galaxy: None,
            xr_engine: None,
            xr_near: std::sync::Mutex::new(None),
            xr_cloud: std::sync::Mutex::new(None),
            xr_lens: std::sync::Mutex::new(XrLens::default()),
            stream: None,
            tokens: Vec::new(),
            prompt_len: 0,
            failure: None,
            shown: 0,
            changed_at: 0.0,
            budget: 0.0,
            pace: 0,
            playing: true,
            scrubbing: false,
            mode,
            stars: true,
            trail: true,
            links: true,
            labels: true,
            panels: true,
            panels_user_toggled: false,
            follow: true,
            camera: (0.0, 0.0),
            zoom: 1.0,
            zoom_target: 1.0,
            anchor: None,
            yaw: 0.6,
            pitch: 0.35,
            dragging: None,
            text_scroll: 0.0,
            text_target: 0.0,
            clock: std::time::Instant::now(),
            last: 0.0,
            dt: 0.0,
            t: 0.0,
            started: 0.0,
            draw_ms: 0.0,
            #[cfg(target_os = "macos")]
            recorder: None,
            rec_request: std::env::var_os("MODELDIVE_RECORD").is_some(),
            rec_started: 0.0,
            autorun: false,
            model_name: String::new(),
            seek: None,
            clock_rev: 0,
            last_tick: None,
            ws_token_seen: None,
            last_recording: None,
            synced_settings: None,
            temperature: 0.7,
            max_tokens: 400,
            guesses: if mode == Mode::Layers { 2 } else { 1 },
            chat: true,
            t2t: Default::default(),
            sd: Default::default(),
            clip: Default::default(),
            vlm: super::live_vlm::LiveVlm::new(),
            audio: super::live_audio::LiveAudio::new(),
            speak: super::live_speak::LiveSpeak::new(),
            rl: super::live_rl::LiveRl::new(),
            ts: super::live_ts::LiveTs::new(),
            gnn: super::live_gnn::LiveGnn::new(),
            rec: super::live_rec::LiveRec::new(),
            gen: super::live_gen::LiveGen::new(),
            recurrent: false,
            engine_seen: None,
            controls: Default::default(),
            terrain: Default::default(),
            pca: Default::default(),
            neurons_k: std::env::var("MODELDIVE_LIVE_NEURONS").ok().and_then(|v| v.parse().ok()).unwrap_or(16),
            colour_by: "default",
            // Snapshots/tests: MODELDIVE_LIVE_PATCH="layer|other prompt" starts with a patch.
            patch_source: std::env::var("MODELDIVE_LIVE_PATCH").ok().and_then(|v| v.split_once('|').and_then(|(l, p)| Some((p.to_string(), l.parse().ok()?)))),
            intervention_log: std::env::var("MODELDIVE_LIVE_PATCH").ok().map(|v| vec![format!("patched from {v:?}")]).unwrap_or_default(),
            baseline: None,
            grad: None,
            quant: None,
            scene3d: Default::default(),
            cell: Default::default(),
            eq: Default::default(),
            eq_on: mode == Mode::Equations,
            eq_synced: std::env::var_os("MODELDIVE_LIVE_MODE").is_some(),
            eq_layer_seen: None,
            run_no: 0,
            has_cellgemma: false,
        }
    }
}

impl LiveView {
    fn start(&mut self, engine: Arc<Engine>, galaxy: Arc<Galaxy>) {
        self.xr_engine = Some(engine.clone());
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
        self.tokens.clear();
        self.prompt_len = 0;
        self.failure = None;
        self.model_name = engine.model.model_type.clone();
        self.shown = 0;
        self.budget = 0.0;
        self.playing = true;
        self.started = self.clock.elapsed().as_secs_f64();
        let text = self.prompt.clone();
        let chat = self.chat && engine.template.is_some();
        let sampling = Sampling { temperature: self.temperature, ..Sampling::default() };
        self.run_no += 1;
        self.eq.sampling = sampling.clone();
        self.eq.ready = false;
        let max_tokens = self.max_tokens.clamp(16, 4096);
        let mut controls = self.controls.clone();
        controls.capture_neurons = self.neurons_k;
        let patch_source = self.patch_source.clone();
        self.baseline = None;
        self.grad = None;
        let lens_every = match self.guesses {
            0 => 0,
            1 => (engine.model.layers() / 5).max(1),
            _ => 1,
        };
        let clock = self.clock;
        let started = self.started;
        self.stream = Some(Stream::spawn_model(move |send, p| {
            p.set(0.0, tr("Tokenizing the prompt"));
            let ids = if chat { super::run::prompt(&engine, &[Message { role: "user".into(), content: text }], false) } else { engine.tokenizer.with_start(engine.tokenizer.encode(&text)) };
            let decode = |i: u32| util::visible(&engine.tokenizer.decode(&[i], false));
            let prompt = ids
                .iter()
                .map(|&i| {
                    let text = decode(i);
                    Token { id: i, special: is_special(&text), text, at: galaxy.place(&engine, i), prompt: true, p: 1.0, entropy: 0.0, alternatives: Vec::new(), time: 0.0, look: None }
                })
                .collect();
            send(Event::Prompt(prompt));
            let stop = super::run::stop_tokens(&engine);
            let mut session = Session::new(&engine.model);
            // Activation patching: the source prompt's residual (same template) at its last
            // position, after the chosen layer, replaces this prompt's at its last position.
            let mut controls = controls;
            if let Some((source, layer)) = &patch_source {
                let src = if chat { super::run::prompt(&engine, &[Message { role: "user".into(), content: source.clone() }], false) } else { engine.tokenizer.with_start(engine.tokenizer.encode(source)) };
                let layer = (*layer).min(engine.model.layers().saturating_sub(1));
                match modeldive_engine::inspect::probe(&engine.model, &src, &Default::default(), modeldive_engine::model::Record { states: true, ..Default::default() }) {
                    // Same length: every position where the tokens differ (the classic clean /
                    // corrupted pair); otherwise the last position.
                    Ok(pr) if !src.is_empty() && !ids.is_empty() => {
                        let at: Vec<(usize, usize)> = if src.len() == ids.len() { (0..ids.len()).filter(|&i| src[i] != ids[i]).map(|i| (i, i)).collect() } else { vec![(ids.len() - 1, src.len() - 1)] };
                        for (to, from) in at {
                            controls.patches.push((layer, to, pr.state(Some(layer), from).to_vec()));
                        }
                    }
                    Ok(_) => {}
                    Err(e) => {
                        send(Event::Failed(e.to_string()));
                        return;
                    }
                }
            }
            let intervened = controls.active();
            send(Event::Setup(Box::new(modeldive_engine::model::Controls { capture_neurons: 0, ..controls.clone() })));
            // Interventions chosen in the headset or by the API (silenced heads/blocks, channel steering).
            session.controls = controls;
            let mut gen = crate::jobs::GenProgress::new(p, ids.len(), max_tokens);
            let r = session.generate_live(&ids, &sampling, max_tokens, &stop, lens_every, |step, live| {
                // The prompt's own columns (first step only): position p is what led to token p + 1.
                if !live.prefill.is_empty() {
                    send(Event::Prefill(live.prefill.iter().map(|l| (l.position + 1, Look::of(l, &decode))).collect()));
                }
                if stop.contains(&step.token) {
                    return Flow::Stop;
                }
                gen.step();
                let text = decode(step.token);
                let token = Token {
                    id: step.token,
                    special: is_special(&text),
                    text,
                    at: galaxy.place(&engine, step.token),
                    prompt: false,
                    p: step.probability,
                    entropy: step.entropy,
                    alternatives: step.alternatives.iter().map(|(i, p)| (decode(*i), *p)).collect(),
                    time: clock.elapsed().as_secs_f64() - started,
                    look: Some(Box::new(Look::of(live, &decode))),
                };
                if send(Event::Token(Box::new(token))) {
                    Flow::Continue
                } else {
                    Flow::Stop
                }
            });
            if let Err(e) = r {
                send(Event::Failed(e.to_string()));
                return;
            }
            if intervened {
                // The unchanged model on the same prompt and sampling, for the before/after.
                let mut plain = Session::new(&engine.model);
                let mut words = String::new();
                let r = plain.generate(&ids, &sampling, 48, &stop, |step| {
                    if !stop.contains(&step.token) {
                        words.push_str(&engine.tokenizer.decode(&[step.token], false));
                    }
                    Flow::Continue
                });
                if r.is_ok() {
                    send(Event::Baseline(words));
                }
            }
        }, Event::Failed).named(&tr("Live")));
    }

    fn pump(&mut self) {
        let Some(stream) = self.stream.as_mut() else { return };
        stream.pump();
        let open = stream.open;
        for ev in std::mem::take(&mut stream.items) {
            match ev {
                Event::Prompt(list) => {
                    self.prompt_len = list.len();
                    self.tokens = list;
                }
                Event::Token(t) => {
                    self.tokens.push(*t);
                    // The full hidden vectors (headset scene) are kept for the newest tokens only.
                    let n = self.tokens.len();
                    if let Some(old) = n.checked_sub(KEEP_VECTORS + 1).and_then(|i| self.tokens.get_mut(i)).and_then(|t| t.look.as_mut()) {
                        old.residual = Vec::new();
                        old.ffn = Vec::new();
                        old.kv_raw = Vec::new();
                        for n in &mut old.neurons {
                            n.field = Vec::new();
                        }
                    }
                }
                Event::Prefill(list) => {
                    for (i, look) in list {
                        if let Some(t) = self.tokens.get_mut(i).filter(|t| t.prompt) {
                            t.look = Some(Box::new(look));
                        }
                    }
                }
                Event::Setup(c) => self.eq.controls = *c,
                Event::Failed(e) => self.failure = Some(e),
                Event::Baseline(b) => self.baseline = Some(b),
            }
        }
        if !open {
            self.stream = None;
            self.record_run();
        }
    }

    /// A finished generation goes to the results history: how many tokens, how fast, how sure.
    fn record_run(&self) {
        let answer = &self.tokens[self.prompt_len.min(self.tokens.len())..];
        if answer.is_empty() || self.failure.is_some() {
            return;
        }
        let secs = answer.last().map_or(0.0, |t| t.time) - answer.first().map_or(0.0, |t| t.time);
        let rate = if secs > 0.0 { (answer.len() - 1) as f64 / secs } else { 0.0 };
        let sure = answer.iter().map(|t| t.p as f64).sum::<f64>() / answer.len() as f64;
        let title: String = self.prompt.chars().take(48).collect();
        let metrics = vec![("tokens".into(), answer.len() as f64), ("tokens per second".into(), rate), ("mean probability".into(), sure), ("temperature".into(), self.temperature as f64)];
        crate::results::append(&crate::results::Record::new("generation", &self.model_name, &title, metrics));
    }

    fn made(&self) -> usize {
        self.tokens.len() - self.prompt_len
    }

    /// Index (into `tokens`) of the token on stage: the newest one shown.
    fn head(&self) -> Option<usize> {
        if self.tokens.is_empty() {
            None
        } else if self.shown > 0 {
            Some(self.prompt_len + self.shown - 1)
        } else {
            Some(self.prompt_len.max(1) - 1)
        }
    }

    fn rate(&self) -> f32 {
        PACES[self.pace].1
    }

    /// Seconds a step takes to settle on stage.
    fn settle(&self) -> f64 {
        if self.rate() == 0.0 {
            0.22
        } else {
            (0.7 / self.rate() as f64).clamp(0.15, 1.0)
        }
    }

    /// 0 → 1 as the newest step arrives, eased.
    fn arrival(&self) -> f32 {
        let k = ((self.t - self.changed_at) / self.settle()).clamp(0.0, 1.0) as f32;
        1.0 - (1.0 - k).powi(3)
    }

    fn set_shown(&mut self, n: usize) {
        let n = n.min(self.made());
        if n != self.shown {
            self.shown = n;
            self.changed_at = self.t;
        }
    }

    fn advance(&mut self, dt: f32) {
        let made = self.made();
        if !self.playing || self.scrubbing {
            return;
        }
        if self.rate() == 0.0 {
            self.set_shown(made);
            return;
        }
        self.budget += dt * self.rate();
        while self.budget >= 1.0 && self.shown < made {
            self.budget -= 1.0;
            self.set_shown(self.shown + 1);
        }
        if self.shown >= made {
            self.budget = self.budget.min(1.0);
        }
    }

    fn moving(&self) -> bool {
        self.stream.is_some()
            || (self.playing && self.shown < self.made())
            || self.t - self.changed_at < self.settle()
            || (self.zoom - self.zoom_target).abs() > 1e-3 * self.zoom_target
            || (self.text_scroll - self.text_target).abs() > 0.5
            || self.dragging.is_some()
            || (self.mode == Mode::Space && self.spinning())
            || self.mode == Mode::Cell
    }

    /// The 3D view turns on its own while there is something to watch.
    fn spinning(&self) -> bool {
        self.stream.is_some() || (self.playing && self.shown < self.made())
    }
}

/// Whether Live shows a model by its own family's picture, with the Equations beside it.
fn family(ctx: &Ctx) -> bool {
    use crate::ModelKind as K;
    let Some(m) = ctx.model.as_ref() else { return false };
    match m.kind {
        K::ImageGeneration | K::Forecaster | K::Generative | K::Recommender | K::Gnn | K::Policy | K::SpeechToText => true,
        K::VisionEncoder => m.vlm_model || m.contrastive,
        K::TextToSpeech => m.audio_runner_kind().is_some(),
        _ => super::probe::is_seq2seq(ctx),
    }
}

impl View for LiveView {
    fn name(&self) -> &'static str {
        mark("Live")
    }
    fn group(&self) -> &'static str {
        mark("Run")
    }
    fn hint(&self) -> &'static str {
        mark("Watch the model think in real time: where each token lives, what it attends to, what every layer guesses")
    }
    fn reset(&mut self) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
        *self = LiveView::default();
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn applies(&self, kind: crate::ModelKind) -> bool {
        use crate::ModelKind::*;
        matches!(kind, TextGeneration | Unknown | Translation | VisionEncoder | ImageGeneration | SpeechToText | TextToSpeech | Policy | Forecaster | Gnn | Generative | Recommender)
    }
    fn accepts_drop(&self, path: &str) -> bool {
        if !self.audio.active {
            return false;
        }
        let lower = path.to_ascii_lowercase();
        matches!(std::path::Path::new(&lower).extension().and_then(|s| s.to_str()), Some("wav" | "mp3" | "m4a" | "aiff" | "flac" | "ogg" | "aac"))
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        if self.audio.active {
            self.audio.path = path.to_string();
        }
    }
    fn snapshot_hold(&self) -> bool {
        self.sd.snapshot_hold()
    }
    fn undo_depth(&self) -> usize {
        self.scene3d.undo_depth()
    }
    fn redo_depth(&self) -> usize {
        self.scene3d.redo_depth()
    }
    fn undo_label(&self) -> Option<String> {
        (self.scene3d.undo_depth() > 0).then(|| tr("3-D scene edit"))
    }
    fn redo_label(&self) -> Option<String> {
        (self.scene3d.redo_depth() > 0).then(|| tr("3-D scene edit"))
    }
    fn undo(&mut self, _ctx: &mut Ctx) -> Option<String> {
        self.scene3d.undo().then(|| tr("3-D scene edit"))
    }
    fn redo(&mut self, _ctx: &mut Ctx) -> Option<String> {
        self.scene3d.redo().then(|| tr("3-D scene edit"))
    }
    fn busy(&self) -> bool {
        // A run asked for (catalog, headset) starts on the next frame: keep frames coming.
        if self.autorun {
            return true;
        }
        if self.rl.active {
            return self.rl.busy();
        }
        if self.ts.active {
            return self.ts.busy();
        }
        if self.gnn.active {
            return self.gnn.busy();
        }
        if self.rec.active {
            return self.rec.busy();
        }
        if self.gen.active {
            return self.gen.busy();
        }
        if self.vlm.active {
            return self.vlm.busy();
        }
        if self.speak.active {
            return self.speak.busy() || (!self.speak.started() && std::env::var_os("MODELDIVE_AUTOSTART").is_some());
        }
        if self.audio.active {
            return self.audio.busy() || (!self.audio.started() && std::env::var_os("MODELDIVE_AUTOSTART").is_some());
        }
        // The VLM and diffusion styles count only when they are the style showing: an idle
        // vision–language state (no job yet) or diffusion state (not autostarted) of another model
        // kept snapshots of every other Live style busy until the 600 s timeout.
        self.equations_busy() || self.t2t.busy() || self.audio.busy() || (self.sd.active && self.sd.busy()) || self.clip.busy() || self.recording() || self.rec_request || self.stream.is_some() || self.galaxy.as_ref().is_some_and(|g| g.result.is_none()) || (self.tokens.is_empty() && !self.audio.started() && std::env::var_os("MODELDIVE_AUTOSTART").is_some())
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let mut r = r;
        if family(ctx) {
            let (bar, rest) = r.take_top(38.0);
            ctx.eq.switch(ui, bar.pad(0.0, 0.0, 0.0, 8.0), &mut ctx.settings);
            r = rest;
        }
        if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::ImageGeneration) {
            // Diffusion style, on the pipeline Generate uses (with whatever adapters it has).
            let Some(m) = ctx.model.as_mut() else { return };
            let loras = m.diffusion.as_ref().map(|(l, _)| l.clone()).unwrap_or_default();
            let runner = m.diffusion(&loras);
            if matches!(runner, crate::Runner::Failed(_)) {
                self.sd.load_failed();
            }
            let Some(pipe) = super::media::loading(ui, r, runner, &tr("Loading the pipeline")) else { return };
            return self.sd.draw(ui, ctx, r, pipe);
        }
        if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::VisionEncoder) {
            if crate::components::remote::run_choice(ui, ctx, r) {
                return;
            }
            if ctx.model.as_ref().is_some_and(|m| m.vlm_model) {
                let Some(m) = ctx.model.as_mut().map(|m| m.vlm()) else { return };
                let Some(model) = super::media::loading(ui, r, m, &tr("Loading the vision-language model")) else { return };
                return self.vlm.draw(ui, ctx, r, model);
            }
            if !ctx.model.as_ref().is_some_and(|m| m.contrastive) {
                return super::empty(ui, r, &tr("Live is for two-tower image–text models here"), &tr("For this image model, the See view shows each layer's patch attention."));
            }
            let Some(m) = ctx.model.as_mut().map(|m| m.clip()) else { return };
            let Some(model) = super::media::loading(ui, r, m, &tr("Loading the image–text model")) else { return };
            return self.clip.draw(ui, ctx, r, model);
        }
        if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::Forecaster) {
            if crate::components::remote::run_choice(ui, ctx, r) {
                return;
            }
            let Some(m) = ctx.model.as_mut().map(|m| m.forecaster()) else { return };
            let Some(f) = super::media::loading(ui, r, m, &tr("Loading the forecaster")) else { return };
            self.ts.active = true;
            return self.ts.draw(ui, ctx, r, f);
        }
        if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::Generative) {
            let Some(m) = ctx.model.as_mut().map(|m| m.generative()) else { return };
            let Some(g) = super::media::loading(ui, r, m, &tr("Loading the generative model")) else { return };
            self.gen.active = true;
            return self.gen.draw(ui, ctx, r, g);
        }
        if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::Recommender) {
            let Some(m) = ctx.model.as_mut().map(|m| m.rec()) else { return };
            let Some(g) = super::media::loading(ui, r, m, &tr("Loading the recommender")) else { return };
            self.rec.active = true;
            return self.rec.draw(ui, ctx, r, g);
        }
        if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::Gnn) {
            let Some(m) = ctx.model.as_mut().map(|m| m.gnn()) else { return };
            let Some(g) = super::media::loading(ui, r, m, &tr("Loading the graph network")) else { return };
            self.gnn.active = true;
            return self.gnn.draw(ui, ctx, r, g);
        }
        if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::Policy) {
            let Some(m) = ctx.model.as_mut().map(|m| m.policy()) else { return };
            let Some(p) = super::media::loading(ui, r, m, &tr("Loading the policy")) else { return };
            self.rl.active = true;
            return self.rl.draw(ui, ctx, r, p);
        }
        if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::TextToSpeech) {
            if crate::components::remote::run_choice(ui, ctx, r) {
                return;
            }
            let Some(m) = ctx.model.as_mut() else { return };
            if m.audio_runner_kind().is_none() {
                return super::empty(ui, r, &tr("Live is for MusicGen and SpeechT5 among text-to-sound models"), &tr("For this model, the Speak view shows each stage."));
            }
            let Some(a) = super::media::loading(ui, r, m.audio(), &tr("Loading the audio model")) else { return };
            self.speak.active = true;
            return self.speak.draw(ui, ctx, r, a);
        }
        if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::SpeechToText) {
            if crate::components::remote::run_choice(ui, ctx, r) {
                return;
            }
            let Some(m) = ctx.model.as_mut() else { return };
            self.audio.active = true;
            if self.audio.path.is_empty() {
                self.audio.path = std::env::var("MODELDIVE_FILE").unwrap_or_default();
            }
            let model = if m.audio_runner_kind().is_some() {
                let Some(a) = super::media::loading(ui, r, m.audio(), &tr("Loading the audio model")) else { return };
                super::live_audio::Audio::Encoder(a)
            } else {
                let Some(w) = super::media::loading(ui, r, m.listener(), &tr("Loading the speech model")) else { return };
                super::live_audio::Audio::Whisper(w)
            };
            return self.audio.draw(ui, ctx, r, model);
        }
        if super::probe::is_seq2seq(ctx) {
            if crate::components::remote::run_choice(ui, ctx, r) {
                return;
            }
            let Some(m) = ctx.model.as_mut().map(|m| m.translator()) else { return };
            let Some(model) = super::media::loading(ui, r, m, &tr("Loading the translator")) else { return };
            return self.t2t.draw(ui, ctx, r, model);
        }
        let Some(engine) = need_engine(ui, ctx, r) else { return };
        if !self.engine_seen.as_ref().is_some_and(|e| Arc::ptr_eq(e, &engine)) {
            self.engine_seen = Some(engine.clone());
            if let Ok(mut t) = self.terrain.lock() {
                t.clear();
            }
        }
        if let Some(m) = ctx.model.as_ref() {
            self.has_cellgemma = m.cellgemma.is_some();
            let folder = m.source.folder();
            let decoders = m.cellgemma.as_ref().map(|c| c.decoders.as_slice()).unwrap_or(&[]);
            self.cell.sync_model(&folder, decoders);
            if !self.has_cellgemma && self.mode == Mode::Cell && std::env::var_os("MODELDIVE_LIVE_MODE").is_none() {
                self.mode = Mode::Galaxy;
            }
            if m.cellgemma.is_some() && !self.cell.auto_activated && std::env::var_os("MODELDIVE_LIVE_MODE").is_none() {
                self.cell.auto_activated = true;
                self.mode = Mode::Cell;
                if self.tokens.is_empty() && std::env::var_os("MODELDIVE_LIVE_PROMPT").is_none() {
                    self.prompt = self.cell.query.format_prompt();
                }
            }
        }
        if !self.eq_synced {
            // The style chosen last time, in any view that has it.
            self.eq_synced = true;
            if ctx.settings.equations {
                self.mode = Mode::Equations;
            }
        }
        let recurrent = engine.model.blocks.iter().all(|b| b.attention_free()) && engine.model.blocks.iter().any(|b| b.recur.is_some() || b.mamba.is_some());
        if recurrent != self.recurrent {
            self.recurrent = recurrent;
            let forced = std::env::var("MODELDIVE_LIVE_MODE").ok();
            if recurrent && matches!(self.mode, Mode::Galaxy | Mode::Space) && forced.as_deref().is_none_or(|f| f == "conveyor") {
                self.mode = Mode::Conveyor;
            } else if !recurrent && self.mode == Mode::Conveyor {
                self.mode = Mode::Galaxy;
            }
        }
        // The stage is a dense picture with its own geometry: it is not mirrored.
        // Restore `ui.state.rtl` cleanly on every return path so split-view companion panes stay RTL.
        let prev_rtl = ui.state.rtl;
        ui.state.rtl = false;
        let now = self.clock.elapsed().as_secs_f64();
        let dt = ((now - self.last) as f32).clamp(0.0, 0.1);
        self.last = now;
        self.dt = dt;
        self.t += dt as f64;
        self.draw_ms = self.draw_ms * 0.9 + ui.state.frame_ms * 0.1;
        let cur_set = (
            ctx.settings.live_pace.min(PACES.len() - 1),
            ctx.settings.live_guesses.min(2),
            ctx.settings.temperature,
            ctx.settings.max_tokens.clamp(16, 4096),
            ctx.settings.is_advanced(),
        );
        if self.synced_settings != Some(cur_set) {
            let prev = self.synced_settings;
            self.synced_settings = Some(cur_set);
            if prev.is_none() || prev.is_some_and(|p| p.0 != cur_set.0) {
                self.pace = cur_set.0;
            }
            if (prev.is_none() || prev.is_some_and(|p| p.1 != cur_set.1)) && std::env::var_os("MODELDIVE_LIVE_MODE").is_none() {
                self.guesses = cur_set.1;
            }
            if prev.is_none() || prev.is_some_and(|p| (p.2 - cur_set.2).abs() > 1e-4) {
                self.temperature = cur_set.2;
                if let Some(t) = std::env::var("MODELDIVE_LIVE_TEMP").ok().and_then(|v| v.parse::<f32>().ok()) {
                    self.temperature = t;
                }
            }
            if prev.is_none() || prev.is_some_and(|p| p.3 != cur_set.3) {
                self.max_tokens = cur_set.3;
            }
            if (prev.is_none() || prev.is_some_and(|p| p.4 != cur_set.4)) && !self.panels_user_toggled && std::env::var_os("MODELDIVE_LIVE_MODE").is_none() {
                self.panels = cur_set.4;
            }
            if prev.is_none() && std::env::var("MODELDIVE_LIVE_CHAT").as_deref() == Ok("0") {
                self.chat = false;
            }
        }
        let galaxy_job = self.galaxy.get_or_insert_with(|| {
            let e = engine.clone();
            // Reading the embedding table is model work: it takes its turn on the model queue.
            Job::spawn_model(move |_| Ok(Arc::new(Galaxy::build(&e)))).named(&tr("Mapping the vocabulary into a galaxy"))
        });
        let galaxy = match galaxy_job.done() {
            None => {
                working(ui, r, &tr("Mapping the vocabulary into a galaxy"), 0.0);
                ui.state.rtl = prev_rtl;
                return;
            }
            Some(Err(e)) => {
                error(ui, r, &e.clone());
                ui.state.rtl = prev_rtl;
                return;
            }
            Some(Ok(g)) => g.clone(),
        };
        self.pump();
        // On-demand jobs (backward pass, quantisation error) finish in any style.
        if let Some(j) = self.grad.as_mut() {
            j.done();
        }
        if let Some(j) = self.quant.as_mut() {
            j.done();
        }
        if self.grad.as_ref().is_some_and(|j| j.result.is_none()) || self.quant.as_ref().is_some_and(|j| j.result.is_none()) {
            ui.state.animating = true;
        }
        self.advance(dt);
        self.keys(ui);
        if let Some(k) = self.seek.filter(|&k| k < self.tokens.len()) {
            // Stop the replay on the handed-over token (a prompt token shows the prompt alone).
            self.playing = false;
            self.set_shown((k + 1).saturating_sub(self.prompt_len));
            self.seek = None;
        }
        self.sync_clock(ctx);

        // Prompt bar (wraps settings onto a second compact row when narrow; Simple mode hides raw
        // layer-guess knobs so beginners focus on the prompt, creativity, and live thought visual).
        let t = ui.theme.clone();
        let advanced = ctx.settings.is_advanced();
        let go_w = ui.button_width(&tr("Go")).max(ui.button_width(&tr("Stop"))).max(96.0);
        let temp = if advanced {
            trf("temp {}", &[&format!("{:.2}", self.temperature)])
        } else {
            format!("{} {:.1}", tr("Creativity"), self.temperature)
        };
        let temp_w = ui.text_width(&temp, 12.0, Font::Mono) + 12.0;
        let guesses = tr("guesses");
        let guesses_w = ui.text_width(&guesses, 12.0, Font::Regular) + 10.0;
        let choices_w = GUESSES.iter().map(|g| ui.text_width(&tr(g), 12.5, Font::Medium) + 22.0).sum::<f32>() + 4.0;
        let settings_w = if advanced {
            4.0 + temp_w + 80.0 + 16.0 + guesses_w + choices_w + 6.0
        } else {
            4.0 + temp_w + 86.0 + 6.0
        };
        let (bar1, rest) = r.take_top(40.0);
        let bar1 = crate::components::header::ask_chip(ui, bar1);
        let two_rows = bar1.w - go_w - settings_w < 160.0;
        let (go, field, settings, rest) = if two_rows {
            let (go, field) = bar1.take_right(go_w);
            let (bar2, rest) = rest.take_top(36.0);
            (go, field, bar2, rest)
        } else {
            let (go, field) = bar1.take_right(go_w);
            let (settings, field) = field.take_right(settings_w);
            (go, field, settings, rest)
        };
        self.sync.pull(&ctx.ws, &mut self.prompt);
        modeldive_ui::audit::bind("run");
        let entered = ui.text_field(id("live-prompt"), field.pad(0.0, 3.0, 10.0, 3.0), &mut self.prompt, &tr("Ask the model something and watch"));
        self.sync.push(&mut ctx.ws, &self.prompt);
        if self.stream.is_some() {
            if crate::components::act::button(ui, "stop", go.pad(0.0, 3.0, 0.0, 3.0), &tr("Stop"), ButtonKind::Normal) {
                if let Some(s) = &self.stream {
                    s.progress.cancel();
                }
            }
        } else if crate::components::act::button(ui, "run", go.pad(0.0, 3.0, 0.0, 3.0), &tr("Go"), ButtonKind::Primary) || entered || self.autorun || (self.tokens.is_empty() && std::env::var_os("MODELDIVE_AUTOSTART").is_some()) {
            self.autorun = false;
            self.start(engine.clone(), galaxy.clone());
        }
        let mut sx = settings.x + if two_rows { 0.0 } else { 4.0 };
        ui.label(Rect::new(sx, settings.y, temp_w, settings.h), &temp, 12.0, Font::Mono, t.ink2);
        sx += temp_w;
        modeldive_ui::audit::bind("options");
        let slider_w = if advanced {
            if two_rows { 72.0f32.min((settings.right() - sx - guesses_w - choices_w - 16.0).max(48.0)) } else { 80.0 }
        } else {
            80.0f32.min((settings.right() - sx - 4.0).max(48.0))
        };
        ui.slider(id("live-temp"), Rect::new(sx, settings.y + (settings.h - 20.0) / 2.0, slider_w, 20.0), &mut self.temperature, 0.0, 1.5);
        if advanced {
            sx += slider_w + 12.0;
            let rem_w = (settings.right() - sx).max(0.0);
            let cw = choices_w.min((rem_w - guesses_w).max(120.0));
            let hint_r = Rect::new(sx, settings.y, guesses_w + cw, settings.h);
            ui.label(Rect::new(sx, settings.y, guesses_w, settings.h), &guesses, 12.0, Font::Regular, t.ink2);
            modeldive_ui::audit::bind("options");
            if let Some(g) = super::segmented(ui, Rect::new(sx + guesses_w, settings.y + (settings.h - 28.0) / 2.0, cw, 28.0), &GUESSES, self.guesses) {
                self.guesses = g;
            }
            ui.tooltip(hint_r, tr("What each layer would have said (the logit lens). 'every layer' fills the Layers view, at some cost in speed. Applies to the next run."));
        }

        let prof = std::env::var_os("MODELDIVE_PROFILE").is_some();
        let mut mark = std::time::Instant::now();
        let mut lap = |name: &str| {
            if prof {
                modeldive_core::log::diag(&format!("{name}: {:.2} ms", mark.elapsed().as_secs_f64() * 1000.0));
                mark = std::time::Instant::now();
            }
        };
        lap("top");
        let r = rest.pad(0.0, 8.0, 0.0, 0.0);
        ui.canvas.fill_round_rect(r, 10.0, c(BG));
        lap("bg");
        let (panels, stage) = if self.panels && self.mode != Mode::Equations { r.take_bottom((r.h * 0.30).clamp(190.0, 250.0)) } else { (Rect::new(r.x, r.bottom(), r.w, 0.0), r) };
        let (strip, stage) = stage.take_top(26.0);
        let (transport, stage) = stage.take_bottom(38.0);
        self.draw_strip(ui, strip, &engine);
        // The token on stage goes to the other views that read a prompt.
        if let Some(h) = self.head() {
            let prompt = if h < self.prompt_len { self.prompt.clone() } else { format!("{}{}", self.prompt, self.tokens[self.prompt_len..=h].iter().filter(|t| !t.special).map(|t| t.text.replace('↵', "\n")).collect::<String>()) };
            let ow = crate::components::open_in_width(ui);
            let at = Rect::new(strip.right() - 140.0 - ow, strip.y + 3.0, ow, strip.h - 4.0);
            crate::components::open_in_menu(ui, ctx, at, None, id("live-token-open-in"), &crate::components::tokens::token_choices(&prompt, h, "Live"));
            let pw = crate::components::ask::width(ui);
            let tok = self.tokens.get(h).map(|t| t.text.clone()).unwrap_or_default();
            let data = format!("Live view, token {h} (the prompt has {} tokens): {tok:?}\ntext so far: {prompt}", self.prompt_len);
            crate::components::ask::pill(ui, Rect::new(at.x - pw - 6.0, at.y, pw, at.h), &tr("Why did the model write this token here?"), &trf("token {}", &[&h]), &data);
        }
        lap("strip");
        let stage = stage.inset(2.0);
        if ui.input.pressed && ui.hover(stage) {
            ui.state.focus = None;
        }
        ui.canvas.push_clip(stage);
        let controls = self.draw_controls_rects(ui, stage, advanced);
        match self.mode {
            Mode::Galaxy | Mode::Space => self.draw_space(ui, stage, &galaxy, &controls),
            Mode::Text => self.draw_text(ui, stage, &controls),
            Mode::Layers => self.draw_layers(ui, stage, &engine),
            Mode::Conveyor => self.draw_conveyor(ui, stage),
            Mode::Neurons => self.draw_neurons(ui, ctx, stage),
            Mode::Scene => self.draw_scene3d(ui, ctx, stage, &controls, now),
            Mode::Equations => {
                // The style chips keep the first row.
                let top = controls.iter().map(|c| c.bottom()).fold(stage.y, f32::max) - stage.y + 6.0;
                self.draw_equations(ui, ctx, stage.pad(12.0, top, 12.0, 0.0), &engine)
            }
            Mode::Cell => {
                let answer_slice = &self.tokens[self.prompt_len.min(self.tokens.len())..];
                let generated: Vec<(String, f32)> = answer_slice.iter().map(|t| (t.text.clone(), t.p)).collect();
                let norm = self
                    .head()
                    .and_then(|h| self.tokens.get(h))
                    .and_then(|t| t.look.as_ref())
                    .and_then(|l| l.norms.last().copied())
                    .unwrap_or(0.0);
                let label = format!("{} · {}L", engine.model.model_type, engine.model.layers());
                if let super::live_cell::CellAction::RunPrompt(p) = self.cell.draw(ui, stage, self.t, &label, self.stream.is_some(), norm, &generated, self.shown) {
                    self.prompt = p;
                    self.sync.push(&mut ctx.ws, &self.prompt);
                    self.start(engine.clone(), galaxy.clone());
                }
            }
        }
        lap("stage");
        if matches!(self.mode, Mode::Galaxy | Mode::Space) {
            self.draw_answer(ui, stage);
        }
        self.draw_controls(ui, stage, advanced);
        ctx.settings.equations = self.mode == Mode::Equations;
        ui.canvas.pop_clip();
        lap("answer+controls");
        self.draw_transport(ui, transport.pad(8.0, 2.0, 8.0, 6.0));
        lap("transport");
        if self.panels && self.mode != Mode::Equations {
            self.draw_panels(ui, panels.pad(8.0, 0.0, 8.0, 8.0), &engine);
        }
        lap("panels");
        self.record(ui, ctx, r, now);
        if self.moving() {
            ui.state.animating = true;
        }
        ui.state.rtl = prev_rtl;
    }

    fn scene(&self, ctx: &Ctx) -> Option<crate::xr::scene::Scene> {
        self.xr_scene(ctx)
    }
    fn context(&self, ctx: &Ctx) -> String {
        if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::ImageGeneration) {
            return self.sd.context();
        }
        if ctx.model.as_ref().is_some_and(|m| m.vlm_model) {
            return self.vlm.context();
        }
        if ctx.model.as_ref().is_some_and(|m| m.contrastive) {
            return self.clip.context();
        }
        if super::probe::is_seq2seq(ctx) {
            return self.t2t.context();
        }
        if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::Policy) {
            return self.rl.context();
        }
        if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::Forecaster) {
            return self.ts.context();
        }
        if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::Gnn) {
            return self.gnn.context();
        }
        if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::Recommender) {
            return self.rec.context();
        }
        if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::Generative) {
            return self.gen.context();
        }
        if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::SpeechToText) {
            return self.audio.context();
        }
        if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::TextToSpeech) {
            return self.speak.context();
        }
        let mut s = format!("Live view, {:?} mode. Prompt: \"{}\". ", self.mode, self.prompt);
        if self.mode == Mode::Equations {
            s.push_str(&ctx.eq.context(&ctx.settings));
        }
        if self.mode == Mode::Cell {
            s.push_str(&self.cell.context_text());
            s.push(' ');
        }
        if self.tokens.is_empty() {
            s.push_str("Nothing has run yet.");
            return s;
        }
        let answer: String = self.tokens[self.prompt_len..].iter().filter(|t| !t.special).map(|t| t.text.replace('↵', "\n")).collect();
        s.push_str(&format!("{} prompt tokens; {} written (showing {}), {}. Answer so far: \"{}\". ", self.prompt_len, self.made(), self.shown, if self.stream.is_some() { "still writing" } else { "finished" }, answer.chars().take(1500).collect::<String>()));
        let unsure: Vec<String> = self.tokens[self.prompt_len..].iter().filter(|t| t.p < 0.3).take(10).map(|t| format!("“{}” {:.0}% (also: {})", t.text.trim(), t.p * 100.0, t.alternatives.iter().skip(1).take(3).map(|(a, p)| format!("{} {:.0}%", a.trim(), p * 100.0)).collect::<Vec<_>>().join(", "))).collect();
        if !unsure.is_empty() {
            s.push_str(&format!("Tokens it was unsure about: {}. ", unsure.join("; ")));
        }
        if let Some(h) = self.head() {
            let tk = &self.tokens[h];
            s.push_str(&format!("Token on stage: “{}”, {:.0}% sure. ", tk.text.trim(), tk.p * 100.0));
            if let Some(look) = &tk.look {
                let mut order: Vec<usize> = (0..look.focus.len().min(self.tokens.len())).collect();
                order.sort_by(|a, b| look.focus[*b].total_cmp(&look.focus[*a]));
                let top: Vec<String> = order.iter().take(6).map(|&k| format!("“{}” {:.0}%", self.tokens[k].text.trim(), look.focus[k] * 100.0)).collect();
                s.push_str(&format!("Its late layers attend most to: {}. ", top.join(", ")));
                let lens: Vec<String> = look.lens.iter().map(|(i, g, p)| format!("{}: “{}” {:.0}%", if *i == 0 { "embed".to_string() } else { format!("L{}", i - 1) }, g.trim(), p * 100.0)).collect();
                if !lens.is_empty() {
                    s.push_str(&format!("Layer guesses: {}. ", lens.join(", ")));
                }
            }
        }
        s
    }

    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("run", mark("Run the prompt live"), "Run a prompt in the Live view so the user can watch the model work, token by token (or step by step for diffusion and contrastive models).").str("prompt", "The prompt.").int("seed", "GAN and flow models: the seed whose sample to replay.").range(0.0, 9.0e15).path("file", "Speech models (wav2vec 2.0, HuBERT, Whisper): the recording to hear (default: the shared one).").str("drawing", "Models that look at pictures: one drawn by hand, a square of digits from 0 (empty) to 9 (full), row by row.").int("digit", "Models that look at pictures: a handwritten digit, 0 to 9.").range(0.0, 9.0).long(),
            A::new("options", mark("Set Live's options"), "Language models in Live: the sampling temperature, how many layers' guesses (logit lens) to show — 0 off, 1 some, 2 every layer — how many MLP neurons to keep per token and layer (with raw K/V and direct logit attribution; 0 = off, bounded memory), and what the headset colours by. Applies to the next run.").num("temperature", "0 to 1.5.").int("guesses", "0 off, 1 some, 2 every layer.").range(0.0, 2.0).int("neurons", "Top-k neurons kept per token and layer, 0 to 256 (default 16).").str("colour", "default, activation, dla, gradient, quant or kv.").bool("chat", "Wrap the prompt in the chat template (default on); off = plain completion."),
            A::new("stop", mark("Stop the run"), "Stop the Live run in progress."),
            A::new("forecast", mark("Replay a forecast live"), "Time-series forecasters: forecast the series (a CSV or the built-in example) and replay it step by step — the context window sweeping over the pieces, the fan growing, attention arcs.").int("seed", "Sampling seed.").path("file", "A CSV to forecast (optional)."),
            A::new("intervene", mark("Intervene and re-run"), "Language models in Live: change one part and run the prompt again so the flow and the answer can be compared (the unchanged answer is shown beside it) — silence a head (part=head, layer + head), scale a head's output (part=head_scale, layer + head + scale), silence a layer's attention or MLP block (part=attention|mlp), add to one MLP neuron (part=neuron, layer + unit + scale), steer one residual channel (part=channel, layer + unit + scale), steer along a residual direction made from words (part=direction, layer + toward/away + scale), or patch the residual from another prompt's run after a layer (part=patch, layer + source; at the positions where the two prompts' tokens differ when they have the same length, else the last position). clear=true removes every intervention.").int("layer", "Layer.").int("head", "Head (part=head, head_scale).").str("part", "head, head_scale, attention, mlp, neuron, channel, direction or patch.").int("unit", "Neuron (part=neuron) or channel (part=channel).").num("scale", "Head scale, amount added to the neuron/channel, or direction strength.").str("toward", "part=direction: a word to steer toward.").str("away", "part=direction: a word to steer away from.").str("source", "part=patch: the other run's prompt.").bool("clear", "Remove every intervention first.").kinds(&["text-generation"]),
            A::new("gradient", mark("Gradient for this token"), "Language models in Live: one backward pass for the chosen token's logit — the gradient at every layer's residual stream (and gradient × activation per channel), shown in the Neurons style and as a colour-by in the headset.").int("token", "Token index (default: the one on stage).").kinds(&["text-generation"]),
            A::new("quant", mark("Measure quantisation error"), "Language models in Live: the simulated 4-bit (blocks of 32) round-trip error of every layer's weights, per layer and per weight block (colour-by quant in the headset).").kinds(&["text-generation"]),
            A::new("scene", mark("Edit the 3-D scene"), "Live's Scene style (the real-data 3-D scene, also the headset's): op=select (rule like `kind=head layer>=3 layer<=5 label~attn`, or id; add=true extends), isolate, hide, show_all, pin, colour (by=scene|kind|value|layer), undo, redo, walk (first person; id or x,y,z), orbit (yaw, pitch, dist, id), reset, ablate / steer (scale) / patch (source) on the selection — these re-run the model and the scene morphs — and stats (measured frame time, parts drawn, click-to-feedback latency).").choice("op", "What to do.", &["select", "isolate", "hide", "show_all", "pin", "colour", "undo", "redo", "walk", "orbit", "reset", "ablate", "steer", "patch", "stats"]).req().str("rule", "Rule-based selection (all terms hold): kind=, layer>=, head=, token<, unit=, value>, label~text, id=.").str("id", "One part's id.").bool("add", "select: add to the selection.").str("by", "colour: scene, kind, value or layer.").num("scale", "steer: amount added to the neuron (default 4).").str("source", "patch: the other run's prompt.").num("yaw", "orbit.").num("pitch", "orbit.").num("dist", "orbit distance.").num("x", "walk.").num("y", "walk.").num("z", "walk."),
            A::new("episode", mark("Run an episode"), "RL policies: run one seeded episode in a built-in environment (CartPole-v1, MountainCar-v0, Pendulum-v1, Acrobot-v1, GridWorld-5x5) and replay it.").str("env", "Environment id; default: the one the policy fits.").int("seed", "Reset seed (Gymnasium-exact)."),
            A::new("style", mark("Choose Live's style"), "Which picture Live shows: galaxy, 3d, text, layers, neurons, scene or equations for language models (conveyor for recurrent ones, cell for CellGemma); for every other kind of model, equations or its own picture (any other name).").choice("style", "The style.", &["galaxy", "3d", "text", "layers", "neurons", "scene", "equations", "conveyor", "cell"]).req(),
            A::new("equations", mark("Show the running equations"), "Live's Equations style: what is being calculated now as formulas with the run's real numbers, one card per operation. Choose the card (step: its number, id, next or back), the layer and head, the camera (zoom: pipeline, step or number), trace one result back to its terms (trace: its index), play or pause. Returns every card with its formula, values and the check against the engine.").bool("on", "Show the style (default) or leave it.").str("step", "Card number from 1, card id, next or back.").int("layer", "Language models: the layer.").int("head", "Language models: the attention head.").choice("zoom", "The camera.", &["pipeline", "step", "number"]).int("trace", "Index of the result to trace back.").bool("playing", "Play or pause.").num("speed", "0.5, 1, 2 or 4."),
            A::new("cell", mark("Run CellGemma single-cell perturbation live"), "Switch Live into CellGemma mode (Context + Perturbation → Residual Response → Diff. Expression / Perturbation Effects / Obs. vs. Pred.), optionally set context, perturbation kind/name/SMILES and Stage 2 ExpressionDecoder, and run live generation.").choice("context", "Cellular context.", &["clinical_tme", "primary_cells", "cell_lines"]).choice("kind", "Perturbation modality.", &["chemical", "cytokines", "clinical", "genetic"]).str("perturbation", "Drug, cytokine, therapy or CRISPR target name.").str("smiles", "Optional SMILES or target descriptor.").str("decoder", "Optional Stage 2 ExpressionDecoder dataset name (or 'none').").bool("run", "Start live generation immediately (default true).").kinds(&["text-generation"]),
        ]
    }
    fn apply(&mut self, ctx: &mut Ctx, target: &crate::workspace::Target) {
        self.sync.pull(&ctx.ws, &mut self.prompt);
        if let Some(p) = target.prompt.as_ref().filter(|p| !p.trim().is_empty()) {
            self.sd.prompt = p.clone();
        }
        if target.run {
            self.autorun = true;
        }
        self.seek = target.token;
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &modeldive_core::Json) -> Option<String> {
        if action == "run" && ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::ImageGeneration) {
            self.sd.run(args.get("prompt").and_then(modeldive_core::Json::as_str));
            return Some("started".into());
        }
        if action == "run" && ctx.model.as_ref().is_some_and(|m| m.vlm_model) {
            let drawn = match (args.get("drawing").and_then(modeldive_core::Json::as_str), args.get("digit").and_then(modeldive_core::Json::as_i64)) {
                (Some(d), _) => Some(crate::examples::drawing(d).ok_or_else(|| "The drawing is a square of digits, 8 to 64 on a side".to_string()).and_then(|(v, side)| crate::examples::drawn(&v, side))),
                (None, Some(k)) => Some(crate::examples::picture(k.max(0) as usize)),
                _ => None,
            };
            match drawn {
                Some(Ok(f)) => ctx.ws.file = Some(f.display().to_string()),
                Some(Err(e)) => return Some(e),
                None => {}
            }
            self.vlm.run(args.get("prompt").and_then(modeldive_core::Json::as_str));
            return Some("started".into());
        }
        if action == "run" && ctx.model.as_ref().is_some_and(|m| m.contrastive) {
            self.clip.run(args.get("prompt").and_then(modeldive_core::Json::as_str));
            return Some("started".into());
        }
        if action == "forecast" || (action == "run" && ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::Forecaster)) {
            self.ts.run(args.get("seed").and_then(modeldive_core::Json::as_i64).map(|s| s.max(0) as u64), args.get("file").and_then(modeldive_core::Json::as_str));
            return Some("started".into());
        }
        if action == "run" && ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::Generative) {
            self.gen.run(args.get("seed").and_then(modeldive_core::Json::as_i64).map(|s| s.max(0) as u64));
            return Some("replaying".into());
        }
        if action == "run" && ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::Recommender) {
            self.rec.run();
            return Some("replaying with the next user".into());
        }
        if action == "run" && ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::SpeechToText) {
            // Speech encoders (wav2vec 2.0, HuBERT…) and Whisper: the recording from `file`, else the shared one.
            if let Some(f) = args.get("file").and_then(modeldive_core::Json::as_str).or(args.get("prompt").and_then(modeldive_core::Json::as_str)).filter(|f| std::path::Path::new(f).is_file()) {
                self.audio.path = f.to_string();
            } else if let Some(f) = ctx.ws.file.clone().filter(|f| crate::workspace::AUDIO.iter().any(|e| f.to_lowercase().ends_with(e))) {
                self.audio.path = f;
            }
            if self.audio.path.is_empty() {
                return Some("no recording: give file".into());
            }
            self.audio.run_next = true;
            return Some("started".into());
        }
        if action == "run" && ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::Gnn) {
            self.gnn.run();
            return Some("replaying".into());
        }
        if action == "episode" || (action == "run" && ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::Policy)) {
            let env = args.get("env").and_then(modeldive_core::Json::as_str).and_then(modeldive_engine::rl_env::EnvKind::parse);
            self.rl.run(env, args.get("seed").and_then(modeldive_core::Json::as_i64).map(|s| s.max(0) as u64));
            return Some("started".into());
        }
        if action == "run" && ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::TextToSpeech) {
            if let Some(p) = args.get("prompt").and_then(modeldive_core::Json::as_str) {
                self.speak.prompt = p.to_string();
            }
            self.speak.run_next = true;
            return Some("started".into());
        }
        if action == "run" && super::probe::is_seq2seq(ctx) {
            self.t2t.run(args.get("prompt").and_then(modeldive_core::Json::as_str));
            return Some("started".into());
        }
        if action == "options" {
            // The user's preferences first (as the first frame would), so they do not later
            // overwrite what this call sets.
            if self.synced_settings.is_none() {
                let cur_set = (
                    ctx.settings.live_pace.min(PACES.len() - 1),
                    ctx.settings.live_guesses.min(2),
                    ctx.settings.temperature,
                    ctx.settings.max_tokens.clamp(16, 4096),
                    ctx.settings.is_advanced(),
                );
                self.synced_settings = Some(cur_set);
                self.pace = cur_set.0;
                self.guesses = cur_set.1;
                self.temperature = cur_set.2;
                self.max_tokens = cur_set.3;
            }
            if let Some(v) = args.get("temperature").and_then(modeldive_core::Json::as_f64) {
                self.temperature = v.clamp(0.0, 1.5) as f32;
            }
            if let Some(v) = args.get("guesses").and_then(modeldive_core::Json::as_i64) {
                self.guesses = v.clamp(0, 2) as usize;
            }
            if let Some(v) = args.get("chat").and_then(modeldive_core::Json::as_bool) {
                self.chat = v;
            }
            if let Some(v) = args.get("neurons").and_then(modeldive_core::Json::as_i64) {
                self.neurons_k = v.clamp(0, 256) as usize;
            }
            if let Some(v) = args.get("colour").and_then(modeldive_core::Json::as_str) {
                match COLOUR_BY.iter().find(|c| **c == v) {
                    Some(c) => self.colour_by = c,
                    None => return Some(format!("colour must be one of {}", COLOUR_BY.join(", "))),
                }
                if self.colour_by == "quant" {
                    self.start_quant();
                }
            }
            return Some(format!("temperature {:.2}, guesses {}, neurons {}, colour {}", self.temperature, GUESSES[self.guesses.min(2)], self.neurons_k, self.colour_by));
        }
        if action == "equations" {
            return Some(self.act_equations(ctx, args));
        }
        if action == "style" {
            let want = args.get("style").and_then(modeldive_core::Json::as_str).unwrap_or("").to_string();
            let names = ["galaxy", "3d", "text", "layers", "neurons", "scene", "equations", "conveyor", "cell"];
            let modes = [Mode::Galaxy, Mode::Space, Mode::Text, Mode::Layers, Mode::Neurons, Mode::Scene, Mode::Equations, Mode::Conveyor, Mode::Cell];
            let Some(k) = names.iter().position(|n| *n == want) else { return Some(format!("style must be one of {}", names.join(", "))) };
            self.eq_on = modes[k] == Mode::Equations;
            self.eq_synced = true;
            ctx.settings.equations = self.eq_on;
            // A model without this style keeps the one it has.
            if self.engine_seen.is_none() || self.modes().iter().any(|m| m.1 == modes[k]) {
                self.mode = modes[k];
            }
            return Some(format!("style {want}"));
        }
        if action == "gradient" {
            let at = args.get("token").and_then(modeldive_core::Json::as_i64).map(|v| v.max(0) as usize).or_else(|| self.head());
            return Some(match at {
                Some(h) => self.start_gradient(h),
                None => "nothing on stage yet: run a prompt first".into(),
            });
        }
        if action == "quant" {
            self.start_quant();
            return Some("measuring the 4-bit round-trip error of every layer's weights".into());
        }
        if action == "scene" {
            let op = args.get("op").and_then(modeldive_core::Json::as_str).unwrap_or("stats").to_string();
            if self.scene3d.scene.is_none() {
                if let Some(s) = self.xr_scene(ctx) {
                    self.scene3d.set_scene(self.scene_key(), s, self.t);
                }
            }
            self.mode = Mode::Scene;
            let out = if op == "model" { self.scene_model_op(ctx, args) } else { self.scene3d.op(&op, args) };
            self.run_scene_requests(ctx);
            return Some(match out {
                Ok(s) | Err(s) => s,
            });
        }
        if action == "intervene" {
            use modeldive_core::Json;
            if args.get("clear").and_then(Json::as_bool) == Some(true) {
                self.controls = Default::default();
                self.patch_source = None;
                self.intervention_log.clear();
            }
            let layer = args.get("layer").and_then(Json::as_i64).map(|v| v.max(0) as usize);
            let part = args.get("part").and_then(Json::as_str).unwrap_or(if args.get("head").is_some() { "head" } else { "" });
            let hidden = self.engine_seen.as_ref().map(|e| e.model.hidden).unwrap_or(0);
            let said = match (part, layer) {
                ("head", Some(l)) => {
                    let h = args.get("head").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
                    self.controls.silenced_heads.push((l, h));
                    format!("silenced L{l} H{h}")
                }
                ("attention", Some(l)) => {
                    self.controls.silenced_attention.push(l);
                    format!("silenced L{l} attention")
                }
                ("mlp", Some(l)) => {
                    self.controls.silenced_feed_forward.push(l);
                    format!("silenced L{l} MLP")
                }
                ("channel", Some(l)) if hidden > 0 => {
                    let u = (args.get("unit").and_then(Json::as_i64).unwrap_or(0).max(0) as usize).min(hidden - 1);
                    let k = args.get("scale").and_then(Json::as_f64).unwrap_or(5.0) as f32;
                    let mut dir = vec![0f32; hidden];
                    dir[u] = 1.0;
                    self.controls.steering.push((l, dir, k));
                    format!("steered L{l} channel {u} by {k}")
                }
                ("head_scale", Some(l)) => {
                    let h = args.get("head").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
                    let k = args.get("scale").and_then(Json::as_f64).unwrap_or(0.0) as f32;
                    self.controls.head_scales.retain(|x| (x.0, x.1) != (l, h));
                    self.controls.head_scales.push((l, h, k));
                    format!("scaled L{l} H{h} × {k}")
                }
                ("neuron", Some(l)) => {
                    let u = args.get("unit").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
                    let k = args.get("scale").and_then(Json::as_f64).unwrap_or(5.0) as f32;
                    self.controls.neuron_add.retain(|x| (x.0, x.1) != (l, u));
                    self.controls.neuron_add.push((l, u, k));
                    format!("added {k} to L{l} neuron {u}")
                }
                ("direction", Some(l)) if hidden > 0 => {
                    // A residual direction from words: unembed(toward) − unembed(away), unit length.
                    let e = self.engine_seen.clone()?;
                    let word = |k: &str| args.get(k).and_then(Json::as_str).filter(|w| !w.is_empty()).map(|w| w.to_string());
                    let first = |w: &str| e.tokenizer.encode(w).first().copied();
                    let toward = word("toward").and_then(|w| first(&w).map(|t| (w, t)));
                    let away = word("away").and_then(|w| first(&w).map(|t| (w, t)));
                    if toward.is_none() && away.is_none() {
                        return Some("direction needs toward and/or away (words)".into());
                    }
                    let mut dir = vec![0f32; hidden];
                    for (sign, t) in [(1.0f32, &toward), (-1.0, &away)] {
                        if let Some((_, id)) = t {
                            for (d, v) in dir.iter_mut().zip(modeldive_engine::inspect::unembed_row(&e.model, *id)) {
                                *d += sign * v;
                            }
                        }
                    }
                    let n = dir.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-9);
                    dir.iter_mut().for_each(|v| *v /= n);
                    let k = args.get("scale").and_then(Json::as_f64).unwrap_or(8.0) as f32;
                    self.controls.steering.push((l, dir, k));
                    format!("steered L{l} toward {:?} away from {:?} by {k}", toward.map(|x| x.0).unwrap_or_default(), away.map(|x| x.0).unwrap_or_default())
                }
                ("patch", Some(l)) => {
                    let Some(src) = args.get("source").and_then(Json::as_str).filter(|v| !v.trim().is_empty()) else { return Some("patch needs source (the other run's prompt)".into()) };
                    self.patch_source = Some((src.to_string(), l));
                    format!("patched L{l} from {src:?} (positions where the prompts differ, else the last)")
                }
                _ if args.get("clear").is_some() => "cleared".to_string(),
                _ => return None,
            };
            if said != "cleared" {
                self.intervention_log.push(said.clone());
            }
            self.autorun = true;
            return Some(format!("{said}; running again"));
        }
        if action == "cell" {
            use modeldive_core::Json;
            use modeldive_engine::bio_cellgemma::{CellContext, PerturbKind};
            self.mode = Mode::Cell;
            let ctx_k = args.get("context").and_then(Json::as_str).and_then(CellContext::parse).unwrap_or(self.cell.query.context);
            let pk = args.get("kind").and_then(Json::as_str).and_then(PerturbKind::parse).unwrap_or(self.cell.query.perturb_kind);
            if args.get("context").is_some() || args.get("kind").is_some() {
                self.cell.select_preset(ctx_k, pk);
            }
            if let Some(p) = args.get("perturbation").and_then(Json::as_str) {
                self.cell.query.perturbation = p.to_string();
            }
            if let Some(s) = args.get("smiles").and_then(Json::as_str) {
                self.cell.query.smiles_or_target = s.to_string();
            }
            if let Some(dec) = args.get("decoder").and_then(Json::as_str) {
                if let Err(e) = self.cell.select_decoder_by_name(Some(dec)) {
                    return Some(format!("⚠ {e}"));
                }
            }
            self.prompt = self.cell.query.format_prompt();
            if args.get("run").and_then(Json::as_bool).unwrap_or(true) {
                self.autorun = true;
            }
            return Some(self.cell.data().to_compact());
        }
        if action == "stop" {
            if let Some(s) = &self.stream {
                s.progress.cancel();
            }
            self.speak.stop();
            return Some("stopped".into());
        }
        if action == "run" {
            if let Some(p) = args.get("prompt").and_then(modeldive_core::Json::as_str) {
                self.prompt = p.to_string();
            }
            if let Some(s) = self.stream.take() {
                s.progress.cancel();
            }
            // Start immediately if engine + galaxy are ready (so VR / MCP calls never stall waiting for desktop hover).
            let ready_engine = ctx.model.as_mut().and_then(|m| m.engine());
            let ready_galaxy = self.galaxy.as_mut().and_then(|j| j.done()).and_then(|r| r.as_ref().ok().cloned());
            if let (Some(e), Some(g)) = (ready_engine, ready_galaxy) {
                self.autorun = false;
                self.start(e, g);
            } else {
                self.autorun = true;
            }
            return Some("started".into());
        }
        None
    }
}

impl LiveView {
    /// One backward pass for token `h` (its logit, given every token before it), on the model queue.
    fn start_gradient(&mut self, h: usize) -> String {
        let Some(engine) = self.engine_seen.clone() else { return "no language model loaded".into() };
        if h == 0 || h >= self.tokens.len() {
            return format!("token {h} has nothing before it to differentiate");
        }
        let ids: Vec<u32> = self.tokens[..h].iter().map(|t| t.id).collect();
        let token = self.tokens[h].id;
        let text = self.tokens[h].text.clone();
        let act: Vec<Vec<f32>> = self.tokens[h].look.as_ref().map(|l| l.residual.clone()).unwrap_or_default();
        self.grad = Some(Job::spawn_model(move |_| neurons::gradient(&engine, &ids, token, h, text, &act).map(Arc::new)).named(&tr("Gradient for this token")));
        format!("one backward pass for token {h}")
    }

    fn start_quant(&mut self) {
        if self.quant.is_some() {
            return;
        }
        let Some(engine) = self.engine_seen.clone() else { return };
        self.quant = Some(Job::spawn_model(move |_| Ok(Arc::new(neurons::quant_layers(&engine)))).named(&tr("Measuring quantisation error")));
    }

    fn draw_neurons(&mut self, ui: &mut Ui, ctx: &Ctx, r: Rect) {
        if let Some(j) = self.grad.as_mut() {
            j.done();
        }
        if let Some(j) = self.quant.as_mut() {
            j.done();
        }
        let grad = self.grad.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).cloned();
        let grad_busy = self.grad.as_ref().is_some_and(|j| j.result.is_none());
        let quant = self.quant.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).cloned();
        let h = self.head();
        let answer: String = self.tokens[self.prompt_len.min(self.tokens.len())..].iter().filter(|t| !t.special).map(|t| t.text.replace('↵', " ")).collect();
        let page = neurons::Page {
            token: h.and_then(|i| self.tokens.get(i)).map(|t| (h.unwrap_or(0), t.text.clone(), t.look.as_deref())),
            layer: ctx.ws.layer,
            neurons_k: self.neurons_k,
            grad: grad.as_deref(),
            grad_busy,
            quant: quant.as_deref().map(|v| v.as_slice()),
            interventions: &self.intervention_log,
            baseline: self.baseline.as_deref(),
            answer: &answer,
            running: self.stream.is_some(),
        };
        match neurons::draw(ui, r, &page) {
            Some("gradient") => {
                if let Some(h) = h {
                    self.start_gradient(h);
                }
            }
            Some("quant") => self.start_quant(),
            _ => {}
        }
        if grad_busy || self.quant.as_ref().is_some_and(|j| j.result.is_none()) {
            ui.state.animating = true;
        }
    }

    /// Start, feed and finish a recording of the whole Live area.
    fn record(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, now: f64) {
        #[cfg(target_os = "macos")]
        {
            let auto = std::env::var_os("MODELDIVE_RECORD");
            if self.rec_request {
                self.rec_request = false;
                if let Some(rec) = self.recorder.take() {
                    match rec.finish() {
                        Ok(p) => {
                            self.last_recording = Some(p.display().to_string());
                            ctx.notify(modeldive_ui::NoticeKind::Success, trf("Recording saved to {}", &[&p.display()]));
                        }
                        Err(e) => ctx.notify(modeldive_ui::NoticeKind::Error, e),
                    }
                } else {
                    let half = ctx.settings.record_scale == 1;
                    let k = if half { 2.0 } else { 1.0 };
                    let (w, h) = ((r.w * ui.canvas.scale / k) as usize, (r.h * ui.canvas.scale / k) as usize);
                    let name = format!("ModelDive Live {}.mp4", crate::bench::now_string().replace(':', ".").replace(" UTC", ""));
                    let path = match &auto {
                        Some(p) if !p.is_empty() => std::path::PathBuf::from(p),
                        _ => std::path::PathBuf::from(&ctx.settings.record_folder).join(name),
                    };
                    match modeldive_ui::mac::video::Recorder::start(&path, w, h, ctx.settings.record_fps, half) {
                        Ok(rec) => {
                            self.recorder = Some(rec);
                            self.rec_started = now;
                        }
                        Err(e) => ctx.notify(modeldive_ui::NoticeKind::Error, e),
                    }
                }
            }
            if let Some(rec) = self.recorder.as_mut() {
                rec.frame(ui.canvas, r, now);
                ui.state.animating = true;
                // Recording for a snapshot run: stop a little after the answer is done.
                if auto.is_some() && self.stream.is_none() && !self.tokens.is_empty() && self.shown >= self.made() && self.t - self.changed_at > 1.5 {
                    self.rec_request = true;
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (ui, ctx, r, now);
            self.rec_request = false;
        }
    }

    /// When the recording started, on the view's animation clock.
    fn rec_started_t(&self) -> f64 {
        self.rec_started - (self.last - self.t)
    }

    fn recording(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.recorder.is_some()
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Input

impl LiveView {
    fn keys(&mut self, ui: &mut Ui) {
        if ui.state.focus.is_some() || ui.input.command {
            return;
        }
        if ui.input.text == " " {
            self.toggle_play();
        }
        if ui.input.key(Key::Left) {
            self.playing = false;
            self.set_shown(self.shown.saturating_sub(1));
        }
        if ui.input.key(Key::Right) {
            self.playing = false;
            self.set_shown(self.shown + 1);
        }
        if ui.input.key(Key::Home) {
            self.set_shown(0);
        }
        if ui.input.key(Key::End) {
            self.set_shown(self.made());
        }
        for (k, (_, m)) in self.modes().iter().enumerate() {
            if ui.input.text == (k + 1).to_string() {
                self.mode = *m;
            }
        }
    }

    /// What the scene depends on: tokens made, the token on stage, the interventions.
    fn scene_key(&self) -> String {
        format!("{}:{:?}:{}:{}", self.tokens.len(), self.head(), self.intervention_log.len(), self.baseline.is_some())
    }

    /// The token on stage's dense data for the Scene's GPU fields (every MLP neuron per layer,
    /// residual stream, KV cache).
    fn scene_dense(&self) -> super::live_scene3d::Dense {
        let shown = (self.prompt_len + self.shown).min(self.tokens.len());
        let Some(l) = self.head().filter(|h| *h < shown).and_then(|i| self.tokens[i].look.as_ref()) else { return Default::default() };
        super::live_scene3d::Dense { neurons: l.neurons.iter().filter(|n| !n.field.is_empty()).map(|n| (n.layer, n.field.clone())).collect(), residual: l.residual.clone(), kv: l.kv.clone(), kv_raw: l.kv_raw.clone() }
    }

    /// Scene op `model`: other models beside this one (`sessions`): `add path=…`, `run
    /// prompt=… [id=…] [tokens=…]` (all loaded models when no id), `unload id=…`, `list`.
    fn scene_model_op(&mut self, ctx: &mut Ctx, args: &modeldive_core::Json) -> Result<String, String> {
        use modeldive_core::Json;
        let s = |k: &str| args.get(k).and_then(Json::as_str).unwrap_or("").to_string();
        let what = s("do");
        let id = args.get("id").and_then(Json::as_f64).map(|v| v as u64);
        match what.as_str() {
            "add" => ctx.sessions.add(std::path::Path::new(&s("path"))).map(|(id, m)| format!("model {id}: {m}")),
            "run" => {
                let prompt = if s("prompt").is_empty() { self.prompt.clone() } else { s("prompt") };
                let n = args.get("tokens").and_then(Json::as_f64).unwrap_or(24.0) as usize;
                let ids: Vec<u64> = match id {
                    Some(i) => vec![i],
                    None => ctx.sessions.list.iter().map(|x| x.id).collect(),
                };
                let out: Vec<String> = ids.iter().map(|i| ctx.sessions.run(*i, &prompt, n, 0.0).unwrap_or_else(|e| e)).collect();
                Ok(out.join(" · "))
            }
            "unload" => ctx.sessions.unload(id.ok_or("unload needs id=")?),
            _ => Ok(ctx.sessions.list.iter().map(|x| format!("{} {} {}", x.id, x.name, x.status().name())).collect::<Vec<_>>().join(" · ")),
        }
    }

    fn draw_scene3d(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, controls: &[Rect], now: f64) {
        // Other loaded models (`sessions`) stand beside this one as their own towers.
        if !ctx.sessions.list.is_empty() {
            ctx.sessions.tick();
        }
        let key = format!("{}:{}", self.scene_key(), ctx.sessions.key());
        // Rebuild on change, at most four times a second while tokens stream in.
        if key != self.scene3d.key && (self.stream.is_none() || now - self.scene3d.built > 0.25 || self.scene3d.scene.is_none()) {
            if let Some(mut s) = self.xr_scene(ctx) {
                s.nodes.extend(ctx.sessions.xr_nodes());
                self.scene3d.set_scene(key, s, now);
                self.scene3d.dense = self.scene_dense();
                self.scene3d.timeline = super::live_scene3d::Timeline { tokens: self.tokens.iter().map(|t| (t.text.clone(), t.prompt)).collect(), head: self.head() };
            }
        }
        // Scripted scene ops for snapshots and benches: `MODELDIVE_SCENE_OPS="select rule=kind=head layer=3;walk"`
        // (each `op key=value…`, values up to the next key; applied once the run is done).
        if self.stream.is_none() && self.scene3d.scene.is_some() && !self.scene3d.scripted {
            self.scene3d.scripted = true;
            if let Ok(script) = std::env::var("MODELDIVE_SCENE_OPS") {
                for cmd in script.split(';').map(str::trim).filter(|c| !c.is_empty()) {
                    let (op, rest) = cmd.split_once(' ').unwrap_or((cmd, ""));
                    let args = super::live_scene3d::parse_args(rest);
                    let out = if op == "model" { self.scene_model_op(ctx, &args) } else { self.scene3d.op(op, &args) };
                    modeldive_core::log::diag(&format!("scene op {cmd:?}: {out:?}"));
                }
            }
        }
        self.scene3d.draw(ui, r, controls, self.dt);
        self.run_scene_requests(ctx);
    }

    /// Interventions asked for in the scene: run them through `intervene` (they re-run).
    fn run_scene_requests(&mut self, ctx: &mut Ctx) {
        use super::live_scene3d::Request;
        let reqs = std::mem::take(&mut self.scene3d.requests);
        for r in reqs {
            let args = match r {
                Request::Ablate { layer, head: Some(h) } => modeldive_core::obj! { "part" => "head", "layer" => layer as i64, "head" => h as i64 },
                Request::Ablate { layer, head: None } => modeldive_core::obj! { "part" => "attention", "layer" => layer as i64 },
                Request::Steer { layer, unit, scale } => modeldive_core::obj! { "part" => "neuron", "layer" => layer as i64, "unit" => unit as i64, "scale" => scale as f64 },
                Request::Patch { layer, source } => modeldive_core::obj! { "part" => "patch", "layer" => layer as i64, "source" => source.as_str() },
                Request::Seek(k) => {
                    // The timeline scrubber: show that token, on the shared clock.
                    let k = k.min(self.tokens.len().saturating_sub(1));
                    self.seek = Some(k);
                    self.playing = false;
                    ctx.ws.tick("live", Some(k), None, false);
                    continue;
                }
            };
            self.act(ctx, "intervene", &args);
        }
    }

    fn toggle_play(&mut self) {
        if !self.playing && self.shown >= self.made() && self.stream.is_none() {
            // Finished: play it again from the start.
            self.set_shown(0);
        }
        self.playing = !self.playing;
        self.budget = 0.0;
    }

    /// Rectangles of the overlay controls, so a drag that starts on them does not move the camera.
    fn modes(&self) -> &'static [(&'static str, Mode)] {
        if self.recurrent {
            &RECUR_MODES
        } else if self.has_cellgemma || self.mode == Mode::Cell {
            &MODES_CELL
        } else {
            &MODES
        }
    }

    /// One clock for Live, Math and the headset: follow another view's scrub, publish ours
    /// (one tick per generated or scrubbed token).
    fn sync_clock(&mut self, ctx: &mut Ctx) {
        // A token chosen elsewhere (headset timeline, another view's workspace.set) wins.
        if ctx.ws.token != self.ws_token_seen {
            self.ws_token_seen = ctx.ws.token;
            if let Some(k) = ctx.ws.token.filter(|k| Some(*k) != self.last_tick) {
                self.seek = Some(k);
                self.last_tick = Some(k);
                ctx.ws.tick("live", Some(k), None, false);
                self.clock_rev = ctx.ws.clock.rev;
                return;
            }
        }
        let c = &ctx.ws.clock;
        if c.rev != self.clock_rev {
            self.clock_rev = c.rev;
            if c.source != "live" {
                if let Some(k) = c.token {
                    self.seek = Some(k);
                    self.last_tick = Some(k);
                    return;
                }
            }
        }
        // When paused on a scrubbed prompt token (`k < prompt_len`, so `shown == 0`), keep the
        // scrubbed token on the shared clock instead of snapping back to `prompt_len - 1`.
        let pos = if !self.playing && self.shown == 0 && self.last_tick.is_some_and(|k| k < self.prompt_len) {
            self.last_tick
        } else {
            (self.prompt_len + self.shown).min(self.tokens.len()).checked_sub(1)
        };
        if pos.is_some() && pos != self.last_tick {
            self.last_tick = pos;
            ctx.ws.tick("live", pos, None, self.playing);
            self.clock_rev = ctx.ws.clock.rev;
            self.ws_token_seen = ctx.ws.token;
        }
    }

    fn draw_conveyor(&mut self, ui: &mut Ui, r: Rect) {
        let Some(h) = self.head() else { return };
        let items: Vec<super::live_recur::Item> = self.tokens[..=h].iter().map(|t| super::live_recur::Item { text: &t.text, prompt: t.prompt }).collect();
        // The state after the token on stage (prompt tokens: the first written token's step).
        let memory = self.tokens[h..].iter().chain(self.tokens.iter()).find_map(|t| t.look.as_ref()).map(|l| l.memory.clone()).unwrap_or_default();
        let arrival = self.arrival();
        super::live_recur::draw(ui, r, &items, h, &memory, arrival);
    }

    fn draw_controls_rects(&mut self, ui: &mut Ui, r: Rect, advanced: bool) -> Vec<Rect> {
        let (modes, toggles) = self.control_layout(ui, r, advanced);
        let mut out: Vec<Rect> = modes.iter().map(|m| m.0).collect();
        out.extend(toggles.iter().map(|t| t.0));
        out
    }

    fn control_layout(&self, ui: &mut Ui, r: Rect, advanced: bool) -> (Vec<(Rect, Mode)>, Vec<(Rect, &'static str)>) {
        let mut x = r.right() - 10.0;
        let y = r.y + 10.0;
        let mut modes = Vec::new();
        for (name, m) in self.modes().iter().rev() {
            // In Simple mode, keep the stage calm with Galaxy · Text · Layers (plus Cell or active mode).
            let keep = advanced || matches!(m, Mode::Galaxy | Mode::Text | Mode::Layers | Mode::Conveyor | Mode::Equations | Mode::Cell) || *m == self.mode;
            if !keep {
                continue;
            }
            let w = ui.text_width(&tr(name), 11.0, Font::Medium) + 22.0;
            x -= w;
            modes.push((Rect::new(x, y, w, 24.0), *m));
            x -= 4.0;
        }
        modes.reverse();
        let names: &[&'static str] = if advanced {
            match self.mode {
                Mode::Galaxy | Mode::Space => &[mark("stars"), mark("trail"), mark("links"), mark("labels"), mark("follow"), mark("panels")],
                Mode::Text => &[mark("links"), mark("follow"), mark("panels")],
                Mode::Layers | Mode::Conveyor | Mode::Cell => &[mark("panels")],
                Mode::Neurons | Mode::Scene | Mode::Equations => &[],
            }
        } else {
            match self.mode {
                Mode::Neurons | Mode::Scene | Mode::Equations => &[],
                _ => &[mark("panels")],
            }
        };
        let mut x = r.right() - 10.0;
        let mut toggles = Vec::new();
        for name in names.iter().rev() {
            let w = ui.text_width(&tr(name), 10.0, Font::Mono) + 18.0;
            x -= w;
            toggles.push((Rect::new(x, y + 30.0, w, 20.0), *name));
            x -= 4.0;
        }
        toggles.reverse();
        (modes, toggles)
    }

    fn toggle(&mut self, name: &str) -> &mut bool {
        match name {
            "stars" => &mut self.stars,
            "trail" => &mut self.trail,
            "links" => &mut self.links,
            "labels" => &mut self.labels,
            "follow" => &mut self.follow,
            _ => &mut self.panels,
        }
    }

    fn draw_controls(&mut self, ui: &mut Ui, r: Rect, advanced: bool) {
        let (modes, toggles) = self.control_layout(ui, r, advanced);
        for (rect, m) in modes {
            let name = MODES.iter().chain(RECUR_MODES.iter()).find(|x| x.1 == m).map(|x| x.0).unwrap_or("");
            if chip(ui, rect, &tr(name), self.mode == m, 11.0, Font::Medium) {
                self.mode = m;
                self.dragging = None;
            }
        }
        for (rect, name) in toggles {
            let on = *self.toggle(name);
            if chip(ui, rect, &tr(name), on, 10.0, Font::Mono) {
                if name == "panels" {
                    self.panels_user_toggled = true;
                }
                let v = self.toggle(name);
                *v = !*v;
            }
        }
        let hint = match self.mode {
            Mode::Galaxy => mark("scroll or pinch to zoom · drag to pan · double-click to reset"),
            Mode::Space => mark("drag to turn · scroll or pinch to zoom · double-click to reset"),
            Mode::Text => mark("scroll to read back · hover a token for its choices"),
            Mode::Layers => mark("hover a row for detail"),
            Mode::Conveyor => mark("each layer keeps a fixed-size state; earlier tokens fade by its half-life"),
            Mode::Neurons => mark("scrub the timeline to change the token · interventions re-run the model"),
            Mode::Scene => mark("Tab to the scene · WASD walk · F inside · I isolate · H hide · P pin · 0 show all"),
            Mode::Equations => return,
            Mode::Cell => mark("pick cellular context & perturbation · Predict streams live CellGemma residual shifts"),
        };
        ui.label_right(Rect::new(r.x, r.bottom() - 20.0, r.w - 12.0, 14.0), &tr(hint), 9.5, Font::Mono, c(MUTED).with_alpha(0.7));
    }

    /// Zoom, pan and orbit with the pointer. Returns the camera's anchor for zooming.
    fn camera_input(&mut self, ui: &mut Ui, r: Rect, controls: &[Rect], unit: f32, core: Option<(f32, f32)>) {
        let over = ui.hover(r) && !controls.iter().any(|c| c.contains(ui.input.mouse.0, ui.input.mouse.1));
        if over {
            let wheel = ui.input.scroll.1;
            let pinch = ui.input.zoom;
            if wheel != 0.0 || pinch != 0.0 {
                self.zoom_target = (self.zoom_target * (wheel * 0.006).exp() * (1.0 + pinch)).clamp(0.35, 14.0);
                self.anchor = Some(if self.follow { core.unwrap_or((r.x + r.w / 2.0, r.y + r.h / 2.0)) } else { ui.input.mouse });
            }
            if ui.input.double {
                self.zoom_target = 1.0;
                self.anchor = None;
                self.follow = true;
                self.yaw = 0.6;
                self.pitch = 0.35;
            } else if ui.input.pressed {
                self.dragging = Some(ui.input.mouse);
            }
            ui.set_cursor(if self.dragging.is_some() { Cursor::Grab } else { Cursor::Arrow });
        }
        if let Some((lx, ly)) = self.dragging {
            if !ui.input.down {
                self.dragging = None;
            } else {
                let (mx, my) = ui.input.mouse;
                let (dx, dy) = (mx - lx, my - ly);
                if self.mode == Mode::Space {
                    self.yaw += dx * 0.008;
                    self.pitch = (self.pitch + dy * 0.008).clamp(-1.4, 1.4);
                } else if dx != 0.0 || dy != 0.0 {
                    self.follow = false;
                    self.camera.0 -= dx / unit;
                    self.camera.1 += dy / unit;
                }
                self.dragging = Some((mx, my));
                ui.set_cursor(Cursor::Grab);
            }
        }
    }
}

/// A small toggle on the night palette.
fn chip(ui: &mut Ui, r: Rect, label: &str, on: bool, size: f32, font: Font) -> bool {
    let hover = ui.hover(r);
    let bg = if on { c(TEAL).with_alpha(0.20) } else if hover { white(0.08) } else { c(PANEL).with_alpha(0.85) };
    ui.canvas.fill_round_rect(r, 6.0, bg);
    ui.canvas.stroke_round_rect(r, 6.0, 1.0, if on { c(TEAL).with_alpha(0.75) } else { white(0.12) });
    ui.label_center(r, label, size, font, if on { c(INK) } else { c(MUTED).mix(c(INK), if hover { 0.5 } else { 0.0 }) });
    if hover {
        ui.set_cursor(Cursor::Hand);
    }
    ui.clicked(r)
}

