//! Inspect → Math: the mathematics of the open model, derived from its own config and weights.
//!
//! Formulas (typeset by `math_tex`) for every block, each symbol linked to its tensor (shape,
//! dtype, statistics, values) and coloured by its role; hovering a symbol highlights it in every
//! formula and selects its tensor in the shared Workspace (Tensors, Architecture map… follow).
//! "Step" walks the chosen block on a real input with our own arithmetic and the engine's check
//! per stage (tiles of the first product filling in, softmax under a live temperature slider,
//! RoPE pairs turning by their real angles, norms rescaling, residual streams merging, routing);
//! "Play" walks every token in turn (the shared clock), with pinned symbols as sparklines.
//! "Whole model" holds parameter and FLOP formulas, spectra, sensitivity, the training step and
//! steering; "Paradigms" the lessons each symbol links to; "Physics" the PINN/FNO/HNN fixtures.
//! Exports: LaTeX, Markdown, Jupyter.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use modeldive_core::{Json, Source};
use modeldive_engine::math::{self, live, physics, step, whole, Derivation, Paradigm};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{ButtonKind, Font, Theme, Ui};

use super::math_tex::{self, Hit, Style};
use super::{ActionSpec, Section, View};
use crate::jobs::Job;
use crate::lang::{mark, tr, trf};
use crate::Ctx;

const TABS: [&str; 7] = [mark("Formulas"), mark("Step through"), mark("Whole model"), mark("Paradigms"), mark("Physics"), mark("Live lab"), mark("Variants")];

#[path = "math_lab.rs"]
mod lab;
const LEVELS: [&str; 3] = [mark("Beginner"), mark("Intermediate"), mark("Expert")];
const DEFAULT_PROMPT: &str = "The capital of France is";

/// The Math view's clock, shared with any view that wants to follow it (3-D, headset): the token
/// and layer the formulas show now. Written every frame the view is drawn.
static CLOCK_TOKEN: AtomicUsize = AtomicUsize::new(0);
static CLOCK_LAYER: AtomicUsize = AtomicUsize::new(0);

/// (token, layer) the Math view follows now.
pub fn clock() -> (usize, usize) {
    (CLOCK_TOKEN.load(Ordering::Relaxed), CLOCK_LAYER.load(Ordering::Relaxed))
}

/// The lesson for each paradigm: title and three depths.
pub fn lesson(p: Paradigm) -> (&'static str, [&'static str; 3]) {
    match p {
        Paradigm::LinearAlgebra => (mark("Linear algebra"), ["A matrix is a machine that turns one list of numbers into another by weighted sums. Every layer of a network is mostly such machines.", "Matmul is a linear map; W_Q, W_K, W_V project the residual stream onto head subspaces; residual adds sum vectors; the SVD W = UΣVᵀ shows which directions a matrix stretches; LoRA adds a rank-r update BA.", "Rank and spectra bound what a layer can express; orthogonal rotations (QuaRot, Hadamard) change the basis without changing the function, spreading outliers before quantisation; attention is a bilinear form xᵀW_QW_Kᵀy of rank ≤ head_dim."]),
        Paradigm::Probability => (mark("Probability and statistics"), ["Softmax turns scores into percentages that add up to 100%. The model's answer is a probability for every token.", "Temperature T divides the logits: T<1 sharpens, T>1 flattens; top-k and top-p cut the tail before sampling. Weight and activation distributions are summarised by mean, variance and kurtosis (outliers).", "softmax is the maximum-entropy distribution with given expected logits; routing is a categorical choice made by top-k; probe and head-significance results need confidence intervals (bootstrap) and permutation tests against shuffled tokens."]),
        Paradigm::Calculus => (mark("Calculus and optimisation"), ["Training nudges every weight a tiny step downhill on the error.", "The gradient is found by the chain rule backwards through the graph (backprop); for the output layer ∂L/∂z = p − one-hot. Adam keeps running means of the gradient (m) and its square (v), with bias correction.", "The block Jacobian ∂h'/∂h ≈ I + small for pre-norm residual blocks; GPTQ uses the Hessian H = 2XXᵀ of the layer's squared error to choose rounding; learning-rate schedules (warm-up, cosine) control the step along the loss landscape."]),
        Paradigm::Information => (mark("Information theory"), ["Entropy measures how unsure the model is about the next token, in nats or bits.", "Cross-entropy −log p(correct) is the training loss; perplexity = e^{loss}; KL divergence measures how much one distribution changed (e.g. by steering or temperature).", "Minimising cross-entropy is maximum likelihood; KL is the expected log-likelihood ratio; the effective rank of a spectrum is the exponential of its entropy."]),
        Paradigm::Numerics => (mark("Numerical analysis"), ["Computers round numbers; smaller formats (bf16, 8-bit, 4-bit) round more.", "Quantisation adds an error roughly like noise with variance Δ²/12 per weight; the signal-to-quantisation-noise ratio is about 6 dB per bit. Softmax subtracts the maximum before exp and norms add ε to stay stable.", "Error propagates through the layer's condition number; per-group scales bound the error by the group's largest weight; accumulation in f32 keeps dot products accurate."]),
        Paradigm::Signal => (mark("Signal processing"), ["Signals are made of waves; filters keep some waves and drop others.", "RoPE rotates pairs at geometric frequencies θ_i = base^{−2i/d}; audio front ends are learned filter banks or STFT + mel; convolution is a sliding weighted sum.", "Convolution is multiplication in the Fourier domain; RoPE scores are Fourier series in the offset; the FNO learns per-mode multipliers."]),
        Paradigm::Geometry => (mark("Geometry and topology"), ["Each token is a point in a space with thousands of directions; similar meanings sit close together.", "Cosine similarity compares directions; norms rescale vectors to the unit sphere (times a gain); features may be stored in superposition, more features than dimensions, nearly orthogonal.", "Representations lie near low-dimensional manifolds; RMSNorm maps to an ellipsoid; linear probes find directions; steering moves along them."]),
        Paradigm::Graphs => (mark("Graph theory"), ["A network is a graph of operations; data flows along its edges.", "The computation graph orders the operations; GNNs pass messages along a data graph's edges.", "Backprop is reverse-mode differentiation over the DAG; attention is message passing on a complete (causal) graph."]),
        Paradigm::Dynamics => (mark("Dynamical systems"), ["Some models keep a memory that changes a little with every new input.", "SSMs/RNNs: h_t = Ā h_{t−1} + B̄ x_t; diffusion runs a noising process forward and a denoising ODE/SDE backward.", "Stability needs |eig(Ā)| < 1; Mamba's zero-order hold e^{ΔA}; the probability-flow ODE shares marginals with the reverse SDE."]),
        Paradigm::Mechanics => (mark("Classical mechanics"), ["Things move along the slope of their energy; with no friction the energy stays the same.", "Hamilton's equations q̇ = ∂H/∂p, ṗ = −∂H/∂q; a Hamiltonian network learns H.", "Symplectic integrators preserve phase-space volume, bounding the energy error; Noether ties symmetries to conserved quantities."]),
        Paradigm::Fluids => (mark("Fluid dynamics"), ["Fluids carry and spread things around.", "Navier–Stokes ∂u/∂t + (u·∇)u = −∇p/ρ + ν∇²u; Burgers is its 1-D toy; neural operators learn the solution map.", "Advection–diffusion balance (Reynolds number) sets how hard the PDE is for a network."]),
        Paradigm::Thermo => (mark("Thermodynamics and statistical mechanics"), ["Heat flows from hot to cold and evens out.", "The heat equation u_t = α u_xx; softmax is a Boltzmann distribution with temperature T.", "Free energy F = −T log Z; the logits' log-sum-exp is a log partition function; diffusion is entropy production."]),
        Paradigm::Symmetry => (mark("Symmetry"), ["A symmetry is a change that leaves the answer the same.", "Convolutions are translation-equivariant; equivariant GNNs respect rotations E(3); RoPE makes attention depend only on relative position.", "Noether's theorem: continuous symmetries ⇔ conserved quantities; equivariance constrains weights to commute with the group action."]),
    }
}

/// Everything computed for one walk: the step-through, the next-token information, counts.
pub struct Pack {
    pub walk: Option<step::Walk>,
    pub walk_error: Option<String>,
    pub info: Option<whole::Info>,
    pub ids: Vec<u32>,
    pub tokens: Vec<String>,
    /// The chosen layer's output norm per token (for the replay rail).
    pub norms: Vec<f32>,
    /// Next-token logits at the chosen token, the final state there, and the next real token
    /// (or the argmax at the end): the inputs of the what-if sampler and the training lab.
    pub logits: Vec<f32>,
    pub h_final: Vec<f32>,
    pub target: usize,
    /// The 64 likeliest next tokens at T = 1, decoded.
    pub names: Vec<(usize, String)>,
    /// Non-decoder models (ViT/BEiT, wav2vec 2.0/WavLM, ResNet, UNet, DiT): (family, layers,
    /// what the input was). Bidirectional attention: only the chosen query's row is known.
    pub encoder: Option<(&'static str, usize, String, (usize, usize))>,
}

/// An equation's explanation in the chosen language: the template translated, its values filled
/// in (word values such as "RMS" translated too; isolated in right-to-left text).
pub fn level_text(e: &math::Eq, level: usize) -> String {
    let level = level.min(2);
    let (tpl, args) = &e.level_tpl[level];
    if args.is_empty() {
        return crate::lang::tr_dyn(&e.levels[level]);
    }
    let rtl = crate::lang::rtl();
    let vals: Vec<String> = args.iter().map(|a| crate::lang::tr_dyn(a)).map(|v| if rtl && !v.is_empty() { format!("\u{2068}{v}\u{2069}") } else { v }).collect();
    math::fill(&crate::lang::tr_dyn(tpl), &vals)
}

/// A full-layer walk (`math::layers`) shown with the step-through's panels.
fn walk_of_layer(fw: &math::layers::FolderWalk) -> step::Walk {
    let w = &fw.walk;
    let n = fw.tokens.max(1);
    let heads = w.probs.len() / n;
    let mut probs = vec![0f32; heads * n * n];
    for h in 0..heads {
        probs[(h * n + w.token) * n..(h * n + w.token + 1) * n].copy_from_slice(&w.probs[h * n..(h + 1) * n]);
    }
    let scores = if heads > 0 { w.probs[..n].iter().map(|p| p.max(1e-30).ln()).collect() } else { Vec::new() };
    let max_err = w.stages.iter().filter_map(|s| s.engine_err).fold(0f32, f32::max);
    step::Walk { layer: w.layer, tokens: n, token: w.token, heads, stages: w.stages.clone(), probs, scores, rope: Vec::new(), tile: step::Tile::default(), routed: None, quant: Vec::new(), max_err, rel_err: w.rel_err }
}

#[derive(Default)]
pub struct Physics {
    pinn: Option<physics::Pinn>,
    fno: Option<(Vec<f64>, Vec<f64>, Vec<f64>)>,
    hnn: Option<(Vec<f64>, Vec<f64>, Vec<(f64, f64)>)>,
    /// The fixtures are trained on a worker thread, never the UI thread.
    job: Option<Job<PhysicsFixtures>>,
}

type PhysicsFixtures = Arc<(physics::Pinn, (Vec<f64>, Vec<f64>, Vec<f64>), (Vec<f64>, Vec<f64>, Vec<(f64, f64)>))>;

pub struct MathView {
    derivation: Option<Arc<Derivation>>,
    derived_for: Option<std::path::PathBuf>,
    derive_error: Option<String>,
    tab: usize,
    level: usize,
    synced_exp: Option<crate::settings::Experience>,
    block: usize,
    eq: usize,
    hot: Option<String>,
    chosen_sym: Option<String>,
    reveal_at: f64,
    job: Option<Job<Arc<Pack>>>,
    pack: Option<Arc<Pack>>,
    walk_key: Option<(usize, usize, String)>,
    token: Option<usize>,
    temperature: f32,
    playing: bool,
    play_at: f64,
    pinned: Vec<(String, Vec<f32>)>,
    whole_job: Option<Job<Arc<WholePack>>>,
    whole: Option<Arc<WholePack>>,
    physics: Physics,
    stats: Option<(String, Result<TensorStats, String>)>,
    /// Animated values per stage (eased towards the walk's numbers).
    shown: Vec<f32>,
    last_t: f64,
    walk_at: f64,
    frames: u64,
    frame_ms: f32,
    status: Option<String>,
    lab: lab::Lab,
    /// Probe runs from the results history (kind `probe`) and when they were read (s).
    probes: Vec<ProbeRow>,
    probes_read: Option<std::time::Instant>,
}

/// One probe run's statistics, as the Probability lesson shows them.
#[derive(Clone, Debug)]
pub struct ProbeRow {
    pub property: String,
    pub model: String,
    pub when: String,
    pub layer: usize,
    pub accuracy: f64,
    pub low: f64,
    pub high: f64,
    pub control: f64,
    pub examples: usize,
    pub binomial_p: f64,
    /// None for runs recorded before the permutation test existed.
    pub permutation_p: Option<f64>,
}

impl ProbeRow {
    pub fn from_record(r: &crate::results::Record) -> Option<ProbeRow> {
        let accuracy = r.metric("held-out accuracy")?;
        let examples = r.metric("examples").unwrap_or(0.0) as usize;
        let correct = r.metric("correct").map(|c| c as usize).unwrap_or((accuracy * examples as f64).round() as usize);
        Some(ProbeRow {
            property: r.title.clone(),
            model: r.model.clone(),
            when: r.when.clone(),
            layer: r.metric("best layer").unwrap_or(0.0) as usize,
            accuracy,
            low: r.metric("interval low").unwrap_or(0.0),
            high: r.metric("interval high").unwrap_or(1.0),
            control: r.metric("control accuracy").unwrap_or(f64::NAN),
            examples,
            binomial_p: r.metric("binomial p").unwrap_or_else(|| modeldive_analysis::probe_fit::binomial_p(correct, examples)),
            permutation_p: r.metric("permutation p"),
        })
    }
    pub fn to_json(&self) -> Json {
        modeldive_core::obj! { "property" => self.property.clone(), "model" => self.model.clone(), "when" => self.when.clone(), "best_layer" => self.layer as i64, "held_out_accuracy" => self.accuracy, "interval_95" => Json::Array(vec![Json::from(self.low), Json::from(self.high)]), "control_accuracy" => self.control, "examples" => self.examples as i64, "binomial_p" => self.binomial_p, "permutation_p" => self.permutation_p.map(Json::from).unwrap_or(Json::Null) }
    }
    pub fn sentence(&self) -> String {
        format!("{} ({}): layer {} {:.1}% [95% CI {:.0}–{:.0}%] on {} held-out examples, control {:.0}%, binomial p {}, permutation p {}", self.property, self.model, self.layer, self.accuracy * 100.0, self.low * 100.0, self.high * 100.0, self.examples, self.control * 100.0, super::creative3::p_value(self.binomial_p), self.permutation_p.map(super::creative3::p_value).unwrap_or_else(|| "not run".into()))
    }
}

/// The newest probe runs first (at most eight).
pub fn probe_rows() -> Vec<ProbeRow> {
    crate::results::load("probe").iter().rev().filter_map(ProbeRow::from_record).take(8).collect()
}

impl Default for MathView {
    fn default() -> Self {
        MathView {
            derivation: None,
            derived_for: None,
            derive_error: None,
            tab: 0,
            level: 0,
            synced_exp: None,
            block: 1,
            eq: 0,
            hot: None,
            chosen_sym: None,
            reveal_at: 0.0,
            job: None,
            pack: None,
            walk_key: None,
            token: None,
            temperature: 1.0,
            playing: false,
            play_at: 0.0,
            pinned: Vec::new(),
            whole_job: None,
            whole: None,
            physics: Physics::default(),
            stats: None,
            shown: Vec::new(),
            last_t: 0.0,
            walk_at: -100.0,
            frames: 0,
            frame_ms: 0.0,
            status: None,
            lab: lab::Lab::new(),
            probes: Vec::new(),
            probes_read: None,
        }
    }
}

pub struct WholePack {
    pub counts: whole::Counts,
    pub formula: String,
    pub spectrum: Vec<(String, Vec<f64>)>,
    pub sensitivity: Option<whole::Sensitivity>,
    pub train: Option<whole::TrainStep>,
    pub steer: Option<whole::Steer>,
    pub noise: Vec<(String, f64)>,
    pub design_params: Option<f64>,
}

#[derive(Clone)]
pub struct TensorStats {
    pub shape: Vec<u64>,
    pub dtype: String,
    pub mean: f64,
    pub std: f64,
    pub min: f64,
    pub max: f64,
    pub kurtosis: f64,
    pub first: Vec<f32>,
    pub read: usize,
}

fn tensor_stats(s: &dyn Source, name: &str) -> Result<TensorStats, String> {
    let info = s.tensors().iter().find(|t| t.name == name).ok_or_else(|| format!("{name} is not in the file"))?.clone();
    let n = info.numel().min(1 << 18);
    let v = s.read_range(name, 0, n).map_err(|e| e.to_string())?;
    let len = v.len().max(1) as f64;
    let mean = v.iter().map(|&x| x as f64).sum::<f64>() / len;
    let var = v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / len;
    let k4 = v.iter().map(|&x| (x as f64 - mean).powi(4)).sum::<f64>() / len;
    Ok(TensorStats {
        shape: info.shape.clone(),
        dtype: info.dtype.clone(),
        mean,
        std: var.sqrt(),
        min: v.iter().copied().fold(f32::INFINITY, f32::min) as f64,
        max: v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64,
        kurtosis: if var > 0.0 { k4 / (var * var) - 3.0 } else { 0.0 },
        first: v.iter().take(8).copied().collect(),
        read: v.len(),
    })
}

/// A role colour for a symbol, the same in every formula (from the theme's categorical palette,
/// which is tuned separately for light and dark).
fn sym_color(t: &Theme, id: &str) -> Color {
    let p = &t.palette;
    match id {
        "Wq" | "q" => p[0],
        "Wk" | "k" => p[1],
        "Wv" | "v" => p[2],
        "Wo" | "A" | "qk" => p[3],
        "Wg" | "Wr" => p[4],
        "Wu" | "Win" | "E" | "xp" => p[5],
        "Wd" | "U" | "D" => p[6],
        "g" | "b" | "theta" | "alpha" | "R" => p[7],
        _ => t.series_strong,
    }
}

fn fmt(v: f64) -> String {
    if v == 0.0 {
        "0".into()
    } else if v.abs() >= 1e4 || v.abs() < 1e-3 {
        format!("{v:.3e}")
    } else {
        format!("{v:.4}")
    }
}

fn big(v: f64) -> String {
    if v >= 1e9 {
        format!("{:.3} B", v / 1e9)
    } else if v >= 1e6 {
        format!("{:.2} M", v / 1e6)
    } else if v >= 1e3 {
        format!("{:.1} K", v / 1e3)
    } else {
        format!("{v:.0}")
    }
}

impl MathView {
    fn derive(&mut self, ctx: &mut Ctx) -> Option<Arc<Derivation>> {
        let m = ctx.model.as_mut()?;
        if self.derived_for.as_ref() != Some(&m.path) {
            self.derivation = None;
            self.derive_error = None;
            self.pack = None;
            self.job = None;
            self.whole = None;
            self.whole_job = None;
            self.walk_key = None;
            self.derived_for = Some(m.path.clone());
            let cfg = m.source.config();
            // Families whose runners live elsewhere: from the config and the tensor table.
            let sched = m.path.join("scheduler/scheduler_config.json");
            let from_cfg = if sched.exists() { std::fs::read_to_string(&sched).ok().and_then(|t| Json::parse(&t).ok()).and_then(|c| math::derive_config(&c, m.source.tensors())) } else { math::derive_config(&cfg, m.source.tensors()) };
            if let Some(d) = from_cfg {
                self.derivation = Some(Arc::new(d));
            }
        }
        if self.derivation.is_none() && self.derive_error.is_none() && m.kind == crate::ModelKind::TextGeneration {
            if let Some(e) = m.engine() {
                let src = m.runnable.clone();
                let dt = move |n: &str| src.tensors().iter().find(|t| t.name == n).map(|t| t.dtype.clone()).unwrap_or_default();
                self.derivation = Some(Arc::new(math::derive_model(&e.model, &dt)));
                self.reveal_at = 0.0;
            }
        }
        self.derivation.clone()
    }

    fn prompt(ctx: &Ctx) -> String {
        if ctx.ws.prompt.trim().is_empty() {
            DEFAULT_PROMPT.into()
        } else {
            ctx.ws.prompt.clone()
        }
    }

    /// Start (or keep) the walk for the chosen layer and token.
    fn ensure_walk(&mut self, ctx: &mut Ctx, layer: usize) {
        let prompt = Self::prompt(ctx);
        let token = self.token.unwrap_or(usize::MAX);
        let key = (layer, token, prompt.clone());
        if self.walk_key.as_ref() == Some(&key) {
            return;
        }
        let Some(m) = ctx.model.as_mut() else { return };
        let Some(e) = m.engine() else { return };
        self.walk_key = Some(key);
        self.job = Some(
            Job::spawn_model(move |p| {
                p.set(0.1, tr("Running the model"));
                let mut ids = e.tokenizer.encode(&prompt);
                ids.truncate(32);
                if ids.is_empty() {
                    return Err(tr("The prompt gave no tokens"));
                }
                let t = ids.len();
                let tok = token.min(t - 1);
                let trace = step::engine_trace(&e.model, &ids).map_err(|x| x.to_string())?;
                p.set(0.5, tr("Computing every step from the equations"));
                let (walk, walk_error) = match step::walk_ids(&e.model, &trace, t, Some(&ids), layer, tok, true) {
                    Ok(w) => (Some(w), None),
                    Err(x) => (None, Some(x.to_string())),
                };
                let logits = e.model.logits(trace.states.last().unwrap(), t);
                let info = Some(whole::information(&logits, e.model.vocab, &ids, tok));
                let (v, hd) = (e.model.vocab, e.model.hidden);
                let row_l = logits[tok * v..(tok + 1) * v].to_vec();
                let h_final = trace.states.last().unwrap()[tok * hd..(tok + 1) * hd].to_vec();
                let mut order: Vec<usize> = (0..v).collect();
                order.sort_by(|a, b| row_l[*b].total_cmp(&row_l[*a]));
                let target = ids.get(tok + 1).map(|&i| i as usize).unwrap_or(order[0]);
                let names = order.iter().take(64).map(|&i| (i, e.tokenizer.decode(&[i as u32], false))).collect();
                let d = e.model.hidden;
                let norms = (0..t).map(|i| trace.states[layer + 1][i * d..(i + 1) * d].iter().map(|v| v * v).sum::<f32>().sqrt()).collect();
                let tokens = ids.iter().map(|&i| e.tokenizer.decode(&[i], false)).collect();
                Ok(Arc::new(Pack { walk, walk_error, info, ids, tokens, norms, logits: row_l, h_final, target, names, encoder: None }))
            })
            .named(&tr("Stepping through the maths")),
        );
    }

    /// The full-layer walk for a model the decoder engine does not run.
    fn ensure_folder_walk(&mut self, ctx: &mut Ctx, layer: usize) {
        let token = self.token.unwrap_or(usize::MAX);
        let key = (layer, token, "folder".to_string());
        if self.walk_key.as_ref() == Some(&key) {
            return;
        }
        let Some(m) = ctx.model.as_ref() else { return };
        let dir = if m.path.is_dir() { m.path.clone() } else { m.path.parent().map(|p| p.to_path_buf()).unwrap_or_default() };
        self.walk_key = Some(key);
        self.job = Some(
            Job::spawn(move |p| {
                p.set(0.2, tr("Computing every step from the equations"));
                let first = math::layers::walk_folder(&dir, layer, 0).map_err(|e| e.to_string())?;
                let fw = if token == usize::MAX { first } else { math::layers::walk_folder(&dir, layer, token.min(first.tokens.saturating_sub(1))).map_err(|e| e.to_string())? };
                let walk = walk_of_layer(&fw);
                let norms = fw.walk.out.chunks(fw.walk.out.len() / fw.tokens.max(1)).map(|r| r.iter().map(|v| v * v).sum::<f32>().sqrt()).collect();
                Ok(Arc::new(Pack { walk: Some(walk), walk_error: None, info: None, ids: (0..fw.tokens as u32).collect(), tokens: fw.labels.clone(), norms, logits: Vec::new(), h_final: Vec::new(), target: 0, names: Vec::new(), encoder: Some((fw.family, fw.layers, fw.input.clone(), fw.size)) }))
            })
            .named(&tr("Stepping through the maths")),
        );
    }

    fn ensure_whole(&mut self, ctx: &mut Ctx, layer: usize) {
        if self.whole_job.is_some() {
            return;
        }
        let prompt = Self::prompt(ctx);
        let Some(m) = ctx.model.as_mut() else { return };
        let Some(e) = m.engine() else { return };
        let cfg = m.source.config();
        self.whole_job = Some(
            Job::spawn_model(move |p| {
                let model = &e.model;
                let counts = whole::counts(model);
                let formula = if model.blocks.is_empty() { String::new() } else { whole::param_formula(model) };
                p.set(0.2, tr("Singular values of the weights"));
                let b = &model.blocks[layer.min(model.blocks.len() - 1)];
                let mut spectrum = Vec::new();
                for l in [&b.attention.q, &b.attention.o] {
                    if l.rows * l.cols <= 16 << 20 && l.rows > 0 {
                        spectrum.push((l.tag.as_deref().unwrap_or("").to_string(), whole::spectrum(l)));
                    }
                }
                let noise = whole::quant_noise(&b.attention.q, 256);
                p.set(0.5, tr("Sensitivity around the input"));
                let mut ids = e.tokenizer.encode(&prompt);
                ids.truncate(16);
                let (mut sensitivity, mut train, mut steer) = (None, None, None);
                if ids.len() > 1 {
                    let t = ids.len();
                    if let Ok(trace) = step::engine_trace(model, &ids) {
                        sensitivity = whole::sensitivity(model, &trace, t, layer, t - 1, 4).ok();
                        let h = &trace.states[model.blocks.len()];
                        let logits = model.logits(h, t);
                        let target = ids[t - 1] as usize;
                        let c = modeldive_engine::train::optim::Config { lr: 1e-4, weight_decay: 0.01, ..Default::default() };
                        train = Some(whole::train_step(model, &h[(t - 2) * model.hidden..(t - 1) * model.hidden], &logits[(t - 2) * model.vocab..(t - 1) * model.vocab], target, &c));
                        p.set(0.8, tr("Steering"));
                        let mut dir = vec![0f32; model.hidden];
                        model.embed.row(target.min(model.embed.rows - 1), &mut dir);
                        let n = dir.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
                        dir.iter_mut().for_each(|v| *v /= n);
                        steer = whole::steer(model, &ids, layer, &dir, 4.0).ok();
                    }
                }
                let design_params = crate::design::from_hf_config(&cfg).map(|d| crate::design::evaluate(&d, &crate::design::Registry::builtin()).params);
                Ok(Arc::new(WholePack { counts, formula, spectrum, sensitivity, train, steer, noise, design_params }))
            })
            .named(&tr("Whole-model maths")),
        );
    }

    fn current_eq<'a>(&self, d: &'a Derivation) -> Option<(&'a math::Block, &'a math::Eq)> {
        let b = d.blocks.get(self.block.min(d.blocks.len().saturating_sub(1)))?;
        Some((b, b.eqs.get(self.eq.min(b.eqs.len().saturating_sub(1)))?))
    }

    fn style(&self, t: &Theme) -> Style<'static> {
        let tc = t.clone();
        Style { var: t.ink, ink: t.ink2, num: t.series_strong, op: t.ink2, sym: Box::new(move |id: &str| sym_color(&tc, id)), hot: self.hot.clone().or(self.chosen_sym.clone()), glow: t.series.with_alpha(if t.dark { 0.22 } else { 0.12 }) }
    }

    fn export(&self, format: &str) -> Option<String> {
        let d = self.derivation.as_ref()?;
        let w = self.pack.as_ref().and_then(|p| p.walk.as_ref());
        let eps = d.fact("eps").and_then(|e| e.replace("\\times 10^{", "e").replace('}', "").parse::<f64>().ok()).unwrap_or(1e-6);
        Some(match format {
            "latex" => math::export::latex(d, w),
            "notebook" => math::export::notebook(d, w, eps),
            _ => math::export::markdown(d, w),
        })
    }

    fn draw_blocks(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, d: &Derivation) {
        let t = ui.theme.clone();
        ui.scroll(modeldive_ui::id("math-blocks"), r, |ui, r| {
            let mut y = r.y;
            for (i, b) in d.blocks.iter().enumerate() {
                let row = Rect::new(r.x, y, r.w, 26.0);
                let on = i == self.block;
                if on {
                    ui.canvas.fill_round_rect(row, 6.0, t.series.with_alpha(if t.dark { 0.2 } else { 0.1 }));
                }
                if ui.hover(row) {
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                    if !on {
                        ui.canvas.fill_round_rect(row, 6.0, t.wash);
                    }
                }
                if ui.clicked(row) {
                    self.block = i;
                    self.eq = 0;
                    self.reveal_at = ui.input.time;
                    if let Some(l) = b.index {
                        ctx.ws.layer = Some(l);
                    }
                }
                let title = match b.index {
                    Some(l) => trf("Layer {}", &[&l]),
                    None => crate::lang::tr_dyn(&b.title),
                };
                ui.label(ui.at(row, 10.0, row.w - 50.0, row.y, row.h), &title, 12.5, if on { Font::Medium } else { Font::Regular }, if on { t.ink } else { t.ink2 });
                ui.label_right(ui.at(row, row.w - 40.0, 32.0, row.y, row.h), &b.eqs.len().to_string(), 11.0, Font::Mono, t.muted);
                y += 28.0;
            }
            y - r.y
        });
    }

    /// The formula card list of one block; returns the symbol hits.
    fn draw_formulas(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, d: &Derivation) {
        let t = ui.theme.clone();
        let Some(b) = d.blocks.get(self.block.min(d.blocks.len().saturating_sub(1))).cloned() else { return };
        let now = ui.input.time;
        if self.reveal_at == 0.0 {
            // First paint shows everything; the build-up plays when the block changes.
            self.reveal_at = now - 10.0;
        }
        let st = self.style(&t);
        let mut hits: Vec<Hit> = Vec::new();
        let level = self.level;
        let mut clicked_eq = None;
        ui.scroll(modeldive_ui::id("math-formulas"), r, |ui, r| {
            let mut y = r.y;
            for (i, e) in b.eqs.iter().enumerate() {
                let node = math_tex::parse(&e.tex);
                let inner_w = r.w - 40.0;
                let fm = math_tex::measure(ui, &node, 19.0);
                let fh = (fm.a + fm.d).max(24.0) * (inner_w / fm.w.max(inner_w)).max(0.6);
                let text = level_text(e, level);
                let ph = ui.paragraph_height(inner_w, &text, 12.5, Font::Regular);
                let h = 44.0 + fh + 14.0 + ph + 30.0;
                let card = Rect::new(r.x, y, r.w, h);
                let on = i == self.eq;
                ui.card(card);
                if on {
                    ui.canvas.stroke_round_rect(card, t.radius, 1.5, t.series.with_alpha(0.6));
                }
                if ui.clicked(card) {
                    clicked_eq = Some(i);
                }
                let (pname, _) = lesson(e.paradigm);
                let pw = ui.text_width(&tr(pname), 11.0, Font::Medium) + 16.0;
                ui.label(ui.at(card, 20.0, inner_w - pw - 16.0, y + 12.0, 20.0), &crate::lang::tr_dyn(&e.title), 13.5, Font::Bold, t.ink);
                let chip = ui.at(card, card.w - pw - 16.0, pw, y + 12.0, 20.0);
                ui.canvas.fill_round_rect(chip, 10.0, t.wash);
                ui.label_center(chip, &tr(pname), 11.0, Font::Medium, t.ink2);
                // Formulas stay left to right in every language.
                let k = (((now - self.reveal_at) as f32 - i as f32 * 0.25) / 0.9).clamp(0.0, 1.0);
                let k = modeldive_ui::motion::ease(modeldive_ui::motion::Ease::OutCubic, k);
                if k < 1.0 {
                    ui.state.animating = true;
                }
                math_tex::formula(ui, &node, Rect::new(card.x + 20.0, y + 42.0, inner_w, fh), 19.0, &st, k, &mut hits);
                let py = y + 42.0 + fh + 14.0;
                ui.paragraph(Rect::new(card.x + 20.0, py, inner_w, ph), &text, 12.5, Font::Regular, t.ink2);
                let foot = format!("{}  ·  {}", e.paper.0, e.code);
                ui.label(Rect::new(card.x + 20.0, py + ph + 6.0, inner_w, 18.0), &foot, 10.5, Font::Regular, t.muted);
                y += h + 12.0;
            }
            y - r.y
        });
        if let Some(i) = clicked_eq {
            self.eq = i;
        }
        // Hover and click on symbols (the shared selection follows).
        self.hot = None;
        for h in &hits {
            if ui.hover(h.rect) {
                self.hot = Some(h.id.clone());
                ui.set_cursor(modeldive_ui::Cursor::Hand);
                if ui.input.pressed {
                    self.chosen_sym = Some(h.id.clone());
                    if let Some(s) = b.eqs.iter().flat_map(|e| &e.syms).find(|s| s.id == h.id) {
                        if let Some(tn) = &s.tensor {
                            ctx.ws.tensor = Some(tn.clone());
                        }
                    }
                }
                if let Some(s) = b.eqs.iter().flat_map(|e| &e.syms).find(|s| s.id == h.id) {
                    let mut tip = format!("{} — {}", s.tex, s.meaning);
                    if let Some(tn) = &s.tensor {
                        tip += &format!("\n{tn}  {:?}  {}", s.shape, s.dtype);
                    } else if !s.shape.is_empty() {
                        tip += &format!("\n{:?}", s.shape);
                    }
                    ui.tip(tip, h.rect);
                }
            }
        }
    }

    fn draw_inspector(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, d: &Derivation) {
        let t = ui.theme.clone();
        ui.card(r);
        let r = r.inset(16.0);
        let Some((_, e)) = self.current_eq(d) else { return };
        let e = e.clone();
        let id = self.hot.clone().or(self.chosen_sym.clone()).or_else(|| e.syms.iter().find(|s| s.tensor.is_some()).map(|s| s.id.clone()));
        let sym = id.as_ref().and_then(|id| d.equations().flat_map(|(_, e)| &e.syms).find(|s| &s.id == id && (self.block_has(d, id))).cloned());
        if let Some(s) = &sym {
            if let Some(tn) = &s.tensor {
                if self.stats.as_ref().map(|(n, _)| n) != Some(tn) {
                    if let Some(m) = ctx.model.as_ref() {
                        self.stats = Some((tn.clone(), tensor_stats(m.runnable.as_ref(), tn).or_else(|_| tensor_stats(m.source.as_ref(), tn))));
                    }
                }
            }
        }
        let st_tex = self.style(&t);
        let stats_snapshot = self.stats.clone();
        let walk_pack = self.pack.clone();
        let level = self.level;
        let mut pin_sym: Option<String> = None;
        let (foot, body_r) = r.take_bottom(64.0);
        ui.scroll(modeldive_ui::id("math-inspector"), body_r, |ui, a| {
            let mut y = a.y;
            ui.label(Rect::new(a.x, y, a.w, 18.0), &tr("Symbol"), 11.0, Font::Medium, t.muted);
            y += 22.0;
            if let Some(s) = &sym {
                let node = math_tex::parse(&format!("\\sym{{{}}}{{{}}}", s.id, s.tex));
                let mut hits = Vec::new();
                math_tex::formula(ui, &node, Rect::new(a.x, y, 80.0, 30.0), 24.0, &st_tex, 1.0, &mut hits);
                let mh = ui.paragraph(Rect::new(a.x + 70.0, y, (a.w - 70.0).max(40.0), 80.0), &s.meaning, 12.0, Font::Regular, t.ink2);
                y += mh.max(36.0) + 10.0;
                if let Some(tn) = &s.tensor {
                    ui.label(Rect::new(a.x, y, a.w, 18.0), tn, 11.0, Font::Mono, t.ink);
                    y += 20.0;
                    if let Some((_, Ok(st))) = &stats_snapshot {
                        let rows = [
                            (tr("Shape"), format!("{:?}", st.shape)),
                            (tr("Type"), st.dtype.clone()),
                            (tr("Mean"), fmt(st.mean)),
                            (tr("Std"), fmt(st.std)),
                            (tr("Range"), format!("{} … {}", fmt(st.min), fmt(st.max))),
                            (tr("Excess kurtosis"), fmt(st.kurtosis)),
                            (tr("First values"), st.first.iter().take(4).map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(" ")),
                        ];
                        for (k, v) in rows {
                            ui.label(ui.at(a, 0.0, 110.0, y, 18.0), &k, 11.5, Font::Regular, t.muted);
                            ui.label(ui.at(a, 112.0, (a.w - 112.0).max(40.0), y, 18.0), &v, 11.5, Font::Mono, t.ink);
                            y += 19.0;
                        }
                        ui.label(Rect::new(a.x, y, a.w, 16.0), &trf("from the first {} values", &[&st.read]), 10.0, Font::Regular, t.muted);
                        y += 22.0;
                    }
                } else if !s.shape.is_empty() {
                    ui.label(Rect::new(a.x, y, a.w, 18.0), &format!("{:?}", s.shape), 11.5, Font::Mono, t.ink);
                    y += 22.0;
                }
                // Live value from the walk.
                if let Some(w) = walk_pack.as_ref().and_then(|p| p.walk.as_ref()) {
                    let stage = match s.id.as_str() {
                        "q" | "Wq" => "q",
                        "k" | "Wk" => "k",
                        "v" | "Wv" => "v",
                        "h" | "x" | "h0" => "input",
                        "y" => "output",
                        _ => "",
                    };
                    if let Some(sv) = w.stage(stage) {
                        ui.label(Rect::new(a.x, y, a.w, 18.0), &trf("Live, token {}", &[&w.token]), 11.0, Font::Medium, t.muted);
                        y += 20.0;
                        ui.label(Rect::new(a.x, y, a.w, 18.0), &sv.row.iter().take(5).map(|v| format!("{v:+.3}")).collect::<Vec<_>>().join(" "), 11.5, Font::Mono, t.ink);
                        y += 24.0;
                    }
                }
                let pin = tr("Pin");
                let bw = ui.button_width(&pin);
                if ui.button(Rect::new(a.x, y, bw, 26.0), &pin, ButtonKind::Normal) {
                    pin_sym = Some(s.id.clone());
                }
                y += 36.0;
            }
            ui.divider_h(a.x, a.right(), y);
            y += 12.0;
            let (pname, lv) = lesson(e.paradigm);
            ui.label(Rect::new(a.x, y, a.w, 18.0), &tr(pname), 12.5, Font::Bold, t.ink);
            y += 22.0;
            let lh = ui.paragraph(Rect::new(a.x, y, a.w, 320.0), &crate::lang::tr_dyn(lv[level]), 11.5, Font::Regular, t.ink2);
            y + lh - a.y + 8.0
        });
        if let Some(sid) = pin_sym {
            if !self.pinned.iter().any(|(i, _)| i == &sid) {
                self.pinned.push((sid, Vec::new()));
            }
        }
        let open = tr("Open lesson");
        let bw = ui.button_width(&open);
        if ui.button(Rect::new(foot.x, foot.bottom() - 26.0, bw.min(foot.w), 26.0), &open, ButtonKind::Ghost) {
            self.tab = 3;
        }
        // Links from the formula: its code (read only), its bytes on the Architecture map, its
        // block in Design.
        let layer = d.blocks.get(self.block).and_then(|b| b.index);
        let tensor = e.syms.iter().find_map(|s| s.tensor.clone()).filter(|t| !t.is_empty());
        let mut x = foot.x;
        let y2 = foot.bottom() - 58.0;
        for (k, label) in [tr("Code"), tr("Architecture"), tr("Design")].iter().enumerate() {
            let bw = ui.button_width(label);
            if x + bw > foot.right() + 2.0 {
                break;
            }
            if ui.button(Rect::new(x, y2, bw, 26.0), label, ButtonKind::Normal) {
                let mut target = crate::workspace::Target::new();
                if let Some(l) = layer {
                    target = target.layer(l);
                }
                if let Some(tn) = &tensor {
                    target = target.tensor(tn);
                }
                match k {
                    0 => self.lab.code = Some(if e.code.is_empty() { "crates/engine/src/math/mod.rs derive_model".into() } else { e.code.clone() }),
                    1 => ctx.open_in("Architecture map", target),
                    _ => ctx.open_in("Design", target),
                }
            }
            x += bw + 6.0;
        }
    }

    fn block_has(&self, d: &Derivation, id: &str) -> bool {
        d.blocks.get(self.block).is_some_and(|b| b.eqs.iter().any(|e| e.syms.iter().any(|s| s.id == id)))
    }

    fn draw_step(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let now = ui.input.time;
        let dt = ((now - self.last_t) as f32).clamp(0.0, 0.1);
        self.last_t = now;
        let Some(pack) = self.pack.clone() else {
            if let Some(j) = self.job.as_mut() {
                let (k, m) = j.progress.get();
                return super::working(ui, r, &m, k);
            }
            return super::empty(ui, r, &tr("Nothing to step through yet"), &tr("Open a model to step through its maths"));
        };
        let Some(w) = pack.walk.as_ref() else {
            return super::error(ui, r, pack.walk_error.as_deref().unwrap_or(""));
        };
        // The token rail (replay/scrub) and transport.
        let (bar, rest) = r.take_top(40.0);
        let play = if self.playing { tr("Pause") } else { tr("Play") };
        let pw = ui.button_width(&play);
        if ui.button(Rect::new(bar.x, bar.y + 4.0, pw, 28.0), &play, ButtonKind::Primary) {
            self.playing = !self.playing;
            self.play_at = now;
        }
        let n = pack.ids.len();
        let rail = Rect::new(bar.x + pw + 16.0, bar.y, bar.w - pw - 16.0, 36.0);
        let cw = rail.w / n.max(1) as f32;
        let maxn = pack.norms.iter().copied().fold(1e-6, f32::max);
        for i in 0..n {
            let c = Rect::new(rail.x + i as f32 * cw + 1.0, rail.y + 2.0, cw - 2.0, 32.0);
            let on = i == w.token;
            ui.canvas.fill_round_rect(c, 5.0, if on { t.series.with_alpha(0.25) } else { t.wash });
            let hgt = 26.0 * pack.norms[i] / maxn;
            ui.canvas.fill_rect(Rect::new(c.x + 3.0, c.bottom() - 3.0 - hgt * 0.3, c.w - 6.0, hgt * 0.3), t.series.with_alpha(0.35));
            let s = pack.tokens.get(i).map(|s| s.replace('\n', "⏎")).unwrap_or_default();
            ui.label_center(Rect::new(c.x, c.y, c.w, 20.0), &s, 11.0, Font::Mono, if on { t.ink } else { t.ink2 });
            if ui.clicked(c) {
                self.token = Some(i);
                ctx.ws.tick("math", Some(i), None, false);
            }
        }
        if self.playing {
            ui.state.animating = true;
            if now - self.play_at > 1.2 && self.job.as_ref().is_none_or(|j| j.result.is_some()) {
                self.play_at = now;
                let next = (w.token + 1) % n;
                self.token = Some(next);
                ctx.ws.tick("math", Some(next), None, true);
            }
        }
        let (left, right) = rest.pad(0.0, 8.0, 0.0, 0.0).take_left(rest.w * 0.5);
        // Stages: values easing towards the walk's numbers.
        let total: usize = w.stages.iter().map(|s| s.row.len().min(48)).sum();
        if self.shown.len() != total {
            // First appearance: show the numbers at once; later walks ease towards theirs.
            self.shown = w.stages.iter().flat_map(|s| {
                let k = s.row.len().min(48);
                let sc = s.row.iter().take(k).fold(1e-6f32, |a, v| a.max(v.abs()));
                s.row.iter().take(k).map(move |v| v / sc).collect::<Vec<f32>>()
            }).collect();
        }
        let mut off = 0;
        let mut moving = false;
        let rows = w.stages.len().max(1) as f32;
        let rh = (left.h / rows).clamp(26.0, 40.0);
        let mut y = left.y;
        for s in &w.stages {
            let k = s.row.len().min(48);
            let row = Rect::new(left.x, y, left.w - 12.0, rh - 4.0);
            // The title shrinks to fit its column, and the bars sit beside it in either direction.
            let title = crate::lang::tr_dyn(&s.title);
            let tw = ui.text_width(&title, 11.5, Font::Regular);
            let size = if tw > 148.0 { (11.5 * 148.0 / tw).max(8.5) } else { 11.5 };
            ui.label(ui.at(row, 0.0, 150.0, row.y, row.h), &title, size, Font::Regular, t.ink2);
            let scale = s.row.iter().take(k).fold(1e-6f32, |a, v| a.max(v.abs()));
            let cells = ui.at(row, 154.0, row.w - 154.0 - 70.0, row.y + 4.0, row.h - 8.0);
            let cwid = cells.w / k.max(1) as f32;
            for j in 0..k {
                let target = s.row[j] / scale;
                let v = &mut self.shown[off + j];
                *v += (target - *v) * (1.0 - (-dt * 10.0).exp());
                if (target - *v).abs() > 1e-3 {
                    moving = true;
                }
                ui.canvas.fill_rect(Rect::new(cells.x + j as f32 * cwid, cells.y, cwid - 1.0, cells.h), t.diverging(*v));
            }
            off += k;
            let (txt, col) = match s.engine_err {
                Some(e) if e < 1e-3 => (format!("✓ {e:.0e}"), t.good),
                Some(e) => (format!("Δ {e:.1e}"), t.warning),
                None => ("—".into(), t.muted),
            };
            ui.label_right(ui.at(row, row.w - 66.0, 66.0, row.y, row.h), &txt, 10.5, Font::Mono, col);
            y += rh;
        }
        if moving {
            ui.state.animating = true;
        }
        // Right: attention + softmax temperature, RoPE circle, tile, routing, quant.
        // Panels only for what the layer has: no attention / RoPE on attention-free layers
        // (convolutions, SSMs, RWKV), no RoPE on encoders, no tile when nothing was tiled.
        let right = right.pad(12.0, 0.0, 0.0, 0.0);
        let (has_att, has_rope, has_tile) = (w.heads > 0 && w.tokens > 0 && !w.probs.is_empty(), !w.rope.is_empty(), w.tile.n > 0);
        let causal = pack.encoder.is_none();
        let (top, bottom) = if has_att || has_rope { right.take_top(right.h * 0.5) } else { right.take_top(0.0) };
        match (has_att, has_rope) {
            (true, true) => {
                let (att, rope) = top.take_left(top.w * 0.5);
                self.draw_attention(ui, att.pad(0.0, 0.0, 8.0, 8.0), w, causal);
                self.draw_rope(ui, rope.pad(8.0, 0.0, 0.0, 8.0), w, now);
            }
            (true, false) => self.draw_attention(ui, top.pad(0.0, 0.0, 8.0, 8.0), w, causal),
            (false, true) => self.draw_rope(ui, top.pad(0.0, 0.0, 8.0, 8.0), w, now),
            _ => {}
        }
        let (tile, side) = if has_tile { bottom.take_left(bottom.w * 0.5) } else { bottom.take_left(0.0) };
        if has_tile {
            self.draw_tile(ui, tile.pad(0.0, 0.0, 8.0, 0.0), w, now);
        }
        let mut yy = side.y + 4.0;
        if let Some((fam, layers, input, size)) = &pack.encoder {
            let sx = side.x + 8.0;
            let name = match *fam {
                "vit" => tr("Vision transformer layer"),
                "speech" => tr("Speech encoder layer"),
                "cnn" => tr("ResNet layer"),
                "unet" => tr("UNet resnet block"),
                _ => tr("DiT joint block"),
            };
            ui.label(Rect::new(sx, yy, side.w - 8.0, 18.0), &trf("Layer walk: {} (layer {} of {})", &[&name, &(w.layer + 1), layers]), 12.0, Font::Bold, t.ink);
            yy += 20.0;
            let input = if size.0 > 0 { trf("{} × {} synthetic picture", &[&size.0, &size.1]) } else { crate::lang::tr_dyn(input) };
            ui.label(Rect::new(sx, yy, side.w - 8.0, 18.0), &input, 11.0, Font::Regular, t.muted);
            yy += 24.0;
        }
        let sx = side.x + 8.0;
        ui.label(Rect::new(sx, yy, side.w, 18.0), &tr("Engine check"), 12.0, Font::Bold, t.ink);
        yy += 20.0;
        ui.label(Rect::new(sx, yy, side.w, 18.0), &trf("max |Δ| {} · relative {}", &[&format!("{:.1e}", w.max_err), &format!("{:.1e}", w.rel_err)]), 11.5, Font::Mono, if w.max_err < 1e-3 { t.good } else { t.warning });
        yy += 26.0;
        if !w.quant.is_empty() {
            ui.label(Rect::new(sx, yy, side.w, 18.0), &tr("Quantisation"), 12.0, Font::Bold, t.ink);
            yy += 20.0;
        }
        for (q, rel, worst) in &w.quant {
            ui.label(Rect::new(sx, yy, side.w, 18.0), &format!("{q}: {:.2}% · {}", rel * 100.0, fmt(*worst as f64)), 11.0, Font::Mono, t.ink2);
            yy += 18.0;
        }
        if let Some(rt) = &w.routed {
            yy += 8.0;
            ui.label(Rect::new(sx, yy, side.w, 18.0), &trf("Routing: top {} of {}", &[&rt.top_k, &rt.probs.len()]), 12.0, Font::Bold, t.ink);
            yy += 20.0;
            let bw = (side.w - 16.0) / rt.probs.len().max(1) as f32;
            let pm = rt.probs.iter().copied().fold(1e-6, f32::max);
            for (e, p) in rt.probs.iter().enumerate() {
                let h = 40.0 * p / pm;
                let col = if rt.chosen.contains(&e) { t.palette[4] } else { t.axis };
                ui.canvas.fill_rect(Rect::new(sx + e as f32 * bw, yy + 40.0 - h, (bw - 1.0).max(1.0), h), col);
            }
            yy += 46.0;
        }
        if let Some(info) = &pack.info {
            yy += 8.0;
            ui.label(Rect::new(sx, yy, side.w, 18.0), &trf("Next token: entropy {} nats, perplexity {}", &[&format!("{:.2}", info.entropy_nats), &format!("{:.1}", info.perplexity)]), 11.0, Font::Regular, t.ink2);
        }
        // Pinned symbols: a sparkline of the layer output's norm per token (the shared clock).
        let _ = yy;
    }

    fn draw_attention(&mut self, ui: &mut Ui, r: Rect, w: &step::Walk, causal: bool) {
        let t = ui.theme.clone();
        ui.label(Rect::new(r.x, r.y, r.w, 18.0), &tr("Attention, head 0, at temperature"), 11.5, Font::Bold, t.ink);
        let sl = Rect::new(r.x, r.y + 22.0, r.w - 50.0, 18.0);
        ui.slider(modeldive_ui::id("math-temp"), sl, &mut self.temperature, 0.1, 4.0);
        ui.label_right(Rect::new(sl.right(), sl.y, 46.0, 18.0), &format!("{:.2}", self.temperature), 11.0, Font::Mono, t.ink2);
        let n = w.tokens;
        if w.heads == 0 || n == 0 {
            return;
        }
        // Rows: ours from the walk; the chosen token's row recomputed live at the slider's temperature.
        let side = r.w.min(r.h - 60.0).max(0.0);
        if side < 8.0 {
            return;
        }
        let g = Rect::new(r.x, r.y + 48.0, side, side);
        let c = g.w / n as f32;
        for i in 0..n {
            let row: Vec<f32> = if i == w.token {
                let mut s: Vec<f32> = w.scores.iter().map(|v| v / self.temperature).collect();
                let m = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut z = 0.0;
                for v in s.iter_mut() {
                    *v = if v.is_finite() { (*v - m).exp() } else { 0.0 };
                    z += *v;
                }
                s.iter().map(|v| v / z.max(1e-20)).collect()
            } else if !causal {
                // A bidirectional layer walk keeps only the chosen query's row.
                vec![f32::NAN; n]
            } else {
                w.probs[i * n..(i + 1) * n].to_vec()
            };
            for (j, p) in row.iter().enumerate() {
                let cell = Rect::new(g.x + j as f32 * c, g.y + i as f32 * c, c - 1.0, c - 1.0);
                ui.canvas.fill_rect(cell, if (causal && j > i) || p.is_nan() { t.wash } else { t.sequential(p.sqrt()) });
            }
            if i == w.token {
                ui.canvas.stroke_round_rect(Rect::new(g.x - 1.0, g.y + i as f32 * c - 1.0, g.w + 1.0, c + 1.0), 2.0, 1.5, t.palette[3]);
            }
        }
    }

    fn draw_rope(&mut self, ui: &mut Ui, r: Rect, w: &step::Walk, now: f64) {
        let t = ui.theme.clone();
        ui.label(Rect::new(r.x, r.y, r.w, 18.0), &trf("RoPE at position {}", &[&w.token]), 11.5, Font::Bold, t.ink);
        if w.rope.is_empty() {
            return;
        }
        let rad = ((r.w.min(r.h - 30.0)) / 2.0 - 8.0).max(10.0);
        let (cx, cy) = (r.x + r.w / 2.0, r.y + 26.0 + rad + 4.0);
        ui.canvas.stroke_circle(cx, cy, rad, 1.0, t.grid);
        ui.canvas.line(cx - rad, cy, cx + rad, cy, 1.0, t.grid);
        ui.canvas.line(cx, cy - rad, cx, cy + rad, 1.0, t.grid);
        // Turn each of the first pairs from its value before to after, eased, on a loop.
        let k = modeldive_ui::motion::ease(modeldive_ui::motion::Ease::InOutCubic, ((now % 3.0) / 2.0).min(1.0) as f32);
        ui.state.animating = true;
        let shown = w.rope.len().min(6);
        let scale = w.rope.iter().take(shown).map(|p| p.before.0.hypot(p.before.1)).fold(1e-6, f32::max);
        for (i, p) in w.rope.iter().take(shown).enumerate() {
            let a0 = p.before.1.atan2(p.before.0);
            let a = a0 + (p.angle as f32).rem_euclid(std::f32::consts::TAU) * k;
            let len = rad * p.before.0.hypot(p.before.1) / scale;
            let col = t.palette[i % 8];
            ui.canvas.line(cx, cy, cx + len * a.cos(), cy - len * a.sin(), 2.0, col);
            ui.canvas.fill_circle(cx + len * a.cos(), cy - len * a.sin(), 3.0, col);
        }
        ui.label(Rect::new(r.x, cy + rad + 6.0, r.w, 16.0), &format!("θ₀={} θ₁={}", fmt(w.rope[0].freq), fmt(w.rope.get(1).map_or(0.0, |p| p.freq))), 10.5, Font::Mono, t.muted);
    }

    fn draw_tile(&mut self, ui: &mut Ui, r: Rect, w: &step::Walk, now: f64) {
        let t = ui.theme.clone();
        let tile = &w.tile;
        ui.label(Rect::new(r.x, r.y, r.w, 18.0), &trf("Matmul tile: {}", &[&tile.tensor]), 11.5, Font::Bold, t.ink);
        let n = tile.n;
        if n == 0 {
            return;
        }
        let size = ((r.h - 40.0) / n as f32).min((r.w - 80.0) / (n + 2) as f32).max(4.0);
        let (x0, y0) = (r.x, r.y + 26.0);
        let m = tile.w.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
        let mx = tile.x.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
        // Cells fill in row by row (one product per tick), as a tiled kernel would.
        // Cells fill in row by row (one product per tick) for a moment after each new walk.
        let since = (now - self.walk_at).max(0.0);
        let filled = if since < 4.0 {
            ui.state.animating = true;
            (since * 18.0) as usize
        } else {
            n * n
        };
        for i in 0..n {
            for j in 0..n {
                let v = tile.w[i * n + j] / m;
                let c = Rect::new(x0 + j as f32 * size, y0 + i as f32 * size, size - 1.0, size - 1.0);
                let on = i * n + j < filled;
                ui.canvas.fill_rect(c, if on { t.diverging(v) } else { t.wash });
            }
            let xv = tile.x[i] / mx;
            ui.canvas.fill_rect(Rect::new(x0 + (n as f32 + 0.5) * size, y0 + i as f32 * size, size - 1.0, size - 1.0), t.diverging(xv));
            if (i + 1) * n <= filled {
                ui.label(Rect::new(x0 + (n as f32 + 1.8) * size, y0 + i as f32 * size, 70.0, size), &format!("{:+.3}", tile.y[i]), 10.0, Font::Mono, t.ink2);
            }
        }
    }

    fn draw_whole(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let wp = match self.whole_job.as_mut().map(|j| j.done().cloned()) {
            Some(Some(Ok(w))) => w,
            Some(Some(Err(e))) => return super::error(ui, r, &e),
            Some(None) => {
                let (k, m) = self.whole_job.as_ref().unwrap().progress.get();
                return super::working(ui, r, &m, k);
            }
            None => return super::empty(ui, r, &tr("Nothing to step through yet"), &tr("Whole-model maths needs the text engine")),
        };
        self.whole = Some(wp.clone());
        let st = self.style(&t);
        let mut hits = Vec::new();
        let cols = r.columns(2, 16.0);
        let (a, b) = (cols[0], cols[1]);
        ui.card(a);
        let a = a.inset(16.0);
        let mut y = a.y;
        ui.label(Rect::new(a.x, y, a.w, 18.0), &tr("Parameters and cost"), 13.0, Font::Bold, t.ink);
        y += 26.0;
        if !wp.formula.is_empty() {
            let node = math_tex::parse(&wp.formula);
            let bx = math_tex::formula(ui, &node, Rect::new(a.x, y, a.w, 40.0), 15.0, &st, 1.0, &mut hits);
            y += bx.a + bx.d + 12.0;
        }
        let c = &wp.counts;
        let rows = [
            (tr("Parameters"), big(c.params)),
            (tr("Active per token"), big(c.active)),
            (tr("Design estimate"), wp.design_params.map(big).unwrap_or_else(|| "—".into())),
            (tr("FLOPs per token, 1K context"), big(whole::flops_per_token(c, 1024))),
            (tr("FLOPs per token, 32K context"), big(whole::flops_per_token(c, 32768))),
            (tr("KV cache per token"), crate::util::bytes(c.kv_bytes)),
            (tr("Weights in memory"), crate::util::bytes(c.weight_bytes)),
        ];
        for (k, v) in rows {
            ui.label(ui.at(a, 0.0, 200.0, y, 18.0), &k, 12.0, Font::Regular, t.ink2);
            ui.label(ui.at(a, 204.0, a.w - 204.0, y, 18.0), &v, 12.0, Font::Mono, t.ink);
            y += 21.0;
        }
        y += 10.0;
        if let Some(tr_) = &wp.train {
            ui.label(Rect::new(a.x, y, a.w, 18.0), &tr("One training step (AdamW on W_U)"), 13.0, Font::Bold, t.ink);
            y += 24.0;
            let f = &tr_.first;
            let tex = format!("m = (1-{b1})\\,g = {},\\ v = (1-{b2})\\,g^2 = {},\\ w \\leftarrow w(1-\\eta\\lambda) - \\eta\\frac{{\\hat m}}{{\\sqrt{{\\hat v}}+{}}} : {} \\to {}", fmt(f[1] as f64), fmt(f[2] as f64), fmt(tr_.eps as f64), fmt(f[5] as f64), fmt(f[6] as f64), b1 = tr_.beta1, b2 = tr_.beta2);
            let node = math_tex::parse(&tex);
            let bx = math_tex::formula(ui, &node, Rect::new(a.x, y, a.w, 40.0), 14.0, &st, 1.0, &mut hits);
            y += bx.a + bx.d + 8.0;
            ui.label(Rect::new(a.x, y, a.w, 18.0), &trf("loss {} · ∂L/∂z_y = {} · η = {} · matches the engine's optimiser to {}", &[&format!("{:.3}", tr_.loss), &format!("{:.4}", tr_.dz_target), &fmt(tr_.lr as f64), &format!("{:.0e}", tr_.max_err.max(1e-12))]), 11.0, Font::Regular, t.ink2);
            y += 28.0;
        }
        if let Some(s) = &wp.steer {
            ui.label(Rect::new(a.x, y, a.w, 18.0), &tr("Steering"), 13.0, Font::Bold, t.ink);
            y += 22.0;
            ui.label(Rect::new(a.x, y, a.w, 18.0), &format!("h ← h + {}·v at L{}:  ‖Δh‖ {:.3} → {:.3} at the end, KL {:.4}", s.alpha, s.layer, s.delta_at, s.delta_last, s.kl), 11.5, Font::Mono, t.ink2);
        }
        ui.card(b);
        let b = b.inset(16.0);
        let mut y = b.y;
        ui.label(Rect::new(b.x, y, b.w, 18.0), &tr("Singular values"), 13.0, Font::Bold, t.ink);
        y += 24.0;
        for (i, (name, s)) in wp.spectrum.iter().enumerate() {
            let (eff, r90) = whole::ranks(s);
            ui.label(Rect::new(b.x, y, b.w, 16.0), &format!("{name}: σ₁ {:.3}, effective rank {:.0}, 90% energy in {r90}", s.first().copied().unwrap_or(0.0), eff), 11.0, Font::Mono, t.ink2);
            y += 18.0;
            let ch = Rect::new(b.x, y, b.w, 70.0);
            let mx = s.first().copied().unwrap_or(1.0).max(1e-12);
            let pts: Vec<(f32, f32)> = s.iter().enumerate().map(|(k, v)| (ch.x + ch.w * k as f32 / s.len().max(1) as f32, ch.bottom() - ch.h * (v / mx) as f32)).collect();
            ui.canvas.line(ch.x, ch.bottom(), ch.right(), ch.bottom(), 1.0, t.axis);
            ui.canvas.fill_under(&pts, ch.bottom(), t.palette[i % 8].with_alpha(0.15));
            ui.canvas.polyline(&pts, 1.5, t.palette[i % 8]);
            y += 80.0;
        }
        if let Some(s) = &wp.sensitivity {
            ui.label(Rect::new(b.x, y, b.w, 18.0), &tr("Jacobian around the input"), 13.0, Font::Bold, t.ink);
            y += 22.0;
            ui.label(Rect::new(b.x, y, b.w, 18.0), &format!("‖J u‖/‖u‖ = {}", s.gains.iter().map(|g| format!("{g:.3}")).collect::<Vec<_>>().join(", ")), 11.0, Font::Mono, t.ink2);
            y += 18.0;
            ui.label(Rect::new(b.x, y, b.w, 18.0), &format!("‖(J−I)u‖/‖u‖ = {} · radial {:.3}", s.block_gains.iter().map(|g| format!("{g:.3}")).collect::<Vec<_>>().join(", "), s.radial), 11.0, Font::Mono, t.ink2);
            y += 26.0;
        }
        ui.label(Rect::new(b.x, y, b.w, 18.0), &tr("Quantisation as noise (W_Q)"), 13.0, Font::Bold, t.ink);
        y += 22.0;
        for (q, db) in &wp.noise {
            ui.label(Rect::new(b.x, y, b.w, 18.0), &format!("{q}: SQNR {db:.1} dB"), 11.5, Font::Mono, t.ink2);
            y += 18.0;
        }
    }

    /// Re-read the probe runs every 3 s, so a run finished in Probes appears while this is open.
    fn refresh_probes(&mut self) {
        if self.probes_read.is_none_or(|t| t.elapsed().as_secs_f64() > 3.0) {
            self.probes = probe_rows();
            self.probes_read = Some(std::time::Instant::now());
        }
    }

    /// The Probability lesson's worked statistics: every probe run's interval and tests.
    fn draw_probe_stats(ui: &mut Ui, r: Rect, y: f32, rows: &[ProbeRow]) -> f32 {
        let t = ui.theme.clone();
        let row_h = 24.0;
        let note = tr("Each probe's held-out accuracy with its 95% Wilson interval, the shuffled-label control, an exact binomial test against guessing and a permutation test (99 label shuffles). Small p: the layer's accuracy is unlikely to be luck.");
        let nh = ui.paragraph_height(r.w - 32.0, &note, 11.5, Font::Regular);
        let body_h = if rows.is_empty() { 24.0 } else { row_h * (rows.len() + 1) as f32 };
        let card = Rect::new(r.x, y, r.w, 44.0 + nh + 8.0 + body_h + 10.0);
        ui.card(card);
        ui.label(Rect::new(card.x + 16.0, y + 12.0, card.w - 32.0, 20.0), &tr("Probe results"), 13.5, Font::Bold, t.ink);
        ui.paragraph(Rect::new(card.x + 16.0, y + 36.0, card.w - 32.0, nh), &note, 11.5, Font::Regular, t.ink2);
        let inner = Rect::new(card.x + 16.0, y + 44.0 + nh, card.w - 32.0, body_h);
        if rows.is_empty() {
            ui.label(inner, &tr("No probe runs yet. Train probes in Interpret → Linear Probes; their statistics appear here."), 12.0, Font::Regular, t.muted);
            return card.h;
        }
        // Columns: property, layer, accuracy, interval, control, binomial p, permutation p.
        let fr = [0.26, 0.10, 0.12, 0.14, 0.12, 0.13, 0.13];
        let heads = [tr("Property"), tr("Best layer"), tr("Held-out accuracy"), tr("95% interval"), tr("control"), tr("Binomial test"), tr("Permutation test")];
        let mut x = 0.0;
        let cols: Vec<(f32, f32)> = fr.iter().map(|f| { let c = (x, f * inner.w); x += f * inner.w; c }).collect();
        for (i, h) in heads.iter().enumerate() {
            ui.label(ui.at(inner, cols[i].0, cols[i].1 - 6.0, inner.y, row_h), h, 11.0, Font::Medium, t.muted);
        }
        for (k, p) in rows.iter().enumerate() {
            let ry = inner.y + row_h * (k + 1) as f32;
            ui.canvas.fill_rect(Rect::new(inner.x, ry, inner.w, 1.0), t.grid);
            let sig = p.permutation_p.unwrap_or(p.binomial_p) < 0.05;
            let cells = [
                p.property.clone(),
                p.layer.to_string(),
                format!("{:.1}%", p.accuracy * 100.0),
                format!("{:.0}–{:.0}%", p.low * 100.0, p.high * 100.0),
                if p.control.is_nan() { "—".into() } else { format!("{:.0}%", p.control * 100.0) },
                super::creative3::p_value(p.binomial_p),
                p.permutation_p.map(super::creative3::p_value).unwrap_or_else(|| "—".into()),
            ];
            for (i, c) in cells.iter().enumerate() {
                let color = if i >= 5 && sig { t.good } else if i == 0 { t.ink } else { t.ink2 };
                ui.label(ui.at(inner, cols[i].0, cols[i].1 - 6.0, ry + 4.0, row_h - 4.0), &crate::lang::digits(c), 11.5, if i == 2 { Font::Medium } else { Font::Regular }, color);
            }
            ui.tooltip(Rect::new(inner.x, ry, inner.w, row_h), format!("{} · {}", p.model, p.when));
        }
        card.h
    }

    fn draw_paradigms(&mut self, ui: &mut Ui, r: Rect) {
        self.refresh_probes();
        let probes = self.probes.clone();
        let t = ui.theme.clone();
        let d = self.derivation.clone();
        let level = self.level;
        let pack = self.pack.clone();
        ui.scroll(modeldive_ui::id("math-paradigms"), r, |ui, r| {
            let mut y = r.y;
            for p in Paradigm::ALL {
                let (title, lv) = lesson(p);
                let uses: Vec<String> = d.as_ref().map(|d| d.equations().filter(|(_, e)| e.paradigm == p || e.syms.iter().any(|s| s.paradigm == p)).map(|(b, e)| format!("{} · {}", b.title, e.title)).take(4).collect()).unwrap_or_default();
                let mut here = if uses.is_empty() { String::new() } else { format!("{}: {}", tr("In this model"), uses.join("; ")) };
                if p == Paradigm::Probability || p == Paradigm::Information {
                    if let Some(i) = pack.as_ref().and_then(|p| p.info.as_ref()) {
                        here += &format!("  —  H = {:.3} nats, PPL {:.2}, KL(T=1‖T=0.5) = {:.3}", i.entropy_nats, i.perplexity, i.kl_sharpen);
                    }
                }
                let lesson_text = crate::lang::tr_dyn(lv[level]);
                let ph = ui.paragraph_height(r.w - 32.0, &lesson_text, 12.5, Font::Regular);
                let hh = ui.paragraph_height(r.w - 32.0, &here, 11.5, Font::Regular);
                let card = Rect::new(r.x, y, r.w, 44.0 + ph + hh + 10.0);
                ui.card(card);
                ui.label(Rect::new(card.x + 16.0, y + 12.0, card.w - 32.0, 20.0), &tr(title), 13.5, Font::Bold, t.ink);
                ui.paragraph(Rect::new(card.x + 16.0, y + 36.0, card.w - 32.0, ph), &lesson_text, 12.5, Font::Regular, t.ink2);
                ui.paragraph(Rect::new(card.x + 16.0, y + 40.0 + ph, card.w - 32.0, hh), &here, 11.5, Font::Regular, t.series_strong);
                y += card.h + 10.0;
                if p == Paradigm::Probability {
                    y += Self::draw_probe_stats(ui, r, y, &probes) + 10.0;
                }
            }
            y - r.y
        });
    }

    fn draw_physics(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let st = self.style(&t);
        let ph = &mut self.physics;
        if ph.pinn.is_none() {
            let job = ph.job.get_or_insert_with(|| {
                Job::spawn(|p| {
                    p.set(0.1, tr("Training the physics-informed network"));
                    let pinn = physics::train_pinn(8, 1500);
                    p.set(0.8, tr("Rolling out the operator and the Hamiltonian"));
                    Ok(Arc::new((pinn, physics::fno_rollout(&physics::Fno::heat(64, 8, 0.01), 40), physics::Hnn::fit(2.0, 3.0).rollout(1.0, 0.0, 0.05, 400))))
                })
            });
            match job.done() {
                Some(Ok(f)) => {
                    let f = f.clone();
                    ph.pinn = Some(f.0.clone());
                    ph.fno = Some(f.1.clone());
                    ph.hnn = Some(f.2.clone());
                    ph.job = None;
                }
                Some(Err(e)) => return crate::views::error(ui, r, &e.clone()),
                None => {
                    ui.state.animating = true;
                    let (k, m) = job.progress.get();
                    return crate::views::working(ui, r, &m, k);
                }
            }
        }
        let min_h = r.h.max(460.0);
        ui.scroll(modeldive_ui::id("math-physics"), r, |ui, area| {
            let full = Rect::new(area.x, area.y, area.w, min_h);
            let (r, extra) = full.take_top(full.h - 132.0);
            Self::draw_burgers(ui, &st, extra.pad(0.0, 12.0, 0.0, 0.0));
            let d = physics::derive();
            let cols = r.columns(3, 14.0);
            let now = ui.input.time as f32;
            if !ui.state.reduced_motion {
                ui.state.animating = true;
            }
            for (i, (col, b)) in cols.iter().zip(&d.blocks).enumerate() {
                ui.card(*col);
                let c = col.inset(14.0);
                let mut y = c.y;
                ui.label(Rect::new(c.x, y, c.w, 18.0), &b.title, 13.5, Font::Bold, t.ink);
                y += 26.0;
                for e in &b.eqs {
                    let node = math_tex::parse(&e.tex);
                    let mut hits = Vec::new();
                    let bx = math_tex::formula(ui, &node, Rect::new(c.x, y, c.w, 60.0), 14.0, &st, 1.0, &mut hits);
                    y += bx.a + bx.d + 10.0;
                }
                let plot = Rect::new(c.x, y + 6.0, c.w, (c.bottom() - y - 60.0).max(60.0));
                ui.canvas.fill_round_rect(plot, 6.0, t.wash);
                match i {
                    0 => {
                        // Residual |u_t − α u_xx| over (x, t), and the solution at a moving time.
                        let p = ph.pinn.as_ref().unwrap();
                        let n = 24;
                        let (cw, chh) = (plot.w / n as f32, plot.h * 0.55 / n as f32);
                        let mut worst = 1e-9f64;
                        let res: Vec<f64> = (0..n * n).map(|k| p.residual((k % n) as f64 / (n - 1) as f64, (k / n) as f64 / (n - 1) as f64).abs()).collect();
                        for v in &res {
                            worst = worst.max(*v);
                        }
                        for (k, v) in res.iter().enumerate() {
                            ui.canvas.fill_rect(Rect::new(plot.x + (k % n) as f32 * cw, plot.y + (k / n) as f32 * chh, cw, chh), t.sequential((v / worst) as f32));
                        }
                        let tt = ((now * 0.25) % 1.0) as f64;
                        let base = plot.bottom() - 6.0;
                        let hh = plot.h * 0.4;
                        let net: Vec<(f32, f32)> = (0..=40).map(|j| (plot.x + plot.w * j as f32 / 40.0, base - hh * p.eval(j as f64 / 40.0, tt).0 as f32)).collect();
                        let ex: Vec<(f32, f32)> = (0..=40).map(|j| (plot.x + plot.w * j as f32 / 40.0, base - hh * physics::heat_exact(j as f64 / 40.0, tt) as f32)).collect();
                        ui.canvas.polyline(&ex, 1.0, t.muted);
                        ui.canvas.polyline(&net, 2.0, t.palette[1]);
                        let (tot, pde, ic, bc) = physics::pinn_terms(p);
                        ui.label(Rect::new(c.x, c.bottom() - 36.0, c.w, 16.0), &format!("t = {tt:.2} · max residual {worst:.2e}"), 10.5, Font::Mono, t.ink2);
                        ui.label(Rect::new(c.x, c.bottom() - 18.0, c.w, 16.0), &format!("L {tot:.1e} = pde {pde:.1e} + ic {ic:.1e} + bc {bc:.1e}"), 10.5, Font::Mono, t.muted);
                    }
                    1 => {
                        let (errs, mass, u) = ph.fno.as_ref().unwrap();
                        let n = u.len();
                        let mid = plot.y + plot.h / 2.0;
                        let pts: Vec<(f32, f32)> = u.iter().enumerate().map(|(j, v)| (plot.x + plot.w * j as f32 / n as f32, mid - plot.h * 0.35 * (*v as f32 - 0.2))).collect();
                        let ex: Vec<(f32, f32)> = (0..n).map(|j| (plot.x + plot.w * j as f32 / n as f32, mid - plot.h * 0.35 * physics::fno_exact(j as f64 / n as f64, 0.4) as f32)).collect();
                        ui.canvas.polyline(&ex, 4.0, t.grid);
                        ui.canvas.polyline(&pts, 1.5, t.palette[2]);
                        ui.label(Rect::new(c.x, c.bottom() - 36.0, c.w, 16.0), &format!("40 steps · max error {:.1e}", errs.iter().cloned().fold(0.0, f64::max)), 10.5, Font::Mono, t.ink2);
                        ui.label(Rect::new(c.x, c.bottom() - 18.0, c.w, 16.0), &format!("mass {:.6} → {:.6}", mass[0], mass[mass.len() - 1]), 10.5, Font::Mono, t.muted);
                    }
                    _ => {
                        let (lf, eu, traj) = ph.hnn.as_ref().unwrap();
                        let (cx, cy) = (plot.x + plot.w / 2.0, plot.y + plot.h / 2.0);
                        let s = plot.h.min(plot.w) * 0.35;
                        let pts: Vec<(f32, f32)> = traj.iter().map(|(q, p)| (cx + s * *q as f32, cy - s * *p as f32 / 2.5)).collect();
                        ui.canvas.polyline(&pts, 1.0, t.palette[0].with_alpha(0.6));
                        let k = ((now * 20.0) as usize) % traj.len().max(1);
                        if let Some(&(px, py)) = pts.get(k) {
                            ui.canvas.fill_circle(px, py, 4.0, t.palette[0]);
                        }
                        let drift = |e: &[f64]| (e[e.len() - 1] - e[0]) / e[0];
                        ui.label(Rect::new(c.x, c.bottom() - 36.0, c.w, 16.0), &format!("leapfrog ΔE/E {:+.1e}", drift(lf)), 10.5, Font::Mono, t.good);
                        ui.label(Rect::new(c.x, c.bottom() - 18.0, c.w, 16.0), &format!("explicit Euler ΔE/E {:+.1e}", drift(eu)), 10.5, Font::Mono, t.critical);
                    }
                }
            }
            min_h
        });
    }
}

impl MathView {
    /// Viscous Burgers' exact travelling shock, its PDE residual, and the units of every term.
    fn draw_burgers(ui: &mut Ui, st: &Style<'static>, r: Rect) {
        let t = ui.theme.clone();
        ui.card(r);
        let c = r.inset(14.0);
        let (left, right) = c.take_left(c.w * 0.5);
        let mut hits = Vec::new();
        ui.label(Rect::new(left.x, left.y, left.w, 18.0), &tr("Burgers' equation (viscous)"), 13.0, Font::Bold, t.ink);
        math_tex::formula(ui, &math_tex::parse("u_t + u\\,u_x = \\nu\\,u_{xx},\\quad u = c - a\\tanh\\frac{a(x - ct)}{2\\nu}"), Rect::new(left.x, left.y + 24.0, left.w, 40.0), 14.0, st, 1.0, &mut hits);
        let nu = 0.1;
        let u = live::burgers_shock(0.5, 1.0, nu);
        let worst = (0..40).map(|i| live::burgers_residual(&u, nu, -1.0 + i as f64 * 0.05, 0.3).abs()).fold(0.0, f64::max);
        ui.label(Rect::new(left.x, left.bottom() - 16.0, left.w, 16.0), &trf("ν = {} · max residual of the exact shock {} (central differences)", &[&nu, &format!("{worst:.1e}")]), 10.5, Font::Mono, t.ink2);
        let plot = Rect::new(right.x, right.y, right.w * 0.5, right.h);
        ui.canvas.fill_round_rect(plot, 6.0, t.wash);
        let tt = (ui.input.time * 0.3) % 2.0;
        ui.state.animating = true;
        let pts: Vec<(f32, f32)> = (0..=60).map(|i| {
            let x = -2.0 + 4.0 * i as f64 / 60.0;
            (plot.x + plot.w * i as f32 / 60.0, plot.y + plot.h * 0.5 - plot.h * 0.35 * (u(x, tt) - 0.5) as f32)
        }).collect();
        ui.canvas.polyline(&pts, 2.0, t.palette[3]);
        let ux = Rect::new(right.x + right.w * 0.5 + 14.0, right.y, right.w * 0.5 - 14.0, right.h);
        ui.label(Rect::new(ux.x, ux.y, ux.w, 16.0), &tr("Units (M, L, T)"), 12.0, Font::Bold, t.ink);
        let terms = [("u_t", [0, 1, -2]), ("u u_x", [0, 1, -2]), ("ν u_xx", [0, 1, -2])];
        let ok = live::dims_match([0, 1, -2], &terms.iter().map(|t| t.1).collect::<Vec<_>>());
        for (i, (n, d)) in terms.iter().enumerate() {
            ui.label(Rect::new(ux.x, ux.y + 20.0 + i as f32 * 17.0, ux.w, 16.0), &format!("{n}: L¹ T⁻²  {:?}", d), 10.5, Font::Mono, t.ink2);
        }
        ui.label(Rect::new(ux.x, ux.bottom() - 16.0, ux.w, 16.0), &if ok { tr("every term has the same units") } else { tr("units disagree") }, 10.5, Font::Medium, if ok { t.good } else { t.critical });
    }
}

impl View for MathView {
    fn name(&self) -> &'static str {
        mark("Math")
    }
    fn group(&self) -> &'static str {
        mark("Look inside")
    }
    fn section(&self) -> Section {
        Section::Inspect
    }
    fn hint(&self) -> &'static str {
        mark("The real equations of every block, with the model's own numbers")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn reset(&mut self) {
        *self = MathView::default();
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none()) || self.whole_job.as_ref().is_some_and(|j| j.result.is_none() && self.tab == 2)
    }
    fn context(&self, ctx: &Ctx) -> String {
        let probes = probe_rows();
        let probe_text = if probes.is_empty() { String::new() } else { format!("Probe statistics (results history): {}. ", probes.iter().map(ProbeRow::sentence).collect::<Vec<_>>().join("; ")) };
        let Some(d) = &self.derivation else { return format!("Math view: no derivation yet (open a model). {probe_text}") };
        let mut s = format!("Math view of {} ({}). Facts: {}. ", d.title, d.family.id(), d.facts.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(", "));
        if let Some((b, e)) = self.current_eq(d) {
            s += &format!("Showing {} — {}: {} ", b.title, e.title, math::export::plain_tex(&e.tex));
        }
        if let Some(w) = self.pack.as_ref().and_then(|p| p.walk.as_ref()) {
            s += &format!("Step-through of layer {} at token {} matches the engine to {:.1e}. ", w.layer, w.token, w.max_err);
        }
        if let Some(l) = ctx.ws.layer {
            s += &format!("Workspace layer {l}. ");
        }
        s += &probe_text;
        s
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let mut o = Json::object();
        if let Some(d) = &self.derivation {
            o.insert("derivation", d.to_json());
        }
        let (tok, layer) = clock();
        let mut c = Json::object();
        c.insert("token", tok);
        c.insert("layer", layer);
        o.insert("clock", c);
        o.insert("tab", TABS[self.tab]);
        o.insert("probes", Json::Array(probe_rows().iter().map(ProbeRow::to_json).collect()));
        let mut lj = Json::object();
        lj.insert("sub", lab::SUBS[self.lab.sub]);
        lj.insert("recorded", self.lab.rec.frames.iter().map(|f| f.clock).collect::<Vec<usize>>());
        lj.insert("temperature", self.lab.temperature as f64);
        lj.insert("top_k", self.lab.top_k as usize);
        lj.insert("eps", 10f64.powf(self.lab.log_eps as f64));
        lj.insert("training_step", self.lab.step as usize);
        lj.insert("code", self.lab.code.clone());
        o.insert("lab", lj);
        o.insert("level", LEVELS[self.level]);
        o.insert("block", self.block);
        o.insert("equation", self.eq);
        o.insert("symbol", self.chosen_sym.clone());
        if let Some(w) = self.pack.as_ref().and_then(|p| p.walk.as_ref()) {
            let stages: Vec<Json> = w
                .stages
                .iter()
                .map(|s| {
                    let mut j = Json::object();
                    j.insert("id", s.id.as_str());
                    j.insert("latex", s.tex.as_str());
                    j.insert("width", s.width);
                    j.insert("values", s.row.iter().take(16).map(|v| *v as f64).collect::<Vec<f64>>());
                    j.insert("engine_max_abs_diff", s.engine_err.map(|e| e as f64));
                    j
                })
                .collect();
            let mut wj = Json::object();
            wj.insert("layer", w.layer);
            wj.insert("token", w.token);
            wj.insert("stages", stages);
            wj.insert("max_err", w.max_err as f64);
            wj.insert("quantisation", w.quant.iter().map(|(q, r, x)| format!("{q}: rel {r:.3e}, worst weight change {x:.3e}")).collect::<Vec<String>>());
            wj.insert("rope_angles", w.rope.iter().take(8).map(|p| p.angle).collect::<Vec<f64>>());
            o.insert("walk", wj);
        }
        if let Some(wp) = &self.whole {
            let mut j = Json::object();
            j.insert("params", wp.counts.params);
            j.insert("active_params", wp.counts.active);
            j.insert("flops_per_token_1k", whole::flops_per_token(&wp.counts, 1024));
            j.insert("kv_bytes_per_token", wp.counts.kv_bytes);
            j.insert("design_params", wp.design_params);
            o.insert("whole", j);
        }
        // The 3-D / headset hook: the part shown now and its formula.
        if let Some((b, e)) = self.derivation.as_ref().and_then(|d| self.current_eq(d)) {
            let mut sc = Json::object();
            sc.insert("layer", b.index);
            sc.insert("equation", e.id.as_str());
            sc.insert("latex", math::export::plain_tex(&e.tex));
            sc.insert("tensors", e.syms.iter().filter_map(|s| s.tensor.clone()).collect::<Vec<String>>());
            o.insert("scene", sc);
        }
        o
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use ActionSpec as A;
        vec![
            A::new("select", mark("Show a block's equations"), "Choose the block (layer, or -1 for embedding / output parts by index) and equation shown; sets the Workspace layer. Returns the equations with their symbols linked to tensors.").int("block", "Block index in the derivation (0 = embedding, 1.. = layers, last = output).").int("equation", "Equation index within the block.").str("symbol", "A symbol id to select (its tensor becomes the Workspace tensor)."),
            A::new("tab", mark("Switch the Math tab"), "Show formulas, the step-through, whole-model maths, paradigm lessons, the physics fixtures, the live lab or the variant / family cards.").choice("tab", "Which tab.", &["formulas", "step", "whole", "paradigms", "physics", "lab", "variants"]).req(),
            A::new("lab", mark("Set the live lab"), "Choose the live-lab panel and what-if values; they re-run live. Returns the lab state.").choice("panel", "Panel.", &["whatif", "training", "record", "story"]).num("temperature", "Sampling temperature.").range(0.05, 2.5).int("top_k", "Top-k (0 = all).").range(0.0, 40.0).num("log_eps", "log10 of the norm epsilon.").range(-12.0, 1.0).num("nudge", "Residual nudge α.").range(-8.0, 8.0).int("unit", "Residual direction.").int("step", "Training step shown (sets the shared clock)."),
            A::new("code", mark("Show a formula's code"), "Open the read-only source view for a reference such as 'crates/engine/src/ops.rs Norm::apply'; returns file:line.").str("reference", "File path and function.").req().read_only(),
            A::new("level", mark("Explanation depth"), "Explanations at beginner, intermediate or expert depth.").choice("level", "Depth.", &["beginner", "intermediate", "expert"]).req(),
            A::new("step", mark("Step through a block on a real input"), "Walk the chosen layer at a token on the Workspace prompt with the derived equations, checked stage by stage against the engine; returns every stage's values and the engine difference.").int("layer", "Layer, from 0.").int("token", "Token position, from 0.").long().kinds(&["text-generation"]),
            A::new("get", mark("Get the current maths and values"), "Return the derivation (every equation in LaTeX with symbols, tensors, shapes, papers, explanations), the step-through values, the clock and whole-model numbers, for follow-up questions.").read_only(),
            A::new("temperature", mark("Set the softmax temperature"), "Set the temperature of the live softmax in the step-through (0.1-4).").num("value", "Temperature.").range(0.1, 4.0).req(),
            A::new("play", mark("Play through the tokens"), "Start or stop stepping through every token in turn (the shared clock).").bool("on", "Play or pause.").req(),
            A::new("export", mark("Export the maths"), "Write the derivation and the current step-through as LaTeX, Markdown or a Jupyter notebook.").choice("format", "Format.", &["latex", "markdown", "notebook"]).req().path("path", "Where to write the file.").req().bool("overwrite", "Replace an existing file."),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let int = |k: &str| args.get(k).and_then(Json::as_i64).map(|v| v.max(0) as usize);
        match action {
            "lab" => {
                if let Some(i) = ["whatif", "training", "record", "story"].iter().position(|x| Some(*x) == args.get("panel").and_then(Json::as_str)) {
                    self.lab.sub = i;
                }
                let num = |k: &str| args.get(k).and_then(Json::as_f64).map(|v| v as f32);
                if let Some(v) = num("temperature") {
                    self.lab.temperature = v.clamp(0.05, 2.5);
                }
                if let Some(v) = int("top_k") {
                    self.lab.top_k = v.min(40) as f32;
                }
                if let Some(v) = num("log_eps") {
                    self.lab.log_eps = v.clamp(-12.0, 1.0);
                }
                if let Some(v) = num("nudge") {
                    self.lab.nudge = v.clamp(-8.0, 8.0);
                }
                if let Some(v) = int("unit") {
                    self.lab.unit = v as f32;
                }
                if let Some(v) = int("step") {
                    self.lab.step = v as f32;
                    ctx.ws.tick("math", None, Some(v), false);
                }
                self.tab = 5;
                Some(format!("lab {}", lab::SUBS[self.lab.sub]))
            }
            "code" => {
                let r = args.get("reference").and_then(Json::as_str)?.to_string();
                let at = lab::code_lines(&r).map(|(p, l, _)| format!("{p}:{l}"));
                self.lab.code = Some(r);
                Some(at.unwrap_or_else(|| "source not found next to this build".into()))
            }
            "select" => {
                if let Some(b) = int("block") {
                    self.block = b;
                    if let Some(l) = self.derivation.as_ref().and_then(|d| d.blocks.get(b)).and_then(|b| b.index) {
                        ctx.ws.layer = Some(l);
                    }
                }
                if let Some(e) = int("equation") {
                    self.eq = e;
                }
                if let Some(s) = args.get("symbol").and_then(Json::as_str) {
                    self.chosen_sym = Some(s.to_string());
                }
                self.tab = 0;
                Some(format!("showing block {} equation {}", self.block, self.eq))
            }
            "tab" => {
                let i = ["formulas", "step", "whole", "paradigms", "physics", "lab", "variants"].iter().position(|x| Some(*x) == args.get("tab").and_then(Json::as_str)).unwrap_or(0);
                self.tab = i;
                Some(format!("tab {}", TABS[i]))
            }
            "level" => {
                self.level = ["beginner", "intermediate", "expert"].iter().position(|x| Some(*x) == args.get("level").and_then(Json::as_str)).unwrap_or(1);
                Some(format!("level {}", LEVELS[self.level]))
            }
            "step" => {
                if let Some(l) = int("layer") {
                    ctx.ws.layer = Some(l);
                    self.block = l + 1;
                }
                if let Some(t) = int("token") {
                    self.token = Some(t);
                    ctx.ws.token = Some(t);
                }
                self.tab = 1;
                self.walk_key = None;
                Some("stepping through".into())
            }
            "get" => Some("current maths in data".into()),
            "temperature" => {
                self.temperature = args.get("value").and_then(Json::as_f64).unwrap_or(1.0).clamp(0.1, 4.0) as f32;
                Some(format!("temperature {}", self.temperature))
            }
            "play" => {
                self.playing = args.get("on").and_then(Json::as_bool).unwrap_or(true);
                self.tab = 1;
                Some(if self.playing { "playing".into() } else { "paused".into() })
            }
            "export" => {
                let format = args.get("format").and_then(Json::as_str).unwrap_or("markdown");
                let path = args.get("path").and_then(Json::as_str)?;
                Some(match self.export(format) {
                    Some(text) => match std::fs::write(path, text) {
                        Ok(()) => format!("wrote {path}"),
                        Err(e) => format!("could not write {path}: {e}"),
                    },
                    None => "nothing to export yet".into(),
                })
            }
            _ => None,
        }
    }
    fn apply(&mut self, _ctx: &mut Ctx, target: &crate::workspace::Target) {
        if let Some(l) = target.layer {
            self.block = l + 1;
        }
        if let Some(t) = target.token {
            self.token = Some(t);
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let t0 = std::time::Instant::now();
        if self.synced_exp != Some(ctx.settings.experience) {
            self.synced_exp = Some(ctx.settings.experience);
            self.level = ctx.settings.experience.math_level();
        }
        let r = super::header(ui, r, &tr("Math"), &tr("The equations of every block, derived from this model's own configuration and weights. Hover a symbol to see its tensor; step through a block on a real input and every number is checked against the engine."));
        if let Ok(sub) = std::env::var("MODELDIVE_MATH_LAB") {
            if let Ok(i) = sub.parse::<usize>() {
                self.lab.sub = i.min(lab::SUBS.len() - 1);
            }
        }
        if let Ok(c) = std::env::var("MODELDIVE_MATH_CODE") {
            self.lab.code = Some(c.replacen(".rs_", ".rs ", 1));
        }
        if let Ok(tab) = std::env::var("MODELDIVE_MATH_TAB") {
            if let Ok(i) = tab.parse::<usize>() {
                self.tab = i.min(TABS.len() - 1);
            }
        }
        let advanced = ctx.settings.is_advanced();
        // In Simple mode, keep the tab strip calm (Formulas · Step through · Paradigms · Physics);
        // Advanced mode exposes all 7 deep tabs plus Markdown/LaTeX export.
        let simple_indices: [usize; 4] = [0, 1, 3, 4];
        let simple_labels: [&str; 4] = [TABS[0], TABS[1], TABS[3], TABS[4]];
        let show_simple_tabs = !advanced && simple_indices.contains(&self.tab);
        let tab_slice: &[&str] = if show_simple_tabs { &simple_labels } else { &TABS };
        let active_tab_pos = if show_simple_tabs {
            simple_indices.iter().position(|&idx| idx == self.tab).unwrap_or(0)
        } else {
            self.tab
        };
        let tabs_w = crate::components::segmented_width(ui, tab_slice);
        let levels_w = crate::components::segmented_width(ui, &LEVELS);
        let ex = tr("Export");
        let ew = if advanced { ui.button_width(&ex) } else { 0.0 };
        let trailing_extra = if advanced { ew + 12.0 } else { 0.0 };
        let rest = if tabs_w + levels_w + trailing_extra + 16.0 <= r.w {
            let (bar, rest) = r.take_top(40.0);
            if let Some(i) = crate::components::segmented_fit(ui, ui.at(bar, 0.0, tabs_w, bar.y, 30.0), tab_slice, active_tab_pos) {
                self.tab = if show_simple_tabs { simple_indices[i] } else { i };
                self.reveal_at = ui.input.time;
            }
            if let Some(i) = crate::components::segmented_fit(ui, ui.at(bar, bar.w - trailing_extra - levels_w, levels_w, bar.y, 30.0), &LEVELS, self.level) {
                self.level = i;
            }
            if advanced && ui.button(ui.at(bar, bar.w - ew, ew, bar.y, 30.0), &ex, ButtonKind::Normal) {
                if let Some(text) = self.export("markdown") {
                    ui.state.clipboard_out = Some(text);
                    self.status = Some(tr("Copied the Markdown; LaTeX and notebooks via the export action"));
                }
            }
            rest
        } else {
            let (bar1, rest) = r.take_top(38.0);
            if let Some(i) = crate::components::segmented_fit(ui, ui.at(bar1, 0.0, tabs_w.min(bar1.w), bar1.y, 30.0), tab_slice, active_tab_pos) {
                self.tab = if show_simple_tabs { simple_indices[i] } else { i };
                self.reveal_at = ui.input.time;
            }
            let (bar2, rest) = rest.take_top(38.0);
            let lw = levels_w.min((bar2.w - trailing_extra).max(120.0));
            if let Some(i) = crate::components::segmented_fit(ui, ui.at(bar2, 0.0, lw, bar2.y, 30.0), &LEVELS, self.level) {
                self.level = i;
            }
            if advanced && ui.button(ui.at(bar2, bar2.w - ew, ew, bar2.y, 30.0), &ex, ButtonKind::Normal) {
                if let Some(text) = self.export("markdown") {
                    ui.state.clipboard_out = Some(text);
                    self.status = Some(tr("Copied the Markdown; LaTeX and notebooks via the export action"));
                }
            }
            rest
        };
        let rest = rest.pad(0.0, 6.0, 0.0, 0.0);
        if self.tab == 4 {
            self.draw_physics(ui, rest);
            return self.finish(ui, t0);
        }
        if self.tab == 6 {
            self.draw_variants(ui, rest);
            if self.lab.code.is_some() {
                let (code, _) = ui.trail(rest, 560.0f32.min(rest.w * 0.5));
                self.draw_code(ui, code);
            }
            return self.finish(ui, t0);
        }
        let d = match self.derive(ctx) {
            Some(d) => d,
            None => {
                if ctx.model.is_none() {
                    if self.tab == 3 {
                        self.draw_paradigms(ui, rest);
                    } else {
                        self.tab = 4;
                        self.draw_physics(ui, rest);
                    }
                    return self.finish(ui, t0);
                }
                if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::TextGeneration) {
                    let Some(_) = super::need_engine(ui, ctx, rest) else { return };
                }
                return super::empty(ui, rest, &tr("Math"), &tr("No equations are derived for this kind of model yet"));
            }
        };
        // Follow the shared selection: the workspace layer picks the block.
        if let Some(l) = ctx.ws.layer {
            if let Some(i) = d.blocks.iter().position(|b| b.index == Some(l)) {
                if i != self.block && self.tab != 0 {
                    self.block = i;
                }
            }
        }
        // The shared clock wins (Live / Train advance it); else the shared token.
        if let Some(tk) = ctx.ws.clock.token.filter(|_| ctx.ws.clock.source != "math").or(ctx.ws.token) {
            self.token = Some(tk);
        }
        self.block = self.block.min(d.blocks.len().saturating_sub(1));
        let layer = d.blocks.get(self.block).and_then(|b| b.index).unwrap_or(0);
        CLOCK_LAYER.store(layer, Ordering::Relaxed);
        CLOCK_TOKEN.store(self.token.unwrap_or(0), Ordering::Relaxed);
        let text = ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::TextGeneration);
        let encoder = !text && matches!(d.family, math::Family::Vit | math::Family::Cnn | math::Family::Audio | math::Family::Diffusion);
        if (text && matches!(d.family, math::Family::TextLlm | math::Family::Moe | math::Family::Ssm)) || encoder {
            if encoder {
                self.ensure_folder_walk(ctx, layer);
            } else {
                self.ensure_walk(ctx, layer);
            }
            if let Some(j) = self.job.as_mut() {
                if let Some(Ok(p)) = j.done() {
                    let p = p.clone();
                    // Pinned symbols record the layer output norm at the walked token over time.
                    if let Some(w) = &p.walk {
                        let nrm = w.stage("output").map(|s| s.row.iter().map(|v| v * v).sum::<f32>().sqrt()).unwrap_or(0.0);
                        for (_, h) in self.pinned.iter_mut() {
                            if h.len() < 4096 && self.pack.as_ref().is_none_or(|old| !Arc::ptr_eq(old, &p)) {
                                h.push(nrm);
                            }
                        }
                    }
                    if self.pack.as_ref().is_some_and(|old| !Arc::ptr_eq(old, &p)) {
                        self.walk_at = ui.input.time;
                    }
                    self.pack = Some(p);
                }
            }
            if self.tab == 2 && !encoder {
                self.ensure_whole(ctx, layer);
            }
        }
        match self.tab {
            0 => {
                let (side, main) = ui.lead(rest, 170.0);
                self.draw_blocks(ui, ctx, side.pad(0.0, 0.0, 10.0, 0.0), &d);
                let (insp, main) = ui.trail(main, 300.0f32.min(main.w * 0.32));
                self.draw_formulas(ui, ctx, main.pad(4.0, 0.0, 12.0, 0.0), &d);
                self.draw_inspector(ui, ctx, insp, &d);
            }
            1 => self.draw_step(ui, ctx, rest),
            2 => self.draw_whole(ui, rest),
            5 => self.draw_lab(ui, ctx, rest),
            _ => self.draw_paradigms(ui, rest),
        }
        if self.lab.code.is_some() {
            let (code, _) = ui.trail(rest, 560.0f32.min(rest.w * 0.5));
            self.draw_code(ui, code);
        }
        // Pinned sparklines along the bottom.
        if !self.pinned.is_empty() {
            let mut x = rest.x;
            let y = rest.bottom() - 26.0;
            for (id, h) in &self.pinned {
                ui.label(Rect::new(x, y, 40.0, 20.0), id, 11.0, Font::Mono, sym_color(&t, id));
                let ch = Rect::new(x + 40.0, y + 2.0, 90.0, 18.0);
                if h.len() > 1 {
                    let mx = h.iter().copied().fold(1e-6, f32::max);
                    let pts: Vec<(f32, f32)> = h.iter().enumerate().map(|(i, v)| (ch.x + ch.w * i as f32 / (h.len() - 1) as f32, ch.bottom() - ch.h * v / mx)).collect();
                    ui.canvas.polyline(&pts, 1.5, sym_color(&t, id));
                }
                x += 140.0;
            }
        }
        if let Some(s) = &self.status {
            let sy = if self.pinned.is_empty() { rest.bottom() - 18.0 } else { rest.bottom() - 46.0 };
            ui.label_right(Rect::new(rest.x, sy, rest.w, 16.0), s, 11.0, Font::Regular, t.muted);
        }
        self.finish(ui, t0);
    }
}

impl MathView {
    fn finish(&mut self, ui: &mut Ui, t0: std::time::Instant) {
        self.frames += 1;
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        self.frame_ms = if self.frames == 1 { ms } else { self.frame_ms * 0.9 + ms * 0.1 };
        if std::env::var("MODELDIVE_MATH_FPS").is_ok() && self.frames.is_multiple_of(30) {
            modeldive_core::log::diag(&format!("math view: {:.2} ms per frame (drawing)", self.frame_ms));
        }
        let _ = ui;
    }
}
