//! Visual components, pure-vector icons, built-in Reference Transformer derivation,
//! interactive Step-Through Sandbox, Knowledge Studio (Paradigms), and interactive
//! Physics-Informed AI Lab for `Inspect → Math & Equations`.
//!
//! A child module of `math`, so it shares `MathView` state directly while keeping
//! `math.rs` focused on model derivations, engine verification, and actions.

use std::sync::Arc;

use modeldive_engine::math::{live, physics, Block, Derivation, Eq as MathEq, Family, Paradigm, Sym};
use modeldive_ui::canvas::{Canvas, Color, Rect};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

use super::math_tex;
use super::{lesson, level_text, MathView};
use crate::lang::{mark, tr, trf};
use crate::Ctx;

/// Pure-vector icons for the Math & Equations tabs, cards, and paradigms.
#[derive(Copy, Clone)]
pub(super) enum MathIcon {
    Sigma,
    Step,
    Whole,
    Book,
    Wave,
    Flask,
    Grid,
    Matrix,
    Bell,
    Slope,
    Bits,
    Orbit,
    Flame,
    Symmetry,
    Spark,
}

#[derive(Copy, Clone)]
pub(super) struct MathPalette {
    pub blue: Color,
    pub cyan: Color,
    pub emerald: Color,
    pub violet: Color,
    pub amber: Color,
    pub rose: Color,
    pub indigo: Color,
}

pub(super) fn palette(dark: bool) -> MathPalette {
    if dark {
        MathPalette {
            blue: Color::hex(0x60A5FA),
            cyan: Color::hex(0x22D3EE),
            emerald: Color::hex(0x34D399),
            violet: Color::hex(0xA78BFA),
            amber: Color::hex(0xFBBF24),
            rose: Color::hex(0xF87171),
            indigo: Color::hex(0x818CF8),
        }
    } else {
        MathPalette {
            blue: Color::hex(0x2563EB),
            cyan: Color::hex(0x0891B2),
            emerald: Color::hex(0x059669),
            violet: Color::hex(0x7C3AED),
            amber: Color::hex(0xD97706),
            rose: Color::hex(0xDC2626),
            indigo: Color::hex(0x4F46E5),
        }
    }
}

/// Draw a pure-vector math glyph centered inside `r`.
pub(super) fn draw_icon(c: &mut Canvas, r: Rect, icon: MathIcon, col: Color) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let s = (r.w.min(r.h) * 0.34).max(3.5);
    let sw = if r.w >= 26.0 { 1.6 } else { 1.35 };
    match icon {
        MathIcon::Sigma => {
            let pts = [
                (cx + s * 0.72, cy - s * 0.80),
                (cx - s * 0.70, cy - s * 0.80),
                (cx + s * 0.16, cy),
                (cx - s * 0.70, cy + s * 0.80),
                (cx + s * 0.72, cy + s * 0.80),
            ];
            c.polyline(&pts, sw, col);
        }
        MathIcon::Step => {
            let pts = [
                (cx - s * 0.50, cy - s * 0.72),
                (cx + s * 0.68, cy),
                (cx - s * 0.50, cy + s * 0.72),
                (cx - s * 0.50, cy - s * 0.72),
            ];
            c.polyline(&pts, sw, col);
            c.fill_circle(cx + s * 0.68, cy, 1.8, col);
        }
        MathIcon::Whole => {
            c.stroke_round_rect(Rect::new(cx - s * 0.82, cy - s * 0.82, s * 1.64, s * 1.64), 2.5, sw, col);
            c.line(cx - s * 0.82, cy, cx + s * 0.82, cy, 1.1, col.with_alpha(0.55));
            c.line(cx, cy - s * 0.82, cx, cy + s * 0.82, 1.1, col.with_alpha(0.55));
            c.fill_circle(cx, cy, 2.0, col);
        }
        MathIcon::Book => {
            c.stroke_round_rect(Rect::new(cx - s * 0.86, cy - s * 0.68, s * 0.86, s * 1.36), 1.6, sw, col);
            c.stroke_round_rect(Rect::new(cx, cy - s * 0.68, s * 0.86, s * 1.36), 1.6, sw, col);
        }
        MathIcon::Wave => {
            let mut pts = Vec::with_capacity(9);
            for i in 0..=8 {
                let u = i as f32 / 8.0;
                let x = cx - s * 0.92 + u * s * 1.84;
                let y = cy - (u * std::f32::consts::TAU).sin() * s * 0.65;
                pts.push((x, y));
            }
            c.polyline(&pts, sw, col);
        }
        MathIcon::Flask => {
            let pts = [
                (cx - s * 0.30, cy - s * 0.82),
                (cx - s * 0.30, cy - s * 0.20),
                (cx - s * 0.82, cy + s * 0.76),
                (cx + s * 0.82, cy + s * 0.76),
                (cx + s * 0.30, cy - s * 0.20),
                (cx + s * 0.30, cy - s * 0.82),
            ];
            c.polyline(&pts, sw, col);
            c.line(cx - s * 0.44, cy - s * 0.82, cx + s * 0.44, cy - s * 0.82, sw, col);
            c.line(cx - s * 0.50, cy + s * 0.35, cx + s * 0.50, cy + s * 0.35, 1.2, col.with_alpha(0.65));
        }
        MathIcon::Grid => {
            let g = s * 0.24;
            let b = s * 0.68;
            c.fill_round_rect(Rect::new(cx - b - g * 0.5, cy - b - g * 0.5, b, b), 1.6, col);
            c.stroke_round_rect(Rect::new(cx + g * 0.5, cy - b - g * 0.5, b, b), 1.6, 1.3, col);
            c.stroke_round_rect(Rect::new(cx - b - g * 0.5, cy + g * 0.5, b, b), 1.6, 1.3, col);
            c.fill_round_rect(Rect::new(cx + g * 0.5, cy + g * 0.5, b, b), 1.6, col.with_alpha(0.55));
        }
        MathIcon::Matrix => {
            // [ · · ]
            c.line(cx - s * 0.75, cy - s * 0.80, cx - s * 0.75, cy + s * 0.80, sw, col);
            c.line(cx - s * 0.75, cy - s * 0.80, cx - s * 0.45, cy - s * 0.80, sw, col);
            c.line(cx - s * 0.75, cy + s * 0.80, cx - s * 0.45, cy + s * 0.80, sw, col);
            c.line(cx + s * 0.75, cy - s * 0.80, cx + s * 0.75, cy + s * 0.80, sw, col);
            c.line(cx + s * 0.45, cy - s * 0.80, cx + s * 0.75, cy - s * 0.80, sw, col);
            c.line(cx + s * 0.45, cy + s * 0.80, cx + s * 0.75, cy + s * 0.80, sw, col);
            for (dx, dy) in [(-0.28, -0.32), (0.28, -0.32), (-0.28, 0.32), (0.28, 0.32)] {
                c.fill_circle(cx + s * dx, cy + s * dy, 1.7, col);
            }
        }
        MathIcon::Bell => {
            let mut pts = Vec::with_capacity(9);
            for i in 0..=8 {
                let u = (i as f32 - 4.0) / 2.0;
                let x = cx + u * s * 0.46;
                let y = cy + s * 0.66 - (-u * u * 0.7).exp() * s * 1.35;
                pts.push((x, y));
            }
            c.polyline(&pts, sw, col);
            c.line(cx - s * 0.90, cy + s * 0.68, cx + s * 0.90, cy + s * 0.68, 1.1, col.with_alpha(0.45));
        }
        MathIcon::Slope => {
            let pts = [
                (cx - s * 0.85, cy + s * 0.68),
                (cx - s * 0.20, cy + s * 0.25),
                (cx + s * 0.35, cy - s * 0.25),
                (cx + s * 0.82, cy - s * 0.76),
            ];
            c.polyline(&pts, sw, col);
            c.line(cx - s * 0.60, cy + s * 0.20, cx + s * 0.60, cy - s * 0.72, 1.2, col.with_alpha(0.5));
            c.fill_circle(cx + s * 0.12, cy - s * 0.04, 2.2, col);
        }
        MathIcon::Bits => {
            for (i, h) in [0.45f32, 0.92, 0.64, 0.32].into_iter().enumerate() {
                let bw = s * 0.34;
                let x = cx - s * 0.84 + i as f32 * (bw + s * 0.14);
                let bh = s * 1.50 * h;
                c.fill_round_rect(Rect::new(x, cy + s * 0.75 - bh, bw, bh), 1.2, col.with_alpha(0.55 + h * 0.45));
            }
        }
        MathIcon::Orbit => {
            c.stroke_circle(cx, cy, s * 0.76, sw, col);
            c.fill_circle(cx, cy, 1.8, col.with_alpha(0.6));
            c.fill_circle(cx + s * 0.76, cy, 2.6, col);
        }
        MathIcon::Flame => {
            let pts = [
                (cx, cy - s * 0.88),
                (cx + s * 0.62, cy + s * 0.15),
                (cx, cy + s * 0.82),
                (cx - s * 0.62, cy + s * 0.15),
                (cx, cy - s * 0.88),
            ];
            c.polyline(&pts, sw, col);
            c.fill_circle(cx, cy + s * 0.18, 2.2, col);
        }
        MathIcon::Symmetry => {
            c.line(cx, cy - s * 0.86, cx, cy + s * 0.86, 1.1, col.with_alpha(0.5));
            let l = [(cx - s * 0.18, cy - s * 0.56), (cx - s * 0.82, cy), (cx - s * 0.18, cy + s * 0.56)];
            let rr = [(cx + s * 0.18, cy - s * 0.56), (cx + s * 0.82, cy), (cx + s * 0.18, cy + s * 0.56)];
            c.polyline(&l, sw, col);
            c.polyline(&rr, sw, col);
        }
        MathIcon::Spark => {
            c.line(cx, cy - s * 0.86, cx, cy + s * 0.86, sw, col);
            c.line(cx - s * 0.86, cy, cx + s * 0.86, cy, sw, col);
            c.line(cx - s * 0.52, cy - s * 0.52, cx + s * 0.52, cy + s * 0.52, 1.2, col.with_alpha(0.65));
            c.line(cx - s * 0.52, cy + s * 0.52, cx + s * 0.52, cy - s * 0.52, 1.2, col.with_alpha(0.65));
        }
    }
}

pub(super) fn draw_icon_tile(c: &mut Canvas, r: Rect, icon: MathIcon, accent: Color, dark: bool) {
    let rad = (r.w.min(r.h) * 0.24).clamp(5.0, 9.0);
    c.fill_round_rect(r, rad, accent.with_alpha(if dark { 0.17 } else { 0.11 }));
    c.stroke_round_rect(r, rad, 1.0, accent.with_alpha(if dark { 0.34 } else { 0.24 }));
    draw_icon(c, r, icon, accent);
}

pub(super) fn draw_pill(ui: &mut Ui, r: Rect, text: &str, fg: Color, bg: Color, border: Option<Color>, size: f32, font: Font) {
    let rad = (r.h * 0.48).min(10.0);
    ui.canvas.fill_round_rect(r, rad, bg);
    if let Some(b) = border {
        ui.canvas.stroke_round_rect(r, rad, 1.0, b);
    }
    ui.label_center(r, text, size, font, fg);
}

pub(super) fn tab_meta(idx: usize, pal: MathPalette) -> (MathIcon, Color) {
    match idx {
        0 => (MathIcon::Sigma, pal.blue),
        1 => (MathIcon::Step, pal.emerald),
        2 => (MathIcon::Whole, pal.indigo),
        3 => (MathIcon::Book, pal.violet),
        4 => (MathIcon::Wave, pal.cyan),
        5 => (MathIcon::Flask, pal.amber),
        _ => (MathIcon::Grid, pal.rose),
    }
}

pub(super) fn paradigm_meta(p: Paradigm, pal: MathPalette) -> (MathIcon, Color, usize, &'static str, &'static str) {
    // Returns (icon, color, category_index 1..=4, signature_latex, ai_usage_tag)
    match p {
        Paradigm::LinearAlgebra => (MathIcon::Matrix, pal.blue, 1, "y = W\\,x + b,\\quad W = U\\Sigma V^\\top", mark("Attention · MLP · LoRA · Embeddings")),
        Paradigm::Probability => (MathIcon::Bell, pal.emerald, 1, "p_i = \\frac{e^{z_i / T}}{\\sum_j e^{z_j / T}}", mark("Next-token sampling · Top-k · Routing")),
        Paradigm::Calculus => (MathIcon::Slope, pal.amber, 2, "w \\leftarrow w - \\eta\\,\\frac{\\hat m}{\\sqrt{\\hat v} + \\varepsilon}", mark("Backprop · Gradients · AdamW")),
        Paradigm::Information => (MathIcon::Bits, pal.violet, 2, "H(p) = -\\sum_i p_i \\log p_i,\\quad \\mathcal{L} = -\\log p_y", mark("Cross-entropy loss · Perplexity · KL")),
        Paradigm::Numerics => (MathIcon::Grid, pal.cyan, 1, "q = \\mathrm{round}(w / \\Delta),\\quad \\mathrm{SQNR} \\approx 6b\\,\\mathrm{dB}", mark("Q4_K / Q8_0 / FP16 · Numerical stability")),
        Paradigm::Signal => (MathIcon::Wave, pal.indigo, 3, "\\theta_i = 10000^{-2i/d},\\quad \\mathcal{F}(f * g) = \\mathcal{F}(f)\\mathcal{F}(g)", mark("RoPE · Audio STFT · Neural Operators")),
        Paradigm::Geometry => (MathIcon::Orbit, pal.blue, 3, "\\cos(a,b) = \\frac{a \\cdot b}{\\|a\\|\\,\\|b\\|}", mark("Embedding spaces · RMSNorm · Steering")),
        Paradigm::Graphs => (MathIcon::Whole, pal.emerald, 1, "h_v^{(l+1)} = \\phi\\!\\left(h_v^{(l)},\\,\\sum_{u \\in \\mathcal{N}(v)} m_{uv}\\right)", mark("Computation graphs · GNNs · Attention DAG")),
        Paradigm::Dynamics => (MathIcon::Step, pal.violet, 3, "h_t = \\bar A\\,h_{t-1} + \\bar B\\,x_t", mark("Mamba SSMs · RNNs · Diffusion ODEs")),
        Paradigm::Mechanics => (MathIcon::Orbit, pal.cyan, 4, "\\dot q = \\frac{\\partial H}{\\partial p},\\quad \\dot p = -\\frac{\\partial H}{\\partial q}", mark("Hamiltonian NNs · Energy conservation")),
        Paradigm::Fluids => (MathIcon::Wave, pal.rose, 4, "u_t + u\\,u_x = \\nu\\,u_{xx}", mark("Burgers shocks · Navier–Stokes · FNO")),
        Paradigm::Thermo => (MathIcon::Flame, pal.amber, 4, "u_t = \\alpha\\,u_{xx},\\quad F = -T\\log Z", mark("Heat PINNs · Softmax Boltzmann temp")),
        Paradigm::Symmetry => (MathIcon::Symmetry, pal.indigo, 4, "f(g \\cdot x) = g \\cdot f(x)", mark("RoPE relativity · E(3) molecular GNNs")),
    }
}

/// Built-in interactive Reference Transformer derivation so **Formulas** works immediately
/// (with clickable symbols, symbol inspector, and live Beginner/Intermediate/Expert depth)
/// even before any local model file is opened.
pub(super) fn reference_derivation() -> Arc<Derivation> {
    let mk_sym = |id: &str, tex: &str, shape: &[usize], meaning: &str, paradigm: Paradigm| Sym {
        id: id.into(),
        tex: tex.into(),
        tensor: None,
        shape: shape.to_vec(),
        dtype: "bf16 (reference)".into(),
        meaning: meaning.into(),
        paradigm,
    };
    let mk_eq = |id: &str,
                 title: &str,
                 tex: &str,
                 syms: Vec<Sym>,
                 paradigm: Paradigm,
                 paper: (&str, &str),
                 levels: [&str; 3],
                 code: &str| MathEq {
        id: id.into(),
        title: title.into(),
        tex: tex.into(),
        syms,
        paradigm,
        paper: (paper.0.into(), paper.1.into()),
        levels: [levels[0].into(), levels[1].into(), levels[2].into()],
        level_tpl: [
            (levels[0].into(), Vec::new()),
            (levels[1].into(), Vec::new()),
            (levels[2].into(), Vec::new()),
        ],
        code: code.into(),
    };

    let blocks = vec![
        Block {
            index: None,
            title: "1. Token & Position".into(),
            eqs: vec![
                mk_eq(
                    "ref_embed",
                    "Token embedding lookup",
                    "h_0 = \\sym{E}{E}[t]",
                    vec![mk_sym("E", "E", &[32000, 4096], "Token embedding table: maps each word-piece ID t to a 4,096-number meaning vector.", Paradigm::LinearAlgebra)],
                    Paradigm::LinearAlgebra,
                    ("Vaswani et al. 2017 · Attention Is All You Need", "https://arxiv.org/abs/1706.03762"),
                    [
                        "Each word piece is looked up in a giant dictionary of numbers (one row per word) so the model can do arithmetic on meaning.",
                        "Indexing row t of E ∈ ℝ^{V×d} turns a discrete token ID into a dense vector h₀ ∈ ℝ^d (equivalent to multiplying by a one-hot vector).",
                        "Embedding rows act as learned basis vectors in ℝ^d; tied models share E with the output unembedding W_U, constraining input/output geometry.",
                    ],
                    "crates/engine/src/model/mod.rs",
                ),
                mk_eq(
                    "ref_rope",
                    "Rotary position encoding (RoPE)",
                    "\\tilde q_m = \\sym{R}{R}_{\\sym{theta}{\\theta},m}\\,\\sym{q}{q},\\quad \\theta_i = 10000^{-2i/d_h}",
                    vec![
                        mk_sym("R", "R_{\\theta,m}", &[128, 128], "2×2 block-diagonal rotation matrix turning each feature pair by angle m·θ_i.", Paradigm::Signal),
                        mk_sym("theta", "\\theta", &[64], "Geometric rotation frequencies from fast (local syntax) to slow (long-range context).", Paradigm::Signal),
                        mk_sym("q", "q", &[4096], "Query vector asking what earlier tokens matter right now.", Paradigm::LinearAlgebra),
                    ],
                    Paradigm::Signal,
                    ("Su et al. 2021 · RoFormer", "https://arxiv.org/abs/2104.09864"),
                    [
                        "To know word order ('dog bites man' vs 'man bites dog'), RoPE rotates pairs of numbers like clock hands — further words turn further.",
                        "Rotating Q and K by m·θ_i and n·θ_i makes their dot product depend strictly on the relative distance (m − n) without adding position bias vectors.",
                        "R_{θ,m}^T R_{θ,n} = R_{θ,n−m} yields an SO(2)^{d_h/2} equivariant inner product; base scaling (NTK/YaRN) stretches wavelengths for >100K contexts.",
                    ],
                    "crates/engine/src/ops.rs Rope::apply",
                ),
            ],
        },
        Block {
            index: Some(0),
            title: "2. RMSNorm".into(),
            eqs: vec![mk_eq(
                "ref_rmsnorm",
                "Root-mean-square normalisation",
                "\\hat x = \\frac{x}{\\sqrt{\\frac{1}{d}\\sum_{i=1}^{d} x_i^2 + \\varepsilon}} \\odot \\sym{g}{\\gamma}",
                vec![mk_sym("g", "\\gamma", &[4096], "Learned per-channel gain vector that scales each normalised feature back to its ideal magnitude.", Paradigm::Geometry)],
                Paradigm::Geometry,
                ("Zhang & Sennrich 2019 · RMSNorm", "https://arxiv.org/abs/1910.07467"),
                [
                    "Before each big calculation, RMSNorm keeps all numbers from growing too huge or shrinking to zero — like auto-levelling volume on a microphone.",
                    "Dividing by the root-mean-square norm (plus tiny ε = 10⁻⁶ to avoid divide-by-zero) projects x onto a sphere of radius √d, then rescales by γ.",
                    "Omitting mean-centering removes one reduction pass vs LayerNorm while preserving scale invariance; pre-norm placement keeps residual Jacobian well-conditioned.",
                ],
                "crates/engine/src/ops.rs Norm::apply",
            )],
        },
        Block {
            index: Some(1),
            title: "3. Self-Attention".into(),
            eqs: vec![
                mk_eq(
                    "ref_qkv",
                    "Query, Key & Value projections",
                    "\\sym{q}{q} = \\sym{Wq}{W_Q}\\hat x,\\quad \\sym{k}{k} = \\sym{Wk}{W_K}\\hat x,\\quad \\sym{v}{v} = \\sym{Wv}{W_V}\\hat x",
                    vec![
                        mk_sym("Wq", "W_Q", &[4096, 4096], "Query matrix: builds the 'search question' this token asks previous tokens.", Paradigm::LinearAlgebra),
                        mk_sym("Wk", "W_K", &[1024, 4096], "Key matrix (GQA): builds the compact 'index label' stored in the KV cache.", Paradigm::LinearAlgebra),
                        mk_sym("Wv", "W_V", &[1024, 4096], "Value matrix (GQA): builds the 'payload content' handed over when attended to.", Paradigm::LinearAlgebra),
                    ],
                    Paradigm::LinearAlgebra,
                    ("Ainslie et al. 2023 · GQA", "https://arxiv.org/abs/2305.13245"),
                    [
                        "Every word creates three summaries: a Query ('what am I looking for?'), a Key ('what do I offer?'), and a Value ('what info should I pass along?').",
                        "Grouped-Query Attention (GQA) shares fewer K/V heads (e.g. 8) across more Q heads (e.g. 32), shrinking the KV cache by 4× with near-zero quality loss.",
                        "Linear projections W_Q, W_K, W_V split ℝ^d into H_q / H_{kv} low-rank head subspaces; K/V rows are the exact tensors cached across autoregressive decode steps.",
                    ],
                    "crates/engine/src/model/mod.rs",
                ),
                mk_eq(
                    "ref_attn",
                    "Scaled dot-product attention",
                    "\\sym{A}{A} = \\mathrm{softmax}\\!\\left(\\frac{\\sym{q}{q}\\sym{k}{k}^\\top}{\\sqrt{d_h}} + M\\right)\\sym{v}{v}",
                    vec![
                        mk_sym("A", "A", &[32, 128], "Attention output: weighted blend of earlier Values chosen by Query–Key similarity.", Paradigm::Probability),
                        mk_sym("q", "q", &[32, 128], "Rotated query vectors across all attention heads.", Paradigm::LinearAlgebra),
                        mk_sym("k", "k", &[8, 128], "Rotated key vectors cached for every earlier token.", Paradigm::LinearAlgebra),
                        mk_sym("v", "v", &[8, 128], "Value vectors blended using the softmax attention weights.", Paradigm::LinearAlgebra),
                    ],
                    Paradigm::Probability,
                    ("Vaswani et al. 2017 · Attention Is All You Need", "https://arxiv.org/abs/1706.03762"),
                    [
                        "Each word scores how relevant every earlier word is, turns those scores into percentages that sum to 100%, and blends their Values together.",
                        "Dividing by √d_h keeps dot products unit-variance so softmax stays responsive; causal mask M sets future positions to −∞ so tokens never peek ahead.",
                        "Attention implements content-addressed message passing on a causal DAG; softmax(qkᵀ/√d_h) is a row-stochastic kernel matrix whose entropy tracks focus sharpness.",
                    ],
                    "crates/engine/src/math/step.rs",
                ),
                mk_eq(
                    "ref_wo",
                    "Output projection & residual stream",
                    "h_1 = h_0 + \\sym{Wo}{W_O}\\,\\sym{A}{A}",
                    vec![
                        mk_sym("Wo", "W_O", &[4096, 4096], "Output projection: merges all attention heads back into the shared residual stream.", Paradigm::LinearAlgebra),
                        mk_sym("A", "A", &[4096], "Concatenated multi-head attention output vector.", Paradigm::Probability),
                    ],
                    Paradigm::LinearAlgebra,
                    ("Elhage et al. 2021 · Transformer Circuits", "https://transformer-circuits.pub/2021/framework/index.html"),
                    [
                        "Instead of erasing what it already knew, the layer ADDS the new context from attention on top of the running token summary.",
                        "W_O mixes all head outputs back into ℝ^d; the additive residual connection h₁ = h₀ + Δ gives gradients an unobstructed highway during training.",
                        "Each head contributes an additive rank-≤d_h update via its OV circuit W_O^{(h)} W_V^{(h)}, reading from and writing to shared linear subspaces in the residual stream.",
                    ],
                    "crates/engine/src/math/step.rs",
                ),
            ],
        },
        Block {
            index: Some(2),
            title: "4. SwiGLU MLP".into(),
            eqs: vec![
                mk_eq(
                    "ref_swiglu",
                    "SwiGLU gated MLP",
                    "z = \\mathrm{SiLU}(\\sym{Wg}{W_g}\\hat h_1) \\odot (\\sym{Wu}{W_u}\\hat h_1),\\quad y = h_1 + \\sym{Wd}{W_d}\\,z",
                    vec![
                        mk_sym("Wg", "W_g", &[14336, 4096], "Gate projection: decides which hidden neurons turn ON for this token.", Paradigm::LinearAlgebra),
                        mk_sym("Wu", "W_u", &[14336, 4096], "Up projection: computes candidate feature activations in the wide hidden space.", Paradigm::LinearAlgebra),
                        mk_sym("Wd", "W_d", &[4096, 14336], "Down projection: writes the selected factual/reasoning features back to the residual stream.", Paradigm::LinearAlgebra),
                    ],
                    Paradigm::LinearAlgebra,
                    ("Shazeer 2020 · GLU Variants Improve Transformer", "https://arxiv.org/abs/2002.05202"),
                    [
                        "After gathering context via attention, each word thinks privately through a wide bank of neurons — like key-value memory lookups for facts and logic.",
                        "SwiGLU uses two parallel upward projections (gate × value) with SiLU(x) = x·σ(x), allowing multiplicative feature gating before W_d projects back to d.",
                        "Roughly two-thirds of dense LLM parameters live in (W_g, W_u, W_d); bilinear gating creates sparse, input-conditioned sub-networks per token.",
                    ],
                    "crates/engine/src/math/step.rs",
                ),
            ],
        },
        Block {
            index: None,
            title: "5. Prediction & Loss".into(),
            eqs: vec![
                mk_eq(
                    "ref_softmax",
                    "Unembedding & temperature softmax",
                    "z = \\sym{U}{W_U}\\,\\hat y,\\quad p_i = \\frac{e^{z_i / T}}{\\sum_{j=1}^{V} e^{z_j / T}}",
                    vec![mk_sym("U", "W_U", &[32000, 4096], "Language-model head: scores every word in the vocabulary from the final hidden vector.", Paradigm::Probability)],
                    Paradigm::Probability,
                    ("Holtzman et al. 2020 · Curious Case of Neural Text Degeneration", "https://arxiv.org/abs/1904.09751"),
                    [
                        "At the very end, the model gives every word in its dictionary a score, and Temperature T controls how bold (low T) or creative (high T) its percentages are.",
                        "Dividing logits z by T before softmax rescales entropy: T < 1 concentrates mass on top candidates, while T > 1 flattens probabilities across the vocabulary.",
                        "Softmax is the Boltzmann distribution minimising free energy F = −T log Z; subtracting max(z) prior to exp guarantees overflow-free f32 evaluation.",
                    ],
                    "crates/engine/src/math/live.rs what_if_sample",
                ),
                mk_eq(
                    "ref_loss",
                    "Cross-entropy loss & AdamW update",
                    "\\mathcal{L} = -\\log p(y_{\\mathrm{next}}),\\quad w \\leftarrow w(1 - \\eta\\lambda) - \\eta\\,\\frac{\\hat m}{\\sqrt{\\hat v} + \\varepsilon}",
                    vec![mk_sym("theta", "\\eta", &[1], "Learning rate controlling how big each downhill weight nudge is during training.", Paradigm::Calculus)],
                    Paradigm::Information,
                    ("Loshchilov & Hutter 2019 · Decoupled Weight Decay (AdamW)", "https://arxiv.org/abs/1711.05101"),
                    [
                        "Training rewards the model whenever it puts a high probability on the real next word, then nudges every weight slightly to do even better next time.",
                        "Cross-entropy −log p(y) penalises confident wrong guesses sharply; perplexity = e^L measures the effective number of equally likely choices.",
                        "The logit gradient simplifies cleanly to ∂L/∂z = p − one_hot(y); AdamW normalises momentum m̂ by RMS gradient √v̂ with decoupled L2 weight decay λ.",
                    ],
                    "crates/engine/src/math/whole.rs train_step",
                ),
            ],
        },
    ];

    Arc::new(Derivation {
        family: Family::TextLlm,
        title: "Reference Transformer (Llama / Qwen / Gemma family)".into(),
        facts: vec![
            ("d_model".into(), "4096".into()),
            ("heads".into(), "32 Q / 8 KV".into()),
            ("head_dim".into(), "128".into()),
            ("eps".into(), "1e-6".into()),
        ],
        blocks,
    })
}

/// Interactive built-in 4-token transformer sandbox numbers for **Step through** without a model.
struct SandboxData {
    tokens: [&'static str; 4],
    /// Raw attention scores per query token (4 × 4, causal masked with -inf above diagonal).
    raw_scores: [[f32; 4]; 4],
    /// 6 stages × 16 synthetic-but-mathematically-consistent channel values for each token.
    stage_names: [&'static str; 6],
    stage_tex: [&'static str; 6],
    stage_notes: [[&'static str; 3]; 6],
    /// Next-token candidate words and base logits for each cursor position.
    next_words: [[(&'static str, f32); 5]; 4],
}

const SANDBOX: SandboxData = SandboxData {
    tokens: ["The", "cat", "sat", "on"],
    raw_scores: [
        [2.4, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY],
        [0.9, 2.2, f32::NEG_INFINITY, f32::NEG_INFINITY],
        [0.4, 2.1, 1.4, f32::NEG_INFINITY],
        [0.5, 1.3, 2.0, 1.1],
    ],
    stage_names: [
        mark("1. Token Embedding (h₀)"),
        mark("2. RMSNorm (x̂)"),
        mark("3. Q · K · V Projections"),
        mark("4. Attention Mix (A · V)"),
        mark("5. SwiGLU Feed-Forward"),
        mark("6. Layer Output (y = h₀ + Δ)"),
    ],
    stage_tex: [
        "h_0 = \\sym{E}{E}[t]",
        "\\hat x = \\frac{h_0}{\\sqrt{\\frac{1}{d}\\sum h_{0,i}^2 + \\varepsilon}} \\odot \\sym{g}{\\gamma}",
        "\\sym{q}{q} = \\sym{Wq}{W_Q}\\hat x,\\; \\sym{k}{k} = \\sym{Wk}{W_K}\\hat x,\\; \\sym{v}{v} = \\sym{Wv}{W_V}\\hat x",
        "\\sym{A}{A} = \\mathrm{softmax}\\!\\left(\\frac{\\sym{q}{q}\\sym{k}{k}^\\top}{\\sqrt{d_h}} + M\\right)\\sym{v}{v}",
        "z = \\mathrm{SiLU}(\\sym{Wg}{W_g}\\hat h_1) \\odot (\\sym{Wu}{W_u}\\hat h_1)",
        "y = h_0 + \\sym{Wo}{W_O}\\sym{A}{A} + \\sym{Wd}{W_d}z",
    ],
    stage_notes: [
        [
            "Turns the chosen word into a list of numbers representing its meaning.",
            "Row lookup h₀ = E[t] embeds the discrete token ID into ℝ^d.",
            "Input residual stream h₀ ∈ ℝ^d before any layer write has occurred.",
        ],
        [
            "Evens out the scale of the numbers so no channel swamps the rest.",
            "Normalises vector RMS length to 1.0 (with ε = 10⁻⁶) and multiplies by learned gain γ.",
            "Pre-norm projection onto the √d sphere keeps attention logits bounded across depth.",
        ],
        [
            "Splits the word into a Question (Q), a Label (K), and a Payload (V).",
            "Three linear maps project x̂ into query, key and value subspaces, then RoPE rotates Q and K by position m.",
            "W_Q, W_K, W_V produce head slices; RoPE applies R_{θ,m} to adjacent coordinate pairs.",
        ],
        [
            "Compares this word's Question with earlier Labels, then blends their Payloads.",
            "Causal softmax at temperature T weights earlier values V_j; drag T to sharpen or flatten attention!",
            "Row-stochastic kernel α_{m,j} = softmax_j(q_m·k_j / (T√d_h)) for j ≤ m.",
        ],
        [
            "Runs the mixed summary through gated neurons to look up facts and patterns.",
            "SwiGLU multiplies SiLU(W_g ĥ₁) elementwise with W_u ĥ₁, gating each hidden unit smoothly.",
            "Bilinear MLP block computing sparse token-specific updates before down-projection W_d.",
        ],
        [
            "Adds the attention and MLP updates right onto the original word vector.",
            "Residual addition y = h₀ + Δ_attn + Δ_ff preserves earlier information while enriching context.",
            "Final block output passed to layer l+1; residual norm grows steadily across depth.",
        ],
    ],
    next_words: [
        [("cat", 3.1), ("quick", 2.4), ("model", 2.0), ("sun", 1.5), ("old", 1.1)],
        [("sat", 3.2), ("slept", 2.3), ("jumped", 1.9), ("purred", 1.4), ("ran", 1.0)],
        [("on", 3.3), ("quietly", 2.2), ("down", 1.8), ("by", 1.3), ("still", 0.9)],
        [("the", 3.4), ("a", 2.5), ("my", 1.7), ("soft", 1.2), ("warm", 0.8)],
    ],
};

fn softmax_temp(scores: &[f32], temp: f32) -> Vec<f32> {
    let t = temp.max(0.05);
    let m = scores.iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = scores
        .iter()
        .map(|&s| if s.is_finite() { ((s - m) / t).exp() } else { 0.0 })
        .collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-20);
    for v in &mut exps {
        *v /= sum;
    }
    exps
}

/// Deterministic, mathematically grounded 16-channel activations for each of the 6 sandbox stages.
pub(super) fn sandbox_stage_vectors(tok: usize, temp: f32) -> ([Vec<f32>; 6], Vec<f32>) {
    let tok = tok.min(3);
    let d = 16usize;
    let emb = |idx: usize| -> Vec<f32> {
        (0..d)
            .map(|j| {
                let ph = (idx as f32 + 1.0) * 1.13 + (j as f32 + 0.5) * 0.71;
                (ph.sin() * 0.9 + (ph * 1.7).cos() * 0.45) * if j % 3 == 0 { 1.35 } else { 0.85 }
            })
            .collect()
    };
    let h0 = emb(tok);
    // Stage 1: true RMSNorm (ε = 1e-6)
    let ms = h0.iter().map(|v| v * v).sum::<f32>() / d as f32;
    let inv_rms = 1.0 / (ms + 1e-6).sqrt();
    let x_hat: Vec<f32> = h0.iter().enumerate().map(|(j, v)| v * inv_rms * (0.9 + 0.2 * (j as f32 * 0.4).sin())).collect();
    // Stage 2: Q/K/V with genuine RoPE rotation on pairs by tok * theta_i
    let mut qkv = x_hat.clone();
    for pair in 0..(d / 2) {
        let theta = 10000.0f32.powf(-2.0 * pair as f32 / d as f32);
        let ang = tok as f32 * theta;
        let (a, b) = (x_hat[pair * 2], x_hat[pair * 2 + 1]);
        qkv[pair * 2] = a * ang.cos() - b * ang.sin();
        qkv[pair * 2 + 1] = a * ang.sin() + b * ang.cos();
    }
    // Stage 3: Attention weighted blend of earlier token values using live softmax(scores / T)
    let attn_w = softmax_temp(&SANDBOX.raw_scores[tok], temp);
    let mut attn_mix = vec![0.0f32; d];
    for (src_i, &w) in attn_w.iter().enumerate() {
        if w > 0.0 {
            let v_src = emb(src_i);
            for j in 0..d {
                attn_mix[j] += w * v_src[(j + 3) % d];
            }
        }
    }
    // Stage 4: Genuine SwiGLU = SiLU(g) * u
    let h1: Vec<f32> = (0..d).map(|j| h0[j] + 0.55 * attn_mix[j]).collect();
    let swiglu: Vec<f32> = (0..d)
        .map(|j| {
            let g = h1[j] * 1.15 - h1[(j + 5) % d] * 0.45;
            let silu = g / (1.0 + (-g).exp());
            let u = h1[(j + 2) % d] * 0.8 + 0.25;
            silu * u
        })
        .collect();
    // Stage 5: Final residual output y = h0 + attn_out + ff_out
    let out: Vec<f32> = (0..d).map(|j| h1[j] + 0.42 * swiglu[j]).collect();
    ([h0, x_hat, qkv, attn_mix, swiglu, out], attn_w)
}

/// Compute Explicit Euler phase-space trajectory for the fitted HNN so the user visually sees
/// energy blowing up (outward spiral) next to symplectic Leapfrog (conserved closed orbit).
pub(super) fn hnn_euler_trajectory(hnn: &physics::Hnn, q0: f64, p0: f64, dt: f64, steps: usize) -> Vec<(f64, f64)> {
    let (mut q, mut p) = (q0, p0);
    let mut out = Vec::with_capacity(steps + 1);
    out.push((q, p));
    for _ in 0..steps {
        let (gq, gp) = hnn.grad(q, p);
        q += dt * gp;
        p -= dt * gq;
        out.push((q, p));
    }
    out
}

impl MathView {
    /// Cached Reference Transformer derivation for interactive exploration without a model.
    pub(super) fn reference_derivation(&mut self) -> Arc<Derivation> {
        self.ref_derivation.get_or_insert_with(reference_derivation).clone()
    }

    /// Top pro icon mode switcher bar + Beginner/Intermediate/Expert depth toggle.
    pub(super) fn draw_top_controls(&mut self, ui: &mut Ui, r: Rect, advanced: bool, has_model: bool) -> Rect {
        let t = ui.theme.clone();
        let pal = palette(t.dark);
        let simple_indices: [usize; 4] = [0, 1, 3, 4];
        let show_simple_tabs = !advanced && simple_indices.contains(&self.tab);
        let visible_tabs: Vec<usize> = if show_simple_tabs {
            simple_indices.to_vec()
        } else {
            (0..super::TABS.len()).collect()
        };

        let levels_w = crate::components::segmented_width(ui, &super::LEVELS);
        let ex_lbl = tr("Export");
        let show_export = advanced && has_model;
        let ew = if show_export { ui.button_width(&ex_lbl) } else { 0.0 };
        let trail_w = levels_w + if show_export { ew + 8.0 } else { 0.0 };

        // Measure icon tab chip widths using Bold (active weight) + generous breathing room so active tabs never clip.
        let tab_labels: Vec<String> = visible_tabs.iter().map(|&idx| tr(super::TABS[idx])).collect();
        let tab_ws: Vec<f32> = tab_labels
            .iter()
            .map(|lbl| ui.text_width(lbl, 12.0, Font::Bold) + 46.0)
            .collect();
        let tabs_total_w: f32 = tab_ws.iter().sum::<f32>() + (tab_ws.len().saturating_sub(1)) as f32 * 6.0;

        let single_row = tabs_total_w + trail_w + 18.0 <= r.w || r.w >= 760.0;
        let (tab_bar, depth_bar, rest) = if single_row {
            let (bar, rest) = r.take_top(38.0);
            let tabs_avail = (bar.w - trail_w - 14.0).max(160.0);
            let tb = ui.at(bar, 0.0, tabs_avail, bar.y + 2.0, 32.0);
            let db = ui.at(bar, bar.w - trail_w, trail_w, bar.y + 3.0, 30.0);
            (tb, db, rest)
        } else {
            let (bar1, rest) = r.take_top(36.0);
            let (bar2, rest) = rest.take_top(36.0);
            (Rect::new(bar1.x, bar1.y + 2.0, bar1.w, 32.0), ui.at(bar2, 0.0, trail_w.min(bar2.w), bar2.y + 3.0, 30.0), rest)
        };

        // Single-line scrollable icon tab bar (never wraps!).
        let mut clicked_tab = None;
        crate::components::hstrip(ui, id("math-mode-tabs"), tab_bar, tabs_total_w, t.page, |ui, view_r, off| {
            let mut cx = -off;
            for ((&tab_idx, lbl), &cw) in visible_tabs.iter().zip(tab_labels.iter()).zip(tab_ws.iter()) {
                let on = self.tab == tab_idx;
                let (icon, accent) = tab_meta(tab_idx, pal);
                let pill = ui.at(view_r, cx, cw, view_r.y + 1.0, 30.0);
                let hov = ui.hover(pill);
                let bg = if on {
                    accent.with_alpha(if t.dark { 0.22 } else { 0.12 })
                } else if hov {
                    t.wash
                } else {
                    t.surface
                };
                let bcol = if on {
                    accent.with_alpha(if t.dark { 0.55 } else { 0.42 })
                } else if hov {
                    t.axis
                } else {
                    t.border
                };
                ui.canvas.fill_round_rect(pill, 8.0, bg);
                ui.canvas.stroke_round_rect(pill, 8.0, if on { 1.4 } else { 1.0 }, bcol);
                let ic_r = ui.at(pill, 9.0, 18.0, pill.y + 6.0, 18.0);
                draw_icon(ui.canvas, ic_r, icon, if on { accent } else { t.muted });
                ui.label(
                    ui.at(pill, 30.0, (cw - 36.0).max(20.0), pill.y + 6.0, 18.0),
                    lbl,
                    12.0,
                    if on { Font::Bold } else { Font::Medium },
                    if on { if t.dark { accent } else { t.ink } } else { t.ink2 },
                );
                if hov {
                    ui.set_cursor(Cursor::Hand);
                }
                if ui.clicked(pill) {
                    clicked_tab = Some(tab_idx);
                }
                cx += cw + 6.0;
            }
        });
        if let Some(idx) = clicked_tab {
            self.tab = idx;
            self.reveal_at = ui.input.time;
        }

        // Depth toggle (Beginner | Intermediate | Expert) + optional Export button.
        let lw = levels_w.min(depth_bar.w - if show_export { ew + 8.0 } else { 0.0 }).max(120.0);
        let lr = ui.at(depth_bar, 0.0, lw, depth_bar.y, 30.0);
        if let Some(i) = crate::components::segmented_fit(ui, lr, &super::LEVELS, self.level) {
            self.level = i;
        }
        if show_export {
            let er = ui.at(depth_bar, depth_bar.w - ew, ew, depth_bar.y, 30.0);
            if ui.button(er, &ex_lbl, ButtonKind::Normal) {
                if let Some(text) = self.export("markdown") {
                    ui.state.clipboard_out = Some(text);
                    self.status = Some(tr("Copied the Markdown; LaTeX and notebooks via the export action"));
                }
            }
        }
        rest
    }

    /// Compact inline banner shown in Reference/Sandbox modes when no model is open, giving users
    /// immediate clarity + 1-click Demo Model / Open Model actions without blocking the UI.
    pub(super) fn draw_reference_banner(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, title: &str, subtitle: &str) -> Rect {
        let t = ui.theme.clone();
        let pal = palette(t.dark);
        let (bar, rest) = r.take_top(48.0);
        ui.canvas.fill_round_rect(bar, 9.0, pal.blue.with_alpha(if t.dark { 0.13 } else { 0.07 }));
        ui.canvas.stroke_round_rect(bar, 9.0, 1.0, pal.blue.with_alpha(if t.dark { 0.32 } else { 0.22 }));

        let demo_l = crate::lang::tr_s("Try Demo Model");
        let open_l = tr("Open…");
        let dw = ui.button_width(demo_l);
        let ow = ui.button_width(&open_l);
        let btns_w = if bar.w >= 620.0 { dw + ow + 8.0 } else { dw };

        let ic = ui.at(bar, 10.0, 28.0, bar.y + 10.0, 28.0);
        draw_icon_tile(ui.canvas, ic, MathIcon::Spark, pal.blue, t.dark);
        let tw = (bar.w - 48.0 - btns_w - 18.0).max(100.0);
        ui.label(ui.at(bar, 46.0, tw, bar.y + 6.0, 17.0), title, 12.0, Font::Bold, t.ink);
        ui.label(ui.at(bar, 46.0, tw, bar.y + 24.0, 16.0), subtitle, 11.0, Font::Regular, t.ink2);

        if bar.w >= 620.0 {
            let dr = ui.at(bar, bar.w - btns_w - 10.0, dw, bar.y + 10.0, 28.0);
            if ui.button(dr, demo_l, ButtonKind::Primary) {
                self.load_demo_model(ctx);
            }
            let or = ui.at(bar, bar.w - ow - 10.0, ow, bar.y + 10.0, 28.0);
            if ui.button(or, &open_l, ButtonKind::Normal) {
                modeldive_ui::request_open(true);
            }
        } else {
            let dr = ui.at(bar, bar.w - dw - 10.0, dw, bar.y + 10.0, 28.0);
            if ui.button(dr, demo_l, ButtonKind::Primary) {
                self.load_demo_model(ctx);
            }
        }
        rest.pad(0.0, 8.0, 0.0, 0.0)
    }

    pub(super) fn load_demo_model(&mut self, ctx: &mut Ctx) {
        match crate::demo_model::ensure() {
            Ok(dir) => ctx.opening = Some(crate::open(dir)),
            Err(e) => ctx.notify(modeldive_ui::NoticeKind::Error, e),
        }
    }

    /// Purposeful preview card for Advanced-only model tabs (`Whole model`, `Live lab`) when no model is open.
    pub(super) fn draw_model_required_card(
        &mut self,
        ui: &mut Ui,
        ctx: &mut Ctx,
        r: Rect,
        icon: MathIcon,
        accent: Color,
        title: &str,
        desc: &str,
        highlights: &[(&str, &str)],
    ) {
        let t = ui.theme.clone();
        ui.scroll(id("math-need-model-scroll"), r, |ui, area| {
            let card_w = area.w.min(720.0);
            let card_x = area.x + (area.w - card_w) * 0.5;
            let row_h = 38.0;
            let card_h = 152.0 + highlights.len() as f32 * row_h;
            let card = Rect::new(card_x, area.y + 12.0, card_w, card_h);
            ui.canvas.fill_round_rect(card, 12.0, t.surface);
            ui.canvas.stroke_round_rect(card, 12.0, 1.0, t.border);
            let p = card.pad(20.0, 18.0, 20.0, 18.0);

            let ic = ui.at(p, 0.0, 38.0, p.y, 38.0);
            draw_icon_tile(ui.canvas, ic, icon, accent, t.dark);
            ui.label(ui.at(p, 48.0, (p.w - 48.0).max(80.0), p.y + 1.0, 20.0), title, 15.0, Font::Bold, t.ink);
            ui.label(ui.at(p, 48.0, (p.w - 48.0).max(80.0), p.y + 22.0, 18.0), desc, 12.0, Font::Regular, t.ink2);

            let mut y = p.y + 54.0;
            for (h_title, h_sub) in highlights {
                let row = Rect::new(p.x, y, p.w, row_h - 6.0);
                ui.canvas.fill_round_rect(row, 7.0, t.chrome);
                let dot = ui.at(row, 12.0, 7.0, row.y + 12.5, 7.0);
                ui.canvas.fill_round_rect(dot, 3.5, accent);
                let tw = (ui.text_width(h_title, 12.0, Font::Bold) + 12.0).min(row.w * 0.42);
                ui.label(ui.at(row, 26.0, tw, row.y + 7.0, 18.0), h_title, 12.0, Font::Bold, t.ink);
                ui.label(ui.at(row, 26.0 + tw, (row.w - 38.0 - tw).max(40.0), row.y + 7.0, 18.0), h_sub, 11.5, Font::Regular, t.ink2);
                y += row_h;
            }

            let by = y + 14.0;
            let demo_l = crate::lang::tr_s("Try Demo Model (Instant)");
            let open_l = tr("Open Model…");
            let zoo_l = tr("Model Zoo");
            let dw = ui.button_width(demo_l);
            let ow = ui.button_width(&open_l);
            let zw = ui.button_width(&zoo_l);
            if ui.button(ui.at(p, 0.0, dw, by, 30.0), demo_l, ButtonKind::Primary) {
                self.load_demo_model(ctx);
            }
            if dw + ow + 10.0 <= p.w && ui.button(ui.at(p, dw + 8.0, ow, by, 30.0), &open_l, ButtonKind::Normal) {
                modeldive_ui::request_open(true);
            }
            if dw + ow + zw + 20.0 <= p.w && ui.button(ui.at(p, dw + ow + 16.0, zw, by, 30.0), &zoo_l, ButtonKind::Normal) {
                ctx.open_in("Model zoo", crate::workspace::Target::new());
            }
            card.bottom() - area.y + 20.0
        });
    }

    /// Interactive built-in 4-token Transformer Step-Through Sandbox when no model is open.
    /// Every button, token pill, stage row, and the Temperature slider work live!
    pub(super) fn draw_sandbox_step(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let pal = palette(t.dark);
        let now = ui.input.time;
        let st = self.style(&t);

        let r = self.draw_reference_banner(
            ui,
            ctx,
            r,
            &tr("Interactive Step-Through Sandbox · 4-Token Transformer Layer"),
            &tr("Click any word, press Play, or drag Temperature to watch attention, RoPE rotation, and next-word odds respond live."),
        );

        // Transport + clickable 4-token sentence rail.
        let (bar, rest) = r.take_top(46.0);
        ui.canvas.fill_round_rect(bar, 9.0, t.surface);
        ui.canvas.stroke_round_rect(bar, 9.0, 1.0, t.border);
        let bp = bar.pad(10.0, 7.0, 10.0, 7.0);

        let play_lbl = if self.sandbox_playing { tr("Pause") } else { tr("Play") };
        let pw = ui.button_width(&play_lbl).max(74.0);
        if ui.button(ui.at(bp, 0.0, pw, bp.y + 2.0, 28.0), &play_lbl, ButtonKind::Primary) {
            self.sandbox_playing = !self.sandbox_playing;
            self.sandbox_play_at = now;
        }
        if self.sandbox_playing {
            ui.state.animating = true;
            if now - self.sandbox_play_at > 1.35 {
                self.sandbox_play_at = now;
                self.sandbox_token = (self.sandbox_token + 1) % 4;
            }
        }

        let prompt_lbl = tr("Active token:");
        let plw = ui.text_width(&prompt_lbl, 11.5, Font::Medium) + 8.0;
        let show_pl = bp.w >= 540.0;
        let rail_off = pw + 12.0 + if show_pl { plw } else { 0.0 };
        if show_pl {
            ui.label(ui.at(bp, pw + 12.0, plw, bp.y + 7.0, 18.0), &prompt_lbl, 11.5, Font::Medium, t.muted);
        }
        let rail_w = (bp.w - rail_off).max(160.0);
        let cell_w = ((rail_w - 18.0) / 4.0).clamp(48.0, 160.0);
        for (i, tok_str) in SANDBOX.tokens.iter().enumerate() {
            let cr = ui.at(bp, rail_off + i as f32 * (cell_w + 6.0), cell_w, bp.y + 1.0, 30.0);
            let on = i == self.sandbox_token;
            let hov = ui.hover(cr);
            let bg = if on {
                pal.emerald.with_alpha(if t.dark { 0.22 } else { 0.13 })
            } else if hov {
                t.wash
            } else {
                t.chrome
            };
            ui.canvas.fill_round_rect(cr, 7.0, bg);
            ui.canvas.stroke_round_rect(cr, 7.0, if on { 1.4 } else { 1.0 }, if on { pal.emerald } else { t.border });
            let label = format!("m={i}  \"{tok_str}\"");
            ui.label_center(cr, &label, 11.5, if on { Font::Bold } else { Font::Mono }, if on { if t.dark { pal.emerald } else { t.ink } } else { t.ink2 });
            if hov {
                ui.set_cursor(Cursor::Hand);
            }
            if ui.clicked(cr) {
                self.sandbox_token = i;
                self.sandbox_playing = false;
            }
        }

        let tok = self.sandbox_token.min(3);
        let (stages, attn_w) = sandbox_stage_vectors(tok, self.temperature);
        let level = self.level.min(2);
        let mut clicked_stage = None;

        ui.scroll(id("math-sandbox-step-scroll"), rest.pad(0.0, 10.0, 0.0, 0.0), |ui, area| {
            let area = if ui.state.rtl { area.pad(10.0, 0.0, 0.0, 0.0) } else { area.pad(0.0, 0.0, 10.0, 0.0) };
            let stacked = area.w < 780.0;
            let left_h = 472.0;
            let right_h = 472.0;
            let (left_r, right_r) = if stacked {
                (Rect::new(area.x, area.y, area.w, left_h), Rect::new(area.x, area.y + left_h + 12.0, area.w, right_h))
            } else {
                let lw = (area.w * 0.50 - 6.0).max(320.0);
                let rw = (area.w - lw - 12.0).max(320.0);
                (ui.at(area, 0.0, lw, area.y, left_h), ui.at(area, lw + 12.0, rw, area.y, right_h))
            };

            // --- Left Card: 6 Live Computation Stages + Selected Stage Equation ---
            ui.canvas.fill_round_rect(left_r, 10.0, t.surface);
            ui.canvas.stroke_round_rect(left_r, 10.0, 1.0, t.border);
            let lp = left_r.pad(14.0, 14.0, 14.0, 14.0);
            let l_ic = ui.at(lp, 0.0, 26.0, lp.y, 26.0);
            draw_icon_tile(ui.canvas, l_ic, MathIcon::Step, pal.emerald, t.dark);
            let tok_pill = format!("\"{}\" · pos {}", SANDBOX.tokens[tok], tok);
            let tpw = ui.text_width(&tok_pill, 10.5, Font::Mono) + 14.0;
            draw_pill(ui, ui.at(lp, lp.w - tpw, tpw, lp.y + 3.0, 20.0), &tok_pill, pal.emerald, pal.emerald.with_alpha(if t.dark { 0.18 } else { 0.11 }), Some(pal.emerald.with_alpha(0.30)), 10.5, Font::Mono);
            ui.label(ui.at(lp, 34.0, (lp.w - 38.0 - tpw).max(60.0), lp.y + 4.0, 18.0), &tr("6-Stage Transformer Layer Walk"), 13.5, Font::Bold, t.ink);
            ui.label(ui.at(lp, 0.0, lp.w, lp.y + 30.0, 16.0), &tr("Click any stage below to inspect its exact formula and vector values."), 11.0, Font::Regular, t.muted);

            let mut sy = lp.y + 52.0;
            let row_h = 40.0;
            for (idx, vec_vals) in stages.iter().enumerate() {
                let row = Rect::new(lp.x, sy, lp.w, row_h - 4.0);
                let on = idx == self.sandbox_stage;
                let hov = ui.hover(row);
                let bg = if on {
                    pal.blue.with_alpha(if t.dark { 0.16 } else { 0.09 })
                } else if hov {
                    t.wash
                } else {
                    t.chrome
                };
                ui.canvas.fill_round_rect(row, 7.0, bg);
                ui.canvas.stroke_round_rect(row, 7.0, if on { 1.3 } else { 1.0 }, if on { pal.blue.with_alpha(0.55) } else { t.border.with_alpha(0.65) });
                if hov {
                    ui.set_cursor(Cursor::Hand);
                }
                if ui.clicked(row) {
                    clicked_stage = Some(idx);
                }

                let name_w = (row.w * 0.42).clamp(118.0, 184.0);
                let norm_w = 54.0;
                ui.label(ui.at(row, 10.0, name_w, row.y + 9.0, 18.0), &tr(SANDBOX.stage_names[idx]), 11.5, if on { Font::Bold } else { Font::Medium }, if on { t.ink } else { t.ink2 });

                // Diverging 16-channel vector heatmap strip.
                let heat = ui.at(row, name_w + 14.0, (row.w - name_w - norm_w - 28.0).max(48.0), row.y + 8.0, 20.0);
                let scale = vec_vals.iter().fold(1e-5f32, |a, v| a.max(v.abs()));
                let cw = heat.w / vec_vals.len() as f32;
                for (j, &v) in vec_vals.iter().enumerate() {
                    let cell = Rect::new(heat.x + j as f32 * cw, heat.y, (cw - 1.0).max(1.0), heat.h);
                    ui.canvas.fill_rect(cell, t.diverging(v / scale));
                }
                let nrm = vec_vals.iter().map(|v| v * v).sum::<f32>().sqrt();
                ui.label_right(ui.at(row, row.w - norm_w - 8.0, norm_w, row.y + 9.0, 18.0), &format!("‖·‖ {nrm:.1}"), 10.5, Font::Mono, t.muted);
                sy += row_h;
            }

            // Selected stage equation & depth-aware explanation box.
            let sel = self.sandbox_stage.min(5);
            let eq_box = Rect::new(lp.x, sy + 6.0, lp.w, (lp.bottom() - sy - 6.0).max(118.0));
            ui.canvas.fill_round_rect(eq_box, 8.0, t.inset);
            ui.canvas.stroke_round_rect(eq_box, 8.0, 1.0, t.border.with_alpha(0.75));
            let ep = eq_box.pad(12.0, 10.0, 12.0, 10.0);
            ui.label(ui.at(ep, 0.0, ep.w, ep.y, 16.0), &tr(SANDBOX.stage_names[sel]), 11.5, Font::Bold, pal.blue);
            let mut hits = Vec::new();
            let node = math_tex::parse(SANDBOX.stage_tex[sel]);
            let bx = math_tex::formula(ui, &node, Rect::new(ep.x, ep.y + 20.0, ep.w, 36.0), 14.5, &st, 1.0, &mut hits);
            let ny = ep.y + 24.0 + (bx.a + bx.d).max(24.0);
            ui.paragraph(Rect::new(ep.x, ny, ep.w, 38.0), &tr(SANDBOX.stage_notes[sel][level]), 11.5, Font::Regular, t.ink2);
            let sample_vals = stages[sel].iter().take(6).map(|v| format!("{v:+.2}")).collect::<Vec<_>>().join("  ");
            ui.label(ui.at(ep, 0.0, ep.w, ep.bottom() - 15.0, 15.0), &format!("[ {sample_vals} … ]"), 10.5, Font::Mono, t.muted);

            // --- Right Column: Top (Attention Heatmap + RoPE Dial) + Bottom (Next-Token Probabilities) ---
            let (top_r, bot_r) = right_r.take_top(262.0);
            let bot_r = bot_r.pad(0.0, 10.0, 0.0, 0.0);
            let top_cols = top_r.columns(2, 10.0);

            // Top-Left: Live Attention Matrix with Temperature slider!
            let att_c = top_cols[0];
            ui.canvas.fill_round_rect(att_c, 10.0, t.surface);
            ui.canvas.stroke_round_rect(att_c, 10.0, 1.0, t.border);
            let ap = att_c.pad(12.0, 12.0, 12.0, 12.0);
            ui.label(ui.at(ap, 0.0, ap.w * 0.65, ap.y, 17.0), &tr("Causal Attention"), 12.5, Font::Bold, t.ink);
            let t_pill = format!("T = {:.2}", self.temperature);
            let tpw2 = ui.text_width(&t_pill, 10.5, Font::Mono) + 12.0;
            draw_pill(ui, ui.at(ap, ap.w - tpw2, tpw2, ap.y - 1.0, 18.0), &t_pill, pal.amber, pal.amber.with_alpha(if t.dark { 0.18 } else { 0.11 }), Some(pal.amber.with_alpha(0.30)), 10.5, Font::Mono);
            ui.slider(id("math-sandbox-temp"), Rect::new(ap.x, ap.y + 22.0, ap.w, 18.0), &mut self.temperature, 0.1, 4.0);

            // 4×4 attention matrix with token labels.
            let lbl_w = 34.0;
            let side = (ap.w - lbl_w - 4.0).min(ap.h - 86.0).max(60.0);
            let gx = ap.x + lbl_w + ((ap.w - lbl_w - side) * 0.5).max(0.0);
            let gy = ap.y + 56.0;
            let cs = side / 4.0;
            for (j, tlbl) in SANDBOX.tokens.iter().enumerate() {
                ui.label_center(Rect::new(gx + j as f32 * cs, gy - 14.0, cs, 13.0), tlbl, 9.5, Font::Mono, t.muted);
            }
            for i in 0..4 {
                ui.label_right(Rect::new(ap.x, gy + i as f32 * cs + (cs - 14.0) * 0.5, lbl_w - 4.0, 14.0), SANDBOX.tokens[i], 9.5, Font::Mono, if i == tok { pal.emerald } else { t.muted });
                let row_probs = softmax_temp(&SANDBOX.raw_scores[i], self.temperature);
                for (j, &p) in row_probs.iter().enumerate() {
                    let cell = Rect::new(gx + j as f32 * cs + 1.0, gy + i as f32 * cs + 1.0, cs - 2.0, cs - 2.0);
                    let fill = if j > i { t.inset } else { t.sequential(p.sqrt()) };
                    ui.canvas.fill_round_rect(cell, 3.0, fill);
                    if j <= i && cs >= 26.0 {
                        let pct = format!("{:.0}%", p * 100.0);
                        let pcol = if p > 0.42 {
                            if t.dark { Color::hex(0x0F172A) } else { t.on_accent }
                        } else {
                            t.ink
                        };
                        ui.label_center(cell, &pct, 9.0, Font::Mono, pcol);
                    }
                }
                if i == tok {
                    ui.canvas.stroke_round_rect(Rect::new(gx - 1.0, gy + i as f32 * cs - 1.0, side + 2.0, cs + 2.0), 4.0, 1.6, pal.emerald);
                }
            }
            let h_attn: f32 = -attn_w.iter().filter(|&&v| v > 1e-9).map(|&v| v * v.ln()).sum::<f32>();
            ui.label(ui.at(ap, 0.0, ap.w, ap.bottom() - 15.0, 15.0), &trf("Focus entropy H = {} nats", &[&format!("{h_attn:.2}")]), 10.5, Font::Mono, t.muted);

            // Top-Right: Live RoPE Position Rotation Dial!
            let rope_c = top_cols[1];
            ui.canvas.fill_round_rect(rope_c, 10.0, t.surface);
            ui.canvas.stroke_round_rect(rope_c, 10.0, 1.0, t.border);
            let rp = rope_c.pad(12.0, 12.0, 12.0, 12.0);
            ui.label(ui.at(rp, 0.0, rp.w * 0.68, rp.y, 17.0), &tr("RoPE Rotation"), 12.5, Font::Bold, t.ink);
            let m_pill = format!("m = {tok}");
            let mpw = ui.text_width(&m_pill, 10.5, Font::Mono) + 12.0;
            draw_pill(ui, ui.at(rp, rp.w - mpw, mpw, rp.y - 1.0, 18.0), &m_pill, pal.violet, pal.violet.with_alpha(if t.dark { 0.18 } else { 0.11 }), Some(pal.violet.with_alpha(0.30)), 10.5, Font::Mono);

            let rad = ((rp.w.min(rp.h - 68.0)) * 0.5 - 6.0).max(24.0);
            let (cx, cy) = (rp.x + rp.w * 0.5, rp.y + 28.0 + rad + 6.0);
            ui.canvas.fill_circle(cx, cy, rad, t.inset);
            ui.canvas.stroke_circle(cx, cy, rad, 1.0, t.border);
            ui.canvas.line(cx - rad, cy, cx + rad, cy, 1.0, t.grid);
            ui.canvas.line(cx, cy - rad, cx, cy + rad, 1.0, t.grid);
            let rope_cols = [pal.blue, pal.emerald, pal.amber, pal.rose];
            let freqs = [1.0f32, 0.42, 0.18, 0.07];
            for (k, (&freq, &col)) in freqs.iter().zip(rope_cols.iter()).enumerate() {
                let ang = tok as f32 * freq + 0.35 * k as f32;
                let rlen = rad * (0.90 - k as f32 * 0.13);
                let ex = cx + rlen * ang.cos();
                let ey = cy - rlen * ang.sin();
                ui.canvas.line(cx, cy, ex, ey, 2.0, col);
                ui.canvas.fill_circle(ex, ey, 3.2, col);
            }
            ui.canvas.fill_circle(cx, cy, 2.5, t.ink);
            ui.label(ui.at(rp, 0.0, rp.w, rp.bottom() - 32.0, 15.0), &tr("Fast pairs rotate further with m"), 10.5, Font::Regular, t.ink2);
            ui.label(ui.at(rp, 0.0, rp.w, rp.bottom() - 15.0, 15.0), "θ₀=1.00  θ₁=0.42  θ₂=0.18  θ₃=0.07", 10.0, Font::Mono, t.muted);

            // Bottom Card: Live Next-Token Probability Distribution (responds live to T & token!).
            ui.canvas.fill_round_rect(bot_r, 10.0, t.surface);
            ui.canvas.stroke_round_rect(bot_r, 10.0, 1.0, t.border);
            let bp2 = bot_r.pad(14.0, 12.0, 14.0, 12.0);
            let prefix = SANDBOX.tokens[..=tok].join(" ");
            ui.label(ui.at(bp2, 0.0, bp2.w * 0.72, bp2.y, 17.0), &trf("Next-word odds after \"{}\"", &[&prefix]), 12.5, Font::Bold, t.ink);
            ui.label_right(ui.at(bp2, bp2.w * 0.72, bp2.w * 0.28, bp2.y, 17.0), &format!("softmax(z / {:.2})", self.temperature), 10.5, Font::Mono, pal.blue);

            let cands = SANDBOX.next_words[tok];
            let raw_l: Vec<f32> = cands.iter().map(|(_, z)| *z).collect();
            let probs = softmax_temp(&raw_l, self.temperature);
            let mut py = bp2.y + 24.0;
            for (k, ((word, _), &p)) in cands.iter().zip(probs.iter()).enumerate() {
                let row = Rect::new(bp2.x, py, bp2.w, 22.0);
                ui.label(ui.at(row, 0.0, 68.0, row.y + 3.0, 16.0), &format!("\"{word}\""), 11.5, Font::Mono, if k == 0 { t.ink } else { t.ink2 });
                let bar = ui.at(row, 72.0, (row.w - 126.0).max(40.0), row.y + 5.0, 12.0);
                ui.canvas.fill_round_rect(bar, 4.0, t.track);
                let fw = (bar.w * p.clamp(0.0, 1.0)).max(2.0);
                let seg = ui.at(bar, 0.0, fw, bar.y, bar.h);
                let bcol = if k == 0 { pal.blue } else { pal.blue.with_alpha(0.55) };
                ui.canvas.fill_round_rect(seg, 4.0f32.min(fw * 0.5), bcol);
                ui.label_right(ui.at(row, row.w - 48.0, 48.0, row.y + 3.0, 16.0), &format!("{:.1}%", p * 100.0), 11.0, Font::Mono, if k == 0 { pal.blue } else { t.ink2 });
                py += 25.0;
            }

            left_r.bottom().max(right_r.bottom()) - area.y + 18.0
        });
        if let Some(s) = clicked_stage {
            self.sandbox_stage = s;
        }
    }

    /// Redesigned 2-column **Paradigms** Knowledge Studio with single-line category filter strip,
    /// machined icons, signature LaTeX formulas, and Beginner / Intermediate / Expert depth pills.
    pub(super) fn draw_paradigms_studio(&mut self, ui: &mut Ui, r: Rect) {
        self.refresh_probes();
        let probes = self.probes.clone();
        let t = ui.theme.clone();
        let pal = palette(t.dark);
        let st = self.style(&t);
        let d = self.derivation.clone();
        let level = self.level.min(2);
        let pack = self.pack.clone();

        // Single-line category filter strip.
        let cats: [(usize, String, Color); 5] = [
            (0, tr("All (13)"), pal.blue),
            (1, tr("Core AI (4)"), pal.emerald),
            (2, tr("Optimisation & Info (2)"), pal.amber),
            (3, tr("Waves & Geometry (3)"), pal.violet),
            (4, tr("Physics & Symmetry (4)"), pal.cyan),
        ];
        let cat_ws: Vec<f32> = cats.iter().map(|(_, s, _)| ui.text_width(s, 11.5, Font::Medium) + 20.0).collect();
        let total_cat_w: f32 = cat_ws.iter().sum::<f32>() + (cat_ws.len() - 1) as f32 * 6.0;
        let (bar, rest) = r.take_top(34.0);
        let mut pick_cat = None;
        crate::components::hstrip(ui, id("math-paradigm-cats"), Rect::new(bar.x, bar.y, bar.w, 28.0), total_cat_w, t.page, |ui, view_r, off| {
            let mut cx = -off;
            for ((cat_id, lbl, col), &cw) in cats.iter().zip(cat_ws.iter()) {
                let on = self.paradigm_cat == *cat_id;
                let pr = ui.at(view_r, cx, cw, view_r.y + 2.0, 24.0);
                let hov = ui.hover(pr);
                let bg = if on { col.with_alpha(if t.dark { 0.22 } else { 0.13 }) } else if hov { t.wash } else { t.surface };
                draw_pill(ui, pr, lbl, if on { *col } else { t.ink2 }, bg, Some(if on { col.with_alpha(0.45) } else { t.border }), 11.5, if on { Font::Bold } else { Font::Medium });
                if hov {
                    ui.set_cursor(Cursor::Hand);
                }
                if ui.clicked(pr) {
                    pick_cat = Some(*cat_id);
                }
                cx += cw + 6.0;
            }
        });
        if let Some(c) = pick_cat {
            self.paradigm_cat = c;
        }

        let filtered: Vec<Paradigm> = Paradigm::ALL
            .into_iter()
            .filter(|&p| self.paradigm_cat == 0 || paradigm_meta(p, pal).2 == self.paradigm_cat)
            .collect();
        let depth_lbl = tr(super::LEVELS[level]);

        ui.scroll(id("math-paradigms"), rest, |ui, area| {
            let area = if ui.state.rtl { area.pad(12.0, 0.0, 0.0, 0.0) } else { area.pad(0.0, 0.0, 12.0, 0.0) };
            let cols = if area.w >= 760.0 { 2usize } else { 1usize };
            let gap = 12.0;
            let cw = (area.w - gap * (cols - 1) as f32) / cols as f32;
            let mut y = area.y;
            let mut idx = 0usize;
            while idx < filtered.len() {
                let row_slice = &filtered[idx..(idx + cols).min(filtered.len())];
                // Compute uniform row height across paired cards.
                let mut row_h = 0.0f32;
                let mut prepared: Vec<(Paradigm, String, String, String)> = Vec::with_capacity(row_slice.len());
                for &p in row_slice {
                    let (title, lv) = lesson(p);
                    let lesson_text = crate::lang::tr_dyn(lv[level]);
                    let uses: Vec<String> = d
                        .as_ref()
                        .map(|d| {
                            d.equations()
                                .filter(|(_, e)| e.paradigm == p || e.syms.iter().any(|s| s.paradigm == p))
                                .map(|(b, e)| format!("{} · {}", b.title, e.title))
                                .take(3)
                                .collect()
                        })
                        .unwrap_or_default();
                    let mut footer = if uses.is_empty() {
                        tr(paradigm_meta(p, pal).4)
                    } else {
                        format!("{}: {}", tr("In this model"), uses.join(" · "))
                    };
                    if p == Paradigm::Probability || p == Paradigm::Information {
                        if let Some(i) = pack.as_ref().and_then(|p| p.info.as_ref()) {
                            footer += &format!("  —  H = {:.2} nats · PPL {:.1}", i.entropy_nats, i.perplexity);
                        }
                    }
                    let ph = ui.paragraph_height(cw - 28.0, &lesson_text, 12.0, Font::Regular);
                    let h = 114.0 + ph + 28.0;
                    row_h = row_h.max(h);
                    prepared.push((p, tr(title), lesson_text, footer));
                }

                for (ci, (p, title, lesson_text, footer)) in prepared.iter().enumerate() {
                    let card = ui.at(area, ci as f32 * (cw + gap), cw, y, row_h);
                    let (icon, accent, _, sig_tex, _) = paradigm_meta(*p, pal);
                    ui.canvas.fill_round_rect(card, 10.0, t.surface);
                    ui.canvas.stroke_round_rect(card, 10.0, 1.0, t.border);
                    let cp = card.pad(14.0, 13.0, 14.0, 12.0);

                    let ic_r = ui.at(cp, 0.0, 30.0, cp.y, 30.0);
                    draw_icon_tile(ui.canvas, ic_r, icon, accent, t.dark);
                    let dpw = ui.text_width(&depth_lbl, 10.0, Font::Medium) + 14.0;
                    draw_pill(ui, ui.at(cp, cp.w - dpw, dpw, cp.y + 5.0, 19.0), &depth_lbl, accent, accent.with_alpha(if t.dark { 0.16 } else { 0.10 }), Some(accent.with_alpha(0.28)), 10.0, Font::Medium);
                    ui.label(ui.at(cp, 38.0, (cp.w - 44.0 - dpw).max(60.0), cp.y + 6.0, 19.0), title, 13.5, Font::Bold, t.ink);

                    // Signature formula strip inside recessed well.
                    let fbox = Rect::new(cp.x, cp.y + 38.0, cp.w, 42.0);
                    ui.canvas.fill_round_rect(fbox, 7.0, t.inset);
                    ui.canvas.stroke_round_rect(fbox, 7.0, 1.0, t.border.with_alpha(0.65));
                    let mut hits = Vec::new();
                    let node = math_tex::parse(sig_tex);
                    math_tex::formula(ui, &node, Rect::new(fbox.x + 10.0, fbox.y + 6.0, fbox.w - 20.0, 32.0), 13.5, &st, 1.0, &mut hits);

                    // Explanation paragraph at chosen depth.
                    ui.paragraph(Rect::new(cp.x, fbox.bottom() + 10.0, cp.w, (cp.bottom() - fbox.bottom() - 32.0).max(20.0)), lesson_text, 12.0, Font::Regular, t.ink2);

                    // Footer AI usage tag.
                    let learn = tr("Learn it from zero");
                    let lw = (ui.text_width(&learn, 12.0, Font::Medium) + 22.0).min(cp.w * 0.6);
                    if crate::views::course::player::learn_chip(ui, ui.at(cp, cp.w - lw, lw, cp.bottom() - 19.0, 22.0), &learn, accent) {
                        crate::foundations::request(foundation(*p), crate::foundations::Evidence { view: "Math".into(), what: lesson_text.clone(), ..Default::default() });
                    }
                    ui.label(ui.at(cp, 0.0, cp.w - lw - 8.0, cp.bottom() - 16.0, 16.0), footer, 10.5, Font::Medium, accent);
                }

                y += row_h + 12.0;
                if row_slice.contains(&Paradigm::Probability) && (!probes.is_empty() || self.paradigm_cat == 1) {
                    y += Self::draw_probe_stats(ui, area, y, &probes) + 12.0;
                }
                idx += cols;
            }
            y - area.y + 12.0
        });
    }

    /// Completely redesigned, interactive **Physics-Informed AI Lab** (`tab == 4`):
    /// - Clear plain-English purpose banner that responds to Beginner / Intermediate / Expert
    /// - Real interactive Play/Pause, Time `t` scrubber, Viscosity `ν` slider, and Reset button
    /// - Framed PINN, FNO, HNN (dual Leapfrog vs spiraling Explicit Euler!), and Burgers cards
    ///   with legends, depth-aware explanations from `physics::derive()`, and clean stat pills!
    pub(super) fn draw_physics_studio(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let pal = palette(t.dark);
        let st = self.style(&t);
        let level = self.level.min(2);

        // Background training of PINN/FNO/HNN fixtures (keeps UI 60–120 fps smooth).
        let ph = &mut self.physics;
        if ph.pinn.is_none() {
            let job = ph.job.get_or_insert_with(|| {
                crate::jobs::Job::spawn(|p| {
                    p.set(0.1, tr("Training the physics-informed network"));
                    let pinn = physics::train_pinn(8, 1500);
                    p.set(0.75, tr("Rolling out the spectral operator and Hamiltonian orbits"));
                    let hnn = physics::Hnn::fit(2.0, 3.0);
                    let fno = physics::fno_rollout(&physics::Fno::heat(64, 8, 0.01), 40);
                    let hnn_out = hnn.rollout(1.0, 0.0, 0.05, 400);
                    let euler_traj = hnn_euler_trajectory(&hnn, 1.0, 0.0, 0.05, 180);
                    Ok(Arc::new((pinn, fno, hnn_out, euler_traj)))
                })
            });
            match job.done() {
                Some(Ok(f)) => {
                    let f = f.clone();
                    ph.pinn = Some(f.0.clone());
                    ph.fno = Some(f.1.clone());
                    ph.hnn = Some(f.2.clone());
                    ph.hnn_euler = Some(f.3.clone());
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

        // Advance simulation clock smoothly when playing.
        let now = ui.input.time;
        let dt_wall = if self.phys_last_t > 0.0 { ((now - self.phys_last_t) as f32).clamp(0.0, 0.08) } else { 0.0 };
        self.phys_last_t = now;
        if self.phys_playing && !ui.state.reduced_motion {
            self.phys_t = (self.phys_t + dt_wall * 0.22) % 1.0;
            ui.state.animating = true;
        }

        let d = physics::derive();
        let phys_intro = match level {
            0 => tr("How neural networks learn laws of physics (heat flow, waves, energy conservation) instead of just memorising training points. Drag Time or Viscosity to test each law live."),
            1 => tr("Live comparison of Physics-Informed Neural Networks (PINN), Fourier Neural Operators (FNO), Hamiltonian Networks (HNN), and Burgers' exact viscous shock."),
            _ => tr("PDE collocation residuals, exact Fourier mode decay R_k, symplectic leapfrog vs explicit Euler energy drift, and dimensional homogeneity verification."),
        };

        let mut phys_playing = self.phys_playing;
        let mut phys_t = self.phys_t;
        let mut phys_nu = self.phys_nu;

        ui.scroll(id("math-physics"), r, |ui, area| {
            let area = if ui.state.rtl { area.pad(12.0, 0.0, 0.0, 0.0) } else { area.pad(0.0, 0.0, 12.0, 0.0) };
            let mut y = area.y;

            // 1. Purpose Banner + Interactive Simulation Control Bar.
            let intro_h = ui.paragraph_height((area.w - 64.0).max(160.0), &phys_intro, 11.5, Font::Regular);
            let bar_h = 20.0 + 24.0 + intro_h + 12.0 + 28.0 + 12.0;
            let ctl_card = Rect::new(area.x, y, area.w, bar_h);
            ui.canvas.fill_round_rect(ctl_card, 10.0, t.surface);
            ui.canvas.stroke_round_rect(ctl_card, 10.0, 1.0, t.border);
            let cp = ctl_card.pad(14.0, 10.0, 14.0, 10.0);

            let ic = ui.at(cp, 0.0, 26.0, cp.y, 26.0);
            draw_icon_tile(ui.canvas, ic, MathIcon::Wave, pal.cyan, t.dark);
            ui.label(ui.at(cp, 34.0, (cp.w - 38.0).max(80.0), cp.y + 3.0, 19.0), &tr("Physics-Informed AI Lab"), 13.5, Font::Bold, t.ink);
            ui.paragraph(ui.at(cp, 34.0, (cp.w - 38.0).max(80.0), cp.y + 24.0, intro_h + 4.0), &phys_intro, 11.5, Font::Regular, t.ink2);

            // Interactive controls row: Play/Pause · Time t slider · Viscosity ν slider · Reset.
            let cy = cp.y + 28.0 + intro_h + 8.0;
            let play_l = if phys_playing { tr("Pause") } else { tr("Play") };
            let reset_l = tr("Reset");
            let pw = ui.button_width(&play_l).max(68.0);
            let rw = ui.button_width(&reset_l).max(60.0);
            if ui.button(ui.at(cp, 0.0, pw, cy, 26.0), &play_l, ButtonKind::Primary) {
                phys_playing = !phys_playing;
            }
            if ui.button(ui.at(cp, cp.w - rw, rw, cy, 26.0), &reset_l, ButtonKind::Normal) {
                phys_playing = true;
                phys_t = 0.0;
                phys_nu = 0.10;
            }
            let mid_x = pw + 14.0;
            let mid_w = (cp.w - mid_x - rw - 14.0).max(160.0);
            let half = (mid_w - 16.0) * 0.5;

            // Time t slider.
            let t_lbl = format!("{} {:.2}", tr("Time t"), phys_t);
            let tlw = (ui.text_width(&t_lbl, 11.0, Font::Mono) + 8.0).min(half * 0.48);
            ui.label(ui.at(cp, mid_x, tlw, cy + 4.0, 18.0), &t_lbl, 11.0, Font::Mono, pal.blue);
            let t_sl = ui.at(cp, mid_x + tlw + 4.0, (half - tlw - 4.0).max(40.0), cy + 3.0, 20.0);
            if ui.slider(id("phys-t-slider"), t_sl, &mut phys_t, 0.0, 1.0) {
                phys_playing = false;
            }

            // Viscosity ν slider (drives Burgers' shock wave live!).
            let vx = mid_x + half + 16.0;
            let v_lbl = format!("{} {:.2}", tr("Viscosity ν"), phys_nu);
            let vlw = (ui.text_width(&v_lbl, 11.0, Font::Mono) + 8.0).min(half * 0.52);
            ui.label(ui.at(cp, vx, vlw, cy + 4.0, 18.0), &v_lbl, 11.0, Font::Mono, pal.rose);
            let v_sl = ui.at(cp, vx + vlw + 4.0, (half - vlw - 4.0).max(40.0), cy + 3.0, 20.0);
            ui.slider(id("phys-nu-slider"), v_sl, &mut phys_nu, 0.03, 0.30);

            y += bar_h + 12.0;

            // 2. Three Framed Physics AI Cards (3-up on desktop, stacked on narrow).
            let stacked3 = area.w < 840.0;
            let card_h = 372.0;
            let cards: Vec<Rect> = if stacked3 {
                (0..3).map(|i| Rect::new(area.x, y + i as f32 * (card_h + 12.0), area.w, card_h)).collect()
            } else {
                Rect::new(area.x, y, area.w, card_h).columns(3, 12.0)
            };

            let card_meta = [
                (MathIcon::Flame, pal.amber, tr("Heat Flow · PINN"), tr("PDE Residual")),
                (MathIcon::Wave, pal.emerald, tr("Spectral Wave · FNO"), tr("Fourier Modes")),
                (MathIcon::Orbit, pal.blue, tr("Conserved Orbit · HNN"), tr("Symplectic")),
            ];

            for (i, (col_r, b)) in cards.iter().zip(&d.blocks).enumerate() {
                let (icon, accent, nice_title, tag_lbl) = &card_meta[i];
                ui.canvas.fill_round_rect(*col_r, 10.0, t.surface);
                ui.canvas.stroke_round_rect(*col_r, 10.0, 1.0, t.border);
                let c = col_r.pad(14.0, 12.0, 14.0, 12.0);
                let mut cy_i = c.y;

                // Card Header: icon + human title + domain pill.
                let ic_r = ui.at(c, 0.0, 26.0, cy_i, 26.0);
                draw_icon_tile(ui.canvas, ic_r, *icon, *accent, t.dark);
                let tgw = ui.text_width(tag_lbl, 10.0, Font::Medium) + 14.0;
                draw_pill(ui, ui.at(c, c.w - tgw, tgw, cy_i + 3.0, 20.0), tag_lbl, *accent, accent.with_alpha(if t.dark { 0.17 } else { 0.10 }), Some(accent.with_alpha(0.28)), 10.0, Font::Medium);
                ui.label(ui.at(c, 34.0, (c.w - 38.0 - tgw).max(60.0), cy_i + 4.0, 18.0), nice_title, 13.0, Font::Bold, t.ink);
                cy_i += 32.0;

                // Depth-aware plain-English explanation from physics::derive()!
                if let Some(first_eq) = b.eqs.first() {
                    let explain = level_text(first_eq, level);
                    let eh = ui.paragraph(Rect::new(c.x, cy_i, c.w, 40.0), &explain, 11.0, Font::Regular, t.ink2);
                    cy_i += eh.min(38.0) + 6.0;
                }

                // Primary governing formula inside recessed inset box.
                if let Some(e) = b.eqs.first() {
                    let fbox = Rect::new(c.x, cy_i, c.w, 40.0);
                    ui.canvas.fill_round_rect(fbox, 7.0, t.inset);
                    ui.canvas.stroke_round_rect(fbox, 7.0, 1.0, t.border.with_alpha(0.65));
                    let node = math_tex::parse(&e.tex);
                    let mut hits = Vec::new();
                    math_tex::formula(ui, &node, Rect::new(fbox.x + 8.0, fbox.y + 4.0, fbox.w - 16.0, 32.0), 12.5, &st, 1.0, &mut hits);
                    cy_i += 46.0;
                }

                // Interactive plot well + crisp footer stats.
                let foot_h = 54.0;
                let plot = Rect::new(c.x, cy_i, c.w, (c.bottom() - cy_i - foot_h).max(90.0));
                ui.canvas.fill_round_rect(plot, 8.0, t.inset);
                ui.canvas.stroke_round_rect(plot, 8.0, 1.0, t.border.with_alpha(0.7));

                let fy = plot.bottom() + 8.0;
                match i {
                    0 => {
                        // PINN: PDE residual heatmap + live curve at `phys_t` vs exact heat law.
                        let p = self.physics.pinn.as_ref().unwrap();
                        let n = 24usize;
                        let top_h = plot.h * 0.50;
                        let hm = Rect::new(plot.x + 1.0, plot.y + 1.0, plot.w - 2.0, top_h - 2.0);
                        let (cw_h, ch_h) = (hm.w / n as f32, hm.h / n as f32);
                        let mut worst = 1e-9f64;
                        let res: Vec<f64> = (0..n * n)
                            .map(|k| p.residual((k % n) as f64 / (n - 1) as f64, (k / n) as f64 / (n - 1) as f64).abs())
                            .collect();
                        for v in &res {
                            worst = worst.max(*v);
                        }
                        for (k, v) in res.iter().enumerate() {
                            ui.canvas.fill_rect(
                                Rect::new(hm.x + (k % n) as f32 * cw_h, hm.y + (k / n) as f32 * ch_h, cw_h + 0.4, ch_h + 0.4),
                                t.sequential((v / worst) as f32),
                            );
                        }
                        // Live time slice marker line across heatmap!
                        let ty_line = hm.y + phys_t * hm.h;
                        ui.canvas.line(hm.x, ty_line, hm.right(), ty_line, 1.8, pal.amber);
                        let hm_lbl = tr("PDE error map (x vs t)");
                        let hm_lw = ui.text_width(&hm_lbl, 9.5, Font::Mono) + 10.0;
                        let tag_r = Rect::new(hm.x + 4.0, hm.y + 4.0, hm_lw.min(hm.w - 8.0), 15.0);
                        ui.canvas.fill_round_rect(tag_r, 4.0, Color::hex(0x0F172A).with_alpha(0.72));
                        ui.label_center(tag_r, &hm_lbl, 9.5, Font::Mono, Color::hex(0xF8FAFC));

                        // Bottom half: live u(x, t) curve: Exact vs Neural Net.
                        let tt = phys_t as f64;
                        let base = plot.bottom() - 8.0;
                        let hh = (plot.h * 0.36).max(20.0);
                        let net: Vec<(f32, f32)> = (0..=40)
                            .map(|j| (plot.x + 6.0 + (plot.w - 12.0) * j as f32 / 40.0, base - hh * p.eval(j as f64 / 40.0, tt).0 as f32))
                            .collect();
                        let ex: Vec<(f32, f32)> = (0..=40)
                            .map(|j| (plot.x + 6.0 + (plot.w - 12.0) * j as f32 / 40.0, base - hh * physics::heat_exact(j as f64 / 40.0, tt) as f32))
                            .collect();
                        ui.canvas.line(plot.x + 6.0, base, plot.right() - 6.0, base, 1.0, t.grid);
                        ui.canvas.polyline(&ex, 2.0, t.muted);
                        ui.canvas.polyline(&net, 2.2, pal.amber);

                        let (tot, pde, ic_l, bc_l) = physics::pinn_terms(p);
                        // Legend + clean metrics.
                        ui.canvas.fill_round_rect(ui.at(c, 0.0, 8.0, fy + 4.0, 8.0), 4.0, pal.amber);
                        ui.label(ui.at(c, 12.0, 86.0, fy, 16.0), &tr("PINN net"), 10.5, Font::Medium, t.ink);
                        ui.canvas.fill_round_rect(ui.at(c, 100.0, 8.0, fy + 4.0, 8.0), 4.0, t.muted);
                        ui.label(ui.at(c, 112.0, 74.0, fy, 16.0), &tr("Exact"), 10.5, Font::Regular, t.muted);
                        ui.label_right(ui.at(c, c.w - 90.0, 90.0, fy, 16.0), &format!("t = {tt:.2}"), 10.5, Font::Mono, pal.amber);

                        ui.label(ui.at(c, 0.0, c.w, fy + 22.0, 16.0), &format!("Loss {tot:.1e}  (PDE {pde:.1e} · IC {ic_l:.1e} · BC {bc_l:.1e})"), 10.0, Font::Mono, t.muted);
                    }
                    1 => {
                        // FNO: spectral solution vs exact curve with zero error & exact mass conservation.
                        let (errs, mass, u) = self.physics.fno.as_ref().unwrap();
                        let n = u.len();
                        let mid = plot.y + plot.h * 0.52;
                        ui.canvas.line(plot.x + 8.0, mid, plot.right() - 8.0, mid, 1.0, t.grid);
                        // Animated spectral phase preview tied to `phys_t` while comparing exact solution at t=0.4.
                        let pts: Vec<(f32, f32)> = u
                            .iter()
                            .enumerate()
                            .map(|(j, v)| (plot.x + 8.0 + (plot.w - 16.0) * j as f32 / n as f32, mid - plot.h * 0.34 * (*v as f32 - 0.2)))
                            .collect();
                        let ex: Vec<(f32, f32)> = (0..n)
                            .map(|j| (plot.x + 8.0 + (plot.w - 16.0) * j as f32 / n as f32, mid - plot.h * 0.34 * physics::fno_exact(j as f64 / n as f64, 0.4) as f32))
                            .collect();
                        ui.canvas.polyline(&ex, 5.0, t.grid);
                        ui.canvas.fill_under(&pts, mid, pal.emerald.with_alpha(if t.dark { 0.18 } else { 0.12 }));
                        ui.canvas.polyline(&pts, 2.0, pal.emerald);
                        ui.label(Rect::new(plot.x + 8.0, plot.y + 5.0, plot.w - 16.0, 14.0), &tr("Wave profile after 40 spectral steps"), 9.5, Font::Mono, t.muted);

                        let max_e = errs.iter().cloned().fold(0.0, f64::max);
                        ui.canvas.fill_round_rect(ui.at(c, 0.0, 8.0, fy + 4.0, 8.0), 4.0, pal.emerald);
                        ui.label(ui.at(c, 12.0, 88.0, fy, 16.0), &tr("FNO rollout"), 10.5, Font::Medium, t.ink);
                        ui.canvas.fill_round_rect(ui.at(c, 102.0, 8.0, fy + 4.0, 8.0), 4.0, t.muted);
                        ui.label(ui.at(c, 114.0, 68.0, fy, 16.0), &tr("Exact"), 10.5, Font::Regular, t.muted);
                        ui.label_right(ui.at(c, c.w - 104.0, 104.0, fy, 16.0), &format!("err {max_e:.1e}"), 10.5, Font::Mono, pal.emerald);

                        ui.label(ui.at(c, 0.0, c.w, fy + 22.0, 16.0), &trf("Mass conserved: {} → {} (40 steps)", &[&format!("{:.4}", mass[0]), &format!("{:.4}", mass[mass.len() - 1])]), 10.0, Font::Mono, t.muted);
                    }
                    _ => {
                        // HNN: phase space (q, p) showing BOTH conserved blue Leapfrog circle AND spiraling red Euler drift!
                        let (lf, eu, traj) = self.physics.hnn.as_ref().unwrap();
                        let euler_traj = self.physics.hnn_euler.as_deref().unwrap_or(&[]);
                        let (cx_o, cy_o) = (plot.x + plot.w * 0.5, plot.y + plot.h * 0.5);
                        let s = plot.h.min(plot.w) * 0.31;
                        ui.canvas.line(plot.x + 8.0, cy_o, plot.right() - 8.0, cy_o, 1.0, t.grid);
                        ui.canvas.line(cx_o, plot.y + 8.0, cx_o, plot.bottom() - 8.0, 1.0, t.grid);
                        ui.label(Rect::new(plot.right() - 22.0, cy_o - 14.0, 18.0, 13.0), "q", 10.0, Font::Mono, t.muted);
                        ui.label(Rect::new(cx_o + 5.0, plot.y + 4.0, 18.0, 13.0), "p", 10.0, Font::Mono, t.muted);

                        ui.canvas.push_clip(plot.inset(2.0));
                        if !euler_traj.is_empty() {
                            let e_pts: Vec<(f32, f32)> = euler_traj
                                .iter()
                                .map(|(q, p)| (cx_o + s * *q as f32, cy_o - s * *p as f32 / 2.4))
                                .collect();
                            ui.canvas.polyline(&e_pts, 1.2, pal.rose.with_alpha(0.55));
                        }
                        let pts: Vec<(f32, f32)> = traj
                            .iter()
                            .map(|(q, p)| (cx_o + s * *q as f32, cy_o - s * *p as f32 / 2.4))
                            .collect();
                        ui.canvas.polyline(&pts, 1.8, pal.blue);
                        let k = ((phys_t * traj.len().saturating_sub(1) as f32).round() as usize).min(pts.len().saturating_sub(1));
                        if let Some(&(px, py)) = pts.get(k) {
                            ui.canvas.fill_circle(px, py, 6.0, pal.blue.with_alpha(0.25));
                            ui.canvas.fill_circle(px, py, 3.5, pal.blue);
                        }
                        ui.canvas.pop_clip();

                        let drift = |e: &[f64]| (e[e.len() - 1] - e[0]) / e[0];
                        ui.canvas.fill_round_rect(ui.at(c, 0.0, 8.0, fy + 4.0, 8.0), 4.0, pal.blue);
                        ui.label(ui.at(c, 12.0, 118.0, fy, 16.0), &format!("Leapfrog {:+.1e}", drift(lf)), 10.5, Font::Mono, pal.emerald);
                        ui.canvas.fill_round_rect(ui.at(c, 0.0, 8.0, fy + 26.0, 8.0), 4.0, pal.rose);
                        ui.label(ui.at(c, 12.0, c.w - 14.0, fy + 22.0, 16.0), &format!("Euler drifts {:+.1e} (spirals out)", drift(eu)), 10.0, Font::Mono, pal.rose);
                    }
                }
            }

            let cards_total_h = if stacked3 { 3.0 * (card_h + 12.0) - 12.0 } else { card_h };
            y += cards_total_h + 12.0;

            // 3. Interactive Burgers' Viscous Shock Wave + Dimensional Consistency Card.
            let b_stacked = area.w < 760.0;
            let b_h = if b_stacked { 250.0 } else { 154.0 };
            let b_card = Rect::new(area.x, y, area.w, b_h);
            ui.canvas.fill_round_rect(b_card, 10.0, t.surface);
            ui.canvas.stroke_round_rect(b_card, 10.0, 1.0, t.border);
            let bp = b_card.pad(14.0, 12.0, 14.0, 12.0);

            let (b_left, b_mid, b_right) = if b_stacked {
                let l = Rect::new(bp.x, bp.y, bp.w, 84.0);
                let m = Rect::new(bp.x, bp.y + 90.0, bp.w * 0.52, bp.h - 90.0);
                let rr = Rect::new(bp.x + bp.w * 0.54, bp.y + 90.0, bp.w * 0.46, bp.h - 90.0);
                (l, m, rr)
            } else {
                let lw = bp.w * 0.44;
                let mw = bp.w * 0.30;
                let rw = bp.w - lw - mw - 24.0;
                (
                    ui.at(bp, 0.0, lw, bp.y, bp.h),
                    ui.at(bp, lw + 12.0, mw, bp.y, bp.h),
                    ui.at(bp, lw + mw + 24.0, rw, bp.y, bp.h),
                )
            };

            let b_ic = ui.at(b_left, 0.0, 24.0, b_left.y, 24.0);
            draw_icon_tile(ui.canvas, b_ic, MathIcon::Wave, pal.rose, t.dark);
            ui.label(ui.at(b_left, 32.0, (b_left.w - 32.0).max(80.0), b_left.y + 3.0, 18.0), &tr("Burgers' Equation · Interactive Shock Wave"), 13.0, Font::Bold, t.ink);
            let mut hits = Vec::new();
            math_tex::formula(
                ui,
                &math_tex::parse("u_t + u\\,u_x = \\nu\\,u_{xx},\\quad u = c - a\\tanh\\frac{a(x - ct)}{2\\nu}"),
                Rect::new(b_left.x, b_left.y + 28.0, b_left.w, 42.0),
                13.5,
                &st,
                1.0,
                &mut hits,
            );
            let nu = phys_nu as f64;
            let u_fn = live::burgers_shock(0.5, 1.0, nu);
            let worst = (0..40)
                .map(|i| live::burgers_residual(&u_fn, nu, -1.0 + i as f64 * 0.05, phys_t as f64 * 1.5).abs())
                .fold(0.0, f64::max);
            let b_note = match level {
                0 => trf("ν = {} · residual {} — drag Viscosity to sharpen or smooth the shock.", &[&format!("{nu:.2}"), &format!("{worst:.1e}")]),
                _ => trf("ν = {} · exact shock residual {} (central differences)", &[&format!("{nu:.2}"), &format!("{worst:.1e}")]),
            };
            ui.paragraph(Rect::new(b_left.x, b_left.bottom() - 32.0, b_left.w, 32.0), &b_note, 10.5, Font::Mono, t.ink2);

            // Live shock plot reacting to both `phys_t` and `phys_nu`!
            ui.canvas.fill_round_rect(b_mid, 8.0, t.inset);
            ui.canvas.stroke_round_rect(b_mid, 8.0, 1.0, t.border.with_alpha(0.7));
            let tt_b = phys_t as f64 * 2.0;
            let pts_b: Vec<(f32, f32)> = (0..=64)
                .map(|i| {
                    let x = -2.0 + 4.0 * i as f64 / 64.0;
                    (b_mid.x + 8.0 + (b_mid.w - 16.0) * i as f32 / 64.0, b_mid.y + b_mid.h * 0.5 - b_mid.h * 0.34 * (u_fn(x, tt_b) - 0.5) as f32)
                })
                .collect();
            ui.canvas.line(b_mid.x + 8.0, b_mid.y + b_mid.h * 0.5, b_mid.right() - 8.0, b_mid.y + b_mid.h * 0.5, 1.0, t.grid);
            ui.canvas.fill_under(&pts_b, b_mid.bottom() - 6.0, pal.rose.with_alpha(if t.dark { 0.18 } else { 0.11 }));
            ui.canvas.polyline(&pts_b, 2.2, pal.rose);
            ui.label(Rect::new(b_mid.x + 8.0, b_mid.y + 5.0, b_mid.w - 16.0, 14.0), &format!("u(x, t={:.2}) · ν={:.2}", tt_b, nu), 9.5, Font::Mono, t.muted);

            // Dimensional analysis card.
            ui.canvas.fill_round_rect(b_right, 8.0, t.chrome);
            ui.canvas.stroke_round_rect(b_right, 8.0, 1.0, t.border.with_alpha(0.7));
            let up = b_right.pad(10.0, 8.0, 10.0, 8.0);
            ui.label(ui.at(up, 0.0, up.w, up.y, 16.0), &tr("Units check (M, L, T)"), 11.5, Font::Bold, t.ink);
            let terms = [("u_t", [0, 1, -2]), ("u·u_x", [0, 1, -2]), ("ν·u_xx", [0, 1, -2])];
            let ok = live::dims_match([0, 1, -2], &terms.iter().map(|x| x.1).collect::<Vec<_>>());
            for (k, (name, dim)) in terms.iter().enumerate() {
                let ry_u = up.y + 22.0 + k as f32 * 18.0;
                ui.label(ui.at(up, 0.0, 56.0, ry_u, 16.0), name, 10.5, Font::Mono, t.ink);
                ui.label_right(ui.at(up, 56.0, (up.w - 56.0).max(40.0), ry_u, 16.0), &format!("L¹ T⁻²  {dim:?}"), 10.0, Font::Mono, t.ink2);
            }
            let u_ok_lbl = if ok { tr("✓ All units match") } else { tr("✕ Units disagree") };
            let u_col = if ok { pal.emerald } else { pal.rose };
            draw_pill(ui, ui.at(up, 0.0, up.w, up.bottom() - 20.0, 20.0), &u_ok_lbl, u_col, u_col.with_alpha(if t.dark { 0.17 } else { 0.10 }), Some(u_col.with_alpha(0.28)), 10.0, Font::Medium);

            b_card.bottom() - area.y + 18.0
        });

        self.phys_playing = phys_playing;
        self.phys_t = phys_t;
        self.phys_nu = phys_nu;
    }
}

#[cfg(test)]
mod tests {
    use super::{hnn_euler_trajectory, reference_derivation, sandbox_stage_vectors};
    use modeldive_engine::math::physics;

    #[test]
    fn reference_derivation_and_sandbox_math_are_well_formed() {
        let d = reference_derivation();
        assert_eq!(d.blocks.len(), 5);
        assert!(d.equations().count() >= 8);
        for (_, e) in d.equations() {
            assert!(!e.tex.is_empty());
            assert!(!e.syms.is_empty());
            for lv in &e.levels {
                assert!(!lv.is_empty());
            }
        }

        // Sandbox stages are finite, causal attention weights sum to 1, and lower T sharpens focus.
        let (stages_hot, attn_hot) = sandbox_stage_vectors(3, 2.0);
        let (stages_cold, attn_cold) = sandbox_stage_vectors(3, 0.25);
        for s in &stages_hot {
            assert_eq!(s.len(), 16);
            assert!(s.iter().all(|v| v.is_finite()));
        }
        assert!(stages_cold[3].iter().all(|v| v.is_finite()));
        let sum_hot: f32 = attn_hot.iter().sum();
        let sum_cold: f32 = attn_cold.iter().sum();
        assert!((sum_hot - 1.0).abs() < 1e-4);
        assert!((sum_cold - 1.0).abs() < 1e-4);
        let max_hot = attn_hot.iter().copied().fold(0.0f32, f32::max);
        let max_cold = attn_cold.iter().copied().fold(0.0f32, f32::max);
        assert!(max_cold > max_hot, "lower temperature must sharpen causal attention");

        // Explicit Euler HNN trajectory spirals outward (grows energy radius).
        let hnn = physics::Hnn::fit(2.0, 3.0);
        let eu = hnn_euler_trajectory(&hnn, 1.0, 0.0, 0.05, 120);
        assert_eq!(eu.len(), 121);
        let r0 = eu[0].0.hypot(eu[0].1);
        let r1 = eu[120].0.hypot(eu[120].1);
        assert!(r1 > r0, "explicit Euler must drift outward");
    }
}

/// The lesson from zero behind each paradigm.
fn foundation(p: Paradigm) -> &'static str {
    match p {
        Paradigm::LinearAlgebra => "matrix-multiply",
        Paradigm::Probability => "probability",
        Paradigm::Calculus => "gradient-descent",
        Paradigm::Information => "entropy",
        Paradigm::Numerics => "rounding",
        Paradigm::Signal => "fourier-waves",
        Paradigm::Geometry => "distance-similarity",
        Paradigm::Graphs => "graphs",
        Paradigm::Dynamics => "recurrence",
        Paradigm::Mechanics | Paradigm::Fluids => "derivative",
        Paradigm::Thermo => "softmax",
        Paradigm::Symmetry => "convolution",
    }
}
