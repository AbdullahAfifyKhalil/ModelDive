//! The mathematics of the open model, derived from its own configuration and weights.
//!
//! `derive_model` reads a loaded text model (`model::Model`: dense, mixture-of-experts and
//! Mamba blocks) and writes each block's equations with the real numbers in them: the norm's
//! epsilon, the rotary base and frequencies, the head counts and head width, the activation, the
//! router's top-k. `derive_config` does the same from a `config.json` and the tensor table for the
//! families whose runners live elsewhere (ViT, CNN, audio front-ends, diffusion schedules, SSMs).
//! `step` walks one block on a real input with its own arithmetic and checks every stage against
//! the engine's trace; `whole` holds the whole-model maths (FLOPs, memory, parameters, spectra,
//! sensitivity, information measures, optimiser updates); `physics` the physics-informed
//! fixtures; `export` writes LaTeX, Markdown and Jupyter notebooks.
//!
//! Formulas are kept in a small LaTeX subset that the studio typesets itself. A symbol linked
//! to a tensor is written `\sym{id}{tex}`; exports drop the wrapper.

pub mod blocks;
pub mod export;
pub mod gif;
pub mod layers;
pub mod live;
pub mod physics;
pub mod step;
pub mod step_mix;
pub mod token;
pub mod whole;

use modeldive_core::{Json, TensorInfo};

use crate::model::{FeedForward, Model, Routing};
use crate::ops::{Activation, Norm, NormKind, RopeStyle};

/// A field of mathematics a formula leans on; each has a lesson in the Math view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Paradigm {
    LinearAlgebra,
    Probability,
    Calculus,
    Information,
    Numerics,
    Signal,
    Geometry,
    Graphs,
    Dynamics,
    Mechanics,
    Fluids,
    Thermo,
    Symmetry,
}

impl Paradigm {
    pub const ALL: [Paradigm; 13] = [
        Paradigm::LinearAlgebra,
        Paradigm::Probability,
        Paradigm::Calculus,
        Paradigm::Information,
        Paradigm::Numerics,
        Paradigm::Signal,
        Paradigm::Geometry,
        Paradigm::Graphs,
        Paradigm::Dynamics,
        Paradigm::Mechanics,
        Paradigm::Fluids,
        Paradigm::Thermo,
        Paradigm::Symmetry,
    ];
    pub fn id(self) -> &'static str {
        match self {
            Paradigm::LinearAlgebra => "linear-algebra",
            Paradigm::Probability => "probability",
            Paradigm::Calculus => "calculus",
            Paradigm::Information => "information",
            Paradigm::Numerics => "numerics",
            Paradigm::Signal => "signal",
            Paradigm::Geometry => "geometry",
            Paradigm::Graphs => "graphs",
            Paradigm::Dynamics => "dynamics",
            Paradigm::Mechanics => "mechanics",
            Paradigm::Fluids => "fluids",
            Paradigm::Thermo => "thermo",
            Paradigm::Symmetry => "symmetry",
        }
    }
    pub fn from_id(s: &str) -> Option<Paradigm> {
        Paradigm::ALL.into_iter().find(|p| p.id() == s)
    }
}

/// One symbol of a formula and what it stands for in this model.
#[derive(Debug, Clone)]
pub struct Sym {
    pub id: String,
    pub tex: String,
    /// The tensor in the file, when the symbol is a weight.
    pub tensor: Option<String>,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub meaning: String,
    pub paradigm: Paradigm,
}

/// One equation with its symbols, its source paper and three depths of explanation.
#[derive(Debug, Clone)]
pub struct Eq {
    pub id: String,
    pub title: String,
    pub tex: String,
    pub syms: Vec<Sym>,
    pub paradigm: Paradigm,
    /// (title, url) of the paper the formula comes from.
    pub paper: (String, String),
    /// Beginner, intermediate, expert (English, values filled in).
    pub levels: [String; 3],
    /// The same as translatable templates (`{}` slots) and their values, for `trf`-style lookup.
    pub level_tpl: [(String, Vec<String>); 3],
    /// Where the engine computes it (read-only reference: file and function).
    pub code: String,
}

#[derive(Debug, Clone)]
pub struct Block {
    /// The layer index, or `None` for the parts around the stack (embedding, head, schedule).
    pub index: Option<usize>,
    pub title: String,
    pub eqs: Vec<Eq>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    TextLlm,
    Moe,
    Ssm,
    Vit,
    Cnn,
    Audio,
    Diffusion,
    Physics,
    Other,
}

impl Family {
    pub fn id(self) -> &'static str {
        match self {
            Family::TextLlm => "text-llm",
            Family::Moe => "moe",
            Family::Ssm => "ssm",
            Family::Vit => "vit",
            Family::Cnn => "cnn",
            Family::Audio => "audio",
            Family::Diffusion => "diffusion",
            Family::Physics => "physics",
            Family::Other => "other",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Derivation {
    pub family: Family,
    pub title: String,
    /// The numbers the formulas use, by name ("d_model" → "1536").
    pub facts: Vec<(String, String)>,
    pub blocks: Vec<Block>,
}

impl Derivation {
    pub fn equations(&self) -> impl Iterator<Item = (&Block, &Eq)> {
        self.blocks.iter().flat_map(|b| b.eqs.iter().map(move |e| (b, e)))
    }
    pub fn fact(&self, k: &str) -> Option<&str> {
        self.facts.iter().find(|(a, _)| a == k).map(|(_, v)| v.as_str())
    }
    pub fn to_json(&self) -> Json {
        let mut o = Json::object();
        o.insert("family", self.family.id());
        o.insert("title", self.title.as_str());
        let mut facts = Json::object();
        for (k, v) in &self.facts {
            facts.insert(k.as_str(), v.as_str());
        }
        o.insert("facts", facts);
        let blocks: Vec<Json> = self
            .blocks
            .iter()
            .map(|b| {
                let mut j = Json::object();
                j.insert("layer", b.index);
                j.insert("title", b.title.as_str());
                j.insert("equations", b.eqs.iter().map(eq_json).collect::<Vec<Json>>());
                j
            })
            .collect();
        o.insert("blocks", blocks);
        o
    }
}

pub fn eq_json(e: &Eq) -> Json {
    let mut j = Json::object();
    j.insert("id", e.id.as_str());
    j.insert("title", e.title.as_str());
    j.insert("latex", export::plain_tex(&e.tex));
    j.insert("paradigm", e.paradigm.id());
    j.insert("paper", e.paper.0.as_str());
    j.insert("paper_url", e.paper.1.as_str());
    j.insert("code", e.code.as_str());
    j.insert("beginner", e.levels[0].as_str());
    j.insert("intermediate", e.levels[1].as_str());
    j.insert("expert", e.levels[2].as_str());
    let syms: Vec<Json> = e
        .syms
        .iter()
        .map(|s| {
            let mut o = Json::object();
            o.insert("id", s.id.as_str());
            o.insert("latex", s.tex.as_str());
            o.insert("tensor", s.tensor.clone());
            o.insert("shape", s.shape.clone());
            o.insert("dtype", s.dtype.as_str());
            o.insert("meaning", s.meaning.as_str());
            o
        })
        .collect();
    j.insert("symbols", syms);
    j
}

/// A short float for formulas: 1e-06, 1000000, 0.125.
pub fn num(v: f64) -> String {
    if v == 0.0 {
        return "0".into();
    }
    if v.fract() == 0.0 && v.abs() < 1e7 {
        return format!("{}", v as i64);
    }
    if v.abs() < 1e-3 || v.abs() >= 1e7 {
        let s = format!("{v:.3e}");
        let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
        let m = m.trim_end_matches('0').trim_end_matches('.');
        return format!("{m}\\times 10^{{{}}}", e.trim_start_matches('+'));
    }
    let s = format!("{v:.5}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// One explanation as a template with `{}` slots and the values that fill them.
#[derive(Debug, Clone, Default)]
pub struct Lv {
    pub tpl: String,
    pub args: Vec<String>,
}

impl Lv {
    pub fn new(tpl: &str, args: Vec<String>) -> Lv {
        Lv { tpl: tpl.into(), args }
    }
    /// The English text: slots filled in order (other braces are literal).
    pub fn text(&self) -> String {
        fill(&self.tpl, &self.args)
    }
}

impl From<String> for Lv {
    fn from(s: String) -> Lv {
        Lv { tpl: s, args: Vec::new() }
    }
}

impl From<&str> for Lv {
    fn from(s: &str) -> Lv {
        Lv { tpl: s.into(), args: Vec::new() }
    }
}

/// Fill `{}` (in order) and `{1}`, `{2}`… (by number) with `args`; any other brace is literal.
pub fn fill(tpl: &str, args: &[String]) -> String {
    if args.is_empty() {
        return tpl.to_string();
    }
    let mut out = String::with_capacity(tpl.len() + 16);
    let (mut next, mut rest) = (0, tpl);
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let close = after.find('}').filter(|&c| c == 0 || after[..c].bytes().all(|b| b.is_ascii_digit()));
        let Some(close) = close else {
            out.push('{');
            rest = after;
            continue;
        };
        let index = if close == 0 {
            next += 1;
            next - 1
        } else {
            after[..close].parse::<usize>().unwrap_or(0).saturating_sub(1)
        };
        match args.get(index) {
            Some(v) => out.push_str(v),
            None => out.push_str(&rest[open..open + close + 2]),
        }
        rest = &after[close + 1..];
    }
    out.push_str(rest);
    out
}

macro_rules! lv {
    ($fmt:literal $(, $a:expr)* $(,)?) => {
        $crate::math::Lv::new($fmt, vec![$(format!("{}", $a)),*])
    };
}

pub(crate) struct EqB(Eq);

impl EqB {
    pub(crate) fn new(id: &str, title: &str, tex: String, p: Paradigm) -> EqB {
        EqB(Eq { id: id.into(), title: title.into(), tex, syms: Vec::new(), paradigm: p, paper: (String::new(), String::new()), levels: Default::default(), level_tpl: Default::default(), code: String::new() })
    }
    pub(crate) fn sym(mut self, id: &str, tex: &str, tensor: Option<(&str, &[usize], &str)>, meaning: &str, p: Paradigm) -> EqB {
        let (tensor, shape, dtype) = match tensor {
            Some((n, s, d)) => (Some(n.to_string()), s.to_vec(), d.to_string()),
            None => (None, Vec::new(), String::new()),
        };
        self.0.syms.push(Sym { id: id.into(), tex: tex.into(), tensor, shape, dtype, meaning: meaning.into(), paradigm: p });
        self
    }
    pub(crate) fn shape(mut self, id: &str, shape: &[usize]) -> EqB {
        if let Some(s) = self.0.syms.iter_mut().find(|s| s.id == id) {
            s.shape = shape.to_vec();
        }
        self
    }
    pub(crate) fn paper(mut self, t: &str, u: &str) -> EqB {
        self.0.paper = (t.into(), u.into());
        self
    }
    pub(crate) fn levels(mut self, b: Lv, i: Lv, e: Lv) -> EqB {
        self.0.levels = [b.text(), i.text(), e.text()];
        self.0.level_tpl = [(b.tpl, b.args), (i.tpl, i.args), (e.tpl, e.args)];
        self
    }
    pub(crate) fn code(mut self, c: &str) -> EqB {
        self.0.code = c.into();
        self
    }
    pub(crate) fn done(self) -> Eq {
        self.0
    }
}

fn tag(l: &crate::linear::Linear) -> String {
    l.tag.as_deref().unwrap_or("").to_string()
}

fn lin<'a>(l: &'a crate::linear::Linear, dtypes: &dyn Fn(&str) -> String) -> (String, [usize; 2], String) {
    let n = tag(l);
    let d = dtypes(&n);
    (n, [l.rows, l.cols], d)
}

/// The norm's equation with its real epsilon and kind.
pub fn norm_eq(id: &str, n: &Norm, width: usize, weight: &str, dtype: &str) -> Eq {
    let eps = num(n.eps as f64);
    let scale = if n.offset { "(1+\\sym{g}{\\gamma})" } else { "\\sym{g}{\\gamma}" };
    let (tex, title, paper) = match n.kind {
        NormKind::Rms => (
            format!("\\sym{{y}}{{y}} = \\frac{{\\sym{{x}}{{x}}}}{{\\sqrt{{\\frac{{1}}{{{width}}}\\sum_{{i=1}}^{{{width}}} x_i^2 + {eps}}}}} \\odot {scale}"),
            "RMSNorm",
            ("Zhang & Sennrich 2019, Root Mean Square Layer Normalization", "https://arxiv.org/abs/1910.07467"),
        ),
        NormKind::Layer => (
            format!("\\sym{{y}}{{y}} = \\frac{{\\sym{{x}}{{x}} - \\mu}}{{\\sqrt{{\\sigma^2 + {eps}}}}} \\odot {scale} + \\sym{{b}}{{\\beta}}"),
            "LayerNorm",
            ("Ba, Kiros & Hinton 2016, Layer Normalization", "https://arxiv.org/abs/1607.06450"),
        ),
    };
    let what = if n.kind == NormKind::Rms { "root-mean-square" } else { "mean and standard deviation" };
    let mut b = EqB::new(id, title, tex, Paradigm::LinearAlgebra)
        .sym("x", "x", None, "the residual stream entering the norm, one row per token", Paradigm::LinearAlgebra)
        .shape("x", &[width])
        .sym("y", "y", None, "the normalised row", Paradigm::LinearAlgebra)
        .shape("y", &[width])
        .paper(paper.0, paper.1)
        .levels(
            lv!("Each token's vector is rescaled so its size is about 1, then each of its {} numbers is multiplied by a learned gain. This keeps the numbers from growing layer after layer.", width),
            lv!("The {} of the {} values is computed per token; {} keeps the division safe when the vector is near zero. The gain \u{3b3} (and bias \u{3b2} for LayerNorm) restores a learned scale per channel{}.", what, width, n.eps, if n.offset { "; this model stores \u{3b3} as an offset from 1" } else { "" }),
            "The map is scale-invariant in x (up to eps), so its Jacobian is (g/rms)(I − x̂x̂ᵀ/d): it projects out the radial direction. Gradients through it are orthogonal to x, which is why pre-norm stacks train stably.".into(),
        )
        .code("crates/engine/src/ops.rs Norm::apply");
    if !weight.is_empty() {
        b = b.sym("g", "\\gamma", Some((weight, &[width], dtype)), "the learned per-channel gain", Paradigm::LinearAlgebra);
    }
    if n.kind == NormKind::Layer {
        b = b.sym("b", "\\beta", None, "the learned per-channel bias", Paradigm::LinearAlgebra);
    }
    b.done()
}

fn act_tex(a: Activation) -> (&'static str, &'static str) {
    match a {
        Activation::Silu => ("\\operatorname{SiLU}(z) = \\frac{z}{1+e^{-z}}", "SiLU"),
        Activation::GeluTanh => ("\\operatorname{GELU}(z) \\approx \\frac{z}{2}\\left(1+\\tanh\\left(\\sqrt{\\frac{2}{\\pi}}(z+0.044715z^3)\\right)\\right)", "GELU (tanh)"),
        Activation::Gelu => ("\\operatorname{GELU}(z) = z\\,\\Phi(z)", "GELU"),
        #[allow(unreachable_patterns)]
        _ => ("\\phi(z)", "activation"),
    }
}

/// The base a rotary embedding was built with, read back from its frequencies.
pub fn rope_base(inv: &[f64], dims: usize) -> f64 {
    if inv.len() < 2 || dims < 4 {
        return 0.0;
    }
    // inv[i] = base^(−2i/dims) ⇒ base = inv[1]^(−dims/2).
    inv[1].powf(-(dims as f64) / 2.0)
}

/// Derive every block's equations from a loaded text model. `dtypes` names the storage type of a
/// tensor ("bfloat16", "Q4_K"…), from the file's tensor table.
pub fn derive_model(m: &Model, dtypes: &dyn Fn(&str) -> String) -> Derivation {
    let d = m.hidden;
    let mut facts: Vec<(String, String)> = vec![("d_model".into(), d.to_string()), ("layers".into(), m.blocks.len().to_string()), ("vocab".into(), m.vocab.to_string())];
    let mut family = Family::TextLlm;
    let mut blocks = Vec::new();
    // Embedding.
    let (en, es, ed) = lin(&m.embed, dtypes);
    let mut eqs = vec![EqB::new("embed", "Token embedding", format!("\\sym{{h0}}{{h^{{(0)}}_t}} = {}\\sym{{E}}{{E}}_{{\\sym{{tok}}{{x_t}}}}", if m.embed_scale != 1.0 { format!("{}\\,", num(m.embed_scale as f64)) } else { String::new() }), Paradigm::LinearAlgebra)
        .sym("E", "E", Some((&en, &es, &ed)), "the embedding table: one row per token id", Paradigm::Geometry)
        .sym("tok", "x_t", None, "the id of token t", Paradigm::LinearAlgebra)
        .sym("h0", "h^{(0)}_t", None, "the residual stream entering layer 0", Paradigm::Geometry)
        .shape("h0", &[d])
        .paper("Mikolov et al. 2013, Distributed representations", "https://arxiv.org/abs/1310.4546")
        .levels(lv!("Each token id picks one row of a {}×{} table: the token's starting vector.", es[0], es[1]), "A lookup is a matmul with a one-hot vector: h = Eᵀ e_x. Similar tokens end up with nearby rows (cosine similarity).".into(), lv!("The rows span a {}-dimensional space shared by every layer (the residual stream); tied embeddings reuse E as the unembedding, so logits are inner products with these rows.{}", d, if m.embed_scale != 1.0 { " The scale √d keeps the embedding's norm comparable to the layers' writes." } else { "" }))
        .code("crates/engine/src/model.rs Model::forward (embedding)")
        .done()];
    if let Some(n) = &m.embed_norm {
        eqs.push(norm_eq("embed_norm", n, d, "", ""));
    }
    blocks.push(Block { index: None, title: "Embedding".into(), eqs });
    for (li, b) in m.blocks.iter().enumerate() {
        let mut eqs = Vec::new();
        if let Some(n) = &b.attn_norm {
            eqs.push(norm_eq("attn_norm", n, d, "", ""));
        }
        let a = &b.attention;
        if let Some(mb) = &b.mamba {
            family = Family::Ssm;
            let (inn, ins, ind) = lin(&mb.in_proj, dtypes);
            let (e, n, r) = (mb.inner, mb.state, mb.dt_rank);
            eqs.push(EqB::new("ssm_in", "Input projection and causal convolution", format!("[\\sym{{u}}{{u}};\\, z] = \\sym{{Win}}{{W_{{in}}}} x,\\quad u_t \\leftarrow \\operatorname{{SiLU}}\\left(\\sum_{{k=0}}^{{{}}} w_{{k}} \\odot u_{{t-k}} + b\\right)", mb.kernel - 1), Paradigm::Signal)
                .sym("Win", "W_{in}", Some((&inn, &ins, &ind)), "projects to the inner width twice: the stream u and the gate z", Paradigm::LinearAlgebra)
                .sym("u", "u", None, "the convolved input", Paradigm::Signal).shape("u", &[e])
                .paper("Gu & Dao 2023, Mamba", "https://arxiv.org/abs/2312.00752")
                .levels(lv!("The token is widened to {} channels and mixed with the previous {} tokens by a short filter.", e, mb.kernel - 1), lv!("A depthwise causal convolution of width {} gives each channel a little local context before the scan.", mb.kernel), "The convolution is a finite impulse response filter per channel; it supplies the local shift that the diagonal recurrence cannot.".into())
                .code("crates/engine/src/model.rs Mamba::forward").done());
            let (xn, xs, xd) = lin(&mb.x_proj, dtypes);
            eqs.push(EqB::new("ssm_scan", "Selective state-space scan", "\\Delta_t = \\operatorname{softplus}(W_{\\Delta} \\sym{xp}{W_x} u_t),\\quad \\sym{h}{h_t} = e^{\\Delta_t \\sym{A}{A}} \\odot h_{t-1} + \\Delta_t B_t u_t,\\quad y_t = C_t^{\\top} h_t + \\sym{D}{D} \\odot u_t".to_string(), Paradigm::Dynamics)
                .sym("A", "A", Some(("A_log", &[e, n], "float32")), "the (negative) decay rates, −exp(A_log), one per channel and state", Paradigm::Dynamics)
                .sym("xp", "W_x", Some((&xn, &xs, &xd)), &format!("gives Δ's {r}-rank input and B, C ({n} each) from the token"), Paradigm::LinearAlgebra)
                .sym("h", "h_t", None, "the recurrent state", Paradigm::Dynamics).shape("h", &[e, n])
                .sym("D", "D", None, "the skip connection per channel", Paradigm::LinearAlgebra)
                .paper("Gu & Dao 2023, Mamba: Linear-Time Sequence Modeling with Selective State Spaces", "https://arxiv.org/abs/2312.00752")
                .levels(lv!("Each of {} channels keeps {} numbers of memory. Every token decides how much to forget (Δ) and what to write (B), and reads the memory out through C.", e, n), "It is a discretised linear ODE ḣ = A h + B u (zero-order hold): e^{ΔA} is the exact decay over a step of length Δ. Because Δ, B, C depend on the input, the model selects what to remember.".into(), "A is diagonal and negative, so |e^{ΔA}| < 1: the recurrence is stable and its gradient decays geometrically. The scan is associative, which allows a parallel prefix computation during training.".into())
                .code("crates/engine/src/model.rs Mamba::forward").done());
            facts.push((format!("L{li}.ssm"), format!("inner {e}, state {n}, dt rank {r}, kernel {}", mb.kernel)));
        } else if b.recur.is_some() || b.conv.is_some() || b.delta.is_some() {
            family = Family::Ssm;
            eqs.push(EqB::new("recur", "Recurrent token mixer", "h_t = \\operatorname{decay}_t \\odot h_{t-1} + k_t^{\\top} v_t,\\quad y_t = r_t \\, h_t".into(), Paradigm::Dynamics).paper("Peng et al. 2023, RWKV / Dao & Gu 2024, Mamba-2", "https://arxiv.org/abs/2405.21060").levels("A memory that is decayed and written once per token.".into(), "A linear recurrence with input-dependent decay; the general form shared by RWKV, Mamba-2 and DeltaNet.".into(), "The exact per-variant equations are not derived yet for this mixer (shown in its general form).".into()).code("crates/engine/src/recur.rs").done());
        } else {
            let (nh, nk, hd) = (a.heads, a.kv_heads, a.head_dim);
            let kind = if nk == nh { "MHA" } else if nk == 1 { "MQA" } else { "GQA" };
            let (qn, qs, qd) = lin(&a.q, dtypes);
            let (kn, ks, kd) = lin(&a.k, dtypes);
            let (vn, vs, vd) = lin(&a.v, dtypes);
            let (on, os, od) = lin(&a.o, dtypes);
            eqs.push(EqB::new("qkv", "Query, key and value projections", format!("\\sym{{q}}{{q}} = \\sym{{Wq}}{{W_Q}}\\, x{},\\quad \\sym{{k}}{{k}} = \\sym{{Wk}}{{W_K}}\\, x{},\\quad \\sym{{v}}{{v}} = \\sym{{Wv}}{{W_V}}\\, x{}", if a.q.bias.is_some() { " + b_Q" } else { "" }, if a.k.bias.is_some() { " + b_K" } else { "" }, if a.v.bias.is_some() { " + b_V" } else { "" }), Paradigm::LinearAlgebra)
                .sym("Wq", "W_Q", Some((&qn, &qs, &qd)), &format!("{nh} query heads of width {hd}"), Paradigm::LinearAlgebra)
                .sym("Wk", "W_K", Some((&kn, &ks, &kd)), &format!("{nk} key heads of width {hd}"), Paradigm::LinearAlgebra)
                .sym("Wv", "W_V", Some((&vn, &vs, &vd)), &format!("{nk} value heads of width {}", a.v_dim), Paradigm::LinearAlgebra)
                .sym("q", "q", None, "queries", Paradigm::Geometry).shape("q", &[nh, hd])
                .sym("k", "k", None, "keys", Paradigm::Geometry).shape("k", &[nk, hd])
                .sym("v", "v", None, "values", Paradigm::Geometry).shape("v", &[nk, a.v_dim])
                .paper("Vaswani et al. 2017, Attention Is All You Need", "https://arxiv.org/abs/1706.03762")
                .levels(lv!("Three learned matrices turn the token into a question (query), a label (key) and a message (value). There are {} question heads and {} label heads.", nh, nk), lv!("{}: {} query heads share {} key/value heads ({} queries per key head), so the KV cache is {}× smaller than full multi-head attention.", kind, nh, nk, nh / nk.max(1), nh / nk.max(1)), lv!("Each W is a linear map ℝ^{} → ℝ^(heads·{}); per head it projects the stream onto a {}-dimensional subspace. W_Q W_Kᵀ per head is a rank-≤{} bilinear form on the residual stream.", d, hd, hd, hd))
                .code("crates/engine/src/model.rs Attention::forward").done());
            if let Some(qn) = &a.q_norm {
                eqs.push(norm_eq("qk_norm", qn, if a.qk_norm_per_head { hd } else { nh * hd }, "", ""));
            }
            if let Some(rope) = &a.rope {
                let base = rope_base(&rope.inv_freq, rope.dims);
                let style = if rope.style == RopeStyle::Half { "(i, i+d/2)" } else { "(2i, 2i+1)" };
                facts.push(("rope_base".into(), num(base)));
                eqs.push(EqB::new("rope", "Rotary position embedding", format!("\\begin{{pmatrix}} q'_{{a}} \\\\ q'_{{b}} \\end{{pmatrix}} = \\begin{{pmatrix}} \\cos m\\theta_i & -\\sin m\\theta_i \\\\ \\sin m\\theta_i & \\cos m\\theta_i \\end{{pmatrix}} \\begin{{pmatrix}} q_a \\\\ q_b \\end{{pmatrix}},\\quad \\sym{{theta}}{{\\theta_i}} = {}^{{-2i/{}}}", num(base), rope.dims), Paradigm::Signal)
                    .sym("theta", "\\theta_i", None, &format!("{} rotation frequencies, from 1 down to {}", rope.dims / 2, num(rope.inv_freq.last().copied().unwrap_or(0.0))), Paradigm::Signal).shape("theta", &[rope.dims / 2])
                    .paper("Su et al. 2021, RoFormer: Rotary Position Embedding", "https://arxiv.org/abs/2104.09864")
                    .levels(lv!("Position m turns each pair of numbers in q and k by an angle m·θ. {} pairs turn at different speeds, like the hands of many clocks.", rope.dims / 2), lv!("Pairs {}; base {}. Because rotations compose, q'·k' depends only on the distance m − n, so attention sees relative positions.", style, num(base)), lv!("Rᵀ_m R_n = R_(n−m): the score is a sum of cosines of (n−m)θ_i weighted by the pairs' complex products — a Fourier series in the offset. High frequencies resolve nearby tokens, low ones (down to {}) carry long range.{}", num(rope.inv_freq.last().copied().unwrap_or(0.0)), if rope.scaling != 1.0 { format!(" cos and sin are scaled by {}.", num(rope.scaling as f64)) } else { String::new() }))
                    .code("crates/engine/src/ops.rs Rope::apply").done());
            }
            let scale = num(a.scale as f64);
            eqs.push(EqB::new("attn", "Scaled dot-product attention", format!("\\sym{{A}}{{A}}_{{h}} = \\operatorname{{softmax}}\\left(\\sym{{qk}}{{q_h k_{{g(h)}}^{{\\top}}}} \\cdot {scale}{}{} \\right),\\quad o_h = A_h\\, \\sym{{v}}{{v_{{g(h)}}}}", if a.window.is_some() { " + M_{\\text{window}}" } else { " + M_{\\text{causal}}" }, if a.softcap.is_some() { ",\\ \\text{softcap}" } else { "" }), Paradigm::Probability)
                .sym("A", "A", None, "attention weights: each row sums to 1", Paradigm::Probability).shape("A", &[nh])
                .sym("qk", "qk^{\\top}", None, &format!("similarity of query and key, scaled by {scale} (1/√{hd})"), Paradigm::Geometry)
                .sym("v", "v", None, "values mixed by the weights", Paradigm::LinearAlgebra)
                .paper("Vaswani et al. 2017, Attention Is All You Need", "https://arxiv.org/abs/1706.03762")
                .levels("Each token compares its question with every earlier token's label, turns the scores into percentages, and takes that blend of their messages.".into(), lv!("Scores are divided by √{} so their variance stays near 1; softmax turns them into a probability distribution over earlier positions (the causal mask sets later ones to −∞). g(h) = ⌊h/{}⌋ picks the shared key head.", hd, nh / nk.max(1)), "softmax(qKᵀ/√d) is a normalised exponential kernel: attention is Nadaraya–Watson kernel regression of values on keys. The softmax Jacobian diag(p) − ppᵀ shows why saturated heads pass little gradient.".into())
                .code("crates/engine/src/model.rs Attention::forward").done());
            eqs.push(EqB::new("o", "Output projection and residual", format!("\\sym{{h}}{{h}} \\leftarrow h + {}\\sym{{Wo}}{{W_O}} [o_1; \\dots; o_{{{nh}}}]", if m.residual_scale != 1.0 { format!("{}\\,", num(m.residual_scale as f64)) } else { String::new() }), Paradigm::LinearAlgebra)
                .sym("Wo", "W_O", Some((&on, &os, &od)), "writes the heads back into the residual stream", Paradigm::LinearAlgebra)
                .sym("h", "h", None, "the residual stream", Paradigm::Geometry).shape("h", &[d])
                .paper("He et al. 2015, Deep Residual Learning", "https://arxiv.org/abs/1512.03385")
                .levels("The heads' results are joined and added onto the token's running vector.".into(), "The residual add keeps the identity path: each layer only writes a change into a shared stream.".into(), "W_O = Σ_h W_O^h: the layer's write is a sum of per-head rank-≤head_dim updates; the Jacobian of the block is I + (small), which keeps deep stacks well conditioned.".into())
                .code("crates/engine/src/model.rs Model::forward").done());
            facts.push((format!("L{li}.attention"), format!("{kind} {nh}/{nk} heads × {hd}")));
        }
        if let Some(n) = &b.ff_norm {
            eqs.push(norm_eq("ff_norm", n, d, "", ""));
        }
        let (at, an) = act_tex(m.activation);
        let mlp = |id: &str, ex: &crate::model::Expert| -> Eq {
            let (un, us, ud) = lin(&ex.up, dtypes);
            let (dn, ds, dd) = lin(&ex.down, dtypes);
            let f = ex.up.rows;
            match &ex.gate {
                Some(g) => {
                    let (gn, gs, gd) = lin(g, dtypes);
                    EqB::new(id, &format!("Gated feed-forward ({an} GLU)"), format!("\\sym{{y}}{{y}} = \\sym{{Wd}}{{W_{{down}}}}\\left(\\phi(\\sym{{Wg}}{{W_{{gate}}}}\\,x) \\odot \\sym{{Wu}}{{W_{{up}}}}\\,x\\right),\\quad {at}"), Paradigm::LinearAlgebra)
                        .sym("Wg", "W_{gate}", Some((&gn, &gs, &gd)), &format!("widens to {f}"), Paradigm::LinearAlgebra)
                        .sym("Wu", "W_{up}", Some((&un, &us, &ud)), &format!("widens to {f}"), Paradigm::LinearAlgebra)
                        .sym("Wd", "W_{down}", Some((&dn, &ds, &dd)), &format!("narrows back to {}", ex.down.rows), Paradigm::LinearAlgebra)
                        .sym("y", "y", None, "the block's write", Paradigm::LinearAlgebra).shape("y", &[ex.down.rows])
                        .paper("Shazeer 2020, GLU Variants Improve Transformer", "https://arxiv.org/abs/2002.05202")
                        .levels(lv!("The vector is widened to {} numbers twice; one copy decides (through {}) how much of the other to let through; then it is narrowed back.", f, an), lv!("A gated linear unit: φ(W_g x) is a soft, input-dependent mask on W_u x. Each of the {} hidden units is a key–value memory: its gate/up rows read, its down column writes.", f), "The block is a sum of f rank-one maps weighted by data-dependent scalars: y = Σ_j φ(g_j·x)(u_j·x) d_j. Its Jacobian is W_d diag(φ(g)) W_u + W_d diag(φ'(g)⊙u) W_g.".into())
                        .code("crates/engine/src/model.rs Expert::forward").done()
                }
                None => EqB::new(id, &format!("Feed-forward ({an})"), format!("\\sym{{y}}{{y}} = \\sym{{Wd}}{{W_{{2}}}}\\,\\phi(\\sym{{Wu}}{{W_{{1}}}}x + b_1) + b_2,\\quad {at}"), Paradigm::LinearAlgebra)
                    .sym("Wu", "W_1", Some((&un, &us, &ud)), &format!("widens to {f}"), Paradigm::LinearAlgebra)
                    .sym("Wd", "W_2", Some((&dn, &ds, &dd)), "narrows back", Paradigm::LinearAlgebra)
                    .sym("y", "y", None, "the block's write", Paradigm::LinearAlgebra)
                    .paper("Vaswani et al. 2017", "https://arxiv.org/abs/1706.03762")
                    .levels(lv!("Widen to {}, bend with {}, narrow back.", f, an), "A two-layer perceptron applied to each token on its own.".into(), "A universal approximator per position; its kinks (or smooth bends) are where the model's piecewise-linear regions change.".into())
                    .code("crates/engine/src/model.rs Expert::forward").done(),
            }
        };
        match &b.feed_forward {
            FeedForward::Dense(ex) => eqs.push(mlp("mlp", ex)),
            FeedForward::Moe(moe) => {
                family = Family::Moe;
                let (rn, rs, rd) = lin(&moe.router, dtypes);
                let n = moe.experts.len();
                let k = moe.top_k;
                let rule = match moe.routing {
                    Routing::SoftmaxTopK { renormalize } => format!("p = \\operatorname{{softmax}}(\\sym{{Wr}}{{W_r}} x),\\quad \\mathcal{{T}} = \\operatorname{{top}}_{{{k}}}(p){}", if renormalize { ",\\quad w_e = \\frac{p_e}{\\sum_{j \\in \\mathcal{T}} p_j}" } else { ",\\quad w_e = p_e" }),
                    Routing::GroupSoftmax { groups, groups_kept, scale, .. } => format!("p = \\operatorname{{softmax}}(\\sym{{Wr}}{{W_r}} x),\\quad \\mathcal{{T}} = \\operatorname{{top}}_{{{k}}}(p)\\ \\text{{in {groups_kept} of {groups} groups}},\\quad w_e = {}\\,p_e", num(scale as f64)),
                    Routing::TopKSoftmax => format!("\\mathcal{{T}} = \\operatorname{{top}}_{{{k}}}(\\sym{{Wr}}{{W_r}} x),\\quad w = \\operatorname{{softmax}}_{{\\mathcal{{T}}}}(W_r x)"),
                    Routing::Sigmoid { groups, groups_kept, scale, .. } => format!("s = \\sigma(\\sym{{Wr}}{{W_r}} x),\\quad \\mathcal{{T}} = \\operatorname{{top}}_{{{k}}}(s + b)\\ \\text{{in {groups_kept} of {groups} groups}},\\quad w_e = {}\\,\\frac{{s_e}}{{\\sum s}}", num(scale as f64)),
                };
                eqs.push(EqB::new("router", "Mixture-of-experts routing", format!("{rule},\\quad y = \\sum_{{e \\in \\mathcal{{T}}}} w_e\\, E_e(x){}", if moe.shared.is_some() { " + \\sigma(g^{\\top}x) E_{\\text{shared}}(x)" } else { "" }), Paradigm::Probability)
                    .sym("Wr", "W_r", Some((&rn, &rs, &rd)), &format!("scores {n} experts"), Paradigm::Probability)
                    .paper("Shazeer et al. 2017, Outrageously Large Neural Networks / Fedus et al. 2021, Switch", "https://arxiv.org/abs/1701.06538")
                    .levels(lv!("A small scorer picks the best {} of {} expert networks for each token; only those run.", k, n), lv!("Top-{} of {}: the router's probabilities are cut to the best {} and used as mixing weights, so compute per token is {}/{} of the experts' total.", k, n, k, k, n), "The top-k selection is piecewise constant, so gradients reach the router only through the weights w_e of chosen experts; load-balancing losses keep p's marginal near uniform.".into())
                    .code("crates/engine/src/model.rs Moe::forward").done());
                if let Some(e0) = moe.experts.first() {
                    eqs.push(mlp("expert", e0));
                }
                facts.push((format!("L{li}.moe"), format!("top-{k} of {n}")));
            }
            FeedForward::ChannelMix(_) => eqs.push(EqB::new("cmix", "Channel mix", "y = \\sigma(W_r x') \\odot W_v \\operatorname{ReLU}(W_k x')^2".into(), Paradigm::LinearAlgebra).paper("Peng et al. 2023, RWKV", "https://arxiv.org/abs/2305.13048").levels("A gated, squared-ReLU feed-forward on a token-shifted input.".into(), "x' mixes the current and previous token per channel.".into(), "Squared ReLU gives sparse, convex activations.".into()).code("crates/engine/src/recur.rs ChannelMix").done()),
            FeedForward::Nothing => {}
        }
        if eqs.iter().any(|e| e.id == "mlp" || e.id == "expert") {
            eqs.push(EqB::new("residual", "Residual add", "\\sym{h}{h^{(\\ell+1)}} = h' + y".into(), Paradigm::LinearAlgebra).levels("The feed-forward's result is added to the stream.".into(), "Second residual add of the block.".into(), "∂h^(ℓ+1)/∂h' = I + ∂y/∂h'.".into()).code("crates/engine/src/model.rs Model::forward").done());
        }
        blocks.push(Block { index: Some(li), title: format!("Layer {li}"), eqs });
    }
    // Output head.
    let mut eqs = Vec::new();
    if let Some(n) = &m.final_norm {
        eqs.push(norm_eq("final_norm", n, d, "", ""));
    }
    let head = m.head.as_ref().unwrap_or(&m.embed);
    let (hn, hs, hdt) = lin(head, dtypes);
    eqs.push(EqB::new("logits", "Next-token distribution", format!("\\sym{{z}}{{z}} = {}\\sym{{U}}{{W_U}}\\, h^{{(L)}},\\quad P(x_{{t+1}}=i) = \\frac{{e^{{z_i/T}}}}{{\\sum_{{j=1}}^{{{}}} e^{{z_j/T}}}}", if m.logit_scale != 1.0 { format!("{}\\,", num(m.logit_scale as f64)) } else { String::new() }, m.vocab), Paradigm::Probability)
        .sym("U", "W_U", Some((&hn, &hs, &hdt)), if m.head.is_none() { "the unembedding, tied to the embedding table" } else { "the unembedding" }, Paradigm::LinearAlgebra)
        .sym("z", "z", None, "logits", Paradigm::Probability).shape("z", &[m.vocab])
        .paper("Bridle 1990, softmax; Holtzman et al. 2019 on sampling", "https://arxiv.org/abs/1904.09751")
        .levels("The final vector is scored against every token; the scores become probabilities. Temperature T flattens (T>1) or sharpens (T<1) them.".into(), "Cross-entropy −log P(correct) is the training loss; perplexity is its exponential.".into(), "softmax is the gradient of log-sum-exp, the convex conjugate of negative entropy; temperature is an inverse Lagrange multiplier on entropy.".into())
        .code("crates/engine/src/model.rs Model::logits").done());
    blocks.push(Block { index: None, title: "Output".into(), eqs });
    if let Some(b) = m.blocks.first() {
        let a = &b.attention;
        facts.push(("heads".into(), a.heads.to_string()));
        facts.push(("kv_heads".into(), a.kv_heads.to_string()));
        facts.push(("head_dim".into(), a.head_dim.to_string()));
        if let FeedForward::Dense(e) = &b.feed_forward {
            facts.push(("d_ff".into(), e.up.rows.to_string()));
        }
        if let Some(n) = b.attn_norm.as_ref() {
            facts.push(("eps".into(), num(n.eps as f64)));
            facts.push(("eps_value".into(), format!("{:e}", n.eps)));
        }
    }
    let title = format!("{} ({} layers, d={d})", m.model_type, m.blocks.len());
    Derivation { family, title, facts, blocks }
}

fn cint(c: &Json, keys: &[&str]) -> Option<usize> {
    keys.iter().find_map(|k| c.get(k).and_then(Json::as_i64)).map(|v| v as usize)
}

fn cf(c: &Json, keys: &[&str]) -> Option<f64> {
    keys.iter().find_map(|k| c.get(k).and_then(Json::as_f64))
}

fn find<'a>(tensors: &'a [TensorInfo], parts: &[&str]) -> Option<&'a TensorInfo> {
    tensors.iter().find(|t| parts.iter().all(|p| t.name.contains(p)))
}

fn tsym(t: Option<&TensorInfo>) -> Option<(String, Vec<usize>, String)> {
    t.map(|t| (t.name.clone(), t.shape.iter().map(|&v| v as usize).collect(), t.dtype.clone()))
}

fn sym_t(b: EqB, id: &str, tex: &str, t: &Option<(String, Vec<usize>, String)>, meaning: &str, p: Paradigm) -> EqB {
    match t {
        Some((n, s, d)) => b.sym(id, tex, Some((n, s, d)), meaning, p),
        None => b.sym(id, tex, None, meaning, p),
    }
}

/// Derive equations from a configuration and tensor table, for the families the text engine does
/// not load (vision transformers, CNNs, audio encoders, diffusion schedules). Returns `None` when
/// the config names no family this knows.
pub fn derive_config(c: &Json, tensors: &[TensorInfo]) -> Option<Derivation> {
    let mt = c.get("model_type").and_then(Json::as_str).unwrap_or("");
    let class = c.get("_class_name").and_then(Json::as_str).unwrap_or("");
    let mut facts = Vec::new();
    let mut blocks = Vec::new();
    if class.ends_with("Scheduler") || c.get("beta_schedule").is_some() {
        let cfg = crate::sd_sched::Config::from_json(c).ok()?;
        let ac = crate::sd_sched::alphas_cumprod(&cfg).ok()?;
        facts.push(("train_steps".into(), cfg.train_steps.to_string()));
        facts.push(("beta_start".into(), num(cfg.beta_start)));
        facts.push(("beta_end".into(), num(cfg.beta_end)));
        facts.push(("schedule".into(), cfg.beta_schedule.clone()));
        let beta = match cfg.beta_schedule.as_str() {
            "scaled_linear" => format!("\\beta_t = \\left(\\sqrt{{{}}} + \\frac{{t}}{{{}}}\\left(\\sqrt{{{}}}-\\sqrt{{{}}}\\right)\\right)^2", num(cfg.beta_start), cfg.train_steps - 1, num(cfg.beta_end), num(cfg.beta_start)),
            "linear" => format!("\\beta_t = {} + \\frac{{t}}{{{}}}({} - {})", num(cfg.beta_start), cfg.train_steps - 1, num(cfg.beta_end), num(cfg.beta_start)),
            _ => "\\bar\\alpha_t = \\frac{f(t)}{f(0)},\\ f(t)=\\cos^2\\left(\\frac{t/T+0.008}{1.008}\\cdot\\frac{\\pi}{2}\\right)".into(),
        };
        let pred = match cfg.prediction {
            crate::sd_sched::Prediction::V => "v",
            crate::sd_sched::Prediction::Sample => "x_0",
            _ => "\\epsilon",
        };
        let eqs = vec![
            EqB::new("beta", "Noise schedule", format!("{beta},\\quad \\sym{{ab}}{{\\bar\\alpha_t}} = \\prod_{{s=0}}^{{t}} (1-\\beta_s)"), Paradigm::Dynamics)
                .sym("ab", "\\bar\\alpha_t", None, &format!("signal kept after t steps: {} at t=0, {} at t={}", num(ac[0] as f64), num(ac[ac.len() - 1] as f64), ac.len() - 1), Paradigm::Probability).shape("ab", &[ac.len()])
                .paper("Ho et al. 2020, Denoising Diffusion Probabilistic Models", "https://arxiv.org/abs/2006.11239")
                .levels("Training adds a little noise at each of the steps; ᾱ is how much of the picture survives.".into(), lv!("{} steps, {} schedule; the model predicts {}.", cfg.train_steps, cfg.beta_schedule, pred), "The forward process is an Ornstein–Uhlenbeck-like SDE dx = −½β(t)x dt + √β(t) dW; sampling integrates its reverse-time ODE/SDE.".into())
                .code("crates/engine/src/sd_sched.rs alphas_cumprod").done(),
            EqB::new("forward", "Forward (noising) process", "x_t = \\sqrt{\\bar\\alpha_t}\\, x_0 + \\sqrt{1-\\bar\\alpha_t}\\, \\epsilon,\\quad \\epsilon \\sim \\mathcal{N}(0, I)".into(), Paradigm::Probability)
                .paper("Ho et al. 2020", "https://arxiv.org/abs/2006.11239").levels("A noisy picture is a blend of the clean one and random noise.".into(), "q(x_t|x_0) is Gaussian in closed form, so training samples any t directly.".into(), "Signal-to-noise ratio SNR(t)=ᾱ/(1−ᾱ) is monotone; the loss is a weighted integral over log-SNR.".into()).code("crates/engine/src/sd_sched.rs Scheduler::add_noise").done(),
            EqB::new("sampler", &format!("Sampler step ({})", cfg.kind.label()), "\\hat x_0 = \\frac{x_t - \\sqrt{1-\\bar\\alpha_t}\\,\\hat\\epsilon}{\\sqrt{\\bar\\alpha_t}},\\quad x_{t'} = \\sqrt{\\bar\\alpha_{t'}}\\,\\hat x_0 + \\sqrt{1-\\bar\\alpha_{t'}}\\,\\hat\\epsilon".into(), Paradigm::Dynamics)
                .paper("Song, Meng & Ermon 2020, DDIM", "https://arxiv.org/abs/2010.02502").levels("Each step guesses the clean picture and re-noises it a little less.".into(), "The deterministic DDIM update; Euler and DPM-Solver integrate the same probability-flow ODE with other steps.".into(), "dx/dσ = (x − x̂₀(x,σ))/σ in the Karras parametrisation; higher-order solvers cut steps.".into()).code("crates/engine/src/sd_sched.rs Scheduler::step").done(),
        ];
        blocks.push(Block { index: None, title: "Schedule".into(), eqs });
        return Some(Derivation { family: Family::Diffusion, title: format!("{class} ({} steps)", cfg.train_steps), facts, blocks });
    }
    let hidden = cint(c, &["hidden_size", "d_model", "embed_dim"]);
    let layers = cint(c, &["num_hidden_layers", "n_layer", "num_layers"]).unwrap_or(0);
    let heads = cint(c, &["num_attention_heads", "n_head"]).unwrap_or(1);
    let eps = cf(c, &["layer_norm_eps", "layer_norm_epsilon", "rms_norm_eps"]).unwrap_or(1e-12);
    let ln = |width: usize| norm_eq("norm", &Norm { kind: NormKind::Layer, weight: None, bias: None, offset: false, eps: eps as f32 }, width, "", "");
    let encoder_layer = |d: usize, f: usize, act: &str| -> Vec<Eq> {
        let hd = d / heads.max(1);
        vec![
            ln(d),
            EqB::new("attn", "Bidirectional self-attention", format!("A_h = \\operatorname{{softmax}}\\left(\\frac{{q_h k_h^{{\\top}}}}{{\\sqrt{{{hd}}}}}\\right),\\quad h \\leftarrow h + W_O[A_1 v_1;\\dots;A_{{{heads}}} v_{{{heads}}}]"), Paradigm::Probability)
                .paper("Vaswani et al. 2017", "https://arxiv.org/abs/1706.03762").levels(lv!("{} heads let every patch or frame look at every other one.", heads), lv!("No causal mask: each position attends to all {}×{} dims both ways.", heads, hd), "A kernel smoother over the whole sequence; permutation-equivariant without position terms.".into()).code("crates/engine/src/vit_core.rs").done(),
            ln(d),
            EqB::new("mlp", &format!("Feed-forward ({act})"), format!("h \\leftarrow h + W_2\\,\\operatorname{{{act}}}(W_1 \\operatorname{{LN}}(h) + b_1) + b_2,\\quad W_1 \\in \\mathbb{{R}}^{{{f} \\times {d}}}"), Paradigm::LinearAlgebra)
                .paper("Dosovitskiy et al. 2020", "https://arxiv.org/abs/2010.11929").levels(lv!("Widen to {}, bend, narrow back.", f), "A per-position MLP.".into(), "Sum of f ridge functions.".into()).code("crates/engine/src/vit_core.rs").done(),
        ]
    };
    match mt {
        "vit" | "deit" | "dinov2" | "beit" | "clip_vision_model" | "siglip_vision_model" => {
            let d = hidden?;
            let p = cint(c, &["patch_size"]).unwrap_or(16);
            let img = cint(c, &["image_size"]).unwrap_or(224);
            let ch = cint(c, &["num_channels"]).unwrap_or(3);
            let f = cint(c, &["intermediate_size"]).unwrap_or(4 * d);
            let n = (img / p) * (img / p);
            let pt = tsym(find(tensors, &["patch_embeddings", "weight"]).or_else(|| find(tensors, &["patch_embed", "weight"])));
            facts.extend([("d_model".into(), d.to_string()), ("patch".into(), p.to_string()), ("patches".into(), n.to_string()), ("layers".into(), layers.to_string()), ("heads".into(), heads.to_string()), ("eps".into(), num(eps))]);
            let patch = sym_t(EqB::new("patch", "Patch embedding", format!("z^{{(0)}}_i = \\sym{{E}}{{E}}\\,\\operatorname{{vec}}(x_{{p_i}}) + e^{{pos}}_i,\\quad x_{{p_i}} \\in \\mathbb{{R}}^{{{ch} \\times {p} \\times {p}}},\\ i = 1..{n}"), Paradigm::Signal), "E", "E", &pt, &format!("a {p}×{p} stride-{p} convolution: one {d}-vector per patch"), Paradigm::Signal)
                .paper("Dosovitskiy et al. 2020, An Image is Worth 16x16 Words", "https://arxiv.org/abs/2010.11929")
                .levels(lv!("The {}×{} picture is cut into {} squares of {}×{} pixels; each square becomes a vector of {} numbers.", img, img, n, p, p, d), "A convolution with kernel = stride = patch size is the same as flattening each patch and multiplying by one matrix.".into(), lv!("E is a linear map ℝ^{} → ℝ^{}; a [CLS] token and learned position embeddings are added, so the encoder sees {} tokens.", ch * p * p, d, n + 1))
                .code("crates/engine/src/vit_prep.rs / vit_core.rs").done();
            blocks.push(Block { index: None, title: "Patches".into(), eqs: vec![patch] });
            for l in 0..layers {
                blocks.push(Block { index: Some(l), title: format!("Layer {l}"), eqs: encoder_layer(d, f, "GELU") });
            }
            Some(Derivation { family: Family::Vit, title: format!("{mt} ({layers} layers, {n} patches)"), facts, blocks })
        }
        "wav2vec2" | "hubert" | "wavlm" | "whisper" | "audio-spectrogram-transformer" => {
            let d = hidden?;
            let mut eqs = Vec::new();
            if let (Some(dims), Some(ks), Some(st)) = (c.get("conv_dim").and_then(Json::as_array), c.get("conv_kernel").and_then(Json::as_array), c.get("conv_stride").and_then(Json::as_array)) {
                let ks: Vec<i64> = ks.iter().filter_map(Json::as_i64).collect();
                let st: Vec<i64> = st.iter().filter_map(Json::as_i64).collect();
                // Receptive field and hop in samples.
                let (mut rf, mut hop) = (1i64, 1i64);
                for (k, s) in ks.iter().zip(&st) {
                    rf += (k - 1) * hop;
                    hop *= s;
                }
                facts.push(("hop_samples".into(), hop.to_string()));
                facts.push(("receptive_field".into(), rf.to_string()));
                let first = tsym(find(tensors, &["conv_layers.0.conv.weight"]));
                eqs.push(sym_t(EqB::new("conv_fe", "Convolutional feature encoder", format!("c^{{(l)}}_t = \\operatorname{{GELU}}\\left(\\sum_{{k=0}}^{{K_l-1}} \\sym{{W0}}{{W^{{(l)}}}}_k\\, c^{{(l-1)}}_{{s_l t + k}}\\right),\\quad K = ({}),\\ s = ({})", ks.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","), st.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",")), Paradigm::Signal), "W0", "W^{(0)}", &first, &format!("{} conv layers to {} channels", dims.len(), dims.first().and_then(Json::as_i64).unwrap_or(0)), Paradigm::Signal)
                    .paper("Baevski et al. 2020, wav2vec 2.0", "https://arxiv.org/abs/2006.11477")
                    .levels(lv!("The raw waveform is filtered by {} learned filters in a row; each output frame summarises {} samples, one frame every {} samples ({} ms at 16 kHz).", dims.len(), rf, hop, hop as f64 / 16.0), "Strided 1-D convolutions are learned filter banks, like a learned spectrogram.".into(), lv!("Total stride {}, receptive field {} samples: the product of strides and the sum of (K−1)·hop.", hop, rf))
                    .code("crates/engine/src/audio.rs").done());
            } else {
                let mels = cint(c, &["num_mel_bins"]).unwrap_or(80);
                facts.push(("mel_bins".into(), mels.to_string()));
                eqs.push(EqB::new("mel", "Log-mel spectrogram", format!("X_{{m,t}} = \\log_{{10}}\\max\\left(\\sum_f M_{{m,f}}\\left|\\sum_n x_n w_{{n-tH}} e^{{-2\\pi i f n/N}}\\right|^2, 10^{{-10}}\\right),\\ m=1..{mels}"), Paradigm::Signal)
                    .paper("Radford et al. 2022, Whisper", "https://arxiv.org/abs/2212.04356").levels(lv!("Sound is cut into short windows; each window's frequencies are measured and grouped into {} bands that match human hearing.", mels), "A short-time Fourier transform, a mel filter bank, then a log.".into(), "The STFT is a windowed DFT; |·|² discards phase; the log compresses dynamic range (Weber–Fechner).".into()).code("crates/engine/src/audio.rs").done());
            }
            blocks.push(Block { index: None, title: "Front end".into(), eqs });
            let f = cint(c, &["intermediate_size", "encoder_ffn_dim"]).unwrap_or(4 * d);
            for l in 0..layers {
                blocks.push(Block { index: Some(l), title: format!("Layer {l}"), eqs: encoder_layer(d, f, "GELU") });
            }
            facts.extend([("d_model".into(), d.to_string()), ("layers".into(), layers.to_string()), ("heads".into(), heads.to_string())]);
            Some(Derivation { family: Family::Audio, title: format!("{mt} ({layers} layers)"), facts, blocks })
        }
        "resnet" | "convnext" | "mobilenet_v2" | "efficientnet" | "regnet" => {
            let conv = tensors.iter().filter(|t| t.shape.len() == 4).take(1).next();
            let ct = tsym(conv);
            let (co, ci, kh) = conv.map(|t| (t.shape[0], t.shape[1], t.shape[2])).unwrap_or((64, 3, 7));
            let eqs = vec![
                sym_t(EqB::new("conv", "Convolution", format!("y_{{o,i,j}} = \\sum_{{c=1}}^{{{ci}}}\\sum_{{u,v=0}}^{{{}}} \\sym{{W}}{{W}}_{{o,c,u,v}}\\, x_{{c, si+u, sj+v}} + b_o", kh - 1), Paradigm::Signal), "W", "W", &ct, &format!("{co} filters of {ci}×{kh}×{kh}"), Paradigm::Signal)
                    .paper("LeCun et al. 1998; He et al. 2015, ResNet", "https://arxiv.org/abs/1512.03385").levels("A small stencil slides over the picture and responds where its pattern appears.".into(), "Weight sharing across positions makes the layer translation-equivariant.".into(), "Convolution is diagonalised by the Fourier transform: a pointwise product of spectra.".into()).code("crates/engine/src/bb_conv.rs").done(),
                EqB::new("bn", "Batch norm (inference) and ReLU", format!("y = \\max\\left(0,\\ \\gamma\\frac{{x-\\mu}}{{\\sqrt{{\\sigma^2+{}}}}}+\\beta\\right)", num(eps.max(1e-5))), Paradigm::Probability).paper("Ioffe & Szegedy 2015", "https://arxiv.org/abs/1502.03167").levels("Each channel is re-centred with statistics learned in training, then negatives are cut to zero.".into(), "At inference BN is an affine map that folds into the convolution.".into(), "Folding: W' = γW/σ, b' = γ(b−μ)/σ + β.".into()).code("crates/engine/src/bb_conv.rs").done(),
                EqB::new("pool", "Global average pool", "g_c = \\frac{1}{HW}\\sum_{i,j} y_{c,i,j}".into(), Paradigm::Signal).levels("Average each feature map to one number.".into(), "Removes spatial position before the classifier.".into(), "The DC Fourier coefficient of each channel.".into()).code("crates/engine/src/bb_conv.rs").done(),
            ];
            blocks.push(Block { index: None, title: "Stem".into(), eqs });
            Some(Derivation { family: Family::Cnn, title: format!("{mt} CNN"), facts, blocks })
        }
        _ => None,
    }
}

/// The patch-embedding equation computed straight from the stored convolution kernel
/// `[d, c, p, p]` (and bias): one `d`-vector per patch, row-major over the grid.
pub fn patch_embed(s: &dyn modeldive_core::Source, weight: &str, bias: Option<&str>, pixels: &[f32], c: usize, h: usize, w: usize, p: usize) -> modeldive_core::Result<Vec<f32>> {
    let info = s.info(weight)?;
    let d = info.shape[0] as usize;
    let k = s.read_range(weight, 0, info.numel())?;
    let b = match bias {
        Some(n) => s.read_range(n, 0, d as u64)?,
        None => vec![0.0; d],
    };
    let (gh, gw) = (h / p, w / p);
    let mut out = vec![0f32; gh * gw * d];
    for gy in 0..gh {
        for gx in 0..gw {
            for o in 0..d {
                let mut acc = b[o] as f64;
                for ch in 0..c {
                    for u in 0..p {
                        for v in 0..p {
                            acc += k[((o * c + ch) * p + u) * p + v] as f64 * pixels[ch * h * w + (gy * p + u) * w + gx * p + v] as f64;
                        }
                    }
                }
                out[(gy * gw + gx) * d + o] = acc as f32;
            }
        }
    }
    Ok(out)
}

/// One strided 1-D convolution `[out, in, k]` (no bias) on `in × n` samples: the audio front end's
/// first layer, before its norm and GELU.
pub fn conv1d(s: &dyn modeldive_core::Source, weight: &str, x: &[f32], stride: usize) -> modeldive_core::Result<(usize, Vec<f32>)> {
    let info = s.info(weight)?;
    let (o, i, k) = (info.shape[0] as usize, info.shape[1] as usize, info.shape[2] as usize);
    let w = s.read_range(weight, 0, info.numel())?;
    let n = x.len() / i;
    let frames = (n - k) / stride + 1;
    let mut y = vec![0f32; o * frames];
    for oc in 0..o {
        for f in 0..frames {
            let mut acc = 0f64;
            for ic in 0..i {
                for kk in 0..k {
                    acc += w[(oc * i + ic) * k + kk] as f64 * x[ic * n + f * stride + kk] as f64;
                }
            }
            y[oc * frames + f] = acc as f32;
        }
    }
    Ok((frames, y))
}
