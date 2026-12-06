//! Step-through primitives for the block variants round one left out, each written straight from
//! its paper's equation so the Math view can show the numbers: ALiBi biases, attention sinks,
//! logit soft-capping, sigmoid (DeepSeek-V3 style) routing, the short causal conv of hybrid
//! models, the gated DeltaNet recurrence, the RWKV-4 WKV recurrence and the Mamba-2 scalar-decay
//! scan. Every recurrence also has a second, independent form (parallel / closed form) so the
//! tests check the two agree. Plus equation cards for families without a runnable block
//! (seq2seq, VLM, GNN, time series, RL, GAN/flow, recommenders, CLIP, encoders).

use super::{Block, Eq, Paradigm, Sym};

/// ALiBi slopes for `h` heads (Press et al. 2022): 2^(−8i/h) for i = 1..h when h is a power of
/// two, else the power-of-two series for the nearest lower power plus interleaved extras.
pub fn alibi_slopes(h: usize) -> Vec<f64> {
    fn pow2(n: usize) -> Vec<f64> {
        let start = 2f64.powf(-8.0 / n as f64);
        (0..n).map(|i| start.powi(i as i32 + 1)).collect()
    }
    if h.is_power_of_two() {
        return pow2(h);
    }
    let c = 1usize << (usize::BITS - 1 - h.leading_zeros());
    let mut s = pow2(c);
    s.extend(pow2(2 * c).into_iter().step_by(2).take(h - c));
    s
}

/// Softmax over keys 0..=q with ALiBi bias −m·(q−j).
pub fn alibi_softmax(scores: &[f64], slope: f64) -> Vec<f64> {
    let q = scores.len() - 1;
    let b: Vec<f64> = scores.iter().enumerate().map(|(j, s)| s - slope * (q - j) as f64).collect();
    softmax(&b)
}

pub fn softmax(x: &[f64]) -> Vec<f64> {
    let mx = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = x.iter().map(|v| (v - mx).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

/// Attention with a learned sink logit s (gpt-oss): p_j = e^{a_j} / (e^{s} + Σ e^{a_k}); the
/// sink takes the rest of the mass. Returns (probs over keys, sink mass).
pub fn sink_softmax(scores: &[f64], sink: f64) -> (Vec<f64>, f64) {
    let mut x = scores.to_vec();
    x.push(sink);
    let p = softmax(&x);
    let m = p[p.len() - 1];
    (p[..p.len() - 1].to_vec(), m)
}

/// Logit soft-capping (Gemma 2): c·tanh(z/c).
pub fn softcap(z: f64, c: f64) -> f64 {
    c * (z / c).tanh()
}

/// Sigmoid routing with a selection bias (DeepSeek-V3): s_i = σ(u_i); experts chosen by
/// s_i + b_i, gates g_i = s_i / Σ_chosen s_j · scale. Returns (chosen, gates).
pub fn sigmoid_route(logits: &[f64], bias: &[f64], k: usize, scale: f64) -> (Vec<usize>, Vec<f64>) {
    let s: Vec<f64> = logits.iter().map(|u| 1.0 / (1.0 + (-u).exp())).collect();
    let mut idx: Vec<usize> = (0..s.len()).collect();
    idx.sort_by(|&a, &b| (s[b] + bias[b]).total_cmp(&(s[a] + bias[a])));
    idx.truncate(k);
    let tot: f64 = idx.iter().map(|&i| s[i]).sum();
    let g = idx.iter().map(|&i| s[i] / tot * scale).collect();
    (idx, g)
}

/// Depth-wise causal conv of width `w` over `t` steps, `c` channels (x: t×c, weight: c×w).
pub fn short_conv(x: &[f64], t: usize, c: usize, weight: &[f64], w: usize) -> Vec<f64> {
    let mut y = vec![0.0; t * c];
    for i in 0..t {
        for ch in 0..c {
            let mut acc = 0.0;
            for k in 0..w {
                let src = i as isize - (w - 1 - k) as isize;
                if src >= 0 {
                    acc += weight[ch * w + k] * x[src as usize * c + ch];
                }
            }
            y[i * c + ch] = acc;
        }
    }
    y
}

/// Gated DeltaNet (Yang et al. 2024): S_t = α_t S_{t−1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ,
/// o_t = S_t q_t. S is dv×dk. Returns the outputs (t×dv).
pub fn deltanet(q: &[f64], k: &[f64], v: &[f64], alpha: &[f64], beta: &[f64], dk: usize, dv: usize) -> Vec<f64> {
    let t = alpha.len();
    let mut s = vec![0.0; dv * dk];
    let mut out = vec![0.0; t * dv];
    for i in 0..t {
        let (ki, vi, qi) = (&k[i * dk..][..dk], &v[i * dv..][..dv], &q[i * dk..][..dk]);
        // S k (before update), then S ← α(S − β (S k) kᵀ) + β v kᵀ.
        for r in 0..dv {
            let sk: f64 = (0..dk).map(|c| s[r * dk + c] * ki[c]).sum();
            for c in 0..dk {
                s[r * dk + c] = alpha[i] * (s[r * dk + c] - beta[i] * sk * ki[c]) + beta[i] * vi[r] * ki[c];
            }
        }
        for r in 0..dv {
            out[i * dv + r] = (0..dk).map(|c| s[r * dk + c] * qi[c]).sum();
        }
    }
    out
}

/// The same DeltaNet written as an explicit product of transition matrices (independent form):
/// S_t = Σ_j β_j v_j k_jᵀ Π_{i=j+1..t} α_i (I − β_i k_i k_iᵀ).
pub fn deltanet_unrolled(q: &[f64], k: &[f64], v: &[f64], alpha: &[f64], beta: &[f64], dk: usize, dv: usize) -> Vec<f64> {
    let t = alpha.len();
    let mut out = vec![0.0; t * dv];
    for tt in 0..t {
        let mut s = vec![0.0; dv * dk];
        for j in 0..=tt {
            // M = β_j v_j k_jᵀ, then right-multiply by each later transition.
            let mut m = vec![0.0; dv * dk];
            for r in 0..dv {
                for c in 0..dk {
                    m[r * dk + c] = beta[j] * v[j * dv + r] * k[j * dk + c];
                }
            }
            for i in j + 1..=tt {
                let ki = &k[i * dk..][..dk];
                let mut n = vec![0.0; dv * dk];
                for r in 0..dv {
                    let mk: f64 = (0..dk).map(|c| m[r * dk + c] * ki[c]).sum();
                    for c in 0..dk {
                        n[r * dk + c] = alpha[i] * (m[r * dk + c] - beta[i] * mk * ki[c]);
                    }
                }
                m = n;
            }
            for (a, b) in s.iter_mut().zip(&m) {
                *a += b;
            }
        }
        for r in 0..dv {
            out[tt * dv + r] = (0..dk).map(|c| s[r * dk + c] * q[tt * dk + c]).sum();
        }
    }
    out
}

/// RWKV-4 WKV, recurrent form with the numerically stable running max (channel-wise):
/// wkv_t = (Σ_{i<t} e^{−(t−1−i)w + k_i} v_i + e^{u + k_t} v_t) / (same without v).
pub fn rwkv_wkv(k: &[f64], v: &[f64], w: f64, u: f64) -> Vec<f64> {
    let (mut a, mut b, mut p) = (0.0, 0.0, f64::NEG_INFINITY);
    let mut out = Vec::with_capacity(k.len());
    for t in 0..k.len() {
        let ww = u + k[t];
        let q = p.max(ww);
        let (e1, e2) = ((p - q).exp(), (ww - q).exp());
        out.push((e1 * a + e2 * v[t]) / (e1 * b + e2));
        let ww = p - w;
        let q = ww.max(k[t]);
        let (e1, e2) = ((ww - q).exp(), (k[t] - q).exp());
        a = e1 * a + e2 * v[t];
        b = e1 * b + e2;
        p = q;
    }
    out
}

/// The WKV sum written directly (independent form).
pub fn rwkv_wkv_direct(k: &[f64], v: &[f64], w: f64, u: f64) -> Vec<f64> {
    (0..k.len())
        .map(|t| {
            let (mut n, mut d) = ((u + k[t]).exp() * v[t], (u + k[t]).exp());
            for i in 0..t {
                let e = (-((t - 1 - i) as f64) * w + k[i]).exp();
                n += e * v[i];
                d += e;
            }
            n / d
        })
        .collect()
}

/// Mamba-2 SSD with scalar decay per step: h_t = a_t h_{t−1} + B_t x_t, y_t = C_tᵀ h_t (state n).
pub fn ssd_scan(a: &[f64], b: &[f64], c: &[f64], x: &[f64], n: usize) -> Vec<f64> {
    let mut h = vec![0.0; n];
    (0..a.len())
        .map(|t| {
            for j in 0..n {
                h[j] = a[t] * h[j] + b[t * n + j] * x[t];
            }
            (0..n).map(|j| c[t * n + j] * h[j]).sum()
        })
        .collect()
}

/// SSD as the masked "attention" matrix y = (L ∘ C Bᵀ) x with L_ts = Π_{s<i≤t} a_i (duality).
pub fn ssd_quadratic(a: &[f64], b: &[f64], c: &[f64], x: &[f64], n: usize) -> Vec<f64> {
    let t = a.len();
    (0..t)
        .map(|ti| {
            (0..=ti)
                .map(|s| {
                    let l: f64 = (s + 1..=ti).map(|i| a[i]).product();
                    let cb: f64 = (0..n).map(|j| c[ti * n + j] * b[s * n + j]).sum();
                    l * cb * x[s]
                })
                .sum()
        })
        .collect()
}

/// Multi-head latent attention (DeepSeek-V2) cache size per token in values: compressed c_KV
/// (d_c) plus the shared rotary key (d_r), against full K and V of n_h × d_h each.
pub fn mla_cache(d_c: usize, d_r: usize, n_h: usize, d_h: usize) -> (usize, usize) {
    (d_c + d_r, 2 * n_h * d_h)
}

fn sym(id: &str, tex: &str, meaning: &str, p: Paradigm) -> Sym {
    Sym { id: id.into(), tex: tex.into(), tensor: None, shape: vec![], dtype: String::new(), meaning: meaning.into(), paradigm: p }
}

fn eq(id: &str, title: &str, tex: &str, p: Paradigm, paper: (&str, &str), levels: [&str; 3], syms: Vec<Sym>) -> Eq {
    Eq {
        id: id.into(),
        title: title.into(),
        tex: tex.into(),
        syms,
        paradigm: p,
        paper: (paper.0.into(), paper.1.into()),
        levels: levels.map(String::from),
        level_tpl: levels.map(|l| (l.to_string(), Vec::new())),
        code: "crates/engine/src/math/blocks.rs".into(),
    }
}

/// Equation cards for the block variants above (shown when the model uses them).
pub fn variant_block() -> Block {
    use Paradigm::*;
    let eqs = vec![
        eq("alibi", "ALiBi", "\\mathrm{softmax}(q_i K^\\top / \\sqrt{d} - m_h (i - j))", LinearAlgebra, ("Train Short, Test Long (Press et al. 2022)", "https://arxiv.org/abs/2108.12409"), ["Far-away words get a penalty that grows with distance.", "A fixed linear bias per head replaces positional embeddings.", "Slopes m_h = 2^{-8h/H}; the bias is a static Toeplitz matrix, so extrapolation is graceful."], vec![sym("m", "m_h", "per-head slope", Numerics)]),
        eq("sink", "Attention sink", "p_j = e^{a_j} / (e^{s} + \\sum_k e^{a_k})", Probability, ("Efficient Streaming LMs with Attention Sinks (Xiao et al. 2023)", "https://arxiv.org/abs/2309.17453"), ["A head can choose to look at nothing.", "A learned extra logit absorbs probability mass.", "Rows of P sum to 1 − e^s/Z, letting heads be no-ops without a BOS hack."], vec![sym("s", "s", "sink logit", Probability)]),
        eq("softcap", "Logit soft-capping", "z' = c \\tanh(z / c)", Numerics, ("Gemma 2 (Gemma Team 2024)", "https://arxiv.org/abs/2408.00118"), ["Squashes very large scores.", "Smoothly clips logits to (−c, c).", "Bounded, differentiable; slope 1 near 0, so small logits are unchanged."], vec![sym("c", "c", "cap", Numerics)]),
        eq("sigmoid-route", "Sigmoid routing", "g_i = \\frac{\\sigma(u_i)}{\\sum_{j \\in \\mathrm{TopK}(\\sigma(u)+b)} \\sigma(u_j)}", Probability, ("DeepSeek-V3 (2024)", "https://arxiv.org/abs/2412.19437"), ["Each expert gets an independent yes/no score.", "A bias b steers load balance without an auxiliary loss.", "Selection uses σ+b, gating uses σ only, normalised over the chosen set."], vec![sym("b", "b", "balance bias", Numerics)]),
        eq("short-conv", "Short causal conv", "y_{t,c} = \\sum_{k=0}^{w-1} W_{c,k} x_{t-w+1+k,c}", Signal, ("Hyena / Mamba (2023)", "https://arxiv.org/abs/2312.00752"), ["Each channel mixes the last few tokens.", "A depth-wise causal FIR filter.", "Gives local position information before the long-range mixer."], vec![sym("w", "w", "kernel width", Signal)]),
        eq("deltanet", "Gated DeltaNet", "S_t = \\alpha_t S_{t-1}(I - \\beta_t k_t k_t^\\top) + \\beta_t v_t k_t^\\top", Dynamics, ("Gated Delta Networks (Yang et al. 2024)", "https://arxiv.org/abs/2412.06464"), ["A memory matrix that overwrites what it stored for a key.", "Delta rule: one step of online least squares on ‖S k − v‖².", "Householder-like transitions; chunked WY form for training."], vec![sym("beta", "\\beta_t", "write strength", Dynamics), sym("alpha", "\\alpha_t", "decay gate", Dynamics)]),
        eq("rwkv", "RWKV WKV", "wkv_t = \\frac{\\sum_{i<t} e^{-(t-1-i)w + k_i} v_i + e^{u+k_t} v_t}{\\sum_{i<t} e^{-(t-1-i)w + k_i} + e^{u+k_t}}", Dynamics, ("RWKV (Peng et al. 2023)", "https://arxiv.org/abs/2305.13048"), ["A running weighted average of past values.", "Exponential time decay w and a bonus u for the current token.", "Linear-time recurrence equal to a decaying-kernel attention."], vec![sym("w", "w", "decay", Dynamics), sym("u", "u", "bonus", Dynamics)]),
        eq("ssd", "Mamba-2 SSD", "y = (L \\circ C B^\\top) x,\\; L_{ts} = \\prod_{s<i\\le t} a_i", LinearAlgebra, ("Transformers are SSMs (Dao & Gu 2024)", "https://arxiv.org/abs/2405.21060"), ["A scan that is also a masked attention.", "Scalar decay per step makes the state-space a semiseparable matrix.", "Chunk-wise: quadratic inside chunks, recurrent across."], vec![sym("a", "a_t", "decay", Dynamics)]),
        eq("mla", "Multi-head latent attention", "c^{KV}_t = W^{DKV} h_t,\\; k_t = W^{UK} c^{KV}_t,\\; v_t = W^{UV} c^{KV}_t", LinearAlgebra, ("DeepSeek-V2 (2024)", "https://arxiv.org/abs/2405.04434"), ["Keys and values are rebuilt from a small shared code.", "Cache d_c + d_r numbers per token instead of 2 n_h d_h.", "W^{UK} absorbs into W^Q at inference; RoPE lives in a decoupled d_r slice."], vec![sym("dc", "d_c", "latent width", LinearAlgebra)]),
        eq("output-gate", "Gated attention output", "o = \\sigma(W_g h) \\odot \\mathrm{Attn}(h)", Calculus, ("Gated Attention (Qiu et al. 2025)", "https://arxiv.org/abs/2505.06708"), ["A per-channel dimmer on the attention result.", "Sigmoid gate from the input, applied elementwise.", "Adds non-linearity after V·P and removes attention-sink pressure."], vec![]),
        eq("shared-kv", "Shared KV across layers", "K^{(\\ell)}, V^{(\\ell)} = K^{(\\ell')}, V^{(\\ell')}", Numerics, ("Cross-Layer Attention (Brandon et al. 2024)", "https://arxiv.org/abs/2405.12981"), ["Some layers reuse another layer's memory.", "Cuts the KV cache by the sharing factor.", "Gemma 3n / CLA: later layers read the cache of an earlier one."], vec![]),
    ];
    Block { index: None, title: "Block variants".into(), eqs }
}

/// Equation cards per family that has no runnable block in the engine yet.
pub fn family_block(kind: &str) -> Option<Block> {
    use Paradigm::*;
    let (title, eqs) = match kind {
        "seq2seq" => ("Encoder–decoder", vec![eq("xattn", "Cross-attention", "\\mathrm{softmax}(Q_{dec} K_{enc}^\\top / \\sqrt{d}) V_{enc}", LinearAlgebra, ("Attention Is All You Need (2017)", "https://arxiv.org/abs/1706.03762"), ["The decoder looks up the source sentence.", "Queries from the target, keys/values from the encoder.", "p(y|x) = Π_t p(y_t | y_<t, enc(x))."], vec![])]),
        "vlm" => ("Vision–language", vec![eq("proj", "Vision projector", "e_i = W_2\\, \\mathrm{GELU}(W_1 v_i)", LinearAlgebra, ("LLaVA (Liu et al. 2023)", "https://arxiv.org/abs/2304.08485"), ["Image patches become word-like vectors.", "An MLP maps vision features into the LLM embedding space.", "Visual tokens are concatenated with text and attended causally."], vec![])]),
        "gnn" => ("Graph network", vec![eq("mp", "Message passing", "h_v' = \\phi(h_v, \\textstyle\\bigoplus_{u \\in N(v)} \\psi(h_u, h_v, e_{uv}))", Graphs, ("Neural Message Passing (Gilmer et al. 2017)", "https://arxiv.org/abs/1704.01212"), ["Each node listens to its neighbours.", "Permutation-invariant aggregation ⊕ (sum/mean/max).", "Expressivity bounded by 1-WL; E(3)-equivariant variants use relative vectors."], vec![])]),
        "timeseries" => ("Time series", vec![eq("patch", "Patched forecast", "\\hat y_{T+1:T+H} = W\\, \\mathrm{Enc}(\\mathrm{patch}(x_{1:T}) )", Signal, ("PatchTST (Nie et al. 2023)", "https://arxiv.org/abs/2211.14730"), ["Chunks of the past predict the future.", "Patches act as tokens; RevIN normalises each series.", "Loss is MSE or quantile (pinball) over horizon H."], vec![])]),
        "rl" => ("Reinforcement learning", vec![eq("ppo", "PPO objective", "L = \\mathbb{E}[\\min(r_t A_t, \\mathrm{clip}(r_t, 1-\\epsilon, 1+\\epsilon) A_t)]", Probability, ("PPO (Schulman et al. 2017)", "https://arxiv.org/abs/1707.06347"), ["Improve the policy, but not too fast.", "r_t = π/π_old; advantage A_t from GAE.", "Clipped surrogate is a first-order trust region."], vec![])]),
        "gan" | "flow" => ("Generative (GAN / flow)", vec![
            eq("gan", "GAN minimax", "\\min_G \\max_D \\mathbb{E}[\\log D(x)] + \\mathbb{E}[\\log(1 - D(G(z)))]", Probability, ("GAN (Goodfellow et al. 2014)", "https://arxiv.org/abs/1406.2661"), ["A forger and a detective train each other.", "Optimal D gives the Jensen–Shannon divergence.", "Non-saturating loss; Lipschitz constraints for stability."], vec![]),
            eq("fm", "Flow matching", "L = \\mathbb{E}\\|v_\\theta(x_t, t) - (x_1 - x_0)\\|^2,\\; x_t = (1-t)x_0 + t x_1", Calculus, ("Flow Matching (Lipman et al. 2023)", "https://arxiv.org/abs/2210.02747"), ["Learn the direction from noise to data.", "Regress a velocity field along straight paths.", "Sampling integrates the ODE dx/dt = v_θ."], vec![]),
        ]),
        "recsys" => ("Recommender", vec![eq("dlrm", "Dot interaction", "\\hat y = \\sigma(\\mathrm{MLP}([x_{dense}, \\{e_i^\\top e_j\\}_{i<j}]))", LinearAlgebra, ("DLRM (Naumov et al. 2019)", "https://arxiv.org/abs/1906.00091"), ["Likes are predicted from how well features match.", "Embedding tables for sparse ids, pairwise dot products.", "Binary cross-entropy on click; tables dominate memory."], vec![])]),
        "clip" => ("Contrastive (CLIP)", vec![eq("infonce", "InfoNCE", "L = -\\frac{1}{N}\\sum_i \\log \\frac{e^{s_{ii}/\\tau}}{\\sum_j e^{s_{ij}/\\tau}},\\; s_{ij} = \\hat u_i^\\top \\hat v_j", Information, ("CLIP (Radford et al. 2021)", "https://arxiv.org/abs/2103.00020"), ["Matching image–text pairs are pulled together.", "Symmetric cross-entropy over cosine similarities with temperature τ.", "Lower-bounds mutual information; τ is learned (logit_scale)."], vec![])]),
        "encoder" => ("Encoder (BERT)", vec![eq("mlm", "Masked LM", "L = -\\sum_{i \\in M} \\log p(x_i \\mid x_{\\setminus M})", Information, ("BERT (Devlin et al. 2019)", "https://arxiv.org/abs/1810.04805"), ["Guess the hidden words.", "Bidirectional attention, 15% masked.", "Pooled [CLS] or mean embeddings for downstream tasks."], vec![])]),
        "unet" | "dit" => ("Denoiser block", vec![
            eq("resblock", "UNet ResBlock", "h' = h + \\mathrm{Conv}(\\mathrm{SiLU}(\\mathrm{GN}(\\mathrm{Conv}(\\mathrm{SiLU}(\\mathrm{GN}(h)))) + W t_{emb}))", Signal, ("DDPM (Ho et al. 2020)", "https://arxiv.org/abs/2006.11239"), ["A convolution block that also knows the noise level.", "GroupNorm, SiLU, time embedding added between convs.", "Skip connections across resolutions."], vec![]),
            eq("adaln", "DiT adaLN-Zero", "h' = h + \\alpha \\odot f((1+\\gamma) \\odot \\mathrm{LN}(h) + \\beta),\\; (\\alpha,\\beta,\\gamma) = W c", LinearAlgebra, ("DiT (Peebles & Xie 2023)", "https://arxiv.org/abs/2212.09748"), ["The condition sets each block's scale and shift.", "Shift/scale/gate regressed from timestep+class.", "α initialised to zero so each block starts as identity."], vec![]),
        ]),
        _ => return None,
    };
    Some(Block { index: None, title: title.into(), eqs })
}

/// Every family kind `family_block` knows.
pub const FAMILY_KINDS: &[&str] = &["seq2seq", "vlm", "gnn", "timeseries", "rl", "gan", "recsys", "clip", "encoder", "unet"];
