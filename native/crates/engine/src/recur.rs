//! Attention-free token mixers: Mamba-2 and RWKV v4–v7, plus RWKV's channel mix.
//!
//! Each one is a recurrence: a fixed-size state per layer (a short window of past inputs and a
//! state matrix) is updated once per token, so generating costs the same at every position. The
//! state lives in the model's `Cache` (keys = the token-shift / convolution window, values = the
//! recurrent state, extra = the channel mix's shift), so saving and restoring a conversation is
//! cloning the cache, as for a transformer's keys and values.

use crate::linear::Linear;

/// What one recurrent layer did at each token, for the State view: per channel (or head) the
/// fraction of the state kept from the previous token, the input gate (Mamba's Δ, RWKV's
/// receptance) and the size of the state after the update. Each is `tokens × channels`.
#[derive(Debug, Clone, Default)]
pub struct Memory {
    pub layer: usize,
    pub channels: usize,
    pub decay: Vec<f32>,
    pub gate: Vec<f32>,
    pub norm: Vec<f32>,
}

impl Memory {
    fn new(channels: usize, tokens: usize) -> Memory {
        Memory { layer: 0, channels, decay: vec![0.0; tokens * channels], gate: vec![0.0; tokens * channels], norm: vec![0.0; tokens * channels] }
    }
}

/// How many tokens a channel that keeps `decay` of its state per token takes to halve it.
pub fn half_life(decay: f32) -> f32 {
    if decay <= 0.0 {
        0.0
    } else if decay >= 1.0 - 1e-7 {
        f32::INFINITY
    } else {
        (0.5f32).ln() / decay.ln()
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// A matrix stored input-major (`rows_in × cols_out`), as RWKV keeps its small LoRA mixers.
pub struct Dense {
    pub rows: usize,
    pub cols: usize,
    pub w: Vec<f32>,
}

impl Dense {
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0f32; self.cols];
        for (i, xi) in x.iter().enumerate().take(self.rows) {
            if *xi == 0.0 {
                continue;
            }
            let row = &self.w[i * self.cols..(i + 1) * self.cols];
            for (o, w) in y.iter_mut().zip(row) {
                *o += xi * w;
            }
        }
        y
    }
}

/// Layer norm over groups (RWKV's ln_x: one group per head).
fn group_norm(x: &mut [f32], groups: usize, weight: &[f32], bias: &[f32], eps: f32) {
    let width = x.len() / groups.max(1);
    for (g, chunk) in x.chunks_mut(width.max(1)).enumerate() {
        let mean = chunk.iter().sum::<f32>() / width as f32;
        let var = chunk.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / width as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for (j, v) in chunk.iter_mut().enumerate() {
            let c = g * width + j;
            *v = (*v - mean) * inv * weight[c] + bias[c];
        }
    }
}

/// Mamba-2's state-space duality layer: scalar decay per head, B and C shared within groups.
pub struct Mamba2 {
    pub in_proj: Linear,
    pub conv: Vec<f32>,
    pub conv_bias: Option<Vec<f32>>,
    pub kernel: usize,
    pub dt_bias: Vec<f32>,
    /// −exp(A_log), one per head.
    pub a: Vec<f32>,
    pub d: Vec<f32>,
    pub norm: Vec<f32>,
    pub eps: f32,
    pub out_proj: Linear,
    pub heads: usize,
    pub head_dim: usize,
    pub groups: usize,
    pub state: usize,
    /// Groups of the gated RMS norm (transformers: one over the whole width).
    pub norm_groups: usize,
    pub dt_limit: (f32, f32),
}

impl Mamba2 {
    pub fn inner(&self) -> usize {
        self.heads * self.head_dim
    }

    fn conv_dim(&self) -> usize {
        self.inner() + 2 * self.groups * self.state
    }

    /// The numbers each token's state takes: the convolution window and the SSM state.
    pub fn state_floats(&self) -> usize {
        (self.kernel - 1) * self.conv_dim() + self.heads * self.head_dim * self.state
    }

    pub fn forward(&self, x: &[f32], tokens: usize, window: &mut Vec<f32>, ssm: &mut Vec<f32>, record: bool) -> (Vec<f32>, Option<Memory>) {
        let (inner, cd, h, p, n, g) = (self.inner(), self.conv_dim(), self.heads, self.head_dim, self.state, self.groups);
        let width = inner + cd + h;
        let proj = self.in_proj.forward(x, tokens);
        let k = self.kernel;
        if window.len() != (k - 1) * cd {
            *window = vec![0f32; (k - 1) * cd];
        }
        if ssm.len() != h * p * n {
            *ssm = vec![0f32; h * p * n];
        }
        let mut mem = record.then(|| Memory::new(h, tokens));
        let mut out = vec![0f32; tokens * inner];
        let per_group = (h / g.max(1)).max(1);
        let mut xbc = vec![0f32; cd];
        for t in 0..tokens {
            let row = &proj[t * width..(t + 1) * width];
            let (z, rest) = row.split_at(inner);
            let (raw, dt_raw) = rest.split_at(cd);
            // Causal depthwise convolution over the window and this token, then SiLU.
            for c in 0..cd {
                let mut acc = self.conv_bias.as_ref().map_or(0.0, |b| b[c]);
                for j in 0..k - 1 {
                    acc += self.conv[c * k + j] * window[j * cd + c];
                }
                acc += self.conv[c * k + k - 1] * raw[c];
                xbc[c] = silu(acc);
            }
            window.drain(..cd.min(window.len()));
            window.extend_from_slice(raw);
            let (xs, bc) = xbc.split_at(inner);
            let (b, cm) = bc.split_at(g * n);
            let y = &mut out[t * inner..(t + 1) * inner];
            for head in 0..h {
                let dt = softplus(dt_raw[head] + self.dt_bias[head]).clamp(self.dt_limit.0, self.dt_limit.1);
                let da = (dt * self.a[head]).exp();
                let grp = (head / per_group).min(g - 1);
                let bg = &b[grp * n..(grp + 1) * n];
                let cg = &cm[grp * n..(grp + 1) * n];
                let mut size = 0f32;
                for j in 0..p {
                    let xv = xs[head * p + j];
                    let s = &mut ssm[(head * p + j) * n..(head * p + j + 1) * n];
                    let mut acc = 0f32;
                    for q in 0..n {
                        s[q] = da * s[q] + dt * xv * bg[q];
                        acc += s[q] * cg[q];
                        size += s[q] * s[q];
                    }
                    y[head * p + j] = acc + self.d[head] * xv;
                }
                if let Some(m) = mem.as_mut() {
                    m.decay[t * h + head] = da;
                    m.gate[t * h + head] = dt;
                    m.norm[t * h + head] = size.sqrt();
                }
            }
            // Gated RMS norm: y · silu(z), normalised in groups.
            for (v, zv) in y.iter_mut().zip(z) {
                *v *= silu(*zv);
            }
            let gw = inner / self.norm_groups.max(1);
            for (gi, chunk) in y.chunks_mut(gw.max(1)).enumerate() {
                let ms = chunk.iter().map(|v| v * v).sum::<f32>() / gw as f32;
                let inv = 1.0 / (ms + self.eps).sqrt();
                for (j, v) in chunk.iter_mut().enumerate() {
                    *v *= inv * self.norm[gi * gw + j];
                }
            }
        }
        (self.out_proj.forward(&out, tokens), mem)
    }
}

/// RWKV-4's time mix: one exponentially decaying average per channel (kept stable in log space).
pub struct Rwkv4 {
    pub mix_k: Vec<f32>,
    pub mix_v: Vec<f32>,
    pub mix_r: Vec<f32>,
    /// −exp(time_decay): the log of the fraction kept per token.
    pub decay: Vec<f32>,
    pub first: Vec<f32>,
    pub key: Linear,
    pub value: Linear,
    pub receptance: Linear,
    pub output: Linear,
}

/// RWKV-5.2 / 6's time mix: a matrix-valued state per head, with a gate and a group norm.
/// Version 6 makes the token shift and the decay depend on the input through small mixers.
pub struct Rwkv6 {
    pub heads: usize,
    /// v5: fixed token-shift mixes (k, v, r, g); v6: the base mixes (x, w, k, v, r, g).
    pub mix: Vec<Vec<f32>>,
    /// v6: the shift mixer (C × 5D, then 5 × D × C) and the decay mixer (C × D, D × C).
    pub maa: Option<(Dense, Vec<Dense>)>,
    pub decay_mix: Option<(Dense, Dense)>,
    /// v5: the decay itself, exp(−exp(time_decay)); v6: time_decay before the exponentials.
    pub decay: Vec<f32>,
    pub first: Vec<f32>,
    pub key: Linear,
    pub value: Linear,
    pub receptance: Linear,
    pub gate: Linear,
    pub output: Linear,
    pub ln_w: Vec<f32>,
    pub ln_b: Vec<f32>,
    pub eps: f32,
}

/// RWKV-7's time mix: a generalised delta rule on a per-head state matrix.
pub struct Rwkv7 {
    pub heads: usize,
    pub layer: usize,
    /// x_r, x_w, x_k, x_v, x_a, x_g.
    pub mix: Vec<Vec<f32>>,
    pub w0: Vec<f32>,
    pub w1: Dense,
    pub w2: Dense,
    pub a0: Vec<f32>,
    pub a1: Dense,
    pub a2: Dense,
    pub v0: Vec<f32>,
    pub v1: Option<(Dense, Dense)>,
    pub g1: Dense,
    pub g2: Dense,
    pub k_k: Vec<f32>,
    pub k_a: Vec<f32>,
    pub r_k: Vec<f32>,
    pub key: Linear,
    pub value: Linear,
    pub receptance: Linear,
    pub output: Linear,
    pub ln_w: Vec<f32>,
    pub ln_b: Vec<f32>,
    pub eps: f32,
}

pub enum Mixer {
    Mamba2(Mamba2),
    Rwkv4(Rwkv4),
    Rwkv6(Rwkv6),
    Rwkv7(Rwkv7),
}

/// The previous token's input for every position: the saved one, then this call's own rows.
fn shifted(x: &[f32], tokens: usize, c: usize, prev: &mut Vec<f32>) -> Vec<f32> {
    if prev.len() != c {
        *prev = vec![0f32; c];
    }
    let mut s = Vec::with_capacity(tokens * c);
    s.extend_from_slice(prev);
    if tokens > 1 {
        s.extend_from_slice(&x[..(tokens - 1) * c]);
    }
    prev.copy_from_slice(&x[(tokens - 1) * c..tokens * c]);
    s
}

/// `x + (shift − x) · mix`, the token shift's interpolation, for every row. RWKV 4 and 5 write
/// it as `x · m + shift · (1 − m)`: their loader stores `1 − m`.
fn lerp(x: &[f32], sx: &[f32], mix: &[f32], c: usize) -> Vec<f32> {
    x.iter().zip(sx).enumerate().map(|(i, (a, b))| a + (b - a) * mix[i % c]).collect()
}

impl Mixer {
    pub fn width(&self) -> usize {
        match self {
            Mixer::Mamba2(m) => m.out_proj.rows,
            Mixer::Rwkv4(m) => m.output.rows,
            Mixer::Rwkv6(m) => m.output.rows,
            Mixer::Rwkv7(m) => m.output.rows,
        }
    }

    /// Floats of recurrent state this layer keeps (the analogue of a KV cache, but constant).
    pub fn state_floats(&self) -> usize {
        match self {
            Mixer::Mamba2(m) => m.state_floats(),
            Mixer::Rwkv4(m) => m.mix_k.len() + 3 * m.key.rows,
            Mixer::Rwkv6(m) => m.mix[0].len() + m.key.rows * m.key.rows / m.heads.max(1),
            Mixer::Rwkv7(m) => m.mix[0].len() + m.key.rows * m.key.rows / m.heads.max(1),
        }
    }

    /// Runs `tokens` rows of the normed residual stream through the mixer, updating the state.
    pub fn forward(&self, x: &[f32], tokens: usize, keys: &mut Vec<f32>, values: &mut Vec<f32>, v_first: &mut Vec<f32>, record: bool) -> (Vec<f32>, Option<Memory>) {
        match self {
            Mixer::Mamba2(m) => m.forward(x, tokens, keys, values, record),
            Mixer::Rwkv4(m) => m.forward(x, tokens, keys, values, record),
            Mixer::Rwkv6(m) => m.forward(x, tokens, keys, values, record),
            Mixer::Rwkv7(m) => m.forward(x, tokens, keys, values, v_first, record),
        }
    }
}

impl Rwkv4 {
    fn forward(&self, x: &[f32], tokens: usize, prev: &mut Vec<f32>, state: &mut Vec<f32>, record: bool) -> (Vec<f32>, Option<Memory>) {
        let c = self.mix_k.len();
        let a = self.key.rows;
        let sx = shifted(x, tokens, c, prev);
        let k = self.key.forward(&lerp(x, &sx, &self.mix_k, c), tokens);
        let v = self.value.forward(&lerp(x, &sx, &self.mix_v, c), tokens);
        let r = self.receptance.forward(&lerp(x, &sx, &self.mix_r, c), tokens);
        if state.len() != 3 * a {
            *state = [vec![0f32; a], vec![0f32; a], vec![-1e38f32; a]].concat();
        }
        let mut mem = record.then(|| Memory::new(a, tokens));
        let mut out = vec![0f32; tokens * a];
        for t in 0..tokens {
            for ch in 0..a {
                let (aa, bb, pp) = (state[ch], state[a + ch], state[2 * a + ch]);
                let (kk, vv) = (k[t * a + ch], v[t * a + ch]);
                let ww = self.first[ch] + kk;
                let p = pp.max(ww);
                let (e1, e2) = ((pp - p).exp(), (ww - p).exp());
                let wkv = (e1 * aa + e2 * vv) / (e1 * bb + e2);
                let rr = sigmoid(r[t * a + ch]);
                out[t * a + ch] = rr * wkv;
                let ww = self.decay[ch] + pp;
                let p = ww.max(kk);
                let (e1, e2) = ((ww - p).exp(), (kk - p).exp());
                state[ch] = e1 * aa + e2 * vv;
                state[a + ch] = e1 * bb + e2;
                state[2 * a + ch] = p;
                if let Some(m) = mem.as_mut() {
                    m.decay[t * a + ch] = self.decay[ch].exp();
                    m.gate[t * a + ch] = rr;
                    m.norm[t * a + ch] = (state[ch] / state[a + ch].max(1e-30)).abs();
                }
            }
        }
        (self.output.forward(&out, tokens), mem)
    }
}

impl Rwkv6 {
    fn forward(&self, x: &[f32], tokens: usize, prev: &mut Vec<f32>, state: &mut Vec<f32>, record: bool) -> (Vec<f32>, Option<Memory>) {
        let c = self.mix[0].len();
        let (h, n) = (self.heads, c / self.heads.max(1));
        let sx = shifted(x, tokens, c, prev);
        // Inputs to each projection: fixed (v5) or input-dependent (v6) interpolations.
        let (mut xw, mut xk, mut xv, mut xr, mut xg) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        match &self.maa {
            None => {
                xk = lerp(x, &sx, &self.mix[0], c);
                xv = lerp(x, &sx, &self.mix[1], c);
                xr = lerp(x, &sx, &self.mix[2], c);
                xg = lerp(x, &sx, &self.mix[3], c);
            }
            Some((w1, w2)) => {
                for t in 0..tokens {
                    let xt = &x[t * c..(t + 1) * c];
                    let dx: Vec<f32> = sx[t * c..(t + 1) * c].iter().zip(xt).map(|(s, a)| s - a).collect();
                    let xxx: Vec<f32> = xt.iter().zip(&dx).zip(&self.mix[0]).map(|((a, d), m)| a + d * m).collect();
                    let hidden: Vec<f32> = w1.apply(&xxx).into_iter().map(f32::tanh).collect();
                    let dm = w1.cols / 5;
                    let outs = [&mut xw, &mut xk, &mut xv, &mut xr, &mut xg];
                    for (i, o) in outs.into_iter().enumerate() {
                        let m = w2[i].apply(&hidden[i * dm..(i + 1) * dm]);
                        o.extend(xt.iter().zip(&dx).enumerate().map(|(j, (a, d))| a + d * (self.mix[i + 1][j] + m[j])));
                    }
                }
            }
        }
        let r = self.receptance.forward(&xr, tokens);
        let k = self.key.forward(&xk, tokens);
        let v = self.value.forward(&xv, tokens);
        let g: Vec<f32> = self.gate.forward(&xg, tokens).into_iter().map(silu).collect();
        if state.len() != h * n * n {
            *state = vec![0f32; h * n * n];
        }
        let mut mem = record.then(|| Memory::new(c, tokens));
        let mut out = vec![0f32; tokens * c];
        let mut w = vec![0f32; c];
        for t in 0..tokens {
            match &self.decay_mix {
                None => w.copy_from_slice(&self.decay),
                Some((d1, d2)) => {
                    let hid: Vec<f32> = d1.apply(&xw[t * c..(t + 1) * c]).into_iter().map(f32::tanh).collect();
                    let dd = d2.apply(&hid);
                    for j in 0..c {
                        w[j] = (-(self.decay[j] + dd[j]).exp()).exp();
                    }
                }
            }
            for head in 0..h {
                let s = &mut state[head * n * n..(head + 1) * n * n];
                for i in 0..n {
                    let ci = head * n + i;
                    let (ri, ki) = (r[t * c + ci], k[t * c + ci]);
                    let u = self.first[ci];
                    let mut size = 0f32;
                    for j in 0..n {
                        let a = ki * v[t * c + head * n + j];
                        out[t * c + head * n + j] += ri * (u * a + s[i * n + j]);
                        s[i * n + j] = a + w[ci] * s[i * n + j];
                        size += s[i * n + j] * s[i * n + j];
                    }
                    if let Some(m) = mem.as_mut() {
                        m.decay[t * c + ci] = w[ci];
                        m.gate[t * c + ci] = ri;
                        m.norm[t * c + ci] = size.sqrt();
                    }
                }
            }
            let o = &mut out[t * c..(t + 1) * c];
            group_norm(o, h, &self.ln_w, &self.ln_b, self.eps);
            for (ov, gv) in o.iter_mut().zip(&g[t * c..(t + 1) * c]) {
                *ov *= gv;
            }
        }
        (self.output.forward(&out, tokens), mem)
    }
}

impl Rwkv7 {
    fn forward(&self, x: &[f32], tokens: usize, prev: &mut Vec<f32>, state: &mut Vec<f32>, v_first: &mut Vec<f32>, record: bool) -> (Vec<f32>, Option<Memory>) {
        let c = self.mix[0].len();
        let (h, n) = (self.heads, c / self.heads.max(1));
        let sx = shifted(x, tokens, c, prev);
        let inputs: Vec<Vec<f32>> = self.mix.iter().map(|m| lerp(x, &sx, m, c)).collect();
        let r = self.receptance.forward(&inputs[0], tokens);
        let mut k = self.key.forward(&inputs[2], tokens);
        let mut v = self.value.forward(&inputs[3], tokens);
        if self.layer == 0 {
            *v_first = v.clone();
        }
        if state.len() != h * n * n {
            *state = vec![0f32; h * n * n];
        }
        let mut mem = record.then(|| Memory::new(c, tokens));
        let mut out = vec![0f32; tokens * c];
        for t in 0..tokens {
            let row = |m: &[f32]| m[t * c..(t + 1) * c].to_vec();
            let wl = self.w2.apply(&self.w1.apply(&row(&inputs[1])).into_iter().map(f32::tanh).collect::<Vec<_>>());
            let w: Vec<f32> = (0..c).map(|j| (-0.606531 * sigmoid(self.w0[j] + wl[j])).exp()).collect();
            let al = self.a2.apply(&self.a1.apply(&row(&inputs[4])));
            let a: Vec<f32> = (0..c).map(|j| sigmoid(self.a0[j] + al[j])).collect();
            let g = self.g2.apply(&self.g1.apply(&row(&inputs[5])).into_iter().map(sigmoid).collect::<Vec<_>>());
            let kt = &mut k[t * c..(t + 1) * c];
            // kk: the key scaled by k_k and normalised per head; then k is pulled towards a.
            let mut kk: Vec<f32> = kt.iter().zip(&self.k_k).map(|(a, b)| a * b).collect();
            for head in kk.chunks_mut(n) {
                let norm = head.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                head.iter_mut().for_each(|v| *v /= norm);
            }
            for j in 0..c {
                kt[j] *= 1.0 + (a[j] - 1.0) * self.k_a[j];
            }
            if let (Some((v1, v2)), true) = (&self.v1, self.layer > 0 && v_first.len() == tokens * c) {
                let vm = v2.apply(&v1.apply(&row(&inputs[3])));
                for j in 0..c {
                    let mix = sigmoid(self.v0[j] + vm[j]);
                    let vf = v_first[t * c + j];
                    v[t * c + j] += (vf - v[t * c + j]) * mix;
                }
            }
            let rt = &r[t * c..(t + 1) * c];
            let vt = &v[t * c..(t + 1) * c];
            let o = &mut out[t * c..(t + 1) * c];
            for head in 0..h {
                let s = &mut state[head * n * n..(head + 1) * n * n];
                let b = head * n;
                // state = state·diag(w) + (state·(−kk))·(kk·a)ᵀ + v·kᵀ   (rows: value index)
                for i in 0..n {
                    let srow = &mut s[i * n..(i + 1) * n];
                    let sa: f32 = (0..n).map(|j| srow[j] * -kk[b + j]).sum();
                    let mut y = 0f32;
                    for j in 0..n {
                        srow[j] = srow[j] * w[b + j] + sa * kk[b + j] * a[b + j] + vt[b + i] * kt[b + j];
                        y += srow[j] * rt[b + j];
                    }
                    o[b + i] = y;
                }
                if let Some(m) = mem.as_mut() {
                    for j in 0..n {
                        let size: f32 = (0..n).map(|i| s[i * n + j] * s[i * n + j]).sum();
                        m.decay[t * c + b + j] = w[b + j];
                        m.gate[t * c + b + j] = rt[b + j];
                        m.norm[t * c + b + j] = size.sqrt();
                    }
                }
            }
            group_norm(o, h, &self.ln_w, &self.ln_b, self.eps);
            for head in 0..h {
                let b = head * n;
                let bonus: f32 = (0..n).map(|j| rt[b + j] * kt[b + j] * self.r_k[b + j]).sum();
                for j in 0..n {
                    o[b + j] = (o[b + j] + bonus * vt[b + j]) * g[b + j];
                }
            }
        }
        (self.output.forward(&out, tokens), mem)
    }
}

/// RWKV's channel mix (its feed-forward): token shift, squared ReLU, and (v4–v6) a receptance gate.
pub struct ChannelMix {
    pub mix_k: Vec<f32>,
    pub mix_r: Option<Vec<f32>>,
    pub key: Linear,
    pub value: Linear,
    pub receptance: Option<Linear>,
}

impl ChannelMix {
    pub fn forward(&self, x: &[f32], tokens: usize, prev: &mut Vec<f32>) -> Vec<f32> {
        let c = self.mix_k.len();
        let sx = shifted(x, tokens, c, prev);
        let k: Vec<f32> = self.key.forward(&lerp(x, &sx, &self.mix_k, c), tokens).into_iter().map(|v| v.max(0.0).powi(2)).collect();
        let mut out = self.value.forward(&k, tokens);
        if let (Some(rw), Some(mr)) = (&self.receptance, &self.mix_r) {
            let r = rw.forward(&lerp(x, &sx, mr, c), tokens);
            for (o, rv) in out.iter_mut().zip(r) {
                *o *= sigmoid(rv);
            }
        }
        out
    }
}
