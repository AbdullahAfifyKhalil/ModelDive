//! Hadamard rotation & incoherent processing (`HadamardOp`, `RotationPlan`).

use super::*;

// ---------------------------------------------------------------------------------------------
// Hadamard rotation (QuaRot / SpinQuant R1, offline part).

/// An orthogonal n×n matrix: `D · (H_{2^k} ⊗ R_m)` for n = 2^k·m, H the normalised Sylvester
/// Hadamard matrix, R_m a seeded random orthogonal matrix (identity when m = 1) and D random
/// signs (QuaRot's randomised Hadamard; QuaRot uses fixed Hadamard tables for m = 12, 20, 28…,
/// here R_m is random instead).
#[cfg(test)]
pub fn random_hadamard(n: usize, seed: u64) -> Vec<f32> {
    // Widths K·2^k with a known order-K Hadamard matrix (QuaRot / quip-sharp tables: 12, 20, 28,
    // 36, 52, 60, 108, …, 172): a true Hadamard matrix with random signs, no random odd factor.
    if !n.is_power_of_two() && modeldive_core::quip::has_hadamard(n) {
        return table_hadamard(n, seed);
    }
    let mut k = 1usize;
    while n.is_multiple_of(k * 2) {
        k *= 2;
    }
    let m = n / k;
    let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut gauss = || {
        let u1 = ((next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        let u2 = ((next() >> 11) as f64) / (1u64 << 53) as f64;
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    };
    // R_m by Gram–Schmidt of Gaussian rows.
    let mut r = vec![0f64; m * m];
    if m == 1 {
        r[0] = 1.0;
    } else {
        for i in 0..m {
            let mut v: Vec<f64> = (0..m).map(|_| gauss()).collect();
            for j in 0..i {
                let d: f64 = (0..m).map(|c| v[c] * r[j * m + c]).sum();
                (0..m).for_each(|c| v[c] -= d * r[j * m + c]);
            }
            let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            (0..m).for_each(|c| r[i * m + c] = v[c] / nrm);
        }
    }
    let signs: Vec<f64> = (0..n).map(|_| if gauss() < 0.0 { -1.0 } else { 1.0 }).collect();
    let h = 1.0 / (k as f64).sqrt();
    let mut q = vec![0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            let had = if ((i / m) & (j / m)).count_ones().is_multiple_of(2) { h } else { -h };
            q[i * n + j] = (signs[i] * had * r[(i % m) * m + j % m]) as f32;
        }
    }
    q
}

/// diag(random signs) · H_n / √n with H_n from quip-sharp's `matmul_hadU` (Sylvester ⊗ table).
#[cfg(test)]
pub fn table_hadamard(n: usize, seed: u64) -> Vec<f32> {
    let mut q = vec![0f32; n * n];
    (0..n).for_each(|i| q[i * n + i] = 1.0);
    modeldive_core::quip::had_u(&mut q, n, false);
    // Rows of had_u(I) are H's columns; transpose to H, then sign the rows.
    let mut h = vec![0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            h[i * n + j] = q[j * n + i];
        }
    }
    let signs = crate::weights::quip::signs(n, seed ^ 0x51A7);
    for (i, row) in h.chunks_mut(n).enumerate() {
        row.iter_mut().for_each(|v| *v *= signs[i]);
    }
    h
}

/// Streaming in-place $O(n \log n)$ orthogonal Hadamard operator $Q = \text{diag}(s) \cdot H_n$:
/// stores only $O(n + m^2)$ parameters instead of a dense $n \times n$ matrix, matching
/// `random_hadamard(n, seed)` identically while applying right-multiply ($A \cdot Q$) and
/// left-transpose multiply ($Q^\top \cdot W$) in place.
pub(super) enum HadamardKind {
    Pow2,
    Table,
    Factor { k: usize, m: usize, r: Vec<f32> },
}

pub(super) struct HadamardOp {
    n: usize,
    signs: Vec<f32>,
    kind: HadamardKind,
}

impl HadamardOp {
    pub(super) fn new(n: usize, seed: u64) -> HadamardOp {
        if !n.is_power_of_two() && modeldive_core::quip::has_hadamard(n) {
            return HadamardOp { n, signs: crate::weights::quip::signs(n, seed ^ 0x51A7), kind: HadamardKind::Table };
        }
        let mut k = 1usize;
        while n > 0 && n.is_multiple_of(k * 2) {
            k *= 2;
        }
        let m = n / k.max(1);
        let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut gauss = || {
            let u1 = ((next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            let u2 = ((next() >> 11) as f64) / (1u64 << 53) as f64;
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        };
        let mut r = vec![0f64; m * m];
        if m == 1 {
            r[0] = 1.0;
        } else {
            for i in 0..m {
                let mut v: Vec<f64> = (0..m).map(|_| gauss()).collect();
                for j in 0..i {
                    let d: f64 = (0..m).map(|c| v[c] * r[j * m + c]).sum();
                    (0..m).for_each(|c| v[c] -= d * r[j * m + c]);
                }
                let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-30);
                (0..m).for_each(|c| r[i * m + c] = v[c] / nrm);
            }
        }
        let signs: Vec<f32> = (0..n).map(|_| if gauss() < 0.0 { -1.0 } else { 1.0 }).collect();
        let kind = if m == 1 {
            HadamardKind::Pow2
        } else {
            HadamardKind::Factor { k, m, r: r.into_iter().map(|v| v as f32).collect() }
        };
        HadamardOp { n, signs, kind }
    }

    fn fwht_pow2(row: &mut [f32]) {
        let n = row.len();
        let mut step = 1usize;
        while step < n {
            let pair = step * 2;
            let mut base = 0;
            while base < n {
                for off in 0..step {
                    let a = row[base + off];
                    let b = row[base + off + step];
                    row[base + off] = a + b;
                    row[base + off + step] = a - b;
                }
                base += pair;
            }
            step = pair;
        }
        let inv = 1.0 / (n as f32).sqrt();
        row.iter_mut().for_each(|v| *v *= inv);
    }

    /// In-place `A ← A · Q` for row-major `A` (`rows × n`).
    pub(super) fn apply_right(&self, a: &mut [f32]) {
        let n = self.n;
        if n == 0 || a.is_empty() {
            return;
        }
        match &self.kind {
            HadamardKind::Pow2 => {
                for row in a.chunks_exact_mut(n) {
                    for (x, &s) in row.iter_mut().zip(&self.signs) {
                        *x *= s;
                    }
                    Self::fwht_pow2(row);
                }
            }
            HadamardKind::Table => {
                for row in a.chunks_exact_mut(n) {
                    for (x, &s) in row.iter_mut().zip(&self.signs) {
                        *x *= s;
                    }
                    modeldive_core::quip::had_u(row, n, true);
                }
            }
            HadamardKind::Factor { k, m, r } => {
                let (k, m) = (*k, *m);
                let inv = 1.0 / (k as f32).sqrt();
                let mut tmp = vec![0f32; m];
                for row in a.chunks_exact_mut(n) {
                    for (x, &s) in row.iter_mut().zip(&self.signs) {
                        *x *= s;
                    }
                    // FWHT across the `k` chunks of width `m`.
                    let mut step = 1usize;
                    while step < k {
                        let pair = step * 2;
                        let mut base = 0;
                        while base < k {
                            for off in 0..step {
                                let (ca, cb) = ((base + off) * m, (base + off + step) * m);
                                for j in 0..m {
                                    let u = row[ca + j];
                                    let v = row[cb + j];
                                    row[ca + j] = u + v;
                                    row[cb + j] = u - v;
                                }
                            }
                            base += pair;
                        }
                        step = pair;
                    }
                    // Multiply each width-`m` chunk on the right by `R_m` and scale by `1/√k`.
                    for chunk in row.chunks_exact_mut(m) {
                        for j in 0..m {
                            let mut acc = 0f32;
                            for i in 0..m {
                                acc += chunk[i] * r[i * m + j];
                            }
                            tmp[j] = acc * inv;
                        }
                        chunk.copy_from_slice(&tmp);
                    }
                }
            }
        }
    }

    /// In-place `W ← Qᵀ · W` for row-major `W` (`n × cols`).
    pub(super) fn apply_left_t(&self, w: &mut [f32], cols: usize) {
        let n = self.n;
        if n == 0 || cols == 0 || w.is_empty() {
            return;
        }
        if matches!(self.kind, HadamardKind::Pow2) {
            for (r, &s) in self.signs.iter().enumerate() {
                if s < 0.0 {
                    w[r * cols..(r + 1) * cols].iter_mut().for_each(|v| *v = -*v);
                }
            }
            // Cache-sequential row butterflies along axis 0 (zero transpose!).
            let mut step = 1usize;
            while step < n {
                let pair = step * 2;
                let mut base = 0;
                while base < n {
                    for off in 0..step {
                        let (ra, rb) = (base + off, base + off + step);
                        let (lo, hi) = w.split_at_mut(rb * cols);
                        let row_a = &mut lo[ra * cols..(ra + 1) * cols];
                        let row_b = &mut hi[..cols];
                        for (x, y) in row_a.iter_mut().zip(row_b.iter_mut()) {
                            let (u, v) = (*x, *y);
                            *x = u + v;
                            *y = u - v;
                        }
                    }
                    base += pair;
                }
                step = pair;
            }
            let inv = 1.0 / (n as f32).sqrt();
            w.iter_mut().for_each(|v| *v *= inv);
            return;
        }
        // Tiled column-to-row transform (64 columns at a time -> <= 2 MiB scratch).
        const TILE: usize = 64;
        let mut buf = vec![0f32; TILE * n];
        let mut c0 = 0;
        while c0 < cols {
            let ch = TILE.min(cols - c0);
            for r in 0..n {
                for j in 0..ch {
                    buf[j * n + r] = w[r * cols + c0 + j];
                }
            }
            self.apply_right(&mut buf[..ch * n]);
            for r in 0..n {
                for j in 0..ch {
                    w[r * cols + c0 + j] = buf[j * n + r];
                }
            }
            c0 += ch;
        }
    }

    /// Calibration statistics of a rotated input: `x' = (x / γ) · Q`, so `H' = Qᵀ Γ⁻¹ H Γ⁻¹ Q`.
    pub(super) fn apply_stat(&self, st: &mut Stat, g: &[f32]) {
        let n = g.len();
        let inv: Vec<f32> = g.iter().map(|v| if *v != 0.0 { 1.0 / v } else { 0.0 }).collect();
        if !st.h.is_empty() {
            for i in 0..n {
                let ii = inv[i];
                for j in 0..n {
                    st.h[i * n + j] *= ii * inv[j];
                }
            }
            self.apply_right(&mut st.h);
            self.apply_left_t(&mut st.h, n);
        }
        if !st.x.is_empty() {
            st.x.chunks_mut(n).for_each(|row| row.iter_mut().zip(&inv).for_each(|(v, k)| *v *= k));
            self.apply_right(&mut st.x);
        }
    }
}

/// Lightweight streaming plan for QuaRot Hadamard rotation (stores only tensor name rules +
/// `O(n)` FWHT operator, never copying the model's weights into RAM).
pub(super) struct RotationPlan {
    n: usize,
    pub(super) op: HadamardOp,
    pub(super) untied: bool,
    /// Matrix name → preceding RMSNorm weight tensor name fused into its input columns.
    input_norm: HashMap<String, String>,
    /// Calibration input key → preceding RMSNorm weight tensor name.
    pub(super) stat_norm: HashMap<String, String>,
    /// Matrix names whose output rows are left-multiplied by `Qᵀ` (`o_proj`, `down_proj`).
    output_rot: HashSet<String>,
    /// Bias names right-multiplied by `Q`.
    bias_rot: HashSet<String>,
    /// Norm names fused away (replaced by all-1 vectors on read).
    fused_norms: HashSet<String>,
}

impl RotationPlan {
    pub(super) fn plan(shapes: &HashMap<String, Vec<u64>>, config: &Json, seed: u64) -> Result<RotationPlan> {
        let mt = config.get("model_type").and_then(Json::as_str).unwrap_or("");
        if mt.starts_with("gemma") || !shapes.contains_key("model.embed_tokens.weight") || !shapes.contains_key("model.norm.weight") {
            bail!("Hadamard rotation supports Llama-style decoders with RMSNorm (model.embed_tokens, model.layers.N, model.norm); this model is {mt}");
        }
        let n = shapes["model.embed_tokens.weight"][1] as usize;
        let op = HadamardOp::new(n, seed);
        let mut input_norm = HashMap::new();
        let mut stat_norm = HashMap::new();
        let mut output_rot = HashSet::new();
        let mut bias_rot = HashSet::new();
        let mut fused_norms = HashSet::new();
        let layers = (0..).take_while(|i| shapes.contains_key(&format!("model.layers.{i}.input_layernorm.weight"))).count();
        for l in 0..layers {
            let pre = format!("model.layers.{l}");
            for (norm, group) in [("input_layernorm", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"].as_slice()), ("post_attention_layernorm", ["mlp.gate_proj", "mlp.up_proj"].as_slice())] {
                let nn = format!("{pre}.{norm}.weight");
                if shapes.contains_key(&format!("{pre}.{norm}.bias")) {
                    bail!("Hadamard rotation needs RMSNorm (found a norm bias in {pre})");
                }
                for lin in group {
                    let wn = format!("{pre}.{lin}.weight");
                    if !shapes.contains_key(&wn) {
                        bail!("Hadamard rotation: {wn} missing (Llama-style layers only)");
                    }
                    input_norm.insert(wn, nn.clone());
                }
                stat_norm.insert(format!("{pre}.{}.weight", group[0]), nn.clone());
                fused_norms.insert(nn);
            }
            for lin in ["self_attn.o_proj", "mlp.down_proj"] {
                let wn = format!("{pre}.{lin}.weight");
                if !shapes.contains_key(&wn) {
                    bail!("Hadamard rotation: {wn} missing");
                }
                output_rot.insert(wn);
                let bn = format!("{pre}.{lin}.bias");
                if shapes.contains_key(&bn) {
                    bias_rot.insert(bn);
                }
            }
        }
        let untied = !shapes.contains_key("lm_head.weight");
        input_norm.insert("lm_head.weight".into(), "model.norm.weight".into());
        fused_norms.insert("model.norm.weight".into());
        Ok(RotationPlan { n, op, untied, input_norm, stat_norm, output_rot, bias_rot, fused_norms })
    }

    /// Reads one tensor from `read_src` and applies its QuaRot Hadamard rotation on the fly.
    pub(super) fn read_rotated(&self, name: &str, shapes: &HashMap<String, Vec<u64>>, read_src: &dyn Fn(&str) -> Result<Vec<f32>>) -> Result<Vec<f32>> {
        if self.fused_norms.contains(name) {
            return Ok(vec![1.0; self.n]);
        }
        if name == "model.embed_tokens.weight" {
            let mut w = read_src(name)?;
            self.op.apply_right(&mut w);
            return Ok(w);
        }
        if let Some(nn) = self.input_norm.get(name) {
            let g = read_src(nn)?;
            let mut w = if name == "lm_head.weight" && self.untied {
                read_src("model.embed_tokens.weight")?
            } else {
                read_src(name)?
            };
            w.chunks_mut(self.n).for_each(|row| row.iter_mut().zip(&g).for_each(|(v, k)| *v *= k));
            self.op.apply_right(&mut w);
            return Ok(w);
        }
        if self.output_rot.contains(name) {
            let cols = shapes.get(name).and_then(|s| s.get(1)).copied().unwrap_or(0) as usize;
            let mut w = read_src(name)?;
            self.op.apply_left_t(&mut w, cols);
            return Ok(w);
        }
        if self.bias_rot.contains(name) {
            let mut b = read_src(name)?;
            self.op.apply_right(&mut b);
            return Ok(b);
        }
        read_src(name)
    }
}

// ---------------------------------------------------------------------------------------------
// Calibration statistics.

#[derive(Default)]
pub(super) struct Stat {
    /// Σ x xᵀ (GPTQ), cols × cols.
    pub(super) h: Vec<f32>,
    /// Kept input rows (AWQ), tokens × cols.
    pub(super) x: Vec<f32>,
    /// Largest |x| per input column (SmoothQuant).
    pub(super) amax: Vec<f32>,
    pub(super) tokens: usize,
}

/// The tensor whose input a linear shares (q/k/v read the same normed hidden state; gate/up too).
pub(super) fn input_key(name: &str) -> String {
    for (a, b) in [("k_proj.", "q_proj."), ("v_proj.", "q_proj."), ("up_proj.", "gate_proj."), (".key.", ".query."), (".value.", ".query."), (".w3.", ".w1.")] {
        if name.contains(a) {
            return name.replacen(a, b, 1);
        }
    }
    name.to_string()
}

pub(super) fn layer_of(name: &str) -> Option<usize> {
    name.split('.').find_map(|p| p.parse::<usize>().ok())
}

pub(super) fn collect(model: &crate::model::Model, ids: &[u32], o: &HqOptions, wanted: &HashSet<String>, progress: &dyn Fn(f64, &str), base: f64, span: f64) -> Result<HashMap<String, Stat>> {
    use crate::model::{Controls, Record, Trace};
    let chunk = o.chunk.max(8).min(model.max_positions.max(8));
    let n = (ids.len() / chunk).min(o.chunks.max(1)).max(1);
    let run = |c: usize| -> Result<()> {
        let start = c * chunk;
        let part = &ids[start..(start + chunk).min(ids.len())];
        let mut cache = model.new_cache();
        let mut trace = Trace::default();
        model.forward(part, &mut cache, &Controls::default(), Record::default(), &mut trace)?;
        Ok(())
    };
    collect_with(n, &run, o, wanted, progress, base, span)
}

/// Calibration inputs other than text: pictures through a ViT-family classifier or recordings
/// through a speech encoder (wav2vec 2.0 / HuBERT / WavLM).
pub(super) enum Media {
    Vision(Box<crate::vit::Vit>, Vec<std::path::PathBuf>),
    Speech(Box<crate::speech::Speech>, Vec<std::path::PathBuf>),
}

pub(super) fn media_files(list: &[String], exts: &[&str]) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for p in list {
        let p = std::path::PathBuf::from(p);
        if p.is_dir() {
            let mut v: Vec<_> = std::fs::read_dir(&p).map(|d| d.flatten().map(|e| e.path()).filter(|f| f.extension().is_some_and(|x| exts.contains(&x.to_string_lossy().to_ascii_lowercase().as_str()))).collect()).unwrap_or_default();
            v.sort();
            out.extend(v);
        } else {
            out.push(p);
        }
    }
    out
}

pub(super) fn collect_media(m: &Media, o: &HqOptions, wanted: &HashSet<String>, progress: &dyn Fn(f64, &str), base: f64, span: f64) -> Result<HashMap<String, Stat>> {
    match m {
        Media::Vision(v, files) => {
            let run = |i: usize| -> Result<()> {
                let img = crate::image::open(&files[i])?;
                v.classify(&img, crate::vit::Focus::Class, |_| {})?;
                Ok(())
            };
            collect_with(files.len(), &run, o, wanted, progress, base, span)
        }
        Media::Speech(sp, files) => {
            let run = |i: usize| -> Result<()> {
                let samples = crate::audio::load_rate(&files[i], 16000)?;
                sp.forward(&samples, &[], |_, _| {})?;
                Ok(())
            };
            collect_with(files.len(), &run, o, wanted, progress, base, span)
        }
    }
}

pub(super) fn collect_with(n: usize, run: &dyn Fn(usize) -> Result<()>, o: &HqOptions, wanted: &HashSet<String>, progress: &dyn Fn(f64, &str), base: f64, span: f64) -> Result<HashMap<String, Stat>> {
    let acc: Arc<Mutex<HashMap<String, Stat>>> = Arc::new(Mutex::new(HashMap::new()));
    let sink = acc.clone();
    let want = wanted.clone();
    let gptq = matches!(o.method, Method::Gptq | Method::Exl2 | Method::Quip);
    let sq = o.method == Method::SmoothQuant;
    let tap: Arc<crate::linear::Tap> = Arc::new(move |name: &str, x: &[f32], tokens: usize| {
        if !want.contains(name) {
            return;
        }
        let key = input_key(name);
        if key != name && want.contains(&key) {
            return;
        }
        let cols = x.len() / tokens.max(1);
        let mut m = sink.lock().unwrap();
        let s = m.entry(key).or_default();
        if gptq {
            if s.h.is_empty() {
                s.h = vec![0f32; cols * cols];
            }
            modeldive_analysis::linalg::sgemm(true, false, cols, cols, tokens, 2.0, x, x, 1.0, &mut s.h);
        } else if sq {
            if s.amax.is_empty() {
                s.amax = vec![0f32; cols];
            }
            for row in x.chunks_exact(cols) {
                s.amax.iter_mut().zip(row).for_each(|(a, v)| *a = a.max(v.abs()));
            }
        } else {
            s.x.extend_from_slice(x);
        }
        s.tokens += tokens;
    });
    let guard = crate::linear::TapGuard::install(tap);
    for c in 0..n {
        modeldive_core::stop::check()?;
        run(c)?;
        progress(base + span * (c + 1) as f64 / n as f64, &format!("calibration chunk {} of {n}", c + 1));
    }
    drop(guard);
    let mut m = std::mem::take(&mut *acc.lock().unwrap());
    for s in m.values_mut() {
        let k = 1.0 / s.tokens.max(1) as f32;
        s.h.iter_mut().for_each(|v| *v *= k);
    }
    Ok(m)
}

