//! The small operations a transformer is made of: normalisation, positions, activations.

use modeldive_core::Json;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NormKind {
    /// Root-mean-square normalisation (Llama, Mistral, Qwen, Gemma...).
    Rms,
    /// Layer normalisation: subtract the mean, divide by the standard deviation.
    Layer,
}

#[derive(Debug, Clone)]
pub struct Norm {
    pub kind: NormKind,
    pub weight: Option<Vec<f32>>,
    pub bias: Option<Vec<f32>>,
    /// Gemma stores the weight as an offset from one: the scale is (1 + w).
    pub offset: bool,
    pub eps: f32,
}

impl Norm {
    /// Normalise each row of `width` values in place.
    pub fn apply(&self, x: &mut [f32], width: usize) {
        if width == 0 {
            return;
        }
        for row in x.chunks_mut(width) {
            let n = row.len() as f32;
            let mean = if self.kind == NormKind::Layer { row.iter().sum::<f32>() / n } else { 0.0 };
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
            let scale = 1.0 / (var + self.eps).sqrt();
            for (i, v) in row.iter_mut().enumerate() {
                let mut y = (*v - mean) * scale;
                if let Some(&w) = self.weight.as_deref().and_then(|w| w.get(i)) {
                    y *= if self.offset { 1.0 + w } else { w };
                }
                if let Some(&b) = self.bias.as_deref().and_then(|b| b.get(i)) {
                    y += b;
                }
                *v = y;
            }
        }
    }

    pub fn width(&self) -> Option<usize> {
        self.weight.as_ref().map(Vec::len)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activation {
    Silu,
    GeluTanh,
    Gelu,
    Relu,
    /// Squared ReLU (some Nemotron-style models).
    Relu2,
    /// Hyperbolic tangent (BERT's pooler, classifier heads).
    Tanh,
    /// `x · sigmoid(1.702 x)` (OpenAI CLIP).
    QuickGelu,
}

impl Activation {
    pub fn from_name(name: &str) -> Activation {
        match name {
            "gelu_pytorch_tanh" | "gelu_new" | "gelu_fast" | "gelu_tanh" | "gelu_approx" | "quick_gelu_tanh" => Activation::GeluTanh,
            "gelu" | "gelu_exact" => Activation::Gelu,
            "relu" => Activation::Relu,
            "relu2" | "relu_squared" => Activation::Relu2,
            "tanh" => Activation::Tanh,
            "quick_gelu" => Activation::QuickGelu,
            _ => Activation::Silu,
        }
    }

    #[inline]
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Activation::Silu => x / (1.0 + (-x).exp()),
            Activation::GeluTanh => 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh()),
            Activation::Gelu => 0.5 * x * (1.0 + erf(x / std::f32::consts::SQRT_2)),
            Activation::Relu => x.max(0.0),
            Activation::Tanh => x.tanh(),
            Activation::QuickGelu => x / (1.0 + (-1.702 * x).exp()),
            Activation::Relu2 => {
                let r = x.max(0.0);
                r * r
            }
        }
    }
}

/// The error function, to float precision (Numerical Recipes' erfc approximation).
pub fn erf(x: f32) -> f32 {
    let z = x.abs() as f64;
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = -z * z - 1.265_512_23
        + t * (1.000_023_68 + t * (0.374_091_96 + t * (0.096_784_18 + t * (-0.186_288_06 + t * (0.278_868_07 + t * (-1.135_203_98 + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    let erfc = t * poly.exp();
    let v = (1.0 - erfc) as f32;
    if x >= 0.0 {
        v
    } else {
        -v
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RopeStyle {
    /// Pairs (i, i + d/2): Llama, Mistral, Qwen, NeoX and most others.
    Half,
    /// Pairs (2i, 2i + 1): GPT-J, Cohere, GLM, and GGUF files of Llama-family models.
    Interleaved,
}

/// Rotary position embedding for one kind of layer.
#[derive(Debug, Clone)]
pub struct Rope {
    /// How many of each head's dimensions are rotated (the rest pass through).
    pub dims: usize,
    pub inv_freq: Vec<f64>,
    /// Used past `long_from` positions (LongRoPE switches to long factors there).
    pub long_inv_freq: Option<(usize, Vec<f64>)>,
    /// Dynamic NTK scaling parameters: `(theta, factor, original_max_positions)`.
    pub dynamic: Option<(f64, f64, usize)>,
    pub style: RopeStyle,
    /// Multiplies cos and sin (YaRN and LongRoPE's attention factor).
    pub scaling: f32,
    /// M-RoPE (Qwen2-VL): how many frequencies follow the temporal, height and width positions
    /// (`mrope_section`); empty for ordinary rotary positions.
    pub sections: Vec<usize>,
}

fn float(c: &Json, key: &str) -> Option<f64> {
    c.get(key).and_then(Json::as_f64)
}

impl Rope {
    /// Build from a rotary description (`rope_scaling` / `rope_parameters`) and the base settings.
    pub fn new(head_dim: usize, partial: f64, theta: f64, scaling: Option<&Json>, max_positions: usize, style: RopeStyle) -> Result<Rope, String> {
        let mut dims = ((head_dim as f64 * partial) as usize).max(2);
        dims -= dims % 2;
        let base: Vec<f64> = (0..dims / 2).map(|i| 1.0 / theta.powf(2.0 * i as f64 / dims as f64)).collect();
        let mut rope = Rope { dims, inv_freq: base.clone(), long_inv_freq: None, dynamic: None, style, scaling: 1.0, sections: Vec::new() };
        let Some(s) = scaling else { return Ok(rope) };
        let kind = s.get("rope_type").or_else(|| s.get("type")).and_then(Json::as_str).unwrap_or("default");
        let factor = float(s, "factor").unwrap_or(1.0);
        if let Some(sec) = s.get("mrope_section").and_then(Json::as_array) {
            rope.sections = sec.iter().filter_map(Json::as_i64).map(|v| v.max(0) as usize).collect();
            if rope.sections.iter().sum::<usize>() != dims / 2 {
                return Err(format!("M-RoPE sections {:?} that do not cover {} frequencies", rope.sections, dims / 2));
            }
        }
        if kind == "proportional" {
            // Gemma 4: frequencies for a share of the angles, spaced over the whole head; the rest do not turn.
            let proportion = float(s, "partial_rotary_factor").unwrap_or(1.0);
            let angles = (proportion * head_dim as f64 / 2.0) as usize;
            rope.dims = head_dim;
            rope.inv_freq = (0..head_dim / 2).map(|i| if i < angles { 1.0 / theta.powf(2.0 * i as f64 / head_dim as f64) / factor } else { 0.0 }).collect();
            return Ok(rope);
        }
        match kind {
            "default" | "" | "mrope" => {}
            "linear" => rope.inv_freq.iter_mut().for_each(|f| *f /= factor),
            "dynamic" => {
                let original = float(s, "original_max_position_embeddings").unwrap_or(max_positions as f64).max(1.0) as usize;
                rope.dynamic = Some((theta, factor.max(1.0), original));
            }
            "llama3" => {
                let low = float(s, "low_freq_factor").unwrap_or(1.0);
                let high = float(s, "high_freq_factor").unwrap_or(4.0);
                let original = float(s, "original_max_position_embeddings").unwrap_or(8192.0);
                let (low_wavelen, high_wavelen) = (original / low, original / high);
                for f in rope.inv_freq.iter_mut() {
                    let wavelen = 2.0 * std::f64::consts::PI / *f;
                    if wavelen > low_wavelen {
                        *f /= factor;
                    } else if wavelen >= high_wavelen {
                        let smooth = (original / wavelen - low) / (high - low);
                        *f = (1.0 - smooth) * *f / factor + smooth * *f;
                    }
                }
            }
            "yarn" => {
                let original = float(s, "original_max_position_embeddings").unwrap_or(max_positions as f64);
                let get_mscale = |scale: f64, m: f64| if scale <= 1.0 { 1.0 } else { 0.1 * m * scale.ln() + 1.0 };
                let attention_factor = match (float(s, "attention_factor"), float(s, "mscale"), float(s, "mscale_all_dim")) {
                    (Some(a), ..) => a,
                    (None, Some(m), Some(all)) if m != 0.0 && all != 0.0 => get_mscale(factor, m) / get_mscale(factor, all),
                    _ => get_mscale(factor, 1.0),
                };
                let beta_fast = float(s, "beta_fast").unwrap_or(32.0);
                let beta_slow = float(s, "beta_slow").unwrap_or(1.0);
                let d = dims as f64;
                let correction = |rotations: f64| d * (original / (rotations * 2.0 * std::f64::consts::PI)).ln() / (2.0 * theta.ln());
                let truncate = s.get("truncate").and_then(Json::as_bool).unwrap_or(true);
                let (mut low, mut high) = (correction(beta_fast), correction(beta_slow));
                if truncate {
                    low = low.floor();
                    high = high.ceil();
                }
                let (low, mut high) = (low.max(0.0), high.min(d - 1.0));
                if low == high {
                    high += 0.001;
                }
                rope.inv_freq = (0..dims / 2)
                    .map(|i| {
                        let pos_freq = theta.powf(2.0 * i as f64 / d);
                        let extrapolation = 1.0 / pos_freq;
                        let interpolation = 1.0 / (factor * pos_freq);
                        let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
                        let keep = 1.0 - ramp;
                        interpolation * (1.0 - keep) + extrapolation * keep
                    })
                    .collect();
                rope.scaling = attention_factor as f32;
            }
            "longrope" | "su" => {
                let original = float(s, "original_max_position_embeddings").unwrap_or(max_positions as f64);
                let factors = |key: &str| -> Vec<f64> { s.get(key).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).collect() };
                let (short, long) = (factors("short_factor"), factors("long_factor"));
                let scale = max_positions as f64 / original;
                rope.scaling = float(s, "attention_factor").unwrap_or(if scale <= 1.0 { 1.0 } else { (1.0 + scale.ln() / original.ln()).sqrt() }) as f32;
                let with = |fs: &[f64]| -> Vec<f64> { base.iter().enumerate().map(|(i, b)| b / fs.get(i).copied().unwrap_or(1.0)).collect() };
                if !short.is_empty() {
                    rope.inv_freq = with(&short);
                }
                if !long.is_empty() {
                    rope.long_inv_freq = Some((original as usize, with(&long)));
                }
            }
            other => return Err(format!("the {other} rotary scaling")),
        }
        Ok(rope)
    }

    /// M-RoPE: rotate with a (temporal, height, width) position, frequency `i` following the
    /// axis whose section holds it (transformers' `apply_multimodal_rotary_pos_emb`).
    pub fn apply_3d(&self, x: &mut [f32], heads: usize, head_dim: usize, position: [usize; 3]) {
        let half = self.dims / 2;
        let mut axis = Vec::with_capacity(half);
        for (a, &n) in self.sections.iter().enumerate() {
            axis.extend(std::iter::repeat_n(a.min(2), n));
        }
        axis.resize(half, 0);
        let angles: Vec<(f32, f32)> = (0..half)
            .map(|i| {
                let angle = position[axis[i]] as f64 * self.inv_freq[i];
                ((angle.sin() as f32) * self.scaling, (angle.cos() as f32) * self.scaling)
            })
            .collect();
        for h in 0..heads {
            let v = &mut x[h * head_dim..h * head_dim + self.dims];
            for (i, &(sin, cos)) in angles.iter().enumerate() {
                let (a_at, b_at) = match self.style {
                    RopeStyle::Half => (i, i + half),
                    RopeStyle::Interleaved => (2 * i, 2 * i + 1),
                };
                let (a, b) = (v[a_at], v[b_at]);
                v[a_at] = a * cos - b * sin;
                v[b_at] = b * cos + a * sin;
            }
        }
    }

    /// Effective inverse frequencies for sequence length `total` (handling Dynamic NTK and LongRoPE).
    pub fn inv_freq_for(&self, total: usize) -> std::borrow::Cow<'_, [f64]> {
        if let Some((theta, factor, orig)) = self.dynamic {
            if total > orig && orig > 0 {
                let scale = ((factor * total as f64 / orig as f64) - (factor - 1.0)).max(1e-6);
                let exp = self.dims as f64 / (self.dims as f64 - 2.0).max(1.0);
                let base = theta * scale.powf(exp);
                let half = self.dims / 2;
                let inv: Vec<f64> = (0..half).map(|i| 1.0 / base.powf(2.0 * i as f64 / self.dims as f64)).collect();
                return std::borrow::Cow::Owned(inv);
            }
        }
        if let Some((from, ref long)) = self.long_inv_freq {
            if total > from {
                return std::borrow::Cow::Borrowed(long);
            }
        }
        std::borrow::Cow::Borrowed(&self.inv_freq)
    }

    /// Re-rotate already-cached keys in-place from `old_inv` to `new_inv` so KV cache phases stay
    /// 100% consistent when LongRoPE or Dynamic NTK transitions across `original_max_position_embeddings`.
    pub fn rerotate_cache(&self, keys: &mut [f32], kv_heads: usize, head_dim: usize, start_pos: usize, old_inv: &[f64], new_inv: &[f64]) {
        let half = self.dims / 2;
        if half == 0 || kv_heads == 0 || head_dim < self.dims {
            return;
        }
        let stride = kv_heads * head_dim;
        let tokens = keys.len() / stride;
        let mut angles = [(0f32, 1f32); 128];
        let mut heap_angles = Vec::new();
        for t in 0..tokens {
            let pos = (start_pos + t) as f64;
            let pairs: &mut [(f32, f32)] = if half <= angles.len() {
                &mut angles[..half]
            } else {
                heap_angles.resize(half, (0.0, 1.0));
                &mut heap_angles
            };
            for i in 0..half {
                let delta = pos * (new_inv[i] - old_inv[i]);
                pairs[i] = (delta.sin() as f32, delta.cos() as f32);
            }
            let row = &mut keys[t * stride..(t + 1) * stride];
            for h in 0..kv_heads {
                let v = &mut row[h * head_dim..h * head_dim + self.dims];
                match self.style {
                    RopeStyle::Half => {
                        for (i, &(sin, cos)) in pairs.iter().enumerate() {
                            let (a, b) = (v[i], v[i + half]);
                            v[i] = a * cos - b * sin;
                            v[i + half] = b * cos + a * sin;
                        }
                    }
                    RopeStyle::Interleaved => {
                        for (i, &(sin, cos)) in pairs.iter().enumerate() {
                            let (a, b) = (v[2 * i], v[2 * i + 1]);
                            v[2 * i] = a * cos - b * sin;
                            v[2 * i + 1] = b * cos + a * sin;
                        }
                    }
                }
            }
        }
    }

    /// Rotate the first `dims` dimensions of every head of one token's vector.
    /// Precomputes `(sin, cos)` once per token outside the head loop (eliminating 32–128× redundant trig calls).
    pub fn apply(&self, x: &mut [f32], heads: usize, head_dim: usize, position: usize, total: usize) {
        let inv = self.inv_freq_for(total);
        let half = (self.dims / 2).min(inv.len());
        if half == 0 || heads == 0 {
            return;
        }
        let mut stack = [(0f32, 1f32); 128];
        let mut heap = Vec::new();
        let angles: &mut [(f32, f32)] = if half <= stack.len() {
            &mut stack[..half]
        } else {
            heap.resize(half, (0.0, 1.0));
            &mut heap
        };
        let pos = position as f64;
        for (i, &f) in inv.iter().enumerate().take(half) {
            let angle = pos * f;
            angles[i] = ((angle.sin() as f32) * self.scaling, (angle.cos() as f32) * self.scaling);
        }
        for h in 0..heads {
            let v = &mut x[h * head_dim..h * head_dim + self.dims];
            match self.style {
                RopeStyle::Half => {
                    for (i, &(sin, cos)) in angles.iter().enumerate() {
                        let (a, b) = (v[i], v[i + half]);
                        v[i] = a * cos - b * sin;
                        v[i + half] = b * cos + a * sin;
                    }
                }
                RopeStyle::Interleaved => {
                    for (i, &(sin, cos)) in angles.iter().enumerate() {
                        let (a, b) = (v[2 * i], v[2 * i + 1]);
                        v[2 * i] = a * cos - b * sin;
                        v[2 * i + 1] = b * cos + a * sin;
                    }
                }
            }
        }
    }
}

/// ALiBi slopes, as BLOOM computes them.
pub fn alibi_slopes(heads: usize) -> Vec<f32> {
    let closest = 1usize << (usize::BITS - 1 - heads.leading_zeros());
    let base = 2f64.powf(-(2f64.powf(-((closest as f64).log2() - 3.0))));
    let mut slopes: Vec<f32> = (1..=closest).map(|p| base.powi(p as i32) as f32).collect();
    if closest != heads {
        let extra = 2f64.powf(-(2f64.powf(-((2.0 * closest as f64).log2() - 3.0))));
        slopes.extend((0..heads - closest).map(|i| extra.powi((2 * i + 1) as i32) as f32));
    }
    slopes
}

/// MPT's slopes: 1 / 2^(max_bias · k / n), reordered when the head count is not a power of two.
pub fn mpt_alibi_slopes(heads: usize, max_bias: f64) -> Vec<f32> {
    let padded = heads.next_power_of_two();
    let slopes: Vec<f32> = (1..=padded).map(|k| (1.0 / 2f64.powf(k as f64 * max_bias / padded as f64)) as f32).collect();
    if padded == heads {
        return slopes;
    }
    slopes.iter().skip(1).step_by(2).chain(slopes.iter().step_by(2)).copied().take(heads).collect()
}

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn vvexpf(y: *mut f32, x: *const f32, n: *const i32);
    fn vDSP_vsadd(a: *const f32, ia: isize, b: *const f32, c: *mut f32, ic: isize, n: usize);
    fn vDSP_sve(a: *const f32, ia: isize, c: *mut f32, n: usize);
    fn vDSP_vsmul(a: *const f32, ia: isize, b: *const f32, c: *mut f32, ic: isize, n: usize);
}

pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        x.iter_mut().for_each(|v| *v = 0.0);
        return;
    }
    #[cfg(target_os = "macos")]
    if x.len() >= 64 && x.len() < i32::MAX as usize && max.is_finite() {
        // Long rows (attention over thousands of pixels): Accelerate's vector exp and sums.
        let n = x.len();
        let neg = -max;
        unsafe {
            vDSP_vsadd(x.as_ptr(), 1, &neg, x.as_mut_ptr(), 1, n);
            vvexpf(x.as_mut_ptr(), x.as_ptr(), &(n as i32));
            let mut sum = 0f32;
            vDSP_sve(x.as_ptr(), 1, &mut sum, n);
            let inv = 1.0 / sum;
            vDSP_vsmul(x.as_ptr(), 1, &inv, x.as_mut_ptr(), 1, n);
        }
        return;
    }
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}
