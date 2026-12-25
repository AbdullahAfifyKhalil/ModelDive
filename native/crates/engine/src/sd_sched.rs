//! diffusers' samplers for latent diffusion, read from `scheduler_config.json`: DDIM, PNDM
//! (PLMS steps), Euler, Euler ancestral, DPM-Solver++ 2M (optionally on Karras sigmas) and
//! LCM; epsilon, v-prediction and sample targets; leading / trailing / linspace spacing,
//! `steps_offset`, the zero-terminal-SNR beta rescale. Arithmetic follows diffusers: tables in
//! f64 (numpy) rounded to f32, per-element updates in f32 (torch).

use modeldive_core::{bail, Json, Result};

use crate::sd_rng::TorchGen;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Ddim,
    Pndm,
    Euler,
    EulerAncestral,
    DpmPP2M,
    Lcm,
}

pub const KINDS: [Kind; 6] = [Kind::Euler, Kind::EulerAncestral, Kind::DpmPP2M, Kind::Ddim, Kind::Pndm, Kind::Lcm];

impl Kind {
    pub fn from_class(name: &str) -> Option<Kind> {
        Some(match name {
            "DDIMScheduler" => Kind::Ddim,
            "PNDMScheduler" => Kind::Pndm,
            "EulerDiscreteScheduler" => Kind::Euler,
            "EulerAncestralDiscreteScheduler" => Kind::EulerAncestral,
            "DPMSolverMultistepScheduler" => Kind::DpmPP2M,
            "LCMScheduler" => Kind::Lcm,
            _ => return None,
        })
    }

    pub fn from_short(name: &str) -> Option<Kind> {
        Some(match name.to_ascii_lowercase().as_str() {
            "ddim" => Kind::Ddim,
            "pndm" | "plms" => Kind::Pndm,
            "euler" => Kind::Euler,
            "euler_a" | "euler-a" | "euler_ancestral" => Kind::EulerAncestral,
            "dpm" | "dpm++" | "dpmpp_2m" | "dpmpp" | "dpmpp_2m_karras" => Kind::DpmPP2M,
            "lcm" => Kind::Lcm,
            _ => return Kind::from_class(name),
        })
    }

    pub fn class(self) -> &'static str {
        match self {
            Kind::Ddim => "DDIMScheduler",
            Kind::Pndm => "PNDMScheduler",
            Kind::Euler => "EulerDiscreteScheduler",
            Kind::EulerAncestral => "EulerAncestralDiscreteScheduler",
            Kind::DpmPP2M => "DPMSolverMultistepScheduler",
            Kind::Lcm => "LCMScheduler",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Kind::Ddim => "DDIM",
            Kind::Pndm => "PNDM",
            Kind::Euler => "Euler",
            Kind::EulerAncestral => "Euler ancestral",
            Kind::DpmPP2M => "DPM++ 2M",
            Kind::Lcm => "LCM",
        }
    }

    /// Samplers that draw fresh noise every step.
    pub fn stochastic(self) -> bool {
        matches!(self, Kind::EulerAncestral | Kind::Lcm)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Prediction {
    Epsilon,
    V,
    Sample,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spacing {
    Leading,
    Trailing,
    Linspace,
}

/// The settings a scheduler is built from.
#[derive(Debug, Clone)]
pub struct Config {
    pub kind: Kind,
    pub train_steps: usize,
    pub beta_start: f64,
    pub beta_end: f64,
    pub beta_schedule: String,
    pub prediction: Prediction,
    pub spacing: Spacing,
    /// Whether the config named the spacing (otherwise each sampler uses its own default).
    pub spacing_given: bool,
    pub steps_offset: usize,
    /// `None`: the sampler's own default (on for DDIM and LCM, off for PNDM).
    pub set_alpha_to_one: Option<bool>,
    pub zero_snr: bool,
    pub karras: bool,
    /// Clip the clean-sample estimate to ±range (`None`: the sampler's default, on for DDIM).
    pub clip_sample: Option<bool>,
    pub clip_range: f32,
    pub original_steps: usize,
    pub timestep_scaling: f64,
}

fn num(c: &Json, k: &str, d: f64) -> f64 {
    c.get(k).and_then(Json::as_f64).unwrap_or(d)
}

fn flag(c: &Json, k: &str, d: bool) -> bool {
    c.get(k).and_then(Json::as_bool).unwrap_or(d)
}

impl Config {
    pub fn from_json(c: &Json) -> Result<Config> {
        let class = c.get("_class_name").and_then(Json::as_str).unwrap_or("PNDMScheduler");
        let Some(kind) = Kind::from_class(class) else { bail!("The scheduler {class} is not supported; DDIM, PNDM, Euler, Euler ancestral, DPM-Solver++ and LCM are") };
        let prediction = match c.get("prediction_type").and_then(Json::as_str).unwrap_or("epsilon") {
            "v_prediction" => Prediction::V,
            "sample" => Prediction::Sample,
            _ => Prediction::Epsilon,
        };
        let default_spacing = if matches!(kind, Kind::DpmPP2M | Kind::Euler | Kind::EulerAncestral) { "linspace" } else { "leading" };
        let spacing_given = c.get("timestep_spacing").and_then(Json::as_str).is_some();
        let spacing = match c.get("timestep_spacing").and_then(Json::as_str).unwrap_or(default_spacing) {
            "trailing" => Spacing::Trailing,
            "linspace" => Spacing::Linspace,
            _ => Spacing::Leading,
        };
        Ok(Config {
            kind,
            train_steps: num(c, "num_train_timesteps", 1000.0).max(1.0) as usize,
            beta_start: num(c, "beta_start", 0.00085),
            beta_end: num(c, "beta_end", 0.012),
            beta_schedule: c.get("beta_schedule").and_then(Json::as_str).unwrap_or("scaled_linear").to_string(),
            prediction,
            spacing,
            spacing_given,
            steps_offset: num(c, "steps_offset", 0.0).max(0.0) as usize,
            set_alpha_to_one: c.get("set_alpha_to_one").and_then(Json::as_bool),
            zero_snr: flag(c, "rescale_betas_zero_snr", false),
            karras: flag(c, "use_karras_sigmas", false),
            clip_sample: c.get("clip_sample").and_then(Json::as_bool),
            clip_range: num(c, "clip_sample_range", 1.0) as f32,
            original_steps: num(c, "original_inference_steps", 50.0).max(1.0) as usize,
            timestep_scaling: num(c, "timestep_scaling", 10.0),
        })
    }

    /// The same schedule driven by another sampler (diffusers' `from_config`).
    pub fn with_kind(&self, kind: Kind) -> Config {
        let mut c = self.clone();
        c.kind = kind;
        if !c.spacing_given {
            c.spacing = if matches!(kind, Kind::DpmPP2M | Kind::Euler | Kind::EulerAncestral) { Spacing::Linspace } else { Spacing::Leading };
        }
        c
    }
}

/// `alphas_cumprod` in float32, as diffusers keeps it.
pub fn alphas_cumprod(c: &Config) -> Result<Vec<f32>> {
    let n = c.train_steps;
    if n < 2 {
        bail!("train_steps must be at least 2 (got {n})");
    }
    let mut betas: Vec<f32> = match c.beta_schedule.as_str() {
        "scaled_linear" => {
            let (a, b) = (c.beta_start.max(0.0).sqrt() as f32, c.beta_end.max(0.0).sqrt() as f32);
            (0..n).map(|i| a + (b - a) * (i as f32 / (n - 1) as f32)).map(|v| v * v).collect()
        }
        "linear" => {
            let (a, b) = (c.beta_start as f32, c.beta_end as f32);
            (0..n).map(|i| a + (b - a) * (i as f32 / (n - 1) as f32)).collect()
        }
        "squaredcos_cap_v2" => {
            let f = |t: f64| ((t + 0.008) / 1.008 * std::f64::consts::FRAC_PI_2).cos().powi(2);
            (0..n).map(|i| (1.0 - f((i + 1) as f64 / n as f64) / f(i as f64 / n as f64)).min(0.999) as f32).collect()
        }
        other => bail!("The beta schedule {other:?} is not supported"),
    };
    if c.zero_snr {
        // Shift and scale sqrt(alphas_cumprod) so the last step has zero signal.
        let alphas: Vec<f32> = betas.iter().map(|b| 1.0 - b).collect();
        let mut acc = 1f32;
        let mut sqrt_ac: Vec<f32> = alphas
            .iter()
            .map(|a| {
                acc *= a;
                acc.max(0.0).sqrt()
            })
            .collect();
        let (first, last) = (sqrt_ac[0], sqrt_ac[n - 1]);
        let span = first - last;
        if span.abs() > 1e-12 {
            for v in &mut sqrt_ac {
                *v = (*v - last) * first / span;
            }
        }
        let ac: Vec<f32> = sqrt_ac.iter().map(|v| v * v).collect();
        let mut prev = 1f32;
        betas = ac
            .iter()
            .map(|&a| {
                let b = if prev > 1e-12 { (1.0 - a / prev).clamp(0.0, 1.0) } else { 1.0 };
                prev = a;
                b
            })
            .collect();
    }
    let mut acc = 1f32;
    let min_ac = (2f32).powi(-24);
    let ac: Vec<f32> = betas
        .iter()
        .map(|b| {
            acc *= 1.0 - b;
            // Keep alphas_cumprod strictly positive across all schedulers (DDIM/PNDM/DPM++2M/LCM/Euler).
            acc.clamp(min_ac, 1.0)
        })
        .collect();
    Ok(ac)
}

fn interp(x: f64, table: &[f64]) -> f64 {
    let n = table.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 || x <= 0.0 {
        return table[0];
    }
    if x >= (n - 1) as f64 {
        return table[n - 1];
    }
    let i = x.floor() as usize;
    let f = x - i as f64;
    table[i] + (table[i + 1] - table[i]) * f
}

fn sigma_to_t(sigma: f64, log_sigmas: &[f64]) -> f64 {
    let ls = sigma.max(1e-10).ln();
    let n = log_sigmas.len();
    if n < 2 {
        return 0.0;
    }
    let low = log_sigmas.iter().rposition(|&l| ls - l >= 0.0).unwrap_or(0).min(n - 2);
    let (l, h) = (log_sigmas[low], log_sigmas[low + 1]);
    let w = if (l - h).abs() > 1e-30 { ((l - ls) / (l - h)).clamp(0.0, 1.0) } else { 0.0 };
    (1.0 - w) * low as f64 + w * (low + 1) as f64
}

fn karras(sigma_min: f64, sigma_max: f64, steps: usize) -> Vec<f64> {
    let rho = 7.0;
    let (lo, hi) = (sigma_min.powf(1.0 / rho), sigma_max.powf(1.0 / rho));
    (0..steps).map(|i| if steps == 1 { 0.0 } else { i as f64 / (steps - 1) as f64 }).map(|r| (hi + r * (lo - hi)).powf(rho)).collect()
}

/// numpy's `round` (half to even).
fn round_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 {
        2.0 * (x / 2.0).round()
    } else {
        r
    }
}

pub struct Scheduler {
    pub config: Config,
    pub ac: Vec<f32>,
    /// What the UNet is told, one per step.
    pub timesteps: Vec<f32>,
    /// Karras-style samplers: one sigma per step plus the final one.
    pub sigmas: Vec<f32>,
    pub init_noise_sigma: f32,
    final_ac: f32,
    step_ratio: usize,
    index: usize,
    // PNDM.
    ets: Vec<Vec<f32>>,
    counter: usize,
    cur_sample: Option<Vec<f32>>,
    // DPM-Solver++.
    x0s: Vec<Vec<f32>>,
    lower_order: usize,
}

/// One sampler step's result.
pub struct StepOut {
    pub prev: Vec<f32>,
    /// The sampler's estimate of the clean latent at this step.
    pub denoised: Vec<f32>,
}

impl Scheduler {
    pub fn new(config: Config, steps: usize) -> Result<Scheduler> {
        if config.train_steps < 2 {
            bail!("train_steps must be at least 2 (got {})", config.train_steps);
        }
        if steps == 0 || steps > config.train_steps {
            bail!("Steps must be between 1 and {}", config.train_steps);
        }
        let ac = alphas_cumprod(&config)?;
        let n = config.train_steps;
        let final_ac = if config.set_alpha_to_one.unwrap_or(matches!(config.kind, Kind::Ddim | Kind::Lcm)) { 1.0 } else { ac[0] };
        let step_ratio = n / steps;
        let mut sigmas = Vec::new();
        let mut init_noise_sigma = 1.0;
        let off = config.steps_offset as f64;
        let ts: Vec<f64> = match config.kind {
            Kind::Ddim | Kind::Pndm => {
                let base: Vec<f64> = match config.spacing {
                    Spacing::Leading => (0..steps).map(|i| round_even((i * step_ratio) as f64) + off).collect(),
                    Spacing::Trailing => {
                        let r = n as f64 / steps as f64;
                        (0..steps).map(|i| round_even(n as f64 - i as f64 * r) - 1.0).rev().collect()
                    }
                    Spacing::Linspace => (0..steps).map(|i| round_even(if steps == 1 { 0.0 } else { i as f64 * (n - 1) as f64 / (steps - 1) as f64 })).collect(),
                };
                if config.kind == Kind::Pndm {
                    // skip_prk_steps: the last but one step is repeated, then all reversed.
                    let mut v: Vec<f64> = base[..steps - 1].to_vec();
                    if steps >= 2 {
                        v.push(base[steps - 2]);
                    }
                    v.push(base[steps - 1]);
                    v.into_iter().rev().collect()
                } else {
                    base.into_iter().rev().collect()
                }
            }
            Kind::Euler | Kind::EulerAncestral => {
                let ts: Vec<f64> = match config.spacing {
                    Spacing::Linspace => (0..steps).map(|i| (if steps == 1 { 0.0 } else { i as f64 * (n - 1) as f64 / (steps - 1) as f64 }) as f32 as f64).rev().collect(),
                    Spacing::Leading => (0..steps).map(|i| round_even((i * step_ratio) as f64) + off).rev().collect(),
                    Spacing::Trailing => {
                        let r = n as f64 / steps as f64;
                        (0..steps).map(|i| round_even(n as f64 - i as f64 * r) - 1.0).collect()
                    }
                };
                let full: Vec<f64> = ac.iter().map(|&a| ((1.0 - a as f64) / a as f64).sqrt()).collect();
                let log_sigmas: Vec<f64> = full.iter().map(|s| s.ln()).collect();
                let mut s: Vec<f64> = ts.iter().map(|&t| interp(t, &full)).collect();
                let ts = if config.karras && config.kind == Kind::Euler {
                    s = karras(s[s.len() - 1], s[0], steps);
                    s.iter().map(|&x| sigma_to_t(x, &log_sigmas)).collect()
                } else {
                    ts
                };
                sigmas = s.iter().map(|&x| x as f32).collect();
                sigmas.push(0.0);
                let max = sigmas.iter().cloned().fold(0f32, f32::max);
                init_noise_sigma = if matches!(config.spacing, Spacing::Linspace | Spacing::Trailing) { max } else { (max * max + 1.0).sqrt() };
                ts
            }
            Kind::DpmPP2M => {
                let ts: Vec<f64> = match config.spacing {
                    Spacing::Linspace => (0..=steps).map(|i| round_even(i as f64 * (n - 1) as f64 / steps as f64)).rev().take(steps).collect(),
                    Spacing::Leading => {
                        let r = n / (steps + 1);
                        (0..=steps).map(|i| round_even((i * r) as f64) + off).rev().take(steps).collect()
                    }
                    Spacing::Trailing => {
                        let r = n as f64 / steps as f64;
                        (0..steps).map(|i| round_even(n as f64 - i as f64 * r) - 1.0).collect()
                    }
                };
                let full: Vec<f64> = ac.iter().map(|&a| ((1.0 - a as f64) / a as f64).sqrt()).collect();
                let log_sigmas: Vec<f64> = full.iter().map(|s| s.ln()).collect();
                let (s, ts): (Vec<f64>, Vec<f64>) = if config.karras {
                    let s = karras(full[0], full[n - 1], steps);
                    let t = s.iter().map(|&x| round_even(sigma_to_t(x, &log_sigmas))).collect();
                    (s, t)
                } else {
                    (ts.iter().map(|&t| interp(t, &full)).collect(), ts)
                };
                sigmas = s.iter().map(|&x| x as f32).collect();
                sigmas.push(0.0);
                ts
            }
            Kind::Lcm => {
                if config.original_steps == 0 {
                    bail!("LCM original_steps must be at least 1");
                }
                let k = n / config.original_steps;
                if k < 1 {
                    bail!("LCM original_steps ({}) exceeds train_steps ({n})", config.original_steps);
                }
                let origin: Vec<usize> = (1..=config.original_steps).map(|i| i * k - 1).rev().collect();
                if steps > origin.len() {
                    bail!("LCM takes at most {} steps", origin.len());
                }
                (0..steps).map(|i| origin[(i as f64 * origin.len() as f64 / steps as f64).floor() as usize] as f64).collect()
            }
        };
        let timesteps = ts.iter().map(|&t| t as f32).collect();
        Ok(Scheduler { config, ac, timesteps, sigmas, init_noise_sigma, final_ac, step_ratio, index: 0, ets: Vec::new(), counter: 0, cur_sample: None, x0s: Vec::new(), lower_order: 0 })
    }

    pub fn steps(&self) -> usize {
        self.timesteps.len()
    }

    /// The noise level at step `i` as a sigma (`sqrt((1 − ᾱ) / ᾱ)`), for curves.
    pub fn sigma_at(&self, i: usize) -> f32 {
        if !self.sigmas.is_empty() {
            return self.sigmas.get(i).copied().unwrap_or(0.0);
        }
        let t = self.timesteps.get(i).copied().unwrap_or(0.0).clamp(0.0, (self.ac.len() - 1) as f32) as usize;
        ((1.0 - self.ac[t]) / self.ac[t]).sqrt()
    }

    /// Drop the first steps (image to image: start part-way along the schedule).
    pub fn skip(&mut self, first: usize) {
        let first = first.min(self.timesteps.len());
        self.timesteps.drain(..first);
        if !self.sigmas.is_empty() {
            self.sigmas.drain(..first);
        }
    }

    /// Image to image: drop the steps a `strength` skips (diffusers' `get_timesteps` +
    /// `set_begin_index`). Returns how many were dropped.
    pub fn start_at(&mut self, strength: f32) -> usize {
        // PNDM (skip_prk_steps) repeats one timestep: its schedule is one longer than the steps asked for.
        let n = self.timesteps.len();
        let steps = if self.config.kind == Kind::Pndm && n > 1 { n - 1 } else { n };
        let init_t = ((steps as f32 * strength.clamp(0.0, 1.0)) as usize).min(steps);
        let start = steps.saturating_sub(init_t);
        self.skip(start);
        start
    }

    /// Standard-UNet inpainting after step `i`: outside the mask (`mask` is one latent plane,
    /// 1 = repaint) the original latent comes back, re-noised to the next step's level.
    pub fn inpaint_blend(&self, x: &mut [f32], init: &[f32], noise: &[f32], mask: &[f32], i: usize) {
        if mask.is_empty() {
            return;
        }
        let proper = if i + 1 < self.steps() { self.add_noise(init, noise, i + 1) } else { init.to_vec() };
        let plane = mask.len();
        for (j, v) in x.iter_mut().enumerate() {
            let m = mask[j % plane];
            *v = (1.0 - m) * proper[j] + m * *v;
        }
    }

    /// What the UNet reads at step `i`.
    pub fn scale_input(&self, x: &[f32], i: usize) -> Vec<f32> {
        match self.config.kind {
            Kind::Euler | Kind::EulerAncestral => {
                let s = self.sigmas[i];
                let d = (s * s + 1.0).sqrt();
                x.iter().map(|v| v / d).collect()
            }
            _ => x.to_vec(),
        }
    }

    /// `add_noise` at step `i` of the (possibly shortened) schedule.
    pub fn add_noise(&self, x: &[f32], noise: &[f32], i: usize) -> Vec<f32> {
        match self.config.kind {
            Kind::Euler | Kind::EulerAncestral | Kind::DpmPP2M if !self.sigmas.is_empty() && self.config.kind != Kind::DpmPP2M => {
                let s = self.sigmas[i];
                x.iter().zip(noise).map(|(a, n)| a + n * s).collect()
            }
            Kind::DpmPP2M => {
                let s = self.sigmas[i];
                let alpha = 1.0 / (s * s + 1.0).sqrt();
                let sig = s * alpha;
                x.iter().zip(noise).map(|(a, n)| alpha * a + sig * n).collect()
            }
            _ => {
                let t = self.timesteps[i] as usize;
                let a = self.ac[t.min(self.ac.len() - 1)];
                let (sa, sb) = (a.sqrt(), (1.0 - a).sqrt());
                x.iter().zip(noise).map(|(v, n)| sa * v + sb * n).collect()
            }
        }
    }

    fn clips(&self) -> bool {
        match self.config.kind {
            Kind::Ddim => self.config.clip_sample.unwrap_or(true),
            Kind::Lcm => self.config.clip_sample.unwrap_or(false),
            _ => false,
        }
    }

    /// DDIM / LCM: the clean estimate (clipped when configured) and the noise.
    fn x0_eps(&self, mo: &[f32], x: &[f32], a: f32) -> (Vec<f32>, Vec<f32>) {
        let (mut x0, eps) = self.x0_eps_raw(mo, x, a);
        if self.clips() {
            let r = self.config.clip_range;
            // diffusers keeps the unclipped noise (`use_clipped_model_output` is off).
            x0.iter_mut().for_each(|v| *v = v.clamp(-r, r));
        }
        (x0, eps)
    }

    fn x0_eps_raw(&self, mo: &[f32], x: &[f32], a: f32) -> (Vec<f32>, Vec<f32>) {
        let a = a.clamp((2f32).powi(-24), 1.0);
        let sa = a.sqrt().max(1e-12);
        let sb = (1.0 - a).max(0.0).sqrt();
        match self.config.prediction {
            Prediction::Epsilon => (x.iter().zip(mo).map(|(x, e)| (x - sb * e) / sa).collect(), mo.to_vec()),
            Prediction::Sample => {
                let sb_safe = sb.max(1e-12);
                (mo.to_vec(), x.iter().zip(mo).map(|(x, p)| (x - sa * p) / sb_safe).collect())
            }
            Prediction::V => (x.iter().zip(mo).map(|(x, v)| sa * x - sb * v).collect(), x.iter().zip(mo).map(|(x, v)| sa * v + sb * x).collect()),
        }
    }

    fn ac_at(&self, t: i64) -> f32 {
        if t >= 0 {
            self.ac[(t as usize).min(self.ac.len() - 1)]
        } else {
            self.final_ac
        }
    }

    /// One step from `x` given the model output; `gen` supplies the ancestral noise.
    pub fn step(&mut self, mo: &[f32], x: &[f32], gen: &mut TorchGen) -> Result<StepOut> {
        let i = self.index;
        if i >= self.timesteps.len() {
            bail!("The sampler has no steps left");
        }
        let t = self.timesteps[i];
        let out = match self.config.kind {
            Kind::Ddim => {
                let a = self.ac_at(t as i64);
                let ap = self.ac_at(t as i64 - self.step_ratio as i64);
                let (x0, eps) = self.x0_eps(mo, x, a);
                let (sap, sbp) = (ap.sqrt(), (1.0 - ap).sqrt());
                let prev = x0.iter().zip(&eps).map(|(x0, e)| sap * x0 + sbp * e).collect();
                StepOut { prev, denoised: x0 }
            }
            Kind::Pndm => self.step_plms(mo, x, t as i64),
            Kind::Euler | Kind::EulerAncestral => {
                let s = self.sigmas[i];
                let next = self.sigmas[i + 1];
                let x0: Vec<f32> = match self.config.prediction {
                    Prediction::Epsilon => x.iter().zip(mo).map(|(x, e)| x - s * e).collect(),
                    Prediction::V => {
                        let d = (s * s + 1.0).sqrt();
                        x.iter().zip(mo).map(|(x, v)| v * (-s / d) + x / (s * s + 1.0)).collect()
                    }
                    Prediction::Sample => mo.to_vec(),
                };
                if self.config.kind == Kind::Euler {
                    let dt = next - s;
                    let prev = if s.abs() > 1e-12 {
                        x.iter().zip(&x0).map(|(x, p)| x + (x - p) / s * dt).collect()
                    } else {
                        x0.clone()
                    };
                    StepOut { prev, denoised: x0 }
                } else {
                    let up = if s.abs() > 1e-12 {
                        (next * next * (s * s - next * next).max(0.0) / (s * s)).sqrt()
                    } else {
                        0.0
                    };
                    let down = (next * next - up * up).max(0.0).sqrt();
                    let dt = down - s;
                    let noise = gen.randn(x.len());
                    let prev = if s.abs() > 1e-12 {
                        x.iter().zip(&x0).zip(&noise).map(|((x, p), n)| (x + (x - p) / s * dt) + n * up).collect()
                    } else {
                        x0.iter().zip(&noise).map(|(p, n)| p + n * up).collect()
                    };
                    StepOut { prev, denoised: x0 }
                }
            }
            Kind::DpmPP2M => {
                let s0 = self.sigmas[i];
                let st = self.sigmas[i + 1];
                let at = |s: f32| (1.0 / (s * s + 1.0).sqrt(), s / (s * s + 1.0).sqrt());
                let (a0, g0) = at(s0);
                let x0: Vec<f32> = match self.config.prediction {
                    Prediction::Epsilon => x.iter().zip(mo).map(|(x, e)| (x - g0 * e) / a0.max(1e-12)).collect(),
                    Prediction::V => x.iter().zip(mo).map(|(x, v)| a0 * x - g0 * v).collect(),
                    Prediction::Sample => mo.to_vec(),
                };
                self.x0s.push(x0.clone());
                if self.x0s.len() > 2 {
                    self.x0s.remove(0);
                }
                let last = i == self.timesteps.len() - 1;
                let (alpha_t, sigma_t) = at(st);
                let lam = |a: f32, g: f32| a.max(1e-12).ln() - g.max(1e-12).ln();
                let prev = if last && st <= 0.0 {
                    x0.clone()
                } else {
                    let h = lam(alpha_t, sigma_t) - lam(a0, g0);
                    let em = (-h).exp() - 1.0;
                    let ratio = if g0 > 1e-12 { sigma_t / g0 } else { 0.0 };
                    let second_order = if self.lower_order >= 1 && !last && self.x0s.len() >= 2 && i >= 1 && h.abs() > 1e-12 {
                        let s1 = self.sigmas[i - 1];
                        let (a1, g1) = at(s1);
                        let h0 = lam(a0, g0) - lam(a1, g1);
                        let r0 = h0 / h;
                        (r0.abs() > 1e-12 && r0.is_finite()).then_some(r0)
                    } else {
                        None
                    };
                    if let Some(r0) = second_order {
                        let m1 = &self.x0s[0];
                        x.iter().zip(&x0).zip(m1).map(|((x, m0), m1)| ratio * x - alpha_t * em * m0 - 0.5 * alpha_t * em * ((m0 - m1) / r0)).collect()
                    } else {
                        x.iter().zip(&x0).map(|(x, d)| ratio * x - alpha_t * em * d).collect()
                    }
                };
                if self.lower_order < 2 {
                    self.lower_order += 1;
                }
                StepOut { prev, denoised: x0 }
            }
            Kind::Lcm => {
                let t = t as i64;
                let prev_t = self.timesteps.get(i + 1).map_or(t, |&v| v as i64);
                let a = self.ac_at(t);
                let ap = self.ac_at(prev_t);
                let st = t as f64 * self.config.timestep_scaling;
                let sd2 = 0.25;
                let c_skip = (sd2 / (st * st + sd2)) as f32;
                let c_out = (st / (st * st + sd2).sqrt()) as f32;
                let (x0, _) = self.x0_eps(mo, x, a);
                let denoised: Vec<f32> = x0.iter().zip(x).map(|(p, x)| c_out * p + c_skip * x).collect();
                let prev = if i + 1 != self.timesteps.len() {
                    let noise = gen.randn(x.len());
                    let (sa, sb) = (ap.sqrt(), (1.0 - ap).sqrt());
                    denoised.iter().zip(&noise).map(|(d, n)| sa * d + sb * n).collect()
                } else {
                    denoised.clone()
                };
                StepOut { prev, denoised }
            }
        };
        self.index += 1;
        Ok(out)
    }

    fn step_plms(&mut self, mo: &[f32], x: &[f32], t: i64) -> StepOut {
        let r = self.step_ratio as i64;
        let (mut prev_t, mut t) = (t - r, t);
        if self.counter != 1 {
            if self.ets.len() > 3 {
                self.ets.remove(0);
            }
            self.ets.push(mo.to_vec());
        } else {
            prev_t = t;
            t += r;
        }
        let e = &self.ets;
        let n = e.len();
        let mut sample = x.to_vec();
        let mo: Vec<f32> = if n == 1 && self.counter == 0 {
            self.cur_sample = Some(x.to_vec());
            mo.to_vec()
        } else if n == 1 && self.counter == 1 {
            if let Some(c) = self.cur_sample.take() {
                sample = c;
            }
            mo.iter().zip(&e[n - 1]).map(|(a, b)| (a + b) / 2.0).collect()
        } else if n == 2 {
            e[1].iter().zip(&e[0]).map(|(a, b)| (3.0 * a - b) / 2.0).collect()
        } else if n == 3 {
            (0..mo.len()).map(|j| (23.0 * e[2][j] - 16.0 * e[1][j] + 5.0 * e[0][j]) / 12.0).collect()
        } else {
            (0..mo.len()).map(|j| (1.0 / 24.0) * (55.0 * e[n - 1][j] - 59.0 * e[n - 2][j] + 37.0 * e[n - 3][j] - 9.0 * e[n - 4][j])).collect()
        };
        self.counter += 1;
        let min_ac = (2f32).powi(-24);
        let a = self.ac_at(t).clamp(min_ac, 1.0);
        let ap = self.ac_at(prev_t).clamp(min_ac, 1.0);
        let (b, bp) = ((1.0 - a).max(0.0), (1.0 - ap).max(0.0));
        let mo: Vec<f32> = if self.config.prediction == Prediction::V { mo.iter().zip(&sample).map(|(m, s)| a.sqrt() * m + b.sqrt() * s).collect() } else { mo };
        let coeff = (ap / a).sqrt();
        let denom = a * bp.sqrt() + (a * b * ap).sqrt();
        let prev: Vec<f32> = if denom.abs() > 1e-12 {
            sample.iter().zip(&mo).map(|(s, m)| coeff * s - (ap - a) * m / denom).collect()
        } else {
            sample.iter().map(|s| coeff * s).collect()
        };
        let sa = a.sqrt().max(1e-12);
        let denoised = sample.iter().zip(&mo).map(|(s, m)| (s - b.sqrt() * m) / sa).collect();
        StepOut { prev, denoised }
    }
}

/// A sampler step as the blend it is, the same for every value: the clean estimate from the noisy
/// value and the network's output, and the next value from the noisy value and the clean estimate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rule {
    /// clean = clean[0]·x + clean[1]·output.
    pub clean: [f32; 2],
    /// next = next[0]·x + next[1]·clean + noise·fresh. None for samplers that look further back.
    pub next: Option<[f32; 2]>,
    /// How much fresh noise the step adds.
    pub noise: f32,
}

impl Scheduler {
    /// The blend the next call of `step` will use; None where the sampler clips or is not a blend.
    pub fn rule(&self) -> Option<Rule> {
        let i = self.index;
        let t = *self.timesteps.get(i)?;
        let split = |sa: f32, sb: f32| match self.config.prediction {
            Prediction::Epsilon => [1.0 / sa.max(1e-12), -sb / sa.max(1e-12)],
            Prediction::V => [sa, -sb],
            Prediction::Sample => [0.0, 1.0],
        };
        if self.clips() {
            return None;
        }
        Some(match self.config.kind {
            Kind::Pndm => return None,
            Kind::Ddim => {
                let a = self.ac_at(t as i64).clamp((2f32).powi(-24), 1.0);
                let ap = self.ac_at(t as i64 - self.step_ratio as i64);
                let (sa, sb) = (a.sqrt(), (1.0 - a).max(0.0).sqrt());
                let r = (1.0 - ap).sqrt() / sb.max(1e-12);
                Rule { clean: split(sa, sb), next: Some([r, ap.sqrt() - r * sa]), noise: 0.0 }
            }
            Kind::Euler | Kind::EulerAncestral => {
                let (s, n) = (self.sigmas[i], self.sigmas[i + 1]);
                let d2 = s * s + 1.0;
                let clean = match self.config.prediction {
                    Prediction::Epsilon => [1.0, -s],
                    Prediction::V => [1.0 / d2, -s / d2.sqrt()],
                    Prediction::Sample => [0.0, 1.0],
                };
                if s.abs() <= 1e-12 {
                    return Some(Rule { clean, next: None, noise: 0.0 });
                }
                let up = if self.config.kind == Kind::Euler { 0.0 } else { (n * n * (s * s - n * n).max(0.0) / (s * s)).sqrt() };
                let down = (n * n - up * up).max(0.0).sqrt();
                let r = (down - s) / s;
                Rule { clean, next: Some([1.0 + r, -r]), noise: up }
            }
            Kind::DpmPP2M => {
                let at = |s: f32| (1.0 / (s * s + 1.0).sqrt(), s / (s * s + 1.0).sqrt());
                let (a0, g0) = at(self.sigmas[i]);
                let (at_, gt) = at(self.sigmas[i + 1]);
                let last = i + 1 == self.timesteps.len();
                let next = if last && self.sigmas[i + 1] <= 0.0 {
                    Some([0.0, 1.0])
                } else if self.lower_order == 0 || last {
                    let lam = |a: f32, g: f32| a.max(1e-12).ln() - g.max(1e-12).ln();
                    let em = (lam(a0, g0) - lam(at_, gt)).exp() - 1.0;
                    Some([if g0 > 1e-12 { gt / g0 } else { 0.0 }, -at_ * em])
                } else {
                    None
                };
                Rule { clean: split(a0, g0), next, noise: 0.0 }
            }
            Kind::Lcm => {
                let a = self.ac_at(t as i64).clamp((2f32).powi(-24), 1.0);
                let st = t as i64 as f64 * self.config.timestep_scaling;
                let (skip, out) = ((0.25 / (st * st + 0.25)) as f32, (st / (st * st + 0.25).sqrt()) as f32);
                let k = split(a.sqrt(), (1.0 - a).max(0.0).sqrt());
                let more = self.timesteps.get(i + 1).map(|&v| self.ac_at(v as i64));
                Rule { clean: [out * k[0] + skip, out * k[1]], next: Some([0.0, more.map_or(1.0, f32::sqrt)]), noise: more.map_or(0.0, |a| (1.0 - a).sqrt()) }
            }
        })
    }
}
