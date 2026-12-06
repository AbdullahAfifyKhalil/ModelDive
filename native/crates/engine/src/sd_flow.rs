//! diffusers' `FlowMatchEulerDiscreteScheduler`: rectified-flow sampling for Stable Diffusion 3
//! and Flux. The model predicts a velocity `v ≈ noise − clean`; a sample at noise level σ is
//! `(1 − σ)·clean + σ·noise`, and one Euler step moves `x += (σ_next − σ)·v`.
//!
//! Sigmas: a fixed `shift` (`shift·σ / (1 + (shift − 1)·σ)`, SD3) or a resolution-dependent
//! `mu` (`e^mu / (e^mu + (1/σ − 1))`, Flux's dynamic shifting), optionally stretched to a
//! terminal value or respaced as Karras / exponential sigmas. Timesteps are `σ · 1000`.

use modeldive_core::{bail, Json, Result};

#[derive(Debug, Clone, PartialEq)]
pub struct FlowConfig {
    pub train_steps: usize,
    pub shift: f64,
    pub dynamic: bool,
    pub base_shift: f64,
    pub max_shift: f64,
    pub base_seq: usize,
    pub max_seq: usize,
    pub shift_terminal: Option<f64>,
    pub karras: bool,
    pub exponential: bool,
    /// `time_shift_type == "linear"` (otherwise exponential).
    pub linear_shift: bool,
    pub invert: bool,
    pub stochastic: bool,
}

impl Default for FlowConfig {
    fn default() -> FlowConfig {
        FlowConfig { train_steps: 1000, shift: 1.0, dynamic: false, base_shift: 0.5, max_shift: 1.15, base_seq: 256, max_seq: 4096, shift_terminal: None, karras: false, exponential: false, linear_shift: false, invert: false, stochastic: false }
    }
}

impl FlowConfig {
    pub fn from_json(j: &Json) -> Result<FlowConfig> {
        let class = j.get("_class_name").and_then(Json::as_str).unwrap_or("FlowMatchEulerDiscreteScheduler");
        if !class.starts_with("FlowMatch") {
            bail!("{class} is not a flow-matching scheduler");
        }
        let f = |k: &str, d: f64| j.get(k).and_then(Json::as_f64).unwrap_or(d);
        let b = |k: &str| j.get(k).and_then(Json::as_bool).unwrap_or(false);
        if b("use_beta_sigmas") {
            bail!("Beta sigmas are not supported yet");
        }
        Ok(FlowConfig {
            train_steps: f("num_train_timesteps", 1000.0).max(1.0) as usize,
            shift: f("shift", 1.0),
            dynamic: b("use_dynamic_shifting"),
            base_shift: f("base_shift", 0.5),
            max_shift: f("max_shift", 1.15),
            base_seq: f("base_image_seq_len", 256.0) as usize,
            max_seq: f("max_image_seq_len", 4096.0) as usize,
            shift_terminal: j.get("shift_terminal").and_then(Json::as_f64).filter(|v| *v > 0.0),
            karras: b("use_karras_sigmas"),
            exponential: b("use_exponential_sigmas"),
            linear_shift: j.get("time_shift_type").and_then(Json::as_str) == Some("linear"),
            invert: b("invert_sigmas"),
            stochastic: b("stochastic_sampling"),
        })
    }

    /// The training sigmas' ends after the static shift (float32, as the scheduler keeps them).
    fn train_range(&self) -> (f64, f64) {
        let n = self.train_steps as f32;
        let one = |t: f32| -> f64 {
            let s = t / n;
            let s = if self.dynamic { s } else { (self.shift as f32) * s / (1.0 + (self.shift as f32 - 1.0) * s) };
            s as f64
        };
        (one(n), one(1.0))
    }
}

/// Flux's `calculate_shift`: mu grows linearly with the number of image tokens.
pub fn calculate_shift(seq: usize, base_seq: usize, max_seq: usize, base_shift: f64, max_shift: f64) -> f64 {
    let m = (max_shift - base_shift) / (max_seq as f64 - base_seq as f64);
    let b = base_shift - m * base_seq as f64;
    seq as f64 * m + b
}

pub struct FlowScheduler {
    pub config: FlowConfig,
    /// σ per step, then the final σ (0, or 1 when inverted).
    pub sigmas: Vec<f32>,
    pub timesteps: Vec<f32>,
}

impl FlowScheduler {
    /// `sigmas` given (Flux passes `linspace(1, 1/n, n)`) or spaced from the training range
    /// (SD3); `mu` for dynamic shifting.
    pub fn new(config: FlowConfig, steps: usize, sigmas: Option<Vec<f64>>, mu: Option<f64>) -> Result<FlowScheduler> {
        if steps == 0 {
            bail!("At least one step is needed");
        }
        if config.dynamic && mu.is_none() {
            bail!("This scheduler shifts by resolution: mu is needed");
        }
        // Given sigmas are float32 before shifting; spaced ones stay float64 (numpy) until the end.
        let (given, base): (bool, Vec<f64>) = match sigmas {
            Some(s) => (true, s.iter().map(|&v| v as f32 as f64).collect()),
            None => {
                let (smax, smin) = config.train_range();
                let (a, b) = (smax * config.train_steps as f64, smin * config.train_steps as f64);
                let ts: Vec<f64> = if steps == 1 { vec![a] } else { (0..steps).map(|i| a + (b - a) * i as f64 / (steps - 1) as f64).collect() };
                (false, ts.iter().map(|t| t / config.train_steps as f64).collect())
            }
        };
        let mut s: Vec<f64> = if config.dynamic {
            let mu = mu.unwrap_or(0.0);
            if given {
                // float32 arithmetic (numpy keeps the array's type against Python scalars).
                let e = mu.exp() as f32;
                base.iter().map(|&t| {
                    let t = t as f32;
                    let r = 1.0 / t - 1.0;
                    (if config.linear_shift { mu as f32 / (mu as f32 + r) } else { e / (e + r) }) as f64
                }).collect()
            } else {
                let e = mu.exp();
                base.iter().map(|&t| if config.linear_shift { mu / (mu + (1.0 / t - 1.0)) } else { e / (e + (1.0 / t - 1.0)) }).collect()
            }
        } else if given {
            let sh = config.shift as f32;
            base.iter().map(|&t| (sh * t as f32 / (1.0 + (sh - 1.0) * t as f32)) as f64).collect()
        } else {
            base.iter().map(|&t| config.shift * t / (1.0 + (config.shift - 1.0) * t)).collect()
        };
        if let Some(term) = config.shift_terminal {
            let last = 1.0 - s[s.len() - 1];
            let scale = last / (1.0 - term);
            s = s.iter().map(|v| 1.0 - (1.0 - v) / scale).collect();
        }
        let n = s.len();
        if config.karras || config.exponential {
            let (smin, smax) = (s[n - 1], s[0]);
            s = if config.karras {
                let rho = 7.0;
                let (lo, hi) = (smin.powf(1.0 / rho), smax.powf(1.0 / rho));
                (0..n).map(|i| {
                    let r = if n == 1 { 0.0 } else { i as f64 / (n - 1) as f64 };
                    (hi + r * (lo - hi)).powf(rho)
                }).collect()
            } else {
                let (a, b) = (smax.ln(), smin.ln());
                (0..n).map(|i| (a + (b - a) * if n == 1 { 0.0 } else { i as f64 / (n - 1) as f64 }).exp()).collect()
            };
        }
        let mut sig: Vec<f32> = s.iter().map(|&v| v as f32).collect();
        let tn = config.train_steps as f32;
        let mut timesteps: Vec<f32> = sig.iter().map(|v| v * tn).collect();
        if config.invert {
            sig = sig.iter().map(|v| 1.0 - v).collect();
            timesteps = sig.iter().map(|v| v * tn).collect();
            sig.push(1.0);
        } else {
            sig.push(0.0);
        }
        Ok(FlowScheduler { config, sigmas: sig, timesteps })
    }

    pub fn steps(&self) -> usize {
        self.timesteps.len()
    }

    /// Image to image: keep the last `strength` share of the steps (as the SD3 / Flux
    /// pipelines' `get_timesteps`: start at `int(n − n·strength)`); returns the start index.
    pub fn start_at(&mut self, strength: f32) -> usize {
        let n = self.steps();
        let init = (n as f64 * strength as f64).min(n as f64);
        let start = ((n as f64 - init).max(0.0) as usize).min(n);
        self.timesteps.drain(..start);
        self.sigmas.drain(..start);
        start
    }

    /// `σ·noise + (1 − σ)·clean` at step `i` (`scale_noise`).
    pub fn scale_noise(&self, clean: &[f32], noise: &[f32], i: usize) -> Vec<f32> {
        let s = self.sigmas[i];
        clean.iter().zip(noise).map(|(c, n)| s * n + (1.0 - s) * c).collect()
    }

    /// One Euler step from step `i`; also returns the clean estimate `x − σ·v`.
    pub fn step(&self, v: &[f32], x: &[f32], i: usize, noise: Option<&[f32]>) -> (Vec<f32>, Vec<f32>) {
        let (s, sn) = (self.sigmas[i], self.sigmas[i + 1]);
        let x0: Vec<f32> = x.iter().zip(v).map(|(a, b)| a - s * b).collect();
        let prev = match (self.config.stochastic, noise) {
            (true, Some(n)) => x0.iter().zip(n).map(|(c, e)| (1.0 - sn) * c + sn * e).collect(),
            _ => {
                let dt = sn - s;
                x.iter().zip(v).map(|(a, b)| a + dt * b).collect()
            }
        };
        (prev, x0)
    }
}
