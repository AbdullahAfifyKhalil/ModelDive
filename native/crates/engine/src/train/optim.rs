//! Optimisers (SGD with momentum / Nesterov, Adam, AdamW, Lion) and learning-rate schedules,
//! written to give the same numbers as `torch.optim` step for step.

use modeldive_core::{Json, Result};

use super::params::Params;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    Sgd,
    Adam,
    AdamW,
    Lion,
}

impl Kind {
    pub fn from_name(s: &str) -> Kind {
        match s.to_ascii_lowercase().as_str() {
            "sgd" => Kind::Sgd,
            "adam" => Kind::Adam,
            "lion" => Kind::Lion,
            _ => Kind::AdamW,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Kind::Sgd => "sgd",
            Kind::Adam => "adam",
            Kind::AdamW => "adamw",
            Kind::Lion => "lion",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    pub kind: Kind,
    pub lr: f32,
    pub momentum: f32,
    pub nesterov: bool,
    pub dampening: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    /// Leave 1-D tensors (biases, norm weights) out of weight decay.
    pub skip_1d_decay: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config { kind: Kind::AdamW, lr: 1e-3, momentum: 0.0, nesterov: false, dampening: 0.0, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.0, skip_1d_decay: false }
    }
}

#[derive(Debug, Clone)]
pub struct Optimizer {
    pub cfg: Config,
    pub step: u64,
    /// First moments (momentum buffers for SGD), second moments, per parameter.
    pub m: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
}

impl Optimizer {
    pub fn new(cfg: Config, params: &Params) -> Optimizer {
        let n = params.list.len();
        Optimizer { cfg, step: 0, m: vec![Vec::new(); n], v: vec![Vec::new(); n] }
    }

    /// Floats of optimiser state per parameter float.
    pub fn state_per_param(kind: Kind, momentum: f32) -> usize {
        match kind {
            Kind::Sgd => usize::from(momentum != 0.0),
            Kind::Lion => 1,
            Kind::Adam | Kind::AdamW => 2,
        }
    }

    /// One update at learning rate `lr` (the schedule's value) from the stored gradients.
    /// Skips the step without modifying weights or moments if `lr` or any trainable gradient is non-finite.
    pub fn update(&mut self, params: &mut Params, lr: f32) {
        if !lr.is_finite() || !params.grads_finite() {
            return;
        }
        self.step += 1;
        let c = self.cfg.clone();
        let t = self.step.min(i32::MAX as u64) as i32;
        let beta1 = if c.beta1.is_finite() { c.beta1.clamp(0.0, 1.0 - 1e-7) } else { 0.9 };
        let beta2 = if c.beta2.is_finite() { c.beta2.clamp(0.0, 1.0 - 1e-7) } else { 0.999 };
        let eps = if c.eps.is_finite() && c.eps > 0.0 { c.eps } else { 1e-8 };
        for (i, p) in params.list.iter_mut().enumerate() {
            if !p.trainable || p.grad.len() != p.value.len() {
                continue;
            }
            let wd = if c.skip_1d_decay && p.no_decay { 0.0 } else { c.weight_decay };
            let w = std::sync::Arc::make_mut(&mut p.value);
            let g = &p.grad;
            match c.kind {
                Kind::Sgd => {
                    let buf = &mut self.m[i];
                    let fresh = buf.len() != w.len();
                    if fresh && c.momentum != 0.0 {
                        *buf = vec![0.0; w.len()];
                    }
                    for j in 0..w.len() {
                        let mut d = g[j] + wd * w[j];
                        if c.momentum != 0.0 {
                            if fresh {
                                buf[j] = d;
                            } else {
                                buf[j] = c.momentum * buf[j] + (1.0 - c.dampening) * d;
                            }
                            d = if c.nesterov { d + c.momentum * buf[j] } else { buf[j] };
                        }
                        w[j] -= lr * d;
                    }
                }
                Kind::Adam | Kind::AdamW => {
                    let (m, v) = (&mut self.m[i], &mut self.v[i]);
                    if m.len() != w.len() {
                        *m = vec![0.0; w.len()];
                        *v = vec![0.0; w.len()];
                    }
                    let bc1 = (1.0 - (beta1 as f64).powi(t)).max(1e-30) as f32;
                    let bc2 = (1.0 - (beta2 as f64).powi(t)).max(1e-30) as f32;
                    let step_size = lr / bc1;
                    let bc2_sqrt = bc2.sqrt();
                    let decoupled = c.kind == Kind::AdamW;
                    for j in 0..w.len() {
                        let mut gj = g[j];
                        if decoupled {
                            w[j] *= 1.0 - lr * wd;
                        } else {
                            gj += wd * w[j];
                        }
                        m[j] = beta1 * m[j] + (1.0 - beta1) * gj;
                        v[j] = beta2 * v[j] + (1.0 - beta2) * gj * gj;
                        let denom = v[j].max(0.0).sqrt() / bc2_sqrt + eps;
                        w[j] -= step_size * m[j] / denom;
                    }
                }
                Kind::Lion => {
                    let m = &mut self.m[i];
                    if m.len() != w.len() {
                        *m = vec![0.0; w.len()];
                    }
                    for j in 0..w.len() {
                        let u = beta1 * m[j] + (1.0 - beta1) * g[j];
                        w[j] *= 1.0 - lr * wd;
                        w[j] -= lr * if u > 0.0 { 1.0 } else if u < 0.0 { -1.0 } else { 0.0 };
                        m[j] = beta2 * m[j] + (1.0 - beta2) * g[j];
                    }
                }
            }
        }
    }

    /// The state as named tensors for a checkpoint (`optim.m.<name>`, `optim.v.<name>`).
    pub fn state_tensors(&self, params: &Params) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let mut out = Vec::new();
        for (i, p) in params.list.iter().enumerate() {
            if self.m[i].len() == p.value.len() {
                out.push((format!("optim.m.{}", p.name), p.shape.clone(), self.m[i].clone()));
            }
            if self.v[i].len() == p.value.len() {
                out.push((format!("optim.v.{}", p.name), p.shape.clone(), self.v[i].clone()));
            }
        }
        out
    }
    pub fn load_state(&mut self, params: &Params, tensors: &[(String, Vec<usize>, Vec<f32>)], step: u64) {
        for (i, p) in params.list.iter().enumerate() {
            for (n, _, v) in tensors {
                if *n == format!("optim.m.{}", p.name) {
                    self.m[i] = v.clone();
                } else if *n == format!("optim.v.{}", p.name) {
                    self.v[i] = v.clone();
                }
            }
        }
        self.step = step;
    }
    pub fn to_json(&self) -> Json {
        modeldive_core::obj! {
            "kind" => self.cfg.kind.name(), "lr" => self.cfg.lr as f64, "momentum" => self.cfg.momentum as f64,
            "nesterov" => self.cfg.nesterov, "beta1" => self.cfg.beta1 as f64, "beta2" => self.cfg.beta2 as f64,
            "eps" => self.cfg.eps as f64, "weight_decay" => self.cfg.weight_decay as f64,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Schedule {
    Constant,
    Linear,
    Cosine,
}

impl Schedule {
    pub fn from_name(s: &str) -> Schedule {
        match s {
            "linear" => Schedule::Linear,
            "constant" => Schedule::Constant,
            _ => Schedule::Cosine,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Schedule::Constant => "constant",
            Schedule::Linear => "linear",
            Schedule::Cosine => "cosine",
        }
    }
    /// The multiplier for optimiser step `step` (0-based), as transformers'
    /// `get_{constant,linear,cosine}_schedule_with_warmup` compute it.
    pub fn factor(self, step: usize, warmup: usize, total: usize) -> f32 {
        if step < warmup {
            return step as f32 / warmup.max(1) as f32;
        }
        match self {
            Schedule::Constant => 1.0,
            Schedule::Linear => (total.saturating_sub(step) as f32 / total.saturating_sub(warmup).max(1) as f32).max(0.0),
            Schedule::Cosine => {
                let progress = (step - warmup) as f64 / total.saturating_sub(warmup).max(1) as f64;
                (0.5 * (1.0 + (std::f64::consts::PI * progress).cos())).max(0.0) as f32
            }
        }
    }
}

/// Parses an optimiser config from a recipe's JSON.
pub fn config_from(j: &Json) -> Result<Config> {
    let f = |k: &str, d: f32| j.get(k).and_then(Json::as_f64).map(|v| v as f32).unwrap_or(d);
    let kind = Kind::from_name(j.get("optimizer").and_then(Json::as_str).unwrap_or("adamw"));
    Ok(Config {
        kind,
        lr: f("lr", 1e-3),
        momentum: f("momentum", 0.0),
        nesterov: j.get("nesterov").and_then(Json::as_bool).unwrap_or(false),
        dampening: f("dampening", 0.0),
        beta1: f("beta1", if kind == Kind::Lion { 0.9 } else { 0.9 }),
        beta2: f("beta2", if kind == Kind::Lion { 0.99 } else { 0.999 }),
        eps: f("eps", 1e-8),
        weight_decay: f("weight_decay", if kind == Kind::AdamW { 0.01 } else { 0.0 }),
        skip_1d_decay: j.get("skip_1d_decay").and_then(Json::as_bool).unwrap_or(false),
    })
}
