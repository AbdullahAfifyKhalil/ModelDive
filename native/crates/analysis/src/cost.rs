//! Cost and carbon meter (ROADMAP F50): energy, money and CO₂ for running and training a model,
//! from its size, a measured or estimated speed, and the device's power draw.
//!
//! Everything here is an estimate with its inputs shown: energy per token = power ÷ tokens per
//! second; a token costs about 2·N floating-point operations to run and 6·N to train (Kaplan et
//! al. 2020); decode speed, when not measured, is memory-bound: bandwidth ÷ weight bytes × 0.6.

use modeldive_core::{obj, Json, Source};

/// Active (per-token) vs total parameter and byte footprint of a model, accounting for sparse MoE
/// routing (`top_k / experts`) when present.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActiveSize {
    pub total_params: u64,
    pub active_params: u64,
    pub total_bytes: u64,
    pub active_bytes: u64,
    pub is_moe: bool,
    pub experts: Option<u64>,
    pub top_k: Option<u64>,
}

/// Inspect `source` via [`crate::experts::find`] and compute active parameters and active weight
/// bytes per token. Dense models return `active == total`; sparse MoE models scale expert weights
/// by `top_k / experts` while keeping shared/non-expert weights 100% active.
pub fn active_size(source: &dyn Source) -> ActiveSize {
    let total_params: u64 = source.tensors().iter().map(|t| t.numel()).sum();
    let total_bytes: u64 = source.tensors().iter().map(|t| t.nbytes).sum();
    let moe = crate::experts::find(source);
    let is_moe = moe.get("is_moe").and_then(Json::as_bool) == Some(true);
    let experts = moe.get("experts").and_then(Json::as_i64).filter(|&v| v > 0).map(|v| v as u64);
    let top_k = moe.get("top_k").and_then(Json::as_i64).filter(|&v| v > 0).map(|v| v as u64);
    if !is_moe {
        return ActiveSize { total_params, active_params: total_params, total_bytes, active_bytes: total_bytes, is_moe: false, experts, top_k };
    }
    let active_params = moe.get("active_params").and_then(Json::as_i64).map(|v| v.max(0) as u64).unwrap_or_else(|| {
        let ep = moe.get("expert_params").and_then(Json::as_i64).unwrap_or(0).max(0) as f64;
        match (experts, top_k) {
            (Some(e), Some(k)) if e > 0 => (total_params as f64 - ep * (1.0 - (k as f64 / e as f64).clamp(0.0, 1.0))).round() as u64,
            _ => total_params,
        }
    });
    let active_bytes = moe.get("active_bytes").and_then(Json::as_i64).map(|v| v.max(0) as u64).unwrap_or_else(|| {
        let eb = moe.get("expert_bytes").and_then(Json::as_i64).unwrap_or(0).max(0) as f64;
        match (experts, top_k) {
            (Some(e), Some(k)) if e > 0 => (total_bytes as f64 - eb * (1.0 - (k as f64 / e as f64).clamp(0.0, 1.0))).round() as u64,
            _ => total_bytes,
        }
    });
    ActiveSize { total_params, active_params, total_bytes, active_bytes, is_moe: true, experts, top_k }
}

/// Populate [`Inputs::params`] and [`Inputs::weight_bytes`] with per-token active counts for `source`.
pub fn inputs_for_source(source: &dyn Source, mut base: Inputs) -> Inputs {
    let sz = active_size(source);
    base.params = sz.active_params as f64;
    base.weight_bytes = sz.active_bytes as f64;
    base
}

/// Cost and carbon estimate for `source`, using MoE active parameters and active weight bytes when applicable.
pub fn estimate_source(source: &dyn Source, base: Inputs) -> Estimate {
    estimate(&inputs_for_source(source, base))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Inputs {
    pub params: f64,
    pub weight_bytes: f64,
    /// Device power under load, watts.
    pub watts: f64,
    /// Electricity price per kWh (any currency).
    pub price_kwh: f64,
    /// Grid carbon intensity, grams CO₂e per kWh.
    pub grams_kwh: f64,
    /// Measured decode speed, when there is one.
    pub tokens_per_s: Option<f64>,
    /// Memory bandwidth, GB/s, for the estimate when nothing was measured.
    pub bandwidth_gbs: Option<f64>,
    /// Sustained training throughput, TFLOP/s.
    pub train_tflops: f64,
    /// Tokens to train on, for the training estimate.
    pub train_tokens: f64,
}

impl Default for Inputs {
    fn default() -> Self {
        // 40 W: an Apple-silicon laptop under load; 0.15 per kWh; 450 g/kWh is near the 2023
        // world average grid intensity (IEA, Ember).
        Inputs { params: 0.0, weight_bytes: 0.0, watts: 40.0, price_kwh: 0.15, grams_kwh: 450.0, tokens_per_s: None, bandwidth_gbs: None, train_tflops: 10.0, train_tokens: 1e9 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    pub tokens_per_s: f64,
    pub measured: bool,
    pub joules_per_token: f64,
    pub kwh_per_million: f64,
    pub cost_per_million: f64,
    pub grams_per_million: f64,
    pub flops_per_token: f64,
    pub train_flops: f64,
    pub train_hours: f64,
    pub train_kwh: f64,
    pub train_cost: f64,
    pub train_kg: f64,
}

/// Memory-bound decode speed: every token reads all the weights once; 60 % of peak bandwidth.
pub fn estimated_speed(weight_bytes: f64, bandwidth_gbs: f64) -> f64 {
    if weight_bytes <= 0.0 {
        return 0.0;
    }
    bandwidth_gbs * 1e9 * 0.6 / weight_bytes
}

pub fn estimate(i: &Inputs) -> Estimate {
    let (tps, measured) = match i.tokens_per_s.filter(|v| *v > 0.0) {
        Some(v) => (v, true),
        None => (estimated_speed(i.weight_bytes, i.bandwidth_gbs.unwrap_or(100.0)), false),
    };
    let jpt = if tps > 0.0 { i.watts / tps } else { 0.0 };
    let kwh_m = jpt * 1e6 / 3.6e6;
    let train_flops = 6.0 * i.params * i.train_tokens;
    let train_s = if i.train_tflops > 0.0 { train_flops / (i.train_tflops * 1e12) } else { 0.0 };
    let train_kwh = i.watts * train_s / 3.6e6;
    Estimate {
        tokens_per_s: tps,
        measured,
        joules_per_token: jpt,
        kwh_per_million: kwh_m,
        cost_per_million: kwh_m * i.price_kwh,
        grams_per_million: kwh_m * i.grams_kwh,
        flops_per_token: 2.0 * i.params,
        train_flops,
        train_hours: train_s / 3600.0,
        train_kwh,
        train_cost: train_kwh * i.price_kwh,
        train_kg: train_kwh * i.grams_kwh / 1000.0,
    }
}

/// Energy of generations already run: (tokens, seconds) each.
pub fn session(runs: &[(f64, f64)], i: &Inputs) -> (f64, f64, f64, f64) {
    let tokens: f64 = runs.iter().map(|r| r.0).sum();
    let secs: f64 = runs.iter().map(|r| r.1).sum();
    let kwh = i.watts * secs / 3.6e6;
    (tokens, kwh * 3.6e6, kwh * i.price_kwh, kwh * i.grams_kwh)
}

impl Estimate {
    pub fn to_json(&self) -> Json {
        obj! {
            "tokens_per_s" => self.tokens_per_s, "speed_measured" => self.measured,
            "joules_per_token" => self.joules_per_token, "kwh_per_million_tokens" => self.kwh_per_million,
            "cost_per_million_tokens" => self.cost_per_million, "grams_co2_per_million_tokens" => self.grams_per_million,
            "flops_per_token" => self.flops_per_token, "train_flops" => self.train_flops, "train_hours" => self.train_hours,
            "train_kwh" => self.train_kwh, "train_cost" => self.train_cost, "train_kg_co2" => self.train_kg,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hand_worked_numbers() {
        // 40 W at 20 tokens/s → 2 J/token → 2e6 J per million = 0.5556 kWh.
        let i = Inputs { params: 1e9, tokens_per_s: Some(20.0), ..Inputs::default() };
        let e = estimate(&i);
        assert!((e.joules_per_token - 2.0).abs() < 1e-9);
        assert!((e.kwh_per_million - 0.555_555).abs() < 1e-5);
        assert!((e.grams_per_million - 250.0).abs() < 1e-3);
        // 6·1e9·1e9 = 6e18 FLOPs at 10 TFLOP/s = 6e5 s.
        assert!((e.train_hours - 6e5 / 3600.0).abs() < 1e-6);
        // 1 GB at 100 GB/s, 60 % → 60 tokens/s.
        assert!((estimated_speed(1e9, 100.0) - 60.0).abs() < 1e-9);
        let (t, j, _, _) = session(&[(100.0, 5.0), (50.0, 5.0)], &i);
        assert_eq!((t, j), (150.0, 400.0));
    }

    #[test]
    fn moe_active_params_and_bytes_scale_by_top_k_over_experts() {
        use modeldive_core::{Result, TensorInfo};
        use std::path::Path;

        struct MockMoe {
            cfg: Json,
            infos: Vec<TensorInfo>,
        }
        impl Source for MockMoe {
            fn path(&self) -> &Path { Path::new("moe.safetensors") }
            fn format(&self) -> String { "safetensors".into() }
            fn config(&self) -> Json { self.cfg.clone() }
            fn tensors(&self) -> &[TensorInfo] { &self.infos }
            fn read_range(&self, _: &str, _: u64, _: u64) -> Result<Vec<f32>> { unreachable!() }
        }

        // 1 shared embedding (1000 params, 2000 B) + 8 experts (each 1000 params, 1000 B) with top_k=2.
        let mut infos = vec![TensorInfo::new("model.embed_tokens.weight", vec![10, 100], "float16", 2000)];
        for e in 0..8 {
            infos.push(TensorInfo::new(format!("model.layers.0.mlp.experts.{e}.w1.weight"), vec![10, 100], "uint8", 1000));
        }
        let src = MockMoe { cfg: obj! { "num_local_experts" => 8, "num_experts_per_tok" => 2 }, infos };
        let sz = active_size(&src);
        assert!(sz.is_moe);
        assert_eq!(sz.total_params, 9000);
        assert_eq!(sz.active_params, 3000); // 1000 shared + 2/8 * 8000 = 3000
        assert_eq!(sz.total_bytes, 10000);
        assert_eq!(sz.active_bytes, 4000); // 2000 shared + 2/8 * 8000 = 4000
        let est = estimate_source(&src, Inputs { bandwidth_gbs: Some(100.0), ..Inputs::default() });
        assert!((est.flops_per_token - 6000.0).abs() < 1e-9);
        assert!((est.tokens_per_s - estimated_speed(4000.0, 100.0)).abs() < 1e-6);
    }
}
