//! Cost and carbon meter (ROADMAP F50): energy, money and CO₂ for running and training a model,
//! from its size, a measured or estimated speed, and the device's power draw.
//!
//! Everything here is an estimate with its inputs shown: energy per token = power ÷ tokens per
//! second; a token costs about 2·N floating-point operations to run and 6·N to train (Kaplan et
//! al. 2020); decode speed, when not measured, is memory-bound: bandwidth ÷ weight bytes × 0.6.

use modeldive_core::{obj, Json};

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
}
