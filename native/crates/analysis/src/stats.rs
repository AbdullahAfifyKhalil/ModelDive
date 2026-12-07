//! Distribution statistics for one tensor, computed in bounded memory.

use modeldive_core::{obj, Json, Result, Source};

const FINE_BINS: usize = 1920;
const BINS: usize = 96;

#[derive(Debug, Clone, Default)]
pub struct Moments {
    pub count: u64,
    pub nan: u64,
    pub inf: u64,
    pub zeros: u64,
    /// Only present when there is at least one finite value.
    pub finite: Option<Finite>,
}

#[derive(Debug, Clone)]
pub struct Finite {
    pub mean: f64,
    pub std: f64,
    pub min: f64,
    pub max: f64,
    pub abs_mean: f64,
    pub l2_norm: f64,
    pub zero_fraction: f64,
    pub skewness: Option<f64>,
    pub excess_kurtosis: Option<f64>,
}

/// Online centered 4th-order Welford moments (Pébay 2008 / Terriberry 2007), eliminating
/// catastrophic cancellation on shifted narrow distributions such as LayerNorm/RMSNorm gains.
#[derive(Default)]
struct Sums {
    n: u64,
    zeros: u64,
    nan: u64,
    inf: u64,
    mean: f64,
    m2: f64,
    m3: f64,
    m4: f64,
    s2: f64,
    abs: f64,
    lo: f64,
    hi: f64,
}

impl Sums {
    fn add(&mut self, chunk: &[f32]) {
        for &v in chunk {
            if v.is_nan() {
                self.nan += 1;
                continue;
            }
            if v.is_infinite() {
                self.inf += 1;
                continue;
            }
            let x = v as f64;
            let n1 = self.n as f64;
            if self.n == 0 {
                self.lo = x;
                self.hi = x;
            }
            self.n += 1;
            let n = self.n as f64;
            if x == 0.0 {
                self.zeros += 1;
            }
            let delta = x - self.mean;
            let delta_n = delta / n;
            let delta_n2 = delta_n * delta_n;
            let term1 = delta * delta_n * n1;
            self.mean += delta_n;
            self.m4 += term1 * delta_n2 * (n * n - 3.0 * n + 3.0) + 6.0 * delta_n2 * self.m2 - 4.0 * delta_n * self.m3;
            self.m3 += term1 * delta_n * (n - 2.0) - 3.0 * delta_n * self.m2;
            self.m2 += term1;
            self.s2 += x * x;
            self.abs += x.abs();
            self.lo = self.lo.min(x);
            self.hi = self.hi.max(x);
        }
    }

    fn finish(self) -> Moments {
        let mut m = Moments { count: self.n + self.nan + self.inf, nan: self.nan, inf: self.inf, zeros: self.zeros, finite: None };
        if self.n == 0 {
            return m;
        }
        let n = self.n as f64;
        let var = (self.m2 / n).max(0.0);
        let std = var.sqrt();
        let (mut skewness, mut excess_kurtosis) = (None, None);
        if self.m2 > 0.0 && std > 0.0 {
            skewness = Some((n.sqrt() * self.m3) / (self.m2 * self.m2.sqrt()));
            excess_kurtosis = Some((n * self.m4) / (self.m2 * self.m2) - 3.0);
        }
        m.finite = Some(Finite {
            mean: self.mean,
            std,
            min: self.lo,
            max: self.hi,
            abs_mean: self.abs / n,
            l2_norm: self.s2.sqrt(),
            zero_fraction: self.zeros as f64 / n,
            skewness,
            excess_kurtosis,
        });
        m
    }
}

/// Moments of values already in memory.
pub fn moments_of(values: &[f32]) -> Moments {
    let mut sums = Sums::default();
    sums.add(values);
    sums.finish()
}

/// One streaming pass over a stored tensor.
pub fn moments(source: &dyn Source, name: &str) -> Result<Moments> {
    let mut sums = Sums::default();
    source.for_each_chunk(name, &mut |chunk| sums.add(chunk))?;
    Ok(sums.finish())
}

impl Moments {
    pub fn to_json(&self) -> Json {
        let mut o = obj! { "count" => self.count, "nan" => self.nan, "inf" => self.inf, "zeros" => self.zeros };
        if let Some(f) = &self.finite {
            o.insert("mean", f.mean);
            o.insert("std", f.std);
            o.insert("min", f.min);
            o.insert("max", f.max);
            o.insert("abs_mean", f.abs_mean);
            o.insert("l2_norm", f.l2_norm);
            o.insert("zero_fraction", f.zero_fraction);
            if let (Some(s), Some(k)) = (f.skewness, f.excess_kurtosis) {
                o.insert("skewness", s);
                o.insert("excess_kurtosis", k);
            }
        }
        o
    }
}

#[derive(Debug, Clone)]
pub struct Histogram {
    pub min: f64,
    pub max: f64,
    pub counts: Vec<u64>,
    /// (label such as "p50", value)
    pub quantiles: Vec<(String, f64)>,
}

impl Histogram {
    pub fn to_json(&self) -> Json {
        let mut q = Json::object();
        for (k, v) in &self.quantiles {
            q.insert(k.clone(), *v);
        }
        obj! { "min" => self.min, "max" => self.max, "counts" => self.counts.clone(), "quantiles" => q }
    }
}

/// A second pass: a display histogram plus quantiles read off a finer one.
pub fn histogram(source: &dyn Source, name: &str, lo: f64, hi: f64) -> Result<Histogram> {
    if hi <= lo {
        let count = source.info(name)?.numel();
        return Ok(Histogram { min: lo, max: hi, counts: vec![count], quantiles: Vec::new() });
    }
    let mut fine = vec![0u64; FINE_BINS];
    let scale = FINE_BINS as f64 / (hi - lo);
    source.for_each_chunk(name, &mut |chunk| {
        for &v in chunk {
            if !v.is_finite() {
                continue;
            }
            let x = v as f64;
            if x < lo || x > hi {
                continue;
            }
            let bin = (((x - lo) * scale) as usize).min(FINE_BINS - 1);
            fine[bin] += 1;
        }
    })?;
    let mut cumulative = Vec::with_capacity(FINE_BINS);
    let mut total = 0u64;
    for &c in &fine {
        total += c;
        cumulative.push(total);
    }
    let width = (hi - lo) / FINE_BINS as f64;
    let mut quantiles = Vec::new();
    for (q, label) in [(0.001, "p0.1"), (0.01, "p1"), (0.25, "p25"), (0.5, "p50"), (0.75, "p75"), (0.99, "p99"), (0.999, "p99.9")] {
        let target = q * total as f64;
        let index = cumulative.partition_point(|&c| (c as f64) < target);
        quantiles.push((label.to_string(), lo + (index.min(FINE_BINS - 1) as f64 + 0.5) * width));
    }
    let per = FINE_BINS / BINS;
    let counts = fine.chunks(per).map(|c| c.iter().sum()).collect();
    Ok(Histogram { min: lo, max: hi, counts, quantiles })
}

/// The "Distribution" analysis of one tensor.
pub fn analyze(source: &dyn Source, name: &str) -> Result<Json> {
    modeldive_core::remote::take_sampled();
    let m = moments(source, name)?;
    let mut result = m.to_json();
    if let Some(f) = &m.finite {
        result.insert("histogram", histogram(source, name, f.min, f.max)?.to_json());
    }
    if modeldive_core::remote::take_sampled() {
        // The tensor is on a server: these figures come from evenly spaced samples.
        result.insert("sampled", true);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pebay_moments_resist_catastrophic_cancellation_on_norm_gains() {
        // Shifted narrow LayerNorm/RMSNorm gain distribution: 1.0 + 1e-4 * [-2, -1, 0, 1, 2, 0] repeated.
        let base = [-2.0f32, -1.0, 0.0, 1.0, 2.0, 0.0];
        let centered: Vec<f32> = (0..6000).map(|i| base[i % 6] * 1e-4).collect();
        let shifted: Vec<f32> = centered.iter().map(|&x| 1.0 + x).collect();
        let mc = moments_of(&centered).finite.unwrap();
        let ms = moments_of(&shifted).finite.unwrap();
        assert!((ms.mean - 1.0).abs() < 1e-6);
        assert!((ms.std - mc.std).abs() / mc.std < 1e-3, "std mismatch: {} vs {}", ms.std, mc.std);
        assert!(ms.skewness.unwrap().abs() < 1e-3, "skew={:?}", ms.skewness);
        assert!(
            (ms.excess_kurtosis.unwrap() - mc.excess_kurtosis.unwrap()).abs() < 1e-2,
            "kurtosis mismatch: {:?} vs {:?}",
            ms.excess_kurtosis,
            mc.excess_kurtosis
        );
        // Skewed shifted distribution [1.0, 1.0, 1.0, 1.0 + 3e-4] -> positive skewness ~1.1547.
        let skewed = [1.0f32, 1.0, 1.0, 1.0003];
        let sk = moments_of(&skewed).finite.unwrap();
        assert!((sk.skewness.unwrap() - (4.0f64 / 3.0).sqrt()).abs() < 1e-3, "skew={:?}", sk.skewness);
    }
}
