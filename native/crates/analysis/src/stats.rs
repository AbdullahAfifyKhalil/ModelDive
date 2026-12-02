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

#[derive(Default)]
struct Sums {
    n: u64,
    zeros: u64,
    nan: u64,
    inf: u64,
    s1: f64,
    s2: f64,
    s3: f64,
    s4: f64,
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
            if self.n == 0 {
                self.lo = x;
                self.hi = x;
            }
            self.n += 1;
            if x == 0.0 {
                self.zeros += 1;
            }
            let x2 = x * x;
            self.s1 += x;
            self.s2 += x2;
            self.s3 += x2 * x;
            self.s4 += x2 * x2;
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
        let mean = self.s1 / n;
        let var = (self.s2 / n - mean * mean).max(0.0);
        let std = var.sqrt();
        let (mut skewness, mut excess_kurtosis) = (None, None);
        if std > 0.0 {
            let m3 = self.s3 / n - 3.0 * mean * self.s2 / n + 2.0 * mean.powi(3);
            let m4 = self.s4 / n - 4.0 * mean * self.s3 / n + 6.0 * mean * mean * self.s2 / n - 3.0 * mean.powi(4);
            skewness = Some(m3 / std.powi(3));
            excess_kurtosis = Some(m4 / (var * var) - 3.0);
        }
        m.finite = Some(Finite {
            mean,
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
