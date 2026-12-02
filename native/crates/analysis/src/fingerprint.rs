//! Model fingerprinting (ROADMAP F38): a small, format-independent sketch of a model's weights
//! that tells whether two files hold the same weights, weights derived from the same base
//! (fine-tune, merge, quantised copy), or only the same architecture.
//!
//! Each tensor contributes 256 values read at fixed positions (four runs of 64 at 0, ¼, ½ and ¾
//! of the flattened tensor), its mean and spread. Two prints are compared tensor by tensor:
//! tensors are paired by normalised name, then the rest by shape (dims sorted, so GGUF's reversed
//! shapes pair with PyTorch's) in file order, and each pair's samples are correlated (Pearson).
//! Correlation ignores scale, so a quantised copy still scores near 1; independent weights of the
//! same architecture score near 0.

use modeldive_core::{obj, Json, Result, Source};

use crate::Progress;

/// Values read per tensor.
pub const SAMPLE: usize = 256;
const RUN: usize = 64;
/// Tensors smaller than this are left out (scalars, tiny biases).
const MIN_NUMEL: u64 = 64;

#[derive(Debug, Clone)]
pub struct TensorPrint {
    pub name: String,
    pub shape: Vec<u64>,
    pub mean: f32,
    pub std: f32,
    pub sample: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Fingerprint {
    pub path: String,
    pub format: String,
    pub params: u64,
    pub tensors: Vec<TensorPrint>,
    /// FNV-1a over every sampled value's bits: equal digests mean the same stored values.
    pub digest: u64,
}

/// Names that differ only by a wrapper prefix are the same tensor.
pub fn normalise(name: &str) -> String {
    let mut n = name;
    while let Some(rest) = ["model.", "transformer.", "language_model.", "base_model.", "module."].iter().find_map(|p| n.strip_prefix(p)) {
        n = rest;
    }
    n.to_string()
}

fn stats(v: &[f32]) -> (f32, f32) {
    if v.is_empty() {
        return (0.0, 0.0);
    }
    let n = v.len() as f64;
    let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n;
    let var = v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n;
    (mean as f32, var.sqrt() as f32)
}

/// Read one tensor's sample: four runs of 64 values (all values when the tensor is small).
pub fn sample_tensor(src: &dyn Source, name: &str, numel: u64) -> Result<Vec<f32>> {
    if numel <= SAMPLE as u64 {
        return src.read_range(name, 0, numel);
    }
    let mut out = Vec::with_capacity(SAMPLE);
    for q in 0..4u64 {
        let start = (numel * q / 4).min(numel - RUN as u64);
        out.extend(src.read_range(name, start, RUN as u64)?);
    }
    Ok(out)
}

/// Fingerprint a model. `each` sees every tensor print as it is made (for live views).
pub fn fingerprint(src: &dyn Source, progress: &Progress, each: &mut dyn FnMut(&TensorPrint)) -> Result<Fingerprint> {
    let infos: Vec<_> = src.tensors().iter().filter(|t| t.readable && t.numel() >= MIN_NUMEL).collect();
    let params = src.tensors().iter().map(|t| t.numel()).sum();
    let mut tensors = Vec::with_capacity(infos.len());
    let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
    for (i, t) in infos.iter().enumerate() {
        if i % 8 == 0 {
            progress.update(i as f64 / infos.len().max(1) as f64, format!("{} / {}", i, infos.len()))?;
        }
        let Ok(sample) = sample_tensor(src, &t.name, t.numel()) else { continue };
        for v in &sample {
            for b in v.to_bits().to_le_bytes() {
                digest ^= b as u64;
                digest = digest.wrapping_mul(0x100_0000_01b3);
            }
        }
        let (mean, std) = stats(&sample);
        let p = TensorPrint { name: t.name.clone(), shape: t.shape.clone(), mean, std, sample };
        each(&p);
        tensors.push(p);
    }
    progress.update(1.0, "done")?;
    Ok(Fingerprint { path: src.path().display().to_string(), format: src.format(), params, tensors, digest })
}

/// Pearson correlation of two equal-length samples (0 when either is constant).
pub fn pearson(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n < 2 {
        return 0.0;
    }
    let (ma, sa) = stats(&a[..n]);
    let (mb, sb) = stats(&b[..n]);
    if sa <= 1e-12 || sb <= 1e-12 {
        // Two constant tensors (norm weights at 1) of the same value are the same.
        return if sa <= 1e-12 && sb <= 1e-12 && (ma - mb).abs() <= 1e-6 * ma.abs().max(1.0) { 1.0 } else { 0.0 };
    }
    let cov = a[..n].iter().zip(&b[..n]).map(|(&x, &y)| (x - ma) as f64 * (y - mb) as f64).sum::<f64>() / n as f64;
    (cov / (sa as f64 * sb as f64)) as f32
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Identical,
    SameWeights,
    Derived,
    SameArchitecture,
    Unrelated,
}

impl Verdict {
    pub fn id(self) -> &'static str {
        match self {
            Verdict::Identical => "identical",
            Verdict::SameWeights => "same_weights",
            Verdict::Derived => "derived",
            Verdict::SameArchitecture => "same_architecture",
            Verdict::Unrelated => "unrelated",
        }
    }
    /// In English, for the API and the CLI (the app translates its own wording).
    pub fn english(self) -> &'static str {
        match self {
            Verdict::Identical => "Identical weights",
            Verdict::SameWeights => "Same weights (re-saved, converted, quantised or very lightly tuned)",
            Verdict::Derived => "Derived from the same base (fine-tuned or merged)",
            Verdict::SameArchitecture => "Same architecture, independent weights",
            Verdict::Unrelated => "Unrelated models",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Pair {
    pub a: String,
    pub b: String,
    pub r: f32,
}

#[derive(Debug, Clone)]
pub struct Match {
    pub pairs: Vec<Pair>,
    /// Paired tensors over the larger model's tensor count.
    pub coverage: f32,
    /// Median correlation of the pairs.
    pub similarity: f32,
    pub verdict: Verdict,
}

impl Match {
    pub fn to_json(&self, pairs: usize) -> Json {
        let list: Vec<Json> = self.pairs.iter().take(pairs).map(|p| obj! { "a" => p.a.clone(), "b" => p.b.clone(), "r" => p.r }).collect();
        obj! { "verdict" => self.verdict.id(), "verdict_text" => self.verdict.english(), "similarity" => self.similarity, "coverage" => self.coverage, "paired" => self.pairs.len(), "pairs" => list }
    }
}

fn shape_key(s: &[u64]) -> Vec<u64> {
    let mut k = s.to_vec();
    k.sort_unstable();
    k
}

/// Compare two prints.
pub fn compare(a: &Fingerprint, b: &Fingerprint) -> Match {
    let mut used = vec![false; b.tensors.len()];
    let mut pairs = Vec::new();
    let by_name: std::collections::HashMap<String, usize> = b.tensors.iter().enumerate().map(|(i, t)| (normalise(&t.name), i)).collect();
    let mut rest = Vec::new();
    for ta in &a.tensors {
        match by_name.get(&normalise(&ta.name)) {
            Some(&j) if !used[j] && shape_key(&ta.shape) == shape_key(&b.tensors[j].shape) => {
                used[j] = true;
                pairs.push(Pair { a: ta.name.clone(), b: b.tensors[j].name.clone(), r: pearson(&ta.sample, &b.tensors[j].sample) });
            }
            _ => rest.push(ta),
        }
    }
    // The rest by shape, in file order.
    for ta in rest {
        let key = shape_key(&ta.shape);
        if let Some(j) = (0..b.tensors.len()).find(|&j| !used[j] && shape_key(&b.tensors[j].shape) == key) {
            used[j] = true;
            pairs.push(Pair { a: ta.name.clone(), b: b.tensors[j].name.clone(), r: pearson(&ta.sample, &b.tensors[j].sample) });
        }
    }
    let total = a.tensors.len().max(b.tensors.len()).max(1);
    let coverage = pairs.len() as f32 / total as f32;
    let mut rs: Vec<f32> = pairs.iter().map(|p| p.r).collect();
    rs.sort_by(f32::total_cmp);
    let similarity = if rs.is_empty() { 0.0 } else { rs[rs.len() / 2] };
    let verdict = if a.digest == b.digest && a.tensors.len() == b.tensors.len() {
        Verdict::Identical
    } else if coverage >= 0.5 && similarity >= 0.97 {
        Verdict::SameWeights
    } else if coverage >= 0.5 && similarity >= 0.3 {
        Verdict::Derived
    } else if coverage >= 0.8 {
        Verdict::SameArchitecture
    } else {
        Verdict::Unrelated
    };
    Match { pairs, coverage, similarity, verdict }
}

impl Fingerprint {
    /// A short id: the digest in hex.
    pub fn id(&self) -> String {
        format!("{:016x}", self.digest)
    }
    pub fn to_json(&self) -> Json {
        obj! { "path" => self.path.clone(), "format" => self.format.clone(), "params" => self.params, "tensors" => self.tensors.len(), "id" => self.id() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn print(name: &str, vals: Vec<Vec<f32>>) -> Fingerprint {
        let tensors = vals.into_iter().enumerate().map(|(i, s)| TensorPrint { name: format!("model.layers.{i}.w"), shape: vec![16, 16], mean: 0.0, std: 1.0, sample: s }).collect();
        Fingerprint { path: name.into(), format: "test".into(), params: 0, tensors, digest: name.len() as u64 }
    }

    fn noise(seed: u64, n: usize) -> Vec<f32> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
            })
            .collect()
    }

    #[test]
    fn verdicts_follow_the_weights() {
        let base: Vec<Vec<f32>> = (0..8).map(|i| noise(i, SAMPLE)).collect();
        let a = print("a", base.clone());
        // Quantised-like: rounded to a coarse grid.
        let q = print("qq", base.iter().map(|v| v.iter().map(|x| (x * 16.0).round() / 16.0).collect()).collect());
        assert_eq!(compare(&a, &q).verdict, Verdict::SameWeights);
        // Fine-tuned-like: base plus noise of similar size.
        let ft = print("ftt", base.iter().enumerate().map(|(i, v)| v.iter().zip(noise(100 + i as u64, SAMPLE)).map(|(x, n)| x + 0.8 * n).collect()).collect());
        assert_eq!(compare(&a, &ft).verdict, Verdict::Derived);
        let other = print("othe", (0..8).map(|i| noise(50 + i, SAMPLE)).collect());
        assert_eq!(compare(&a, &other).verdict, Verdict::SameArchitecture);
        let mut same = a.clone();
        same.path = "b".into();
        assert_eq!(compare(&a, &same).verdict, Verdict::Identical);
    }

    #[test]
    fn prefixes_do_not_matter() {
        assert_eq!(normalise("model.layers.0.w"), normalise("layers.0.w"));
        assert_eq!(normalise("base_model.model.model.x"), "x");
    }
}
