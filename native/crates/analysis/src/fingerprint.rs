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
    // One of the two nearly whole inside a larger one (a merge, extra parts, layers taken out) is
    // a relation too, though most of the larger one has no partner.
    let small = a.tensors.len().min(b.tensors.len());
    let inside = pairs.len() >= 8 && pairs.len() * 5 >= small * 4;
    let mut rs: Vec<f32> = pairs.iter().map(|p| p.r).collect();
    rs.sort_by(f32::total_cmp);
    let similarity = if rs.is_empty() { 0.0 } else { rs[rs.len() / 2] };
    let verdict = if a.digest == b.digest && a.tensors.len() == b.tensors.len() {
        Verdict::Identical
    } else if coverage >= 0.5 && similarity >= 0.97 {
        Verdict::SameWeights
    } else if (coverage >= 0.5 || inside) && similarity >= 0.3 {
        Verdict::Derived
    } else if coverage >= 0.8 {
        Verdict::SameArchitecture
    } else {
        Verdict::Unrelated
    };
    Match { pairs, coverage, similarity, verdict }
}

/// The block a tensor belongs to and its name without the block's number.
fn place(name: &str) -> (Option<usize>, String) {
    let n = normalise(name);
    let l = crate::timeline::layer_of(&n);
    let role = match l {
        Some(l) => n.splitn(2, &format!(".{l}.")).last().unwrap_or(&n).to_string(),
        None => n,
    };
    (l, role)
}

/// What "nothing in common" looks like for these two models: every paired tensor correlated with
/// the partner of another one of the same shape. The middle and the 95th percentile of |r|.
pub fn background(a: &Fingerprint, b: &Fingerprint, m: &Match) -> Option<(f32, f32)> {
    let find = |f: &Fingerprint| f.tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect::<std::collections::HashMap<_, _>>();
    let (ia, ib) = (find(a), find(b));
    let of: Vec<(&TensorPrint, &TensorPrint)> = m.pairs.iter().filter_map(|p| Some((&a.tensors[*ia.get(&p.a)?], &b.tensors[*ib.get(&p.b)?]))).collect();
    let mut rs = Vec::new();
    for (i, (x, _)) in of.iter().enumerate() {
        // Constant tensors (norms at 1) say nothing about chance.
        let next = (1..of.len()).map(|k| of[(i + k) % of.len()].1).find(|y| shape_key(&y.shape) == shape_key(&x.shape) && y.std > 1e-9);
        if let Some(y) = next.filter(|_| x.std > 1e-9 && x.shape.len() > 1) {
            rs.push(pearson(&x.sample, &y.sample).abs());
        }
    }
    rs.sort_by(f32::total_cmp);
    (!rs.is_empty()).then(|| (rs[rs.len() / 2], rs[((rs.len() as f64 * 0.95) as usize).min(rs.len() - 1)]))
}

/// Every layer of `a` beside every layer of `b`: the median correlation of their matrices, row by
/// row. The same model gives a bright diagonal; layers dropped, repeated or moved shift it.
#[derive(Debug, Clone, Default)]
pub struct LayerMap {
    pub rows: usize,
    pub cols: usize,
    pub r: Vec<f32>,
}

impl LayerMap {
    /// For each layer of `a`: the layer of `b` most like it, and how much.
    pub fn best(&self) -> Vec<(usize, f32)> {
        self.r.chunks(self.cols.max(1)).map(|row| row.iter().copied().enumerate().max_by(|x, y| x.1.total_cmp(&y.1)).unwrap_or((0, 0.0))).collect()
    }
    /// How many layers of `a` have a clear partner (r ≥ 0.3), and how many of those are elsewhere.
    pub fn moved(&self) -> (usize, usize) {
        let found: Vec<(usize, usize)> = self.best().iter().enumerate().filter(|x| x.1 .1 >= 0.3).map(|(i, b)| (i, b.0)).collect();
        (found.len(), found.iter().filter(|(i, j)| i != j).count())
    }
}

pub fn layer_map(a: &Fingerprint, b: &Fingerprint) -> LayerMap {
    // Matrices only: norms are alike in every layer.
    type ByRole<'a> = std::collections::HashMap<String, &'a TensorPrint>;
    let gather = |f: &'_ Fingerprint| -> Vec<Vec<(String, usize)>> {
        let mut v: Vec<Vec<(String, usize)>> = Vec::new();
        for (i, t) in f.tensors.iter().enumerate().filter(|t| t.1.shape.len() > 1) {
            if let (Some(l), role) = place(&t.name) {
                if l < 4096 {
                    v.resize(v.len().max(l + 1), Vec::new());
                    v[l].push((role, i));
                }
            }
        }
        v
    };
    let (la, lb) = (gather(a), gather(b));
    let cols: Vec<ByRole> = lb.iter().map(|l| l.iter().map(|(r, i)| (r.clone(), &b.tensors[*i])).collect()).collect();
    let mut r = Vec::with_capacity(la.len() * lb.len());
    for x in &la {
        for y in &cols {
            let mut rs: Vec<f32> = x.iter().filter_map(|(role, i)| {
                let t = &a.tensors[*i];
                y.get(role).filter(|o| shape_key(&o.shape) == shape_key(&t.shape)).map(|o| pearson(&t.sample, &o.sample))
            }).collect();
            rs.sort_by(f32::total_cmp);
            r.push(if rs.is_empty() { 0.0 } else { rs[rs.len() / 2] });
        }
    }
    LayerMap { rows: la.len(), cols: lb.len(), r }
}

/// The pairs laid out by layer (rows) and by part of the layer (columns, in file order); NaN where
/// a part has no pair.
pub fn part_map(m: &Match) -> (Vec<usize>, Vec<String>, Vec<f32>) {
    let mut layers = std::collections::BTreeSet::new();
    let mut parts: Vec<String> = Vec::new();
    let mut cells = Vec::new();
    for p in &m.pairs {
        if let (Some(l), role) = place(&p.a) {
            layers.insert(l);
            let c = parts.iter().position(|x| *x == role).unwrap_or_else(|| {
                parts.push(role);
                parts.len() - 1
            });
            cells.push((l, c, p.r));
        }
    }
    let layers: Vec<usize> = layers.into_iter().collect();
    let mut r = vec![f32::NAN; layers.len() * parts.len()];
    for (l, c, v) in cells {
        if let Ok(row) = layers.binary_search(&l) {
            r[row * parts.len() + c] = v;
        }
    }
    (layers, parts, r)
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

    /// A model with its third layer dropped: the later layers are found one place on, unrelated
    /// weights have no partner, and the background is what unrelated weights reach.
    #[test]
    fn dropped_layers_show_in_the_map() {
        let base: Vec<Vec<f32>> = (0..8).map(|i| noise(i, SAMPLE)).collect();
        let a = print("a", base.clone());
        let mut less = base.clone();
        less.remove(2);
        let b = print("bb", less);
        let map = layer_map(&a, &b);
        assert_eq!((map.rows, map.cols), (8, 7));
        let to: Vec<usize> = map.best().iter().map(|x| x.0).collect();
        assert_eq!((&to[..2], &to[3..]), (&[0usize, 1][..], &[2usize, 3, 4, 5, 6][..]));
        assert_eq!(map.moved(), (7, 5));
        let other = print("othe", (0..8).map(|i| noise(50 + i, SAMPLE)).collect());
        assert_eq!(layer_map(&a, &other).moved().0, 0);
        // The whole of `a` inside a model four times its size, and a stranger of that size.
        let grown = |first: &dyn Fn(usize) -> u64| print("larger", (0..32).map(|i| noise(first(i), SAMPLE)).collect());
        assert_eq!(compare(&a, &grown(&|i| if i < 8 { i as u64 } else { 900 + i as u64 })).verdict, Verdict::Derived);
        assert_eq!(compare(&a, &grown(&|i| 900 + i as u64)).verdict, Verdict::Unrelated);
        let (mid, high) = background(&a, &a, &compare(&a, &a)).unwrap();
        // |r| of 256 independent values: about 0.67/16 in the middle, 1.96/16 at 95 %.
        assert!(mid < 0.09 && high < 0.25, "{mid} {high}");
        let (layers, parts, r) = part_map(&compare(&a, &a));
        assert_eq!((layers.len(), parts, r.len()), (8, vec!["w".to_string()], 8));
        assert!(r.iter().all(|x| (x - 1.0).abs() < 1e-5), "{r:?}");
    }

    #[test]
    fn prefixes_do_not_matter() {
        assert_eq!(normalise("model.layers.0.w"), normalise("layers.0.w"));
        assert_eq!(normalise("base_model.model.model.x"), "x");
    }
}
