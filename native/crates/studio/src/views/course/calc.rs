//! The small sums behind the pictures: every number a "try it" scene shows is worked out here.

use modeldive_ui::motion::hash01;

/// Least-squares line through points: (height at 0, slope).
pub fn least_squares(p: &[(f32, f32)]) -> (f32, f32) {
    let n = p.len() as f32;
    let (mx, my) = (p.iter().map(|q| q.0).sum::<f32>() / n, p.iter().map(|q| q.1).sum::<f32>() / n);
    let b = p.iter().map(|q| (q.0 - mx) * (q.1 - my)).sum::<f32>() / p.iter().map(|q| (q.0 - mx).powi(2)).sum::<f32>();
    (my - b * mx, b)
}
/// Mean squared error of the line a + b·x.
pub fn mse(p: &[(f32, f32)], a: f32, b: f32) -> f32 {
    p.iter().map(|q| (a + b * q.0 - q.1).powi(2)).sum::<f32>() / p.len() as f32
}
/// `rounds` of gradient descent on that error, from a flat line at 0.9: (a, b, error).
pub fn descend_line(p: &[(f32, f32)], rounds: usize, rate: f32) -> (f32, f32, f32) {
    let (mut a, mut b) = (0.9f32, 0.0f32);
    let n = p.len() as f32;
    for _ in 0..rounds {
        let ga = p.iter().map(|q| 2.0 * (a + b * q.0 - q.1)).sum::<f32>() / n;
        let gb = p.iter().map(|q| 2.0 * (a + b * q.0 - q.1) * q.0).sum::<f32>() / n;
        a -= rate * ga;
        b -= rate * gb;
    }
    (a, b, mse(p, a, b))
}

/// Ten points of a wave with noise; `set` 0 is for training, 1 is new.
pub fn wavy(set: u32) -> Vec<(f32, f32)> {
    (0..10u32)
        .map(|i| {
            let x = (i as f32 + if set == 0 { 0.1 } else { 0.55 }) / 10.0;
            (x, 0.5 + 0.28 * (x * 5.6).sin() + (hash01(i, 40 + set) - 0.5) * 0.2)
        })
        .collect()
}
/// Polynomial of degree `deg` by least squares (Chebyshev basis, a whisper of ridge to keep the
/// solve stable). Weights for `poly_at`.
pub fn poly_fit(p: &[(f32, f32)], deg: usize) -> Vec<f64> {
    let n = deg + 1;
    let mut m = vec![vec![0.0f64; n + 1]; n];
    for q in p {
        let b = basis(q.0 as f64, n);
        for i in 0..n {
            for j in 0..n {
                m[i][j] += b[i] * b[j];
            }
            m[i][n] += b[i] * q.1 as f64;
        }
    }
    for (i, row) in m.iter_mut().enumerate() {
        row[i] += 1e-9;
    }
    solve(m)
}
pub fn basis(x: f64, n: usize) -> Vec<f64> {
    let z = 2.0 * x - 1.0;
    let mut v = vec![1.0, z];
    while v.len() < n {
        let k = v.len();
        v.push(2.0 * z * v[k - 1] - v[k - 2]);
    }
    v.truncate(n);
    v
}
pub fn poly_at(w: &[f64], x: f32) -> f32 {
    basis(x as f64, w.len()).iter().zip(w).map(|(a, b)| a * b).sum::<f64>() as f32
}
/// Root mean squared error of the polynomial on points.
pub fn rms(p: &[(f32, f32)], w: &[f64]) -> f32 {
    (p.iter().map(|q| (poly_at(w, q.0) - q.1).powi(2)).sum::<f32>() / p.len() as f32).sqrt()
}
/// Gaussian elimination with pivoting on an n × (n + 1) table.
pub fn solve(mut m: Vec<Vec<f64>>) -> Vec<f64> {
    let n = m.len();
    for i in 0..n {
        let p = (i..n).max_by(|a, b| m[*a][i].abs().total_cmp(&m[*b][i].abs())).unwrap_or(i);
        m.swap(i, p);
        for r in i + 1..n {
            let f = m[r][i] / m[i][i];
            for k in i..=n {
                let v = m[i][k];
                m[r][k] -= f * v;
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        x[i] = (m[i][n] - (i + 1..n).map(|k| m[i][k] * x[k]).sum::<f64>()) / m[i][i];
    }
    x
}

/// Three loose groups of points in the unit square.
pub fn blobs() -> Vec<(f32, f32)> {
    let c = [(0.25, 0.3), (0.72, 0.26), (0.5, 0.75)];
    (0..45u32).map(|i| (c[(i % 3) as usize].0 + (hash01(i, 21) - 0.5) * 0.32, c[(i % 3) as usize].1 + (hash01(i, 22) - 0.5) * 0.34)).collect()
}
/// k-means from fixed starting centres: (centres, owner of each point, mean distance).
pub fn k_means(p: &[(f32, f32)], k: usize, steps: usize) -> (Vec<(f32, f32)>, Vec<usize>, f32) {
    let start = [(0.45, 0.45), (0.55, 0.4), (0.5, 0.55), (0.62, 0.52), (0.38, 0.55)];
    let mut c: Vec<(f32, f32)> = start[..k.clamp(1, 5)].to_vec();
    let d = |a: (f32, f32), b: (f32, f32)| ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt();
    let near = |c: &[(f32, f32)], q: (f32, f32)| (0..c.len()).min_by(|a, b| d(c[*a], q).total_cmp(&d(c[*b], q))).unwrap_or(0);
    for _ in 0..steps {
        let own: Vec<usize> = p.iter().map(|q| near(&c, *q)).collect();
        for (i, m) in c.iter_mut().enumerate() {
            let mine: Vec<_> = p.iter().zip(&own).filter(|(_, o)| **o == i).map(|(q, _)| *q).collect();
            if !mine.is_empty() {
                let n = mine.len() as f32;
                *m = (mine.iter().map(|q| q.0).sum::<f32>() / n, mine.iter().map(|q| q.1).sum::<f32>() / n);
            }
        }
    }
    let own: Vec<usize> = p.iter().map(|q| near(&c, *q)).collect();
    let spread = p.iter().zip(&own).map(|(q, o)| d(c[*o], *q)).sum::<f32>() / p.len() as f32;
    (c, own, spread)
}

pub fn softmax(z: &[f32], temp: f32) -> Vec<f32> {
    let t = temp.max(1e-3);
    let m = z.iter().copied().fold(f32::MIN, f32::max);
    let e: Vec<f32> = z.iter().map(|v| ((v - m) / t).exp()).collect();
    let sum: f32 = e.iter().sum();
    e.iter().map(|v| v / sum).collect()
}
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    dot(a, b) / (dot(a, a).sqrt() * dot(b, b).sqrt()).max(1e-9)
}
/// Surprise in bits.
pub fn entropy(p: &[f32]) -> f32 {
    -p.iter().filter(|v| **v > 0.0).map(|v| v * v.log2()).sum::<f32>()
}

/// The valley of the descent pictures, its slope, and `n` steps from the left side.
pub fn valley(x: f32) -> f32 {
    0.9 * (x - 0.6).powi(2) * 3.2 + 0.05 * (x * 14.0).cos() + 0.07
}
pub fn valley_slope(x: f32) -> f32 {
    0.9 * 6.4 * (x - 0.6) - 0.05 * 14.0 * (x * 14.0).sin()
}
pub fn walk(rate: f32, n: usize) -> Vec<f32> {
    let mut x = 0.08f32;
    let mut out = vec![x];
    for _ in 0..n {
        x = (x - rate * valley_slope(x)).clamp(-0.5, 1.7);
        out.push(x);
    }
    out
}

/// A picture run through a 3 × 3 filter (no padding), 0..1 by size of the response.
pub fn filter(px: &[f32], side: usize, k: &[f32; 9]) -> Vec<f32> {
    let n = side - 2;
    (0..n * n)
        .map(|i| {
            let (r, q) = (i / n, i % n);
            (0..9).map(|j| px[(r + j / 3) * side + q + j % 3] * k[j]).sum::<f32>().abs().min(1.0)
        })
        .collect()
}
/// Strongest value of each 2 × 2 square.
pub fn pool(px: &[f32], side: usize) -> Vec<f32> {
    let n = side / 2;
    (0..n * n).map(|i| (0..4).map(|j| px[(i / n * 2 + j / 2) * side + i % n * 2 + j % 2]).fold(0.0, f32::max)).collect()
}

/// Byte-pair merges on `words`, up to `n`: the pieces of every word and the merges made.
pub fn merges(words: &[&str], n: usize) -> (Vec<Vec<String>>, Vec<String>) {
    let mut w: Vec<Vec<String>> = words.iter().map(|w| w.chars().map(String::from).collect()).collect();
    let mut made = Vec::new();
    for _ in 0..n {
        let mut counts: Vec<((String, String), usize)> = Vec::new();
        for p in &w {
            for q in p.windows(2) {
                let key = (q[0].clone(), q[1].clone());
                match counts.iter_mut().find(|c| c.0 == key) {
                    Some(c) => c.1 += 1,
                    None => counts.push((key, 1)),
                }
            }
        }
        // The most frequent pair, the first seen when equal.
        let top = counts.iter().map(|c| c.1).max().unwrap_or(0);
        let Some(((a, b), _)) = counts.into_iter().find(|c| c.1 == top && top > 1) else { break };
        for p in &mut w {
            let mut i = 0;
            while i + 1 < p.len() {
                if p[i] == a && p[i + 1] == b {
                    p[i] = format!("{a}{b}");
                    p.remove(i + 1);
                }
                i += 1;
            }
        }
        made.push(format!("{a}{b}"));
    }
    (w, made)
}

/// Sizes of the frequencies 0..n/2 in a signal (plain discrete Fourier transform), 0..1.
pub fn spectrum(x: &[f32]) -> Vec<f32> {
    let n = x.len();
    (0..n / 2)
        .map(|f| {
            let (mut a, mut b) = (0.0f32, 0.0f32);
            for (i, v) in x.iter().enumerate() {
                let g = std::f32::consts::TAU * f as f32 * i as f32 / n as f32;
                a += v * g.cos();
                b += v * g.sin();
            }
            (a * a + b * b).sqrt() * 2.0 / n as f32
        })
        .collect()
}

pub fn mean_sd(v: &[f32]) -> (f32, f32) {
    let m = v.iter().sum::<f32>() / v.len() as f32;
    (m, (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / v.len() as f32).sqrt())
}

/// Letters of DNA in the order of the standard codon table, and the protein letter of each
/// codon ("*" = stop).
pub const BASES: [char; 4] = ['T', 'C', 'A', 'G'];
const CODONS: &[u8; 64] = b"FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG";
pub fn codon(a: usize, b: usize, c: usize) -> char {
    CODONS[(a % 4) * 16 + (b % 4) * 4 + c % 4] as char
}
pub fn amino(letter: char) -> &'static str {
    match letter {
        'F' => "Phe", 'L' => "Leu", 'S' => "Ser", 'Y' => "Tyr", 'C' => "Cys", 'W' => "Trp", 'P' => "Pro", 'H' => "His", 'Q' => "Gln", 'R' => "Arg",
        'I' => "Ile", 'M' => "Met", 'T' => "Thr", 'N' => "Asn", 'K' => "Lys", 'V' => "Val", 'A' => "Ala", 'D' => "Asp", 'E' => "Glu", 'G' => "Gly",
        _ => "stop",
    }
}

/// The bell curve.
pub fn bell(x: f32, m: f32, sd: f32) -> f32 {
    (-(x - m).powi(2) / (2.0 * sd * sd)).exp() / (sd * (std::f32::consts::TAU).sqrt())
}
/// Share of a bell curve below `z` (Abramowitz and Stegun 7.1.26, error under 1e-5).
pub fn below(z: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.3275911 * z.abs() / std::f32::consts::SQRT_2);
    let e = 1.0 - (((((1.061405427 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-z * z / 2.0).exp();
    if z >= 0.0 { 0.5 + e / 2.0 } else { 0.5 - e / 2.0 }
}
