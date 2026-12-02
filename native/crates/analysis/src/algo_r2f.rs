//! Round two (ROADMAP 6u): quantum algorithms as exact state-vector simulations, streaming and
//! sketching, online algorithms, approximation algorithms and cryptographic extras. Each run
//! checks itself (exact reference, proven bound or certificate) and reports `verified`.

use super::num::{gcd, powmod};
use super::{e, nums_json, Entry, Frame, Input, Kind, Res, Rng, Shape, Tracer};
use modeldive_core::obj;
use std::collections::{HashMap, HashSet};

fn fin(t: &mut Tracer, note: impl Into<String>, f: Frame) {
    t.step(note, f);
}

// ---------- state vectors ----------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct C(pub f64, pub f64);
impl C {
    fn mul(self, o: C) -> C {
        C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn add(self, o: C) -> C {
        C(self.0 + o.0, self.1 + o.1)
    }
    fn norm2(self) -> f64 {
        self.0 * self.0 + self.1 * self.1
    }
    fn cis(th: f64) -> C {
        C(th.cos(), th.sin())
    }
    fn scale(self, k: f64) -> C {
        C(self.0 * k, self.1 * k)
    }
}

pub struct Qs {
    pub n: usize,
    pub s: Vec<C>,
}

impl Qs {
    pub fn new(n: usize) -> Qs {
        let mut s = vec![C(0.0, 0.0); 1 << n];
        s[0] = C(1.0, 0.0);
        Qs { n, s }
    }
    fn gate(&mut self, q: usize, m: [[C; 2]; 2], t: &mut Tracer) {
        for i in 0..self.s.len() {
            if i >> q & 1 == 0 {
                let j = i | 1 << q;
                let (a, b) = (self.s[i], self.s[j]);
                self.s[i] = m[0][0].mul(a).add(m[0][1].mul(b));
                self.s[j] = m[1][0].mul(a).add(m[1][1].mul(b));
            }
        }
        t.op(self.s.len() as u64);
    }
    pub fn h(&mut self, q: usize, t: &mut Tracer) {
        let r = std::f64::consts::FRAC_1_SQRT_2;
        self.gate(q, [[C(r, 0.0), C(r, 0.0)], [C(r, 0.0), C(-r, 0.0)]], t);
    }
    pub fn x(&mut self, q: usize, t: &mut Tracer) {
        self.gate(q, [[C(0.0, 0.0), C(1.0, 0.0)], [C(1.0, 0.0), C(0.0, 0.0)]], t);
    }
    pub fn z(&mut self, q: usize, t: &mut Tracer) {
        self.gate(q, [[C(1.0, 0.0), C(0.0, 0.0)], [C(0.0, 0.0), C(-1.0, 0.0)]], t);
    }
    pub fn cphase(&mut self, c: usize, q: usize, th: f64) {
        let w = C::cis(th);
        for i in 0..self.s.len() {
            if i >> c & 1 == 1 && i >> q & 1 == 1 {
                self.s[i] = self.s[i].mul(w);
            }
        }
    }
    pub fn cnot(&mut self, c: usize, q: usize) {
        for i in 0..self.s.len() {
            if i >> c & 1 == 1 && i >> q & 1 == 0 {
                self.s.swap(i, i | 1 << q);
            }
        }
    }
    pub fn swap(&mut self, a: usize, b: usize) {
        for i in 0..self.s.len() {
            if i >> a & 1 == 1 && i >> b & 1 == 0 {
                let j = (i & !(1 << a)) | 1 << b;
                self.s.swap(i, j);
            }
        }
    }
    /// Measure qubit q: sample, collapse, renormalise.
    pub fn measure(&mut self, q: usize, g: &mut Rng) -> usize {
        let p1: f64 = (0..self.s.len()).filter(|i| i >> q & 1 == 1).map(|i| self.s[i].norm2()).sum();
        let b = (g.f() < p1) as usize;
        let k = if b == 1 { p1 } else { 1.0 - p1 }.sqrt();
        for i in 0..self.s.len() {
            self.s[i] = if i >> q & 1 == b { self.s[i].scale(1.0 / k) } else { C(0.0, 0.0) };
        }
        b
    }
    fn probs(&self) -> Vec<f64> {
        self.s.iter().map(|c| c.norm2()).collect()
    }
    fn frame(&self) -> Frame {
        Frame::Series { xy: self.probs().iter().enumerate().map(|(k, &p)| [k as f64, p]).collect(), marks: vec![] }
    }
}

/// QFT on qubits lo..lo+m (little-endian value), with the final swaps.
pub fn qft(q: &mut Qs, lo: usize, m: usize, inverse: bool, t: &mut Tracer) {
    let sg = if inverse { -1.0 } else { 1.0 };
    if !inverse {
        for k in (0..m).rev() {
            q.h(lo + k, t);
            for j in (0..k).rev() {
                q.cphase(lo + j, lo + k, sg * std::f64::consts::PI / (1u64 << (k - j)) as f64);
            }
        }
        for k in 0..m / 2 {
            q.swap(lo + k, lo + m - 1 - k);
        }
    } else {
        for k in 0..m / 2 {
            q.swap(lo + k, lo + m - 1 - k);
        }
        for k in 0..m {
            for j in 0..k {
                q.cphase(lo + j, lo + k, sg * std::f64::consts::PI / (1u64 << (k - j)) as f64);
            }
            q.h(lo + k, t);
        }
    }
}

fn random_state(n: usize, g: &mut Rng) -> Vec<C> {
    let mut v: Vec<C> = (0..1 << n).map(|_| C(g.normal(), g.normal())).collect();
    let nn: f64 = v.iter().map(|c| c.norm2()).sum::<f64>().sqrt();
    for c in v.iter_mut() {
        *c = c.scale(1.0 / nn);
    }
    v
}

fn qft_e(i: &Input, t: &mut Tracer) -> Res {
    let n = i.p("qubits", 5.0).clamp(1.0, 12.0) as usize;
    let mut g = Rng(i.seed ^ 0x9f7);
    let x = random_state(n, &mut g);
    let mut q = Qs { n, s: x.clone() };
    qft(&mut q, 0, n, false, t);
    fin(t, "after the QFT circuit (probabilities)", q.frame());
    let nn = 1usize << n;
    let mut err: f64 = 0.0;
    for k in 0..nn {
        let mut y = C(0.0, 0.0);
        for j in 0..nn {
            y = y.add(x[j].mul(C::cis(std::f64::consts::TAU * (j * k) as f64 / nn as f64)));
        }
        let y = y.scale(1.0 / (nn as f64).sqrt());
        err = err.max((y.0 - q.s[k].0).abs()).max((y.1 - q.s[k].1).abs());
    }
    let mut back = Qs { n, s: q.s.clone() };
    qft(&mut back, 0, n, true, &mut Tracer::quiet());
    let inv_err = back.s.iter().zip(&x).map(|(a, b)| (a.0 - b.0).abs().max((a.1 - b.1).abs())).fold(0.0, f64::max);
    Ok(obj! { "qubits" => n, "max_error_vs_dft" => err, "inverse_error" => inv_err, "verified" => err < 1e-9 && inv_err < 1e-9 })
}

fn grover(i: &Input, t: &mut Tracer) -> Res {
    let n = i.p("qubits", 6.0).clamp(2.0, 14.0) as usize;
    let nn = 1usize << n;
    let marked = (i.seed as usize * 2654435761) % nn;
    let mut q = Qs::new(n);
    for k in 0..n {
        q.h(k, t);
    }
    let th = (1.0 / (nn as f64).sqrt()).asin();
    let iters = (std::f64::consts::FRAC_PI_4 / th).floor() as usize;
    let mut ok = true;
    for it in 1..=iters {
        q.s[marked] = q.s[marked].scale(-1.0);
        // Diffusion 2|s⟩⟨s| − I as inversion about the mean.
        let mean = q.s.iter().fold(C(0.0, 0.0), |a, &c| a.add(c)).scale(1.0 / nn as f64);
        for c in q.s.iter_mut() {
            *c = C(2.0 * mean.0 - c.0, 2.0 * mean.1 - c.1);
        }
        t.op(nn as u64);
        let p = q.s[marked].norm2();
        ok &= (p - ((2 * it + 1) as f64 * th).sin().powi(2)).abs() < 1e-9;
        t.lazy(|| format!("iteration {it}: P(marked) = {p:.4}"), || q.frame());
    }
    let p = q.s[marked].norm2();
    Ok(obj! { "qubits" => n, "marked" => marked, "iterations" => iters, "success_probability" => p, "verified" => ok && p >= 1.0 - 1.0 / nn as f64 - 1e-9 })
}

fn deutsch_jozsa(i: &Input, t: &mut Tracer) -> Res {
    let n = i.p("qubits", 5.0).clamp(1.0, 14.0) as usize;
    let nn = 1usize << n;
    let mut g = Rng(i.seed ^ 0xd7);
    let mut ok = true;
    let mut answers = Vec::new();
    for trial in 0..6 {
        let constant = trial % 2 == 0;
        let f: Vec<bool> = if constant {
            vec![g.below(2) == 1; nn]
        } else {
            let mut v: Vec<bool> = (0..nn).map(|k| k < nn / 2).collect();
            for k in (1..nn).rev() {
                v.swap(k, g.below(k + 1));
            }
            v
        };
        let mut q = Qs::new(n);
        for k in 0..n {
            q.h(k, t);
        }
        for (k, c) in q.s.iter_mut().enumerate() {
            if f[k] {
                *c = c.scale(-1.0);
            }
        }
        for k in 0..n {
            q.h(k, t);
        }
        let p0 = q.s[0].norm2();
        let says_constant = p0 > 0.5;
        ok &= says_constant == constant && (p0 - if constant { 1.0 } else { 0.0 }).abs() < 1e-9;
        answers.push(if says_constant { "constant" } else { "balanced" });
        t.lazy(|| format!("oracle {trial}: P(|0…0⟩) = {p0:.3} → {}", if says_constant { "constant" } else { "balanced" }), || q.frame());
    }
    Ok(obj! { "answers" => answers, "verified" => ok })
}

fn bernstein_vazirani(i: &Input, t: &mut Tracer) -> Res {
    let n = i.p("qubits", 6.0).clamp(1.0, 14.0) as usize;
    let s = (i.seed as usize).wrapping_mul(40503) % (1 << n);
    let mut q = Qs::new(n);
    for k in 0..n {
        q.h(k, t);
    }
    for (x, c) in q.s.iter_mut().enumerate() {
        if (x & s).count_ones() % 2 == 1 {
            *c = c.scale(-1.0);
        }
    }
    for k in 0..n {
        q.h(k, t);
    }
    fin(t, format!("one query reveals s = {s:0n$b}"), q.frame());
    let p = q.s[s].norm2();
    Ok(obj! { "secret" => s, "probability" => p, "verified" => (p - 1.0).abs() < 1e-9 })
}

fn simon(i: &Input, t: &mut Tracer) -> Res {
    let n = 4usize;
    let mut g = Rng(i.seed ^ 0x51);
    let s = 1 + g.below((1 << n) - 1);
    // f(x) = f(x ⊕ s): a random label per pair.
    let mut lab = vec![usize::MAX; 1 << n];
    let mut next: Vec<usize> = (0..1 << n).collect();
    for k in (1..next.len()).rev() {
        next.swap(k, g.below(k + 1));
    }
    let mut c = 0;
    for x in 0..1 << n {
        if lab[x] == usize::MAX {
            lab[x] = next[c];
            lab[x ^ s] = next[c];
            c += 1;
        }
    }
    let mut eqs: Vec<usize> = Vec::new();
    let mut queries = 0;
    while queries < 100 {
        queries += 1;
        let mut q = Qs::new(2 * n);
        for k in 0..n {
            q.h(k, t);
        }
        // Oracle |x⟩|0⟩ → |x⟩|f(x)⟩ (input low bits, output high bits).
        let mut ns = vec![C(0.0, 0.0); q.s.len()];
        for x in 0..1 << n {
            ns[x | lab[x] << n] = q.s[x];
        }
        q.s = ns;
        for k in n..2 * n {
            q.measure(k, &mut g);
        }
        for k in 0..n {
            q.h(k, t);
        }
        let mut y = 0;
        for k in 0..n {
            y |= q.measure(k, &mut g) << k;
        }
        eqs.push(y);
        let rank = {
            let mut b: Vec<usize> = Vec::new();
            for &e0 in &eqs {
                let mut e1 = e0;
                for &r in &b {
                    e1 = e1.min(e1 ^ r);
                }
                if e1 != 0 {
                    b.push(e1);
                }
            }
            b.len()
        };
        t.lazy(|| format!("query {queries}: y = {y:04b}, rank {rank}"), || Frame::Bits { bytes: (0..n).map(|k| (y >> k & 1) as u8).collect(), hi: vec![] });
        if rank == n - 1 {
            break;
        }
    }
    let cand: Vec<usize> = (1..1 << n).filter(|&z| eqs.iter().all(|&y| (y & z).count_ones() % 2 == 0)).collect();
    let found = if cand.len() == 1 { cand[0] } else { 0 };
    Ok(obj! { "secret" => s, "found" => found, "queries" => queries, "verified" => found == s })
}

fn cont_frac_denoms(num: u64, den: u64, max: u64) -> Vec<u64> {
    let (mut a, mut b) = (num, den);
    let (mut p0, mut q0, mut p1, mut q1) = (0u64, 1u64, 1u64, 0u64);
    let mut out = Vec::new();
    while b != 0 {
        let c = a / b;
        let (p2, q2) = (c * p1 + p0, c * q1 + q0);
        if q2 > max {
            break;
        }
        out.push(q2);
        (p0, q0, p1, q1) = (p1, q1, p2, q2);
        (a, b) = (b, a % b);
    }
    out
}

fn shor(i: &Input, t: &mut Tracer) -> Res {
    let ns = [15u64, 21, 33, 35, 39, 51];
    let nn = ns[(i.seed as usize) % ns.len()];
    let mut g = Rng(i.seed ^ 0x5401);
    let a = loop {
        let a = 2 + g.below(nn as usize - 3) as u64;
        if gcd(a, nn) == 1 {
            break a;
        }
    };
    let order = (1..=nn).find(|&r| powmod(a, r, nn) == 1).unwrap();
    let tq = 2 * (64 - nn.leading_zeros()) as usize + 1;
    let qn = 1usize << tq;
    let mut found = 0u64;
    let mut samples = 0;
    while samples < 20 {
        samples += 1;
        // Register after measuring a^x mod N = f0: uniform over x with that value.
        let x0 = g.below(qn) as u64;
        let f0 = powmod(a, x0, nn);
        let mut re: Vec<f64> = (0..qn).map(|x| if powmod(a, x as u64, nn) == f0 { 1.0 } else { 0.0 }).collect();
        let norm = re.iter().sum::<f64>().sqrt();
        re.iter_mut().for_each(|v| *v /= norm);
        let mut im = vec![0.0; qn];
        super::num::fft_in(&mut re, &mut im, false, t);
        let p: Vec<f64> = (0..qn).map(|k| (re[k] * re[k] + im[k] * im[k]) / qn as f64).collect();
        let total: f64 = p.iter().sum();
        let mut u = g.f() * total;
        let mut k = 0;
        while k + 1 < qn && u > p[k] {
            u -= p[k];
            k += 1;
        }
        let mut r_cand = 1u64;
        for d in cont_frac_denoms(k as u64, qn as u64, nn) {
            if d > 0 && powmod(a, d, nn) == 1 {
                r_cand = d;
                break;
            }
        }
        if found == 0 {
            found = r_cand;
        } else {
            found = found / gcd(found, r_cand) * r_cand;
        }
        let pk = p.clone();
        t.lazy(|| format!("sample {samples}: measured k = {k}, candidate period {r_cand}"), || Frame::Series { xy: pk.iter().enumerate().map(|(x, &v)| [x as f64, v]).collect(), marks: vec![[k as f64, pk[k]]] });
        if found > 0 && powmod(a, found, nn) == 1 && found == (1..=found).find(|&r| powmod(a, r, nn) == 1).unwrap() {
            break;
        }
    }
    let mut factors = vec![];
    if found % 2 == 0 {
        let y = powmod(a, found / 2, nn);
        if y != nn - 1 {
            factors = vec![gcd(y + 1, nn), gcd(y + nn - 1, nn)];
        }
    }
    Ok(obj! { "n" => nn, "a" => a, "counting_qubits" => tq, "period" => found, "true_period" => order, "factors" => nums_json(&factors.iter().map(|&x| x as f64).collect::<Vec<_>>()), "verified" => found == order && factors.iter().all(|&f| f == 1 || f == nn || nn % f == 0) })
}

fn teleport(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x7e1);
    let mut ok = true;
    let mut fid = Vec::new();
    for _ in 0..8 {
        let st = random_state(1, &mut g);
        let mut q = Qs::new(3);
        q.s = vec![C(0.0, 0.0); 8];
        q.s[0] = st[0];
        q.s[1] = st[1];
        q.h(1, t);
        q.cnot(1, 2);
        q.cnot(0, 1);
        q.h(0, t);
        let m0 = q.measure(0, &mut g);
        let m1 = q.measure(1, &mut g);
        if m1 == 1 {
            q.x(2, t);
        }
        if m0 == 1 {
            q.z(2, t);
        }
        let base = m0 | m1 << 1;
        let (b0, b1) = (q.s[base], q.s[base | 4]);
        // Fidelity |⟨ψ|φ⟩|².
        let ov = C(st[0].0 * b0.0 + st[0].1 * b0.1 + st[1].0 * b1.0 + st[1].1 * b1.1, st[0].0 * b0.1 - st[0].1 * b0.0 + st[1].0 * b1.1 - st[1].1 * b1.0);
        let f = ov.norm2();
        ok &= (f - 1.0).abs() < 1e-9;
        fid.push(f);
        t.lazy(|| format!("measured {m0}{m1}; Bob's fidelity {f:.6}"), || q.frame());
    }
    Ok(obj! { "fidelities" => nums_json(&fid), "verified" => ok })
}

fn superdense(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x5d);
    let mut ok = true;
    for bits in 0..4usize {
        let mut q = Qs::new(2);
        q.h(0, t);
        q.cnot(0, 1);
        if bits & 1 == 1 {
            q.x(0, t);
        }
        if bits & 2 == 2 {
            q.z(0, t);
        }
        q.cnot(0, 1);
        q.h(0, t);
        let got = q.measure(1, &mut g) | q.measure(0, &mut g) << 1;
        let want = (bits & 1) | (bits >> 1) << 1;
        ok &= got == want;
        fin(t, format!("sent {bits:02b}, Bob reads {got:02b}"), q.frame());
    }
    Ok(obj! { "messages" => 4, "verified" => ok })
}

fn phase_estimation(i: &Input, t: &mut Tracer) -> Res {
    let m = i.p("counting_qubits", 6.0).clamp(1.0, 12.0) as usize;
    let mut g = Rng(i.seed ^ 0x9e);
    let mut ok = true;
    let mut ests = Vec::new();
    for trial in 0..4 {
        let phi = if trial % 2 == 0 { g.below(1 << m) as f64 / (1 << m) as f64 } else { g.f() };
        // Counting qubits 0..m, target qubit m in the eigenstate |1⟩ of U = diag(1, e^{2πiφ}).
        let mut q = Qs::new(m + 1);
        q.x(m, t);
        for k in 0..m {
            q.h(k, t);
            q.cphase(k, m, std::f64::consts::TAU * phi * (1u64 << k) as f64);
        }
        qft(&mut q, 0, m, true, t);
        let p: Vec<f64> = (0..1 << m).map(|k| q.s[k | 1 << m].norm2()).collect();
        let best = (0..1 << m).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap();
        let est = best as f64 / (1 << m) as f64;
        let d = (est - phi).abs().min(1.0 - (est - phi).abs());
        ok &= if trial % 2 == 0 { (p[best] - 1.0).abs() < 1e-9 } else { d <= 1.0 / (1 << m) as f64 && p[best] >= 4.0 / std::f64::consts::PI.powi(2) - 1e-9 };
        ests.push(est);
        let pk = p.clone();
        t.lazy(|| format!("φ = {phi:.5}: most likely estimate {est:.5} (p = {:.3})", pk[best]), || Frame::Series { xy: pk.iter().enumerate().map(|(k, &v)| [k as f64, v]).collect(), marks: vec![] });
    }
    Ok(obj! { "estimates" => nums_json(&ests), "verified" => ok })
}

// ---------- streaming and sketching ----------

fn zipf_stream(g: &mut Rng, n: usize, universe: usize) -> Vec<u64> {
    let w: Vec<f64> = (1..=universe).map(|k| 1.0 / k as f64).collect();
    let tot: f64 = w.iter().sum();
    (0..n)
        .map(|_| {
            let mut u = g.f() * tot;
            let mut k = 0;
            while k + 1 < universe && u > w[k] {
                u -= w[k];
                k += 1;
            }
            k as u64
        })
        .collect()
}

fn hash64(x: u64, seed: u64) -> u64 {
    let mut z = x.wrapping_add(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_add(0x632B_E59B_D9B4_E019);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn exact_counts(s: &[u64]) -> HashMap<u64, usize> {
    let mut m = HashMap::new();
    for &x in s {
        *m.entry(x).or_insert(0) += 1;
    }
    m
}

fn stream_of(i: &Input) -> Vec<u64> {
    let mut g = Rng(i.seed ^ 0x57);
    let n = (i.p("length", 5000.0) as usize).clamp(10, 10_000_000);
    zipf_stream(&mut g, n, 500)
}

fn counters_frame(m: &HashMap<u64, usize>) -> Frame {
    let mut rows: Vec<(u64, usize)> = m.iter().map(|(&k, &v)| (k, v)).collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.1));
    Frame::Table { rows: rows.iter().take(20).map(|(k, v)| (format!("item {k}"), v.to_string())).collect(), hi: vec![] }
}

fn misra_gries(i: &Input, t: &mut Tracer) -> Res {
    let s = stream_of(i);
    let k = 20usize;
    let mut c: HashMap<u64, usize> = HashMap::new();
    for (j, &x) in s.iter().enumerate() {
        t.op(1);
        if let Some(v) = c.get_mut(&x) {
            *v += 1;
        } else if c.len() < k {
            c.insert(x, 1);
        } else {
            c.retain(|_, v| {
                *v -= 1;
                *v > 0
            });
        }
        if j % (s.len() / 20).max(1) == 0 {
            t.lazy(|| format!("after {j} items: {} counters", c.len()), || counters_frame(&c));
        }
    }
    let ex = exact_counts(&s);
    let bound = s.len() / (k + 1);
    let ok = ex.iter().all(|(x, &f)| {
        let est = c.get(x).copied().unwrap_or(0);
        est <= f && f <= est + bound
    });
    Ok(obj! { "counters" => k, "error_bound" => bound, "verified" => ok })
}

fn space_saving(i: &Input, t: &mut Tracer) -> Res {
    let s = stream_of(i);
    let k = 20usize;
    let mut c: HashMap<u64, usize> = HashMap::new();
    for (j, &x) in s.iter().enumerate() {
        t.op(1);
        if let Some(v) = c.get_mut(&x) {
            *v += 1;
        } else if c.len() < k {
            c.insert(x, 1);
        } else {
            let (&mk, &mv) = c.iter().min_by_key(|e| (*e.1, *e.0)).unwrap();
            c.remove(&mk);
            c.insert(x, mv + 1);
        }
        if j % (s.len() / 20).max(1) == 0 {
            t.lazy(|| format!("after {j} items"), || counters_frame(&c));
        }
    }
    let ex = exact_counts(&s);
    let minc = c.values().copied().min().unwrap_or(0);
    let ok = c.iter().all(|(x, &est)| {
        let f = ex.get(x).copied().unwrap_or(0);
        est >= f && est - f <= s.len() / k
    }) && ex.iter().all(|(x, &f)| c.contains_key(x) || f <= minc);
    Ok(obj! { "counters" => k, "min_counter" => minc, "verified" => ok })
}

fn lossy_counting(i: &Input, t: &mut Tracer) -> Res {
    let s = stream_of(i);
    let eps: f64 = 0.01;
    let w = (1.0 / eps).ceil() as usize;
    let mut d: HashMap<u64, (usize, usize)> = HashMap::new();
    for (j, &x) in s.iter().enumerate() {
        let b = j / w + 1;
        let e = d.entry(x).or_insert((0, b - 1));
        e.0 += 1;
        t.op(1);
        if (j + 1) % w == 0 {
            d.retain(|_, v| v.0 + v.1 > b);
            let m: HashMap<u64, usize> = d.iter().map(|(&k, v)| (k, v.0)).collect();
            t.lazy(|| format!("bucket {b} done: {} entries", m.len()), || counters_frame(&m));
        }
    }
    let ex = exact_counts(&s);
    let n = s.len() as f64;
    let ok = ex.iter().all(|(x, &f)| {
        let est = d.get(x).map_or(0, |v| v.0);
        est <= f && f as f64 <= est as f64 + eps * n + 1e-9
    });
    Ok(obj! { "epsilon" => eps, "entries" => d.len(), "verified" => ok })
}

fn count_sketch(i: &Input, t: &mut Tracer) -> Res {
    let s = stream_of(i);
    let (d, w) = (7usize, 256usize);
    let mut tab = vec![vec![0i64; w]; d];
    for &x in &s {
        for r in 0..d {
            let h = hash64(x, r as u64);
            tab[r][(h % w as u64) as usize] += if h >> 63 == 1 { 1 } else { -1 };
        }
        t.op(d as u64);
    }
    let est = |x: u64| {
        let mut v: Vec<i64> = (0..d).map(|r| {
            let h = hash64(x, r as u64);
            tab[r][(h % w as u64) as usize] * if h >> 63 == 1 { 1 } else { -1 }
        }).collect();
        v.sort_unstable();
        v[d / 2]
    };
    let ex = exact_counts(&s);
    let f2: f64 = ex.values().map(|&f| (f * f) as f64).sum();
    let sd = (f2 / w as f64).sqrt();
    let mut worst: f64 = 0.0;
    for x in 0..20u64 {
        worst = worst.max((est(x) - ex.get(&x).copied().unwrap_or(0) as i64).abs() as f64 / sd);
    }
    fin(t, format!("worst error on the top items: {worst:.2} standard deviations"), Frame::Grid { w, h: d, v: tab.iter().flatten().map(|&x| x as f64).collect(), hi: vec![] });
    Ok(obj! { "rows" => d, "width" => w, "worst_error_in_sd" => worst, "verified" => worst <= 3.0 })
}

fn flajolet_martin(i: &Input, t: &mut Tracer) -> Res {
    let s = stream_of(i);
    let m = 64usize;
    let mut bm = vec![0u64; m];
    for &x in &s {
        let h = hash64(x, 99);
        let j = (h % m as u64) as usize;
        let r = (h / m as u64).trailing_zeros().min(63);
        bm[j] |= 1 << r;
        t.op(1);
    }
    let mean_r: f64 = bm.iter().map(|&b| (!b).trailing_zeros() as f64).sum::<f64>() / m as f64;
    let est = m as f64 / 0.77351 * 2f64.powf(mean_r);
    let truth = exact_counts(&s).len() as f64;
    fin(t, format!("PCSA estimate {est:.0}, true {truth}"), Frame::Bits { bytes: bm.iter().map(|&b| (!b).trailing_zeros() as u8).collect(), hi: vec![] });
    Ok(obj! { "estimate" => est, "distinct" => truth, "verified" => (est - truth).abs() <= 0.35 * truth })
}

fn ams_f2(i: &Input, t: &mut Tracer) -> Res {
    let s = stream_of(i);
    let (groups, per) = (9usize, 32usize);
    let mut z = vec![0i64; groups * per];
    for &x in &s {
        for (k, zk) in z.iter_mut().enumerate() {
            *zk += if hash64(x, 1000 + k as u64) & 1 == 1 { 1 } else { -1 };
        }
        t.op(z.len() as u64);
    }
    let mut means: Vec<f64> = (0..groups).map(|gi| z[gi * per..(gi + 1) * per].iter().map(|&v| (v * v) as f64).sum::<f64>() / per as f64).collect();
    means.sort_by(f64::total_cmp);
    let est = means[groups / 2];
    let f2: f64 = exact_counts(&s).values().map(|&f| (f * f) as f64).sum();
    fin(t, format!("median of means {est:.0}, true F₂ {f2}"), Frame::arr(&means, &[groups / 2], &[]));
    Ok(obj! { "estimate" => est, "f2" => f2, "verified" => (est - f2).abs() <= 0.3 * f2 })
}

fn minhash(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x3a);
    let k = 256;
    let a: HashSet<u64> = (0..400).map(|_| g.below(1000) as u64).collect();
    let mut b: HashSet<u64> = a.iter().copied().filter(|_| g.f() < 0.7).collect();
    for _ in 0..150 {
        b.insert(1000 + g.below(500) as u64);
    }
    let sig = |s: &HashSet<u64>| (0..k).map(|h| s.iter().map(|&x| hash64(x, h as u64)).min().unwrap()).collect::<Vec<u64>>();
    let (sa, sb) = (sig(&a), sig(&b));
    t.op((k * (a.len() + b.len())) as u64);
    let est = sa.iter().zip(&sb).filter(|(x, y)| x == y).count() as f64 / k as f64;
    let j = a.intersection(&b).count() as f64 / a.union(&b).count() as f64;
    fin(t, format!("MinHash estimate {est:.3}, exact Jaccard {j:.3}"), Frame::Table { rows: vec![("estimate".into(), format!("{est:.3}")), ("exact".into(), format!("{j:.3}"))], hi: vec![] });
    Ok(obj! { "estimate" => est, "jaccard" => j, "verified" => (est - j).abs() <= 0.1 })
}

fn kmv(i: &Input, t: &mut Tracer) -> Res {
    let s = stream_of(i);
    let k = 128usize;
    let mut mins: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
    for &x in &s {
        let h = hash64(x, 7);
        if mins.len() < k {
            mins.insert(h);
        } else if h < *mins.iter().next_back().unwrap() && !mins.contains(&h) {
            mins.insert(h);
            let last = *mins.iter().next_back().unwrap();
            mins.remove(&last);
        }
        t.op(1);
    }
    let truth = exact_counts(&s).len() as f64;
    let est = if mins.len() < k { mins.len() as f64 } else { (k - 1) as f64 / (*mins.iter().next_back().unwrap() as f64 / u64::MAX as f64) };
    fin(t, format!("k-th smallest hash gives {est:.0} distinct (true {truth})"), Frame::Table { rows: vec![("k".into(), k.to_string()), ("estimate".into(), format!("{est:.0}"))], hi: vec![] });
    Ok(obj! { "estimate" => est, "distinct" => truth, "verified" => (est - truth).abs() <= 0.3 * truth })
}

fn dgim(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xd6);
    let w = 200usize;
    let n = 3000;
    let bits: Vec<u8> = (0..n).map(|k| (g.f() < 0.3 + 0.3 * ((k as f64) / 400.0).sin().abs()) as u8).collect();
    // Buckets (timestamp of newest 1, size), newest first; at most two of each size.
    let mut b: Vec<(usize, usize)> = Vec::new();
    let mut ok = true;
    for (k, &bit) in bits.iter().enumerate() {
        while b.last().is_some_and(|x| x.0 + w <= k) {
            b.pop();
        }
        if bit == 1 {
            b.insert(0, (k, 1));
            let mut j = 0;
            while j + 2 < b.len() {
                if b[j].1 == b[j + 1].1 && b[j + 1].1 == b[j + 2].1 {
                    b[j + 1].1 *= 2;
                    b.remove(j + 2);
                }
                j += 1;
            }
        }
        t.op(1);
        let est = if b.is_empty() { 0.0 } else { b[..b.len() - 1].iter().map(|x| x.1 as f64).sum::<f64>() + b.last().unwrap().1 as f64 / 2.0 };
        let truth = bits[(k + 1).saturating_sub(w)..=k].iter().map(|&x| x as f64).sum::<f64>();
        ok &= (est - truth).abs() <= 0.5 * truth + 1e-9;
        if k % 150 == 0 {
            let sizes: Vec<f64> = b.iter().map(|x| x.1 as f64).collect();
            t.lazy(|| format!("t = {k}: estimate {est}, true {truth}"), || Frame::arr(&sizes, &[], &[]));
        }
    }
    Ok(obj! { "window" => w, "buckets" => b.len(), "verified" => ok })
}

fn gk_quantiles(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x6b);
    let eps = 0.02;
    let n = 4000;
    let data: Vec<f64> = (0..n).map(|_| g.normal() * 10.0 + if g.f() < 0.3 { 30.0 } else { 0.0 }).collect();
    // Tuples (v, g, Δ) sorted by v.
    let mut s: Vec<(f64, usize, usize)> = Vec::new();
    for (k, &v) in data.iter().enumerate() {
        let pos = s.partition_point(|x| x.0 < v);
        let delta = if pos == 0 || pos == s.len() { 0 } else { (2.0 * eps * k as f64).floor() as usize };
        s.insert(pos, (v, 1, delta));
        t.op(1);
        if k % (1.0 / (2.0 * eps)) as usize == 0 {
            let cap = (2.0 * eps * (k + 1) as f64).floor() as usize;
            let mut j = s.len().saturating_sub(2);
            while j >= 1 {
                if s[j].1 + s[j + 1].1 + s[j + 1].2 <= cap {
                    s[j + 1].1 += s[j].1;
                    s.remove(j);
                }
                j -= 1;
            }
            let ks = s.len();
            t.lazy(|| format!("after {k} values: {ks} tuples kept"), || Frame::arr(&s.iter().map(|x| x.0).collect::<Vec<_>>(), &[], &[]));
        }
    }
    let mut sorted = data.clone();
    sorted.sort_by(f64::total_cmp);
    let mut ok = true;
    let mut worst: f64 = 0.0;
    for q in [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99] {
        let r = (q * n as f64).ceil();
        let mut rmin = 0usize;
        let mut ans = s[0].0;
        for (j, x) in s.iter().enumerate() {
            rmin += x.1;
            if (rmin + x.2) as f64 > r + eps * n as f64 {
                ans = s[j.saturating_sub(1)].0;
                break;
            }
            ans = x.0;
        }
        let lo = sorted.partition_point(|&x| x < ans) as f64 + 1.0;
        let hi = sorted.partition_point(|&x| x <= ans) as f64;
        let err = if r < lo { lo - r } else if r > hi { r - hi } else { 0.0 };
        worst = worst.max(err);
        ok &= err <= eps * n as f64;
    }
    Ok(obj! { "epsilon" => eps, "tuples" => s.len(), "worst_rank_error" => worst, "verified" => ok })
}

// ---------- online algorithms ----------

fn ski_rental(i: &Input, t: &mut Tracer) -> Res {
    let buy = i.p("buy_cost", 10.0).clamp(1.0, 1000.0) as usize;
    let mut worst: f64 = 0.0;
    let mut ratios = Vec::new();
    for days in 1..=5 * buy {
        let online = if days < buy { days } else { buy - 1 + buy };
        let opt = days.min(buy);
        let r = online as f64 / opt as f64;
        worst = worst.max(r);
        ratios.push(r);
        t.op(1);
    }
    fin(t, format!("worst ratio {worst:.3} (bound 2 − 1/B = {:.3})", 2.0 - 1.0 / buy as f64), Frame::Series { xy: ratios.iter().enumerate().map(|(k, &r)| [(k + 1) as f64, r]).collect(), marks: vec![] });
    Ok(obj! { "buy_cost" => buy, "worst_ratio" => worst, "verified" => worst <= 2.0 - 1.0 / buy as f64 + 1e-12 })
}

fn lru_vs_opt(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x1c);
    let k = 4usize;
    let reqs: Vec<usize> = (0..400).map(|j| if j % 50 < 25 { g.below(6) } else { g.below(12) }).collect();
    let mut cache: Vec<usize> = Vec::new();
    let mut lru = 0;
    for &p in &reqs {
        if let Some(pos) = cache.iter().position(|&x| x == p) {
            cache.remove(pos);
        } else {
            lru += 1;
            if cache.len() == k {
                cache.remove(0);
            }
        }
        cache.push(p);
        t.op(1);
    }
    // Bélády's OPT.
    let mut c2: Vec<usize> = Vec::new();
    let mut opt = 0;
    for (j, &p) in reqs.iter().enumerate() {
        if c2.contains(&p) {
            continue;
        }
        opt += 1;
        if c2.len() == k {
            let far = *c2.iter().max_by_key(|&&x| reqs[j + 1..].iter().position(|&y| y == x).unwrap_or(usize::MAX)).unwrap();
            c2.retain(|&x| x != far);
        }
        c2.push(p);
    }
    fin(t, format!("LRU {lru} faults, OPT {opt}"), Frame::Table { rows: vec![("LRU".into(), lru.to_string()), ("OPT".into(), opt.to_string())], hi: vec![] });
    Ok(obj! { "lru_faults" => lru, "opt_faults" => opt, "cache" => k, "verified" => opt <= lru && lru <= k * opt + k })
}

fn max_bipartite(n: usize, adj: &[Vec<usize>]) -> usize {
    let mut mr = vec![usize::MAX; n];
    fn aug(u: usize, adj: &[Vec<usize>], seen: &mut Vec<bool>, mr: &mut Vec<usize>) -> bool {
        for &v in &adj[u] {
            if !seen[v] {
                seen[v] = true;
                if mr[v] == usize::MAX || aug(mr[v], adj, seen, mr) {
                    mr[v] = u;
                    return true;
                }
            }
        }
        false
    }
    (0..adj.len()).filter(|&u| aug(u, adj, &mut vec![false; n], &mut mr)).count()
}

fn online_matching(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x0b);
    let mut ok = true;
    let mut rows = Vec::new();
    for _ in 0..10 {
        let (l, r) = (12, 12);
        let adj: Vec<Vec<usize>> = (0..l).map(|_| (0..r).filter(|_| g.f() < 0.2).collect()).collect();
        let mut used = vec![false; r];
        let mut greedy = 0;
        for a in &adj {
            if let Some(&v) = a.iter().find(|&&v| !used[v]) {
                used[v] = true;
                greedy += 1;
            }
            t.op(a.len() as u64);
        }
        let opt = max_bipartite(r, &adj);
        ok &= 2 * greedy >= opt && greedy <= opt;
        rows.push((format!("greedy {greedy}"), format!("optimum {opt}")));
    }
    fin(t, "greedy online matching vs maximum", Frame::Table { rows, hi: vec![] });
    Ok(obj! { "verified" => ok })
}

fn opt_bins(items: &[f64]) -> usize {
    let n = items.len();
    let full = (1usize << n) - 1;
    let mut fits = vec![false; 1 << n];
    for m in 0..1usize << n {
        fits[m] = (0..n).filter(|&k| m >> k & 1 == 1).map(|k| items[k]).sum::<f64>() <= 1.0 + 1e-12;
    }
    let mut dp = vec![usize::MAX; 1 << n];
    dp[0] = 0;
    for m in 1..=full {
        let low = m.isolate_lowest_one();
        let mut sub = m;
        while sub > 0 {
            if sub & low != 0 && fits[sub] && dp[m ^ sub] != usize::MAX {
                dp[m] = dp[m].min(dp[m ^ sub] + 1);
            }
            sub = (sub - 1) & m;
        }
    }
    dp[full]
}

fn bin_pack(items: &[f64], rule: u8, t: &mut Tracer) -> Vec<f64> {
    let mut bins: Vec<f64> = Vec::new();
    for &x in items {
        t.op(bins.len() as u64 + 1);
        let pick = match rule {
            0 => bins.last().filter(|&&b| b + x <= 1.0 + 1e-12).map(|_| bins.len() - 1),
            1 => bins.iter().position(|&b| b + x <= 1.0 + 1e-12),
            _ => (0..bins.len()).filter(|&k| bins[k] + x <= 1.0 + 1e-12).max_by(|&a, &b| bins[a].total_cmp(&bins[b])),
        };
        match pick {
            Some(k) => bins[k] += x,
            None => bins.push(x),
        }
    }
    bins
}

fn bin_e(i: &Input, t: &mut Tracer, rule: u8, decreasing: bool) -> Res {
    let mut g = Rng(i.seed ^ 0xb1 ^ rule as u64);
    let mut ok = true;
    let mut out = Vec::new();
    for trial in 0..6 {
        let mut items: Vec<f64> = (0..10).map(|_| (5 + g.below(60)) as f64 / 100.0).collect();
        if decreasing {
            items.sort_by(|a, b| b.total_cmp(a));
        }
        let mut quiet = Tracer::quiet();
        let bins = bin_pack(&items, rule, if trial == 0 { &mut *t } else { &mut quiet });
        let opt = opt_bins(&items) as f64;
        let b = bins.len() as f64;
        ok &= b >= opt && match (rule, decreasing) {
            (1, true) => b <= 11.0 / 9.0 * opt + 6.0 / 9.0 + 1e-9,
            (0, _) => b <= 2.0 * opt,
            _ => b <= (1.7 * opt).ceil() + 1e-9,
        };
        out.push(b);
        if trial == 0 {
            fin(t, format!("{} bins (optimum {opt})", bins.len()), Frame::arr(&bins, &[], &[]));
        }
    }
    Ok(obj! { "bins" => nums_json(&out), "verified" => ok })
}
fn next_fit(i: &Input, t: &mut Tracer) -> Res {
    bin_e(i, t, 0, false)
}
fn first_fit(i: &Input, t: &mut Tracer) -> Res {
    bin_e(i, t, 1, false)
}
fn best_fit(i: &Input, t: &mut Tracer) -> Res {
    bin_e(i, t, 2, false)
}
fn ffd(i: &Input, t: &mut Tracer) -> Res {
    bin_e(i, t, 1, true)
}

fn secretary(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x5ec);
    let n = 50;
    let trials = 4000;
    let cut = (n as f64 / std::f64::consts::E).round() as usize;
    let mut wins = 0;
    for _ in 0..trials {
        let mut p: Vec<usize> = (0..n).collect();
        for k in (1..n).rev() {
            p.swap(k, g.below(k + 1));
        }
        let best_seen = p[..cut].iter().copied().max().unwrap_or(0);
        let pick = p[cut..].iter().copied().find(|&x| x > best_seen).unwrap_or(p[n - 1]);
        wins += (pick == n - 1) as usize;
        t.op(n as u64);
    }
    let rate = wins as f64 / trials as f64;
    fin(t, format!("hired the best in {rate:.3} of trials (1/e = 0.368)"), Frame::Table { rows: vec![("success".into(), format!("{rate:.3}"))], hi: vec![] });
    Ok(obj! { "success_rate" => rate, "verified" => (rate - 1.0 / std::f64::consts::E).abs() < 0.04 })
}

fn greedy_load(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x10ad);
    let m = 3;
    let mut ok = true;
    for _ in 0..6 {
        let jobs: Vec<u64> = (0..9).map(|_| 1 + g.below(20) as u64).collect();
        let mut load = vec![0u64; m];
        for &j in &jobs {
            let k = (0..m).min_by_key(|&k| load[k]).unwrap();
            load[k] += j;
            t.op(m as u64);
        }
        let mk = *load.iter().max().unwrap();
        let mut opt = u64::MAX;
        for a in 0..3usize.pow(jobs.len() as u32) {
            let mut l = [0u64; 3];
            let mut x = a;
            for &j in &jobs {
                l[x % 3] += j;
                x /= 3;
            }
            opt = opt.min(*l.iter().max().unwrap());
        }
        ok &= mk as f64 <= (2.0 - 1.0 / m as f64) * opt as f64 + 1e-9;
        let lf: Vec<f64> = load.iter().map(|&x| x as f64).collect();
        t.lazy(|| format!("makespan {mk}, optimum {opt}"), || Frame::arr(&lf, &[], &[]));
    }
    Ok(obj! { "machines" => m, "verified" => ok })
}

// ---------- approximation algorithms ----------

fn simple_edges(i: &Input) -> (usize, Vec<(usize, usize)>) {
    let n = i.graph.n;
    let mut es: Vec<(usize, usize)> = i.graph.edges.iter().filter(|e| e.0 < n && e.1 < n && e.0 != e.1).map(|e| (e.0.min(e.1), e.0.max(e.1))).collect();
    es.sort_unstable();
    es.dedup();
    (n, es)
}

fn min_vc_brute(n: usize, es: &[(usize, usize)], w: &[f64]) -> f64 {
    (0u32..1 << n).filter(|m| es.iter().all(|&(a, b)| m >> a & 1 == 1 || m >> b & 1 == 1)).map(|m| (0..n).filter(|&k| m >> k & 1 == 1).map(|k| w[k]).sum::<f64>()).fold(f64::INFINITY, f64::min)
}

fn vc_matching(i: &Input, t: &mut Tracer) -> Res {
    let (n, es) = simple_edges(i);
    let mut inc = vec![false; n];
    for &(a, b) in &es {
        t.op(1);
        if !inc[a] && !inc[b] {
            inc[a] = true;
            inc[b] = true;
        }
    }
    let size = inc.iter().filter(|&&x| x).count() as f64;
    let valid = es.iter().all(|&(a, b)| inc[a] || inc[b]);
    let ok = valid && if n <= 18 { size <= 2.0 * min_vc_brute(n, &es, &vec![1.0; n]) } else { true };
    fin(t, format!("cover of {size} nodes from a maximal matching"), Frame::Graph { node: inc.iter().map(|&x| x as u8 as f64).collect(), hi: (0..n).filter(|&k| inc[k]).collect(), edges: vec![], done: vec![] });
    Ok(obj! { "cover_size" => size, "verified" => ok })
}

fn vc_pricing(i: &Input, t: &mut Tracer) -> Res {
    let (n, es) = simple_edges(i);
    let w: Vec<f64> = (0..n).map(|k| (k % 5 + 1) as f64).collect();
    let mut slack = w.clone();
    let mut tight = vec![false; n];
    for &(a, b) in &es {
        t.op(1);
        if tight[a] || tight[b] {
            continue;
        }
        let p = slack[a].min(slack[b]);
        slack[a] -= p;
        slack[b] -= p;
        tight[a] |= slack[a] <= 1e-12;
        tight[b] |= slack[b] <= 1e-12;
    }
    let cost: f64 = (0..n).filter(|&k| tight[k]).map(|k| w[k]).sum();
    let valid = es.iter().all(|&(a, b)| tight[a] || tight[b]);
    let ok = valid && (n > 18 || cost <= 2.0 * min_vc_brute(n, &es, &w) + 1e-9);
    fin(t, format!("weighted cover cost {cost}"), Frame::Graph { node: w.clone(), hi: (0..n).filter(|&k| tight[k]).collect(), edges: vec![], done: vec![] });
    Ok(obj! { "cost" => cost, "verified" => ok })
}

fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn mst_prim(p: &[[f64; 2]]) -> (f64, Vec<Vec<usize>>) {
    let n = p.len();
    let mut inn = vec![false; n];
    let mut best = vec![(f64::INFINITY, 0usize); n];
    best[0].0 = 0.0;
    let mut adj = vec![vec![]; n];
    let mut tot = 0.0;
    for _ in 0..n {
        let u = (0..n).filter(|&k| !inn[k]).min_by(|&a, &b| best[a].0.total_cmp(&best[b].0)).unwrap();
        inn[u] = true;
        if u != 0 {
            tot += best[u].0;
            adj[u].push(best[u].1);
            adj[best[u].1].push(u);
        }
        for v in 0..n {
            if !inn[v] && dist(p[u], p[v]) < best[v].0 {
                best[v] = (dist(p[u], p[v]), u);
            }
        }
    }
    (tot, adj)
}

fn tour_len(p: &[[f64; 2]], tour: &[usize]) -> f64 {
    (0..tour.len()).map(|k| dist(p[tour[k]], p[tour[(k + 1) % tour.len()]])).sum()
}

fn held_karp(p: &[[f64; 2]]) -> f64 {
    let n = p.len();
    if n <= 1 {
        return 0.0;
    }
    let mut dp = vec![vec![f64::INFINITY; n]; 1 << n];
    dp[1][0] = 0.0;
    for m in 1..1usize << n {
        if m & 1 == 0 {
            continue;
        }
        for last in 0..n {
            let d = dp[m][last];
            if d.is_infinite() {
                continue;
            }
            for nx in 0..n {
                if m >> nx & 1 == 0 {
                    let v = d + dist(p[last], p[nx]);
                    if v < dp[m | 1 << nx][nx] {
                        dp[m | 1 << nx][nx] = v;
                    }
                }
            }
        }
    }
    (1..n).map(|k| dp[(1 << n) - 1][k] + dist(p[k], p[0])).fold(f64::INFINITY, f64::min)
}

fn tsp_mst(i: &Input, t: &mut Tracer) -> Res {
    let p = &i.pts;
    if p.len() < 3 {
        return Err("needs three points".into());
    }
    let (w, adj) = mst_prim(p);
    let mut tour = Vec::new();
    let mut seen = vec![false; p.len()];
    let mut st = vec![0];
    while let Some(u) = st.pop() {
        if seen[u] {
            continue;
        }
        seen[u] = true;
        tour.push(u);
        t.op(1);
        for &v in adj[u].iter().rev() {
            st.push(v);
        }
    }
    let len = tour_len(p, &tour);
    let mut ok = len <= 2.0 * w + 1e-9 && tour.len() == p.len();
    if p.len() <= 12 {
        ok &= len >= held_karp(p) - 1e-9;
    }
    fin(t, format!("tour {len:.2} ≤ 2 × MST {w:.2}"), Frame::Points { pts: p.clone(), path: tour.clone(), segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "length" => len, "mst" => w, "verified" => ok })
}

fn christofides(i: &Input, t: &mut Tracer) -> Res {
    let p = &i.pts;
    let n = p.len();
    if n < 3 {
        return Err("needs three points".into());
    }
    let (w, mut adj) = mst_prim(p);
    let odd: Vec<usize> = (0..n).filter(|&k| adj[k].len() % 2 == 1).collect();
    if odd.len() > 22 {
        return Err("too many odd-degree nodes for the exact matching step".into());
    }
    // Minimum-weight perfect matching on the odd nodes by DP over subsets.
    let k = odd.len();
    let mut dp = vec![f64::INFINITY; 1 << k];
    let mut ch = vec![(0usize, 0usize); 1 << k];
    dp[0] = 0.0;
    for m in 0..1usize << k {
        if dp[m].is_infinite() {
            continue;
        }
        let Some(a) = (0..k).find(|&a| m >> a & 1 == 0) else { continue };
        for b in a + 1..k {
            if m >> b & 1 == 0 {
                let nm = m | 1 << a | 1 << b;
                let v = dp[m] + dist(p[odd[a]], p[odd[b]]);
                if v < dp[nm] {
                    dp[nm] = v;
                    ch[nm] = (a, b);
                }
            }
        }
        t.op(1);
    }
    let mut m = (1usize << k) - 1;
    while m > 0 {
        let (a, b) = ch[m];
        adj[odd[a]].push(odd[b]);
        adj[odd[b]].push(odd[a]);
        m ^= 1 << a | 1 << b;
    }
    // Euler tour (Hierholzer) then shortcut.
    let mut st = vec![0];
    let mut circ = Vec::new();
    while let Some(&u) = st.last() {
        if let Some(v) = adj[u].pop() {
            let pos = adj[v].iter().position(|&x| x == u).unwrap();
            adj[v].swap_remove(pos);
            st.push(v);
        } else {
            circ.push(u);
            st.pop();
        }
    }
    let mut seen = vec![false; n];
    let tour: Vec<usize> = circ.into_iter().filter(|&u| !std::mem::replace(&mut seen[u], true)).collect();
    let len = tour_len(p, &tour);
    let mut ok = tour.len() == n && len <= 2.0 * w + 1e-9;
    if n <= 12 {
        ok &= len <= 1.5 * held_karp(p) + 1e-9;
    }
    fin(t, format!("Christofides tour {len:.2} (matching on {k} odd nodes)"), Frame::Points { pts: p.clone(), path: tour.clone(), segs: vec![], hi: odd.clone(), label: vec![] });
    Ok(obj! { "length" => len, "mst" => w, "odd_nodes" => k, "verified" => ok })
}

fn k_center(i: &Input, t: &mut Tracer) -> Res {
    let p = &i.pts;
    let k = 3usize.min(p.len());
    if k == 0 {
        return Err("needs points".into());
    }
    let mut c = vec![0usize];
    let mut d: Vec<f64> = p.iter().map(|&q| dist(q, p[0])).collect();
    while c.len() < k {
        let far = (0..p.len()).max_by(|&a, &b| d[a].total_cmp(&d[b])).unwrap();
        c.push(far);
        for j in 0..p.len() {
            d[j] = d[j].min(dist(p[j], p[far]));
        }
        t.op(p.len() as u64);
        let cc = c.clone();
        let nc = cc.len();
        t.lazy(|| format!("centre {nc} at point {far}"), || Frame::Points { pts: p.clone(), path: vec![], segs: vec![], hi: cc, label: vec![] });
    }
    let r = d.iter().copied().fold(0.0, f64::max);
    let n = p.len();
    let mut opt = f64::INFINITY;
    if n <= 40 {
        for a in 0..n {
            for b in a + 1..n {
                for cc in b + 1..n {
                    let rr = p.iter().map(|&q| dist(q, p[a]).min(dist(q, p[b])).min(dist(q, p[cc]))).fold(0.0, f64::max);
                    opt = opt.min(rr);
                }
            }
        }
    }
    Ok(obj! { "radius" => r, "optimum" => if opt.is_finite() { opt } else { -1.0 }, "verified" => !(3..=40).contains(&n) || r <= 2.0 * opt + 1e-9 })
}

fn knapsack_fptas(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xf9);
    let eps = i.p("epsilon", 0.1).clamp(0.01, 1.0);
    let n = 14;
    let w: Vec<usize> = (0..n).map(|_| 1 + g.below(30)).collect();
    let v: Vec<f64> = (0..n).map(|_| (1 + g.below(1000)) as f64).collect();
    let cap = w.iter().sum::<usize>() / 2;
    let vmax = v.iter().copied().fold(0.0, f64::max);
    let k = eps * vmax / n as f64;
    let vs: Vec<usize> = v.iter().map(|&x| (x / k).floor() as usize).collect();
    let tot: usize = vs.iter().sum();
    // dp[j][x]: least weight reaching scaled value exactly x with the first j items.
    let mut dp = vec![vec![usize::MAX; tot + 1]; n + 1];
    dp[0][0] = 0;
    for j in 0..n {
        for x in 0..=tot {
            dp[j + 1][x] = dp[j][x];
            if x >= vs[j] && dp[j][x - vs[j]] != usize::MAX {
                dp[j + 1][x] = dp[j + 1][x].min(dp[j][x - vs[j]] + w[j]);
            }
        }
        t.op(tot as u64);
    }
    let best = (0..=tot).filter(|&x| dp[n][x] <= cap).max().unwrap_or(0);
    let mut x = best;
    let mut chosen = vec![];
    for j in (0..n).rev() {
        if dp[j + 1][x] != dp[j][x] {
            chosen.push(j);
            x -= vs[j];
        }
    }
    let got: f64 = chosen.iter().map(|&j| v[j]).sum();
    let gw: usize = chosen.iter().map(|&j| w[j]).sum();
    let mut opt: f64 = 0.0;
    for m in 0u32..1 << n {
        let (ww, vv) = (0..n).filter(|&j| m >> j & 1 == 1).fold((0, 0.0), |a, j| (a.0 + w[j], a.1 + v[j]));
        if ww <= cap {
            opt = opt.max(vv);
        }
    }
    fin(t, format!("value {got} ≥ (1 − ε)·{opt}"), Frame::arr(&v, &chosen, &[]));
    Ok(obj! { "value" => got, "optimum" => opt, "epsilon" => eps, "verified" => gw <= cap && got >= (1.0 - eps) * opt - 1e-9 })
}

fn max_cut_local(i: &Input, t: &mut Tracer) -> Res {
    let (n, es) = simple_edges(i);
    let mut side = vec![false; n];
    loop {
        let mut improved = false;
        for v in 0..n {
            let (same, other) = es.iter().filter(|e| e.0 == v || e.1 == v).fold((0, 0), |a, &(x, y)| {
                let u = if x == v { y } else { x };
                if side[u] == side[v] { (a.0 + 1, a.1) } else { (a.0, a.1 + 1) }
            });
            t.op(1);
            if same > other {
                side[v] = !side[v];
                improved = true;
            }
        }
        if !improved {
            break;
        }
    }
    let cut = es.iter().filter(|&&(a, b)| side[a] != side[b]).count();
    let mut ok = 2 * cut >= es.len();
    if n <= 18 {
        let opt = (0u32..1 << n).map(|m| es.iter().filter(|&&(a, b)| (m >> a & 1) != (m >> b & 1)).count()).max().unwrap_or(0);
        ok &= 2 * cut >= opt;
    }
    fin(t, format!("cut of {cut} of {} edges (local optimum)", es.len()), Frame::Graph { node: side.iter().map(|&b| b as u8 as f64).collect(), hi: vec![], edges: vec![], done: vec![] });
    Ok(obj! { "cut" => cut, "edges" => es.len(), "verified" => ok })
}

fn maxsat_derand(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x3a7);
    let n = 30;
    let f = super::r2e::random_cnf(n, 150, 3, &mut g);
    let mut a: Vec<Option<bool>> = vec![None; n + 1];
    // Method of conditional expectations: E[satisfied] never drops below 7m/8.
    let expect = |a: &[Option<bool>]| -> f64 {
        f.iter().map(|c| {
            let mut free = 0;
            for &l in c {
                match a[l.unsigned_abs() as usize] {
                    Some(v) if v == (l > 0) => return 1.0,
                    Some(_) => {}
                    None => free += 1,
                }
            }
            1.0 - 0.5f64.powi(free)
        }).sum()
    };
    for v in 1..=n {
        a[v] = Some(true);
        let et = expect(&a);
        a[v] = Some(false);
        let ef = expect(&a);
        a[v] = Some(et >= ef);
        t.op(f.len() as u64);
        let e = et.max(ef);
        t.lazy(|| format!("x{v} = {}: expected satisfied {e:.2}", et >= ef), || Frame::Bits { bytes: a.iter().map(|x| x.map_or(2, |b| b as u8)).collect(), hi: vec![v] });
    }
    let sat = f.iter().filter(|c| c.iter().any(|&l| a[l.unsigned_abs() as usize] == Some(l > 0))).count();
    Ok(obj! { "satisfied" => sat, "clauses" => f.len(), "verified" => 8 * sat >= 7 * f.len() })
}

fn greedy_weighted_matching(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n.min(14);
    let mut es: Vec<(usize, usize, f64)> = i.graph.edges.iter().filter(|e| e.0 < n && e.1 < n && e.0 != e.1).copied().collect();
    es.sort_by(|a, b| b.2.total_cmp(&a.2));
    let mut used = vec![false; n];
    let mut w = 0.0;
    let mut chosen = vec![];
    for (k, &(a, b, x)) in es.iter().enumerate() {
        t.op(1);
        if !used[a] && !used[b] {
            used[a] = true;
            used[b] = true;
            w += x;
            chosen.push(k);
        }
    }
    // Exact maximum-weight matching by DP over subsets of nodes.
    let mut best = vec![f64::NEG_INFINITY; 1 << n];
    best[0] = 0.0;
    let mut wm = vec![vec![0.0f64; n]; n];
    for &(a, b, x) in &es {
        wm[a][b] = wm[a][b].max(x);
        wm[b][a] = wm[a][b];
    }
    for m in 0..1usize << n {
        if best[m] == f64::NEG_INFINITY {
            continue;
        }
        let Some(a) = (0..n).find(|&a| m >> a & 1 == 0) else { continue };
        let skip = m | 1 << a;
        best[skip] = best[skip].max(best[m]);
        for b in a + 1..n {
            if m >> b & 1 == 0 && wm[a][b] > 0.0 {
                let nm = m | 1 << a | 1 << b;
                best[nm] = best[nm].max(best[m] + wm[a][b]);
            }
        }
    }
    let opt = best[(1 << n) - 1];
    fin(t, format!("greedy weight {w} ≥ ½ · optimum {opt}"), Frame::Graph { node: vec![0.0; n], hi: vec![], edges: chosen, done: vec![] });
    Ok(obj! { "weight" => w, "optimum" => opt, "verified" => 2.0 * w >= opt - 1e-9 && w <= opt + 1e-9 })
}

// ---------- cryptographic extras ----------

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Pt {
    Inf,
    P(u64, u64),
}

pub struct Curve {
    pub p: u64,
    pub a: u64,
    pub b: u64,
}

impl Curve {
    fn inv(&self, x: u64) -> u64 {
        powmod(x, self.p - 2, self.p)
    }
    pub fn add(&self, u: Pt, v: Pt) -> Pt {
        let p = self.p;
        match (u, v) {
            (Pt::Inf, x) | (x, Pt::Inf) => x,
            (Pt::P(x1, y1), Pt::P(x2, y2)) => {
                if x1 == x2 && (y1 + y2) % p == 0 {
                    return Pt::Inf;
                }
                let l = if x1 == x2 { (3 * x1 % p * x1 % p + self.a) % p * self.inv(2 * y1 % p) % p } else { (y2 + p - y1) % p * self.inv((x2 + p - x1) % p) % p };
                let x3 = (l * l % p + 2 * p - x1 - x2) % p;
                let y3 = (l * ((x1 + p - x3) % p) % p + p - y1) % p;
                Pt::P(x3, y3)
            }
        }
    }
    pub fn mul(&self, mut k: u64, mut q: Pt, t: &mut Tracer) -> Pt {
        let mut r = Pt::Inf;
        while k > 0 {
            if k & 1 == 1 {
                r = self.add(r, q);
            }
            q = self.add(q, q);
            k >>= 1;
            t.op(1);
        }
        r
    }
    pub fn points(&self) -> Vec<Pt> {
        let p = self.p;
        let mut v = vec![Pt::Inf];
        for x in 0..p {
            let rhs = (x * x % p * x % p + self.a * x % p + self.b) % p;
            for y in 0..p {
                if y * y % p == rhs {
                    v.push(Pt::P(x, y));
                }
            }
        }
        v
    }
}

fn pt_frame(c: &Curve, hi: &[Pt]) -> Frame {
    let pts = c.points();
    let xy: Vec<[f64; 2]> = pts.iter().filter_map(|q| if let Pt::P(x, y) = q { Some([*x as f64, *y as f64]) } else { None }).collect();
    let h: Vec<usize> = hi.iter().filter_map(|q| pts.iter().skip(1).position(|r| r == q)).collect();
    Frame::Points { pts: xy, path: vec![], segs: vec![], hi: h, label: vec![] }
}

fn ec_arith(i: &Input, t: &mut Tracer) -> Res {
    let c = Curve { p: 211, a: 2, b: 3 };
    let pts = c.points();
    let order = pts.len() as u64;
    let mut g = Rng(i.seed ^ 0xec);
    let mut ok = true;
    for _ in 0..30 {
        let (a, b, d) = (pts[g.below(pts.len())], pts[g.below(pts.len())], pts[g.below(pts.len())]);
        ok &= c.add(c.add(a, b), d) == c.add(a, c.add(b, d));
        ok &= c.add(a, b) == c.add(b, a);
        ok &= c.mul(order, a, t) == Pt::Inf;
        ok &= pts.contains(&c.add(a, b));
    }
    let g0 = pts[1 + g.below(pts.len() - 1)];
    let k = 1 + g.below(order as usize - 1) as u64;
    let kg = c.mul(k, g0, t);
    fin(t, format!("{k}·G = {kg:?} on y² = x³ + 2x + 3 over F₂₁₁ ({order} points)"), pt_frame(&c, &[g0, kg]));
    Ok(obj! { "points" => order, "verified" => ok })
}

fn ecdh(i: &Input, t: &mut Tracer) -> Res {
    let c = Curve { p: 211, a: 2, b: 3 };
    let pts = c.points();
    let mut g = Rng(i.seed ^ 0xecd);
    let gp = pts[1 + g.below(pts.len() - 1)];
    let (a, b) = (1 + g.below(200) as u64, 1 + g.below(200) as u64);
    let (pa, pb) = (c.mul(a, gp, t), c.mul(b, gp, t));
    let (sa, sb) = (c.mul(a, pb, t), c.mul(b, pa, t));
    fin(t, format!("shared point {sa:?}"), pt_frame(&c, &[gp, pa, pb, sa]));
    Ok(obj! { "alice_public" => format!("{pa:?}"), "bob_public" => format!("{pb:?}"), "shared" => format!("{sa:?}"), "verified" => sa == sb && sa == c.mul(a * b, gp, &mut Tracer::quiet()) })
}

fn ecdsa(i: &Input, t: &mut Tracer) -> Res {
    // A curve whose group order is prime, so every point but O generates it.
    let p = 1009;
    let (c, n) = (1..p).find_map(|b| {
        let c = Curve { p, a: 1, b };
        let n = c.points().len() as u64;
        (n > 2 && super::num::miller_rabin_u64(n, &mut Tracer::quiet()) && (4 + 27 * b * b) % p != 0).then_some((c, n))
    }).unwrap();
    let pts = c.points();
    let mut g = Rng(i.seed ^ 0xd5a);
    let gp = pts[1];
    let d = 1 + g.below(n as usize - 1) as u64;
    let q = c.mul(d, gp, t);
    let h = |m: &[u8]| {
        let x = super::crypto::sha256(m, &mut Tracer::quiet());
        u64::from_be_bytes(x[..8].try_into().unwrap()) % n
    };
    let msg = b"ModelDive";
    let (r, s) = loop {
        let k = 1 + g.below(n as usize - 1) as u64;
        let Pt::P(x, _) = c.mul(k, gp, t) else { continue };
        let r = x % n;
        let s = powmod(k, n - 2, n) * ((h(msg) + r * d % n) % n) % n;
        if r != 0 && s != 0 {
            break (r, s);
        }
    };
    let verify = |m: &[u8], r: u64, s: u64| {
        let w = powmod(s, n - 2, n);
        let (u1, u2) = (h(m) * w % n, r * w % n);
        match c.add(c.mul(u1, gp, &mut Tracer::quiet()), c.mul(u2, q, &mut Tracer::quiet())) {
            Pt::P(x, _) => x % n == r,
            Pt::Inf => false,
        }
    };
    let good = verify(msg, r, s);
    let bad = verify(b"ModelDivf", r, s) || verify(msg, r, (s + 1) % n);
    fin(t, format!("signature (r, s) = ({r}, {s}); verifies: {good}"), pt_frame(&c, &[gp, q]));
    Ok(obj! { "curve_order" => n, "r" => r, "s" => s, "verifies" => good, "tampered_verifies" => bad, "verified" => good && !bad })
}

fn schnorr(i: &Input, t: &mut Tracer) -> Res {
    let (p, q, gg) = (2039u64, 1019u64, 4u64);
    let mut g = Rng(i.seed ^ 0x5c);
    let x = 1 + g.below(q as usize - 1) as u64;
    let y = powmod(gg, x, p);
    let h = |r: u64, m: &[u8]| {
        let mut b = r.to_be_bytes().to_vec();
        b.extend_from_slice(m);
        let d = super::crypto::sha256(&b, &mut Tracer::quiet());
        u64::from_be_bytes(d[..8].try_into().unwrap()) % q
    };
    let k = 1 + g.below(q as usize - 1) as u64;
    let r = powmod(gg, k, p);
    let e = h(r, b"hello");
    let s = (k + q - x * e % q) % q;
    t.op(4);
    let ver = |m: &[u8], s: u64, e: u64| h(powmod(gg, s, p) * powmod(y, e, p) % p, m) == e;
    let good = ver(b"hello", s, e);
    let bad = ver(b"hellp", s, e) || ver(b"hello", (s + 1) % q, e);
    fin(t, format!("signature (s, e) = ({s}, {e})"), Frame::Table { rows: vec![("public y".into(), y.to_string()), ("s".into(), s.to_string()), ("e".into(), e.to_string())], hi: vec![] });
    Ok(obj! { "verifies" => good, "tampered_verifies" => bad, "verified" => good && !bad && powmod(gg, q, p) == 1 })
}

fn paillier(i: &Input, t: &mut Tracer) -> Res {
    let (p, q) = (293u64, 433u64);
    let n = p * q;
    let n2 = n * n;
    let lam = (p - 1) / gcd(p - 1, q - 1) * (q - 1);
    let gg = n + 1;
    let l = |x: u64| (x - 1) / n;
    let mu = {
        let v = l(super::num::powmod(gg, lam, n2)) % n;
        let (_, inv, _) = super::num::ext_gcd(v as i128, n as i128);
        (inv.rem_euclid(n as i128)) as u64
    };
    let mut g = Rng(i.seed ^ 0xa1);
    let enc = |m: u64, g: &mut Rng| loop {
        let r = 1 + g.below(n as usize - 1) as u64;
        if gcd(r, n) == 1 {
            break super::num::mulmod(powmod(gg, m, n2), powmod(r, n, n2), n2);
        }
    };
    let dec = |c: u64| super::num::mulmod(l(powmod(c, lam, n2)), mu, n);
    let mut ok = true;
    let mut rows = Vec::new();
    for _ in 0..10 {
        let (a, b) = (g.below(5000) as u64, g.below(5000) as u64);
        let (ca, cb) = (enc(a, &mut g), enc(b, &mut g));
        let sum = super::num::mulmod(ca, cb, n2);
        t.op(6);
        ok &= dec(ca) == a && dec(sum) == (a + b) % n && dec(powmod(ca, 3, n2)) == 3 * a % n;
        rows.push((format!("{a} + {b}"), dec(sum).to_string()));
    }
    fin(t, "decrypt(E(a)·E(b)) = a + b", Frame::Table { rows, hi: vec![] });
    Ok(obj! { "n" => n, "verified" => ok })
}

fn dlog_brute(gg: u64, h: u64, p: u64) -> Option<u64> {
    let mut x = 1;
    for e in 0..p {
        if x == h {
            return Some(e);
        }
        x = x * gg % p;
    }
    None
}

fn pohlig_hellman(i: &Input, t: &mut Tracer) -> Res {
    let p = 8101u64; // p − 1 = 2² · 3⁴ · 5²
    let fac = [(2u64, 2u32), (3, 4), (5, 2)];
    let gg = (2..p).find(|&g| fac.iter().all(|&(q, _)| powmod(g, (p - 1) / q, p) != 1)).unwrap();
    let mut g = Rng(i.seed ^ 0x9e7);
    let x = g.below(p as usize - 1) as u64;
    let h = powmod(gg, x, p);
    let mut res: Vec<(u64, u64)> = Vec::new();
    for &(q, e) in &fac {
        let qe = q.pow(e);
        let g1 = powmod(gg, (p - 1) / qe, p);
        let h1 = powmod(h, (p - 1) / qe, p);
        // Digits of x mod q^e, one at a time.
        let gamma = powmod(g1, q.pow(e - 1), p);
        let mut xk = 0u64;
        for k in 0..e {
            let hk = powmod(super::num::mulmod(powmod(g1, (qe - xk % qe) % qe, p), h1, p), q.pow(e - 1 - k), p);
            let d = dlog_brute(gamma, hk, p).unwrap_or(0) % q;
            xk += d * q.pow(k);
            t.op(q);
        }
        res.push((xk, qe));
        let r = res.clone();
        t.lazy(|| format!("x ≡ {xk} (mod {qe})"), || Frame::Table { rows: r.iter().map(|(a, m)| (format!("mod {m}"), a.to_string())).collect(), hi: vec![] });
    }
    // CRT.
    let mut xx = 0u64;
    let m = p - 1;
    for &(a, mi) in &res {
        let mm = m / mi;
        let (_, inv, _) = super::num::ext_gcd((mm % mi) as i128, mi as i128);
        xx = (xx + a * mm % m * (inv.rem_euclid(mi as i128) as u64) % m) % m;
    }
    Ok(obj! { "p" => p, "generator" => gg, "x" => xx, "verified" => powmod(gg, xx, p) == h && Some(xx) == dlog_brute(gg, h, p) })
}

fn rho_dlog(i: &Input, t: &mut Tracer) -> Res {
    let (p, q, gg) = (2039u64, 1019u64, 4u64);
    let mut g = Rng(i.seed ^ 0x40);
    let x = g.below(q as usize) as u64;
    let h = powmod(gg, x, p);
    let step = |(y, a, b): (u64, u64, u64)| match y % 3 {
        0 => (y * y % p, 2 * a % q, 2 * b % q),
        1 => (y * gg % p, (a + 1) % q, b),
        _ => (y * h % p, a, (b + 1) % q),
    };
    let mut tries = 0;
    let found = loop {
        tries += 1;
        let a0 = g.below(q as usize) as u64;
        let b0 = g.below(q as usize) as u64;
        let s0 = (powmod(gg, a0, p) * powmod(h, b0, p) % p, a0, b0);
        let (mut tt, mut hh) = (step(s0), step(step(s0)));
        let mut n = 0;
        while tt.0 != hh.0 && n < 10 * q {
            tt = step(tt);
            hh = step(step(hh));
            n += 1;
            t.op(3);
        }
        let (a1, b1, a2, b2) = (tt.1, tt.2, hh.1, hh.2);
        let db = (b2 + q - b1) % q;
        if db != 0 {
            break (a1 + q - a2) % q * powmod(db, q - 2, q) % q;
        }
        if tries > 20 {
            break 0;
        }
    };
    fin(t, format!("log_g h = {found} after {tries} walk(s)"), Frame::Table { rows: vec![("h".into(), h.to_string()), ("x".into(), found.to_string())], hi: vec![] });
    Ok(obj! { "x" => found, "verified" => powmod(gg, found, p) == h && found == x })
}

fn lamport_ots(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x1a3);
    let sk: Vec<[[u8; 32]; 2]> = (0..256).map(|_| {
        let mut a = [[0u8; 32]; 2];
        for b in a.iter_mut().flatten() {
            *b = g.below(256) as u8;
        }
        a
    }).collect();
    let pk: Vec<[[u8; 32]; 2]> = sk.iter().map(|s| [super::crypto::sha256(&s[0], t), super::crypto::sha256(&s[1], t)]).collect();
    let bit = |d: &[u8; 32], k: usize| (d[k / 8] >> (7 - k % 8) & 1) as usize;
    let msg = b"one-time message";
    let d = super::crypto::sha256(msg, t);
    let sig: Vec<[u8; 32]> = (0..256).map(|k| sk[k][bit(&d, k)]).collect();
    let verify = |m: &[u8], sig: &[[u8; 32]]| {
        let d = super::crypto::sha256(m, &mut Tracer::quiet());
        (0..256).all(|k| super::crypto::sha256(&sig[k], &mut Tracer::quiet()) == pk[k][bit(&d, k)])
    };
    let good = verify(msg, &sig);
    let bad = verify(b"one-time messagf", &sig);
    fin(t, format!("256 revealed preimages; verifies: {good}"), Frame::Bits { bytes: d.to_vec(), hi: vec![] });
    Ok(obj! { "verifies" => good, "forged_verifies" => bad, "verified" => good && !bad })
}

fn bbs(i: &Input, t: &mut Tracer) -> Res {
    let (p, q) = (499u64, 547u64); // both ≡ 3 mod 4
    let n = p * q;
    let mut g = Rng(i.seed ^ 0xbb5);
    let x0 = loop {
        let s = 2 + g.below(n as usize - 3) as u64;
        if gcd(s, n) == 1 {
            break s * s % n;
        }
    };
    let mut x = x0;
    let mut bits = Vec::new();
    let mut ok = true;
    let lam = (p - 1) / gcd(p - 1, q - 1) * (q - 1);
    for k in 1..=64u64 {
        x = x * x % n;
        bits.push((x & 1) as u8);
        // Direct formula: x_k = x0^(2^k mod λ(n)) mod n.
        ok &= x == powmod(x0, powmod(2, k, lam), n);
        t.op(1);
    }
    fin(t, "64 output bits (parity of each square)", Frame::Bits { bytes: bits.clone(), hi: vec![] });
    Ok(obj! { "n" => n, "bits" => bits.iter().map(|b| b.to_string()).collect::<String>(), "verified" => ok })
}

pub fn entries() -> Vec<Entry> {
    use Kind::*;
    let (qu, st, on, ap, cr) = ("quantum", "streaming and sketching", "online algorithms", "approximation", "cryptography");
    vec![
        e("qft", "Quantum Fourier transform", qu, "quantum transform", Series, Shape::Params, "n^2 gates", "2^n", qft_e).param("qubits", 5.0, 1.0, 12.0, "qubits").about("The quantum version of the discrete Fourier transform, built from Hadamards and controlled phase turns. | n Hadamards, n(n−1)/2 controlled phases, then a reversal of qubit order. | Exact state-vector simulation; checked against the DFT of the amplitudes and its inverse.").refs("Coppersmith, IBM RC 19642, 1994; Nielsen & Chuang §5.1").related("shor-period-finding,phase-estimation,dft").eq(r"|x\rangle\mapsto\frac{1}{\sqrt N}\sum_k e^{2\pi i xk/N}|k\rangle"),
        e("grover", "Grover's search", qu, "unstructured search", Series, Shape::Params, "sqrt(N)", "2^n", grover).param("qubits", 6.0, 2.0, 14.0, "qubits").about("Finds a marked item among N in about √N questions by rotating the state towards it. | Oracle phase flip, then inversion about the mean, ⌊π/4·√N⌋ times. | Checked: P(marked) = sin²((2k+1)θ) after every step.").refs("Grover, STOC 1996").related("qft").eq(r"P_k=\sin^2\big((2k+1)\theta\big),\ \sin\theta=1/\sqrt N"),
        e("deutsch-jozsa", "Deutsch–Jozsa", qu, "oracle problem", Series, Shape::Params, "1 query", "2^n", deutsch_jozsa).param("qubits", 5.0, 1.0, 14.0, "qubits").about("Tells a constant function from a balanced one with a single query. | Hadamards, phase oracle, Hadamards; all-zero outcome iff constant. | Checked on random constant and balanced oracles.").refs("Deutsch & Jozsa, Proc. R. Soc. A 439, 1992").related("bernstein-vazirani"),
        e("bernstein-vazirani", "Bernstein–Vazirani", qu, "oracle problem", Series, Shape::Params, "1 query", "2^n", bernstein_vazirani).param("qubits", 6.0, 1.0, 14.0, "qubits").about("Reads a hidden bit string s from f(x) = s·x with one query. | Same circuit as Deutsch–Jozsa; the output is s with certainty. | Checked: P(s) = 1.").refs("Bernstein & Vazirani, SIAM J. Comput. 26(5), 1997").related("deutsch-jozsa,simon"),
        e("simon", "Simon's algorithm", qu, "hidden subgroup", Bits, Shape::Params, "n queries", "4^n", simon).about("Finds the hidden XOR period s of a 2-to-1 function exponentially faster than any classical method. | Each run gives y with y·s = 0; n−1 independent ys pin s down (GF(2) elimination). | Checked: recovered s equals the planted one.").refs("Simon, SIAM J. Comput. 26(5), 1997").related("shor-period-finding"),
        e("shor-period-finding", "Shor's period finding", qu, "factoring", Series, Shape::Params, "(log N)^3", "N^2", shor).about("Factors N by finding the period of aˣ mod N with a quantum Fourier transform. | Counting register of 2⌈log N⌉+1 qubits, measure aˣ mod N, QFT, continued fractions; gcd(a^{r/2} ± 1, N). | Simulated for N ≤ 51 (the register is collapsed directly after measuring the second register); checked against the classical order.").refs("Shor, FOCS 1994").related("qft,pollard-rho"),
        e("quantum-teleportation", "Quantum teleportation", qu, "quantum communication", Series, Shape::Params, "3 qubits", "8", teleport).about("Moves an unknown qubit state using one shared entangled pair and two classical bits. | Bell pair, Bell measurement by Alice, X/Z corrections by Bob. | Checked: fidelity 1 for random states.").refs("Bennett et al., PRL 70, 1993").related("superdense-coding"),
        e("superdense-coding", "Superdense coding", qu, "quantum communication", Series, Shape::Params, "2 qubits", "4", superdense).about("Sends two classical bits by transmitting one qubit of an entangled pair. | Alice applies I, X, Z or XZ; Bob undoes the Bell basis. | Checked for all four messages.").refs("Bennett & Wiesner, PRL 69, 1992").related("quantum-teleportation"),
        e("phase-estimation", "Quantum phase estimation", qu, "eigenvalue estimation", Series, Shape::Params, "m qubits", "2^m", phase_estimation).param("counting_qubits", 6.0, 1.0, 12.0, "precision qubits").about("Reads the eigenvalue phase of a unitary into a register. | Controlled U^{2^k}, inverse QFT. | Exact for φ = k/2^m; otherwise the nearest estimate has probability ≥ 4/π². Checked both.").refs("Kitaev, 1995; Cleve et al., Proc. R. Soc. A 454, 1998").related("qft,shor-period-finding"),
        e("misra-gries", "Misra–Gries heavy hitters", st, "frequent items", Table, Shape::Params, "n", "k", misra_gries).param("length", 5000.0, 10.0, 1e7, "stream length").about("Finds the items that occur most in a stream with only k counters. | Increment or add; when full, decrement all. | Deterministic: f − n/(k+1) ≤ estimate ≤ f; checked on a Zipf stream.").refs("Misra & Gries, Sci. Comput. Program. 2, 1982").related("space-saving,count-min-sketch"),
        e("space-saving", "Space-Saving", st, "frequent items", Table, Shape::Params, "n k", "k", space_saving).param("length", 5000.0, 10.0, 1e7, "stream length").about("Top-k items in a stream: a new item replaces the smallest counter and inherits its count. | Overestimates by at most the minimum counter. | Checked: f ≤ estimate ≤ f + n/k.").refs("Metwally, Agrawal & El Abbadi, ICDT 2005").related("misra-gries"),
        e("lossy-counting", "Lossy counting", st, "frequent items", Table, Shape::Params, "n", "1/ε log εn", lossy_counting).param("length", 5000.0, 10.0, 1e7, "stream length").about("Counts frequencies within εn by forgetting rare items at bucket boundaries. | Entries (count, max undercount); prune when count + Δ ≤ bucket. | Checked: f − εn ≤ estimate ≤ f.").refs("Manku & Motwani, VLDB 2002").related("misra-gries"),
        e("count-sketch", "Count sketch", st, "frequency estimation", Grid, Shape::Params, "n d", "d w", count_sketch).param("length", 5000.0, 10.0, 1e7, "stream length").about("Estimates any item's count from a small table of signed counters. | d hash rows, ±1 signs, median of the d estimates. | Error ~ √(F₂/w) with high probability; checked within 3σ on the top items.").refs("Charikar, Chen & Farach-Colton, ICALP 2002").related("count-min-sketch,ams-f2"),
        e("flajolet-martin", "Flajolet–Martin (PCSA)", st, "distinct count", Bits, Shape::Params, "n", "m", flajolet_martin).param("length", 5000.0, 10.0, 1e7, "stream length").about("Counts distinct items from the positions of trailing zeros in hashes. | 64 bitmaps (stochastic averaging), estimate m/0.7735 · 2^{mean R}. | ~10% standard error; checked within 35%.").refs("Flajolet & Martin, JCSS 31, 1985").related("hyperloglog,kmv"),
        e("ams-f2", "AMS F₂ sketch", st, "frequency moments", Array, Shape::Params, "n k", "k", ams_f2).param("length", 5000.0, 10.0, 1e7, "stream length").about("Estimates the sum of squared frequencies with random ±1 sums. | Z = Σ σ(x); E[Z²] = F₂; median of means of 9 groups × 32. | Checked within 30%.").refs("Alon, Matias & Szegedy, STOC 1996").related("count-sketch"),
        e("minhash", "MinHash", st, "similarity", Table, Shape::Params, "k n", "k", minhash).about("Estimates how much two sets overlap from their smallest hash values. | P(min h(A) = min h(B)) = Jaccard(A, B); 256 hashes. | Checked within 0.1 of the exact Jaccard index.").refs("Broder, Compression and Complexity of Sequences, 1997").related("kmv"),
        e("kmv", "K minimum values", st, "distinct count", Table, Shape::Params, "n log k", "k", kmv).param("length", 5000.0, 10.0, 1e7, "stream length").about("Counts distinct items from the k-th smallest hash. | Estimate (k − 1)/h_(k) for hashes in [0, 1). | Checked within 30%.").refs("Bar-Yossef et al., RANDOM 2002; Beyer et al., SIGMOD 2007").related("flajolet-martin,hyperloglog"),
        e("dgim", "DGIM sliding-window count", st, "sliding window", Array, Shape::Params, "log^2 W", "log^2 W", dgim).about("Counts the ones among the last W bits with O(log² W) memory. | Buckets of power-of-two sizes, at most two per size, merged as they fill. | Deterministic error ≤ 50% (checked at every step).").refs("Datar, Gionis, Indyk & Motwani, SIAM J. Comput. 31(6), 2002").related("count-min-sketch"),
        e("gk-quantiles", "Greenwald–Khanna quantiles", st, "quantiles", Array, Shape::Params, "n log(εn)", "1/ε log εn", gk_quantiles).about("Answers 'what is the median?' (or any quantile) of a stream within εn ranks. | Tuples (value, g, Δ) with periodic compression. | Deterministic rank error ≤ εn; checked against the sorted data.").refs("Greenwald & Khanna, SIGMOD 2001").related("running-median").eq(r"r_{\max}(i)-r_{\min}(i)\le 2\epsilon n"),
        e("ski-rental", "Ski rental (break-even)", on, "rent or buy", Series, Shape::Params, "1", "1", ski_rental).param("buy_cost", 10.0, 1.0, 1000.0, "price of buying").about("Rent until renting would have paid for buying, then buy. | Rent for B − 1 days, buy on day B. | Deterministic competitive ratio 2 − 1/B, optimal; checked for every number of ski days.").refs("Karlin, Manasse, Rudolph & Sleator, Algorithmica 3, 1988").related("lru-competitive"),
        e("lru-competitive", "LRU paging (competitive)", on, "paging", Table, Shape::Params, "n", "k", lru_vs_opt).about("Online caching that evicts the least recently used page, compared with Bélády's clairvoyant optimum. | LRU faults ≤ k · OPT faults (+k). | Checked on a phased request sequence.").refs("Sleator & Tarjan, CACM 28(2), 1985").related("page-replacement-lru,page-replacement-opt"),
        e("online-greedy-matching", "Online greedy bipartite matching", on, "online matching", Table, Shape::Params, "E", "V", online_matching).about("Each arriving left node takes any free neighbour. | Maximal matching, so at least half the maximum. | Checked against augmenting-path optimum.").refs("Karp, Vazirani & Vazirani, STOC 1990").related("hopcroft-karp"),
        e("next-fit", "Next fit (bin packing)", on, "bin packing", Array, Shape::Params, "n", "1", next_fit).about("Keep one bin open; open a new one when the item does not fit. | O(n), one open bin. | ≤ 2·OPT; checked against the exact optimum (subset DP).").refs("Johnson, 1973").related("first-fit,best-fit"),
        e("first-fit", "First fit (bin packing)", on, "bin packing", Array, Shape::Params, "n log n", "n", first_fit).about("Put each item in the first bin with room. | Scan bins in order. | ≤ ⌈1.7·OPT⌉ (Dósa & Sgall 2013); checked against the exact optimum.").refs("Johnson et al., SIAM J. Comput. 3(4), 1974; Dósa & Sgall, STACS 2013").related("next-fit,ffd"),
        e("best-fit", "Best fit (bin packing)", on, "bin packing", Array, Shape::Params, "n log n", "n", best_fit).about("Put each item in the fullest bin it fits. | Tightest remaining space. | ≤ ⌈1.7·OPT⌉; checked against the exact optimum.").refs("Johnson et al., 1974").related("first-fit"),
        e("ffd", "First fit decreasing", ap, "bin packing", Array, Shape::Params, "n log n", "n", ffd).about("Sort items largest first, then first fit. | Offline approximation. | ≤ 11/9·OPT + 6/9 (Dósa 2007); checked against the exact optimum.").refs("Johnson, 1973; Dósa, ESCAPE 2007").related("first-fit"),
        e("secretary", "Secretary problem (1/e rule)", on, "optimal stopping", Table, Shape::Params, "n", "1", secretary).about("Interview candidates in random order and hire on the spot: skip the first n/e, then take the first one better than all so far. | Optimal stopping rule. | Hires the best with probability → 1/e; checked over 4,000 simulated hirings.").refs("Lindley, 1961; Dynkin, 1963; Ferguson, Statist. Sci. 4(3), 1989").related("reservoir-sampling"),
        e("greedy-load-balancing", "Greedy load balancing (Graham)", on, "scheduling", Array, Shape::Params, "n m", "m", greedy_load).about("Each job goes to the currently least-loaded machine. | Online list scheduling. | ≤ (2 − 1/m)·OPT; checked against brute force.").refs("Graham, Bell Syst. Tech. J. 45, 1966").related("lpt-scheduling"),
        e("vertex-cover-matching", "Vertex cover (maximal matching)", ap, "vertex cover", Graph, Shape::Graph, "E", "V", vc_matching).about("Take both ends of every edge of a maximal matching. | Any cover needs one end of each matched edge. | ≤ 2·OPT; checked against brute force (n ≤ 18).").refs("Gavril, 1974 (in Garey & Johnson)").related("vertex-cover-pricing"),
        e("vertex-cover-pricing", "Weighted vertex cover (pricing)", ap, "vertex cover", Graph, Shape::Graph, "E", "V", vc_pricing).about("Edges 'pay' their endpoints until a node is fully paid; paid nodes form the cover. | Primal–dual (Bar-Yehuda–Even). | ≤ 2·OPT weighted; checked against brute force.").refs("Bar-Yehuda & Even, J. Algorithms 2, 1981").related("vertex-cover-matching"),
        e("tsp-mst-2approx", "TSP by MST doubling", ap, "travelling salesman", Points, Shape::Points, "n^2", "n", tsp_mst).about("Walk around a minimum spanning tree and skip repeated cities. | Preorder of the MST; triangle inequality. | ≤ 2·MST ≤ 2·OPT (checked as a certificate; and ≥ Held–Karp for n ≤ 12).").refs("Rosenkrantz, Stearns & Lewis, SIAM J. Comput. 6(3), 1977").related("christofides,held-karp"),
        e("christofides", "Christofides", ap, "travelling salesman", Points, Shape::Points, "n^3", "n^2", christofides).about("MST plus a cheapest matching of its odd-degree cities gives an Euler tour; shortcut it. | Matching here is exact by DP over subsets (≤ 22 odd nodes). | ≤ 1.5·OPT; checked against Held–Karp for n ≤ 12.").refs("Christofides, CMU report 388, 1976; Serdyukov, 1978").related("tsp-mst-2approx,held-karp"),
        e("k-center-gonzalez", "k-center (farthest-point)", ap, "clustering", Points, Shape::Points, "n k", "n", k_center).about("Pick centres one at a time, each the point farthest from those chosen. | Gonzalez's greedy. | ≤ 2·OPT radius (best possible unless P = NP); checked against brute force for k = 3.").refs("Gonzalez, TCS 38, 1985").related("k-means"),
        e("knapsack-fptas", "Knapsack FPTAS", ap, "knapsack", Array, Shape::Params, "n^3/ε", "n^2/ε", knapsack_fptas).param("epsilon", 0.1, 0.01, 1.0, "accuracy").about("Near-optimal knapsack in polynomial time by rounding values. | Scale values by εv_max/n, DP over value → min weight. | ≥ (1 − ε)·OPT; checked against brute force.").refs("Ibarra & Kim, JACM 22(4), 1975").related("knapsack-01"),
        e("max-cut-local", "Max-cut (local search)", ap, "max cut", Graph, Shape::Graph, "E^2", "V", max_cut_local).about("Move nodes across the cut while that cuts more edges. | Local optimum: every node has at least half its edges cut. | ≥ |E|/2 ≥ OPT/2; checked.").refs("folklore; Sahni & Gonzalez, JACM 23(3), 1976").related("simulated-annealing"),
        e("maxsat-derandomized", "MAX-3SAT (conditional expectations)", ap, "max SAT", Bits, Shape::Params, "n m", "n", maxsat_derand).about("Set variables one by one so the expected number of satisfied clauses never drops. | Derandomises the random assignment (7/8 of exact 3-clauses). | ≥ 7m/8; checked.").refs("Johnson, JCSS 9, 1974; Erdős & Selfridge, 1973").related("walksat"),
        e("greedy-weighted-matching", "Greedy weighted matching", ap, "weighted matching", Graph, Shape::Graph, "E log E", "V", greedy_weighted_matching).about("Take the heaviest remaining edge that touches no chosen edge. | Sort edges by weight. | ≥ ½·OPT; checked against an exact subset DP.").refs("Avis, Networks 13, 1983").related("blossom"),
        e("ec-point-arithmetic", "Elliptic-curve point arithmetic", cr, "elliptic curves", Points, Shape::Params, "log k", "1", ec_arith).about("Adds points on y² = x³ + ax + b over a prime field (chord and tangent) and multiplies by double-and-add. | Toy curve over F₂₁₁. | Checked: associativity, commutativity and [#E]·P = O for random points.").refs("Koblitz, Math. Comp. 48, 1987; Miller, CRYPTO 1985").related("ecdh,ecdsa"),
        e("ecdh", "Elliptic-curve Diffie–Hellman", cr, "key exchange", Points, Shape::Params, "log k", "1", ecdh).about("Two parties agree on a secret point by multiplying each other's public points. | a·(bG) = b·(aG). | Toy curve; checked: both sides equal (ab)·G.").refs("Koblitz, 1987; Miller, 1985").related("diffie-hellman-toy,ec-point-arithmetic"),
        e("ecdsa", "ECDSA (toy curve)", cr, "signatures", Points, Shape::Params, "log n", "1", ecdsa).about("Elliptic-curve signatures: r from a random point kG, s = k⁻¹(H(m) + rd). | Curve of prime order over F₁₀₀₉; SHA-256 reduced mod n. | Checked: valid signatures verify, tampered ones fail.").refs("FIPS 186-4; Johnson, Menezes & Vanstone, IJIS 1, 2001").related("ecdh,schnorr-signature"),
        e("schnorr-signature", "Schnorr signature", cr, "signatures", Table, Shape::Params, "log q", "1", schnorr).about("Prove you know x with y = gˣ by answering a hashed challenge. | s = k − xe, e = H(gᵏ ∥ m) in a prime-order subgroup (p = 2039, q = 1019). | Checked: verifies; tampering fails.").refs("Schnorr, J. Cryptology 4, 1991").related("ecdsa"),
        e("paillier", "Paillier encryption", cr, "homomorphic encryption", Table, Shape::Params, "log n", "1", paillier).about("Public-key encryption where multiplying ciphertexts adds the hidden numbers. | c = gᵐ rⁿ mod n², g = n + 1, decryption with λ and μ. | Checked: decryption, E(a)·E(b) → a + b, E(a)³ → 3a.").refs("Paillier, EUROCRYPT 1999").related("rsa-toy,elgamal-toy"),
        e("pohlig-hellman", "Pohlig–Hellman discrete log", cr, "discrete logarithm", Table, Shape::Params, "Σ e_i (log n + √q_i)", "1", pohlig_hellman).about("Discrete logs are easy when p − 1 has only small factors. | Solve x mod each prime power digit by digit, combine by CRT. | Checked against brute force in F₈₁₀₁.").refs("Pohlig & Hellman, IEEE Trans. IT 24, 1978").related("baby-step-giant-step,pollard-rho-dlog,crt"),
        e("pollard-rho-dlog", "Pollard's rho for logarithms", cr, "discrete logarithm", Table, Shape::Params, "sqrt(q)", "1", rho_dlog).about("Finds x with gˣ = h by a pseudo-random walk until it meets itself. | Three-way partition walk, Floyd cycle detection, solve the linear relation mod q. | Expected O(√q) steps, O(1) memory; checked.").refs("Pollard, Math. Comp. 32, 1978").related("baby-step-giant-step,pohlig-hellman"),
        e("lamport-signature", "Lamport one-time signature", cr, "signatures", Bits, Shape::Params, "256 hashes", "16 KiB", lamport_ots).about("A signature from nothing but a hash function: reveal one of two secrets per message bit. | 2 × 256 random preimages, public key = their SHA-256 hashes. | Safe for one message only; checked: verifies, a changed message fails.").refs("Lamport, SRI CSL-98, 1979").related("merkle-tree,sha-256"),
        e("blum-blum-shub", "Blum Blum Shub", cr, "pseudo-random bits", Bits, Shape::Params, "log n per bit", "1", bbs).about("Random bits from repeatedly squaring modulo a product of two primes ≡ 3 mod 4. | Output the parity of each xᵢ. | As hard to predict as factoring n; checked: xₖ = x₀^{2ᵏ mod λ(n)}.").refs("Blum, Blum & Shub, SIAM J. Comput. 15(2), 1986").related("lcg,mersenne-twister"),
    ]
}
