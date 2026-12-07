//! EXL2 (exllamav2's format): mixed-bit GPTQ with act-order, 4-bit quantised group scales and a
//! measurement pass that picks, per attention / MLP module, the option that fits a target bits per
//! weight. Transcribed from exllamav2 0.3.2 (`conversion/adaptivegptq.py`, the CUDA kernels
//! `quantize.cu` / `pack_tensor.cu`, `qparams.py`, `optimize.py` and `sim_anneal` in
//! `ext_quant.cpp`), run on the CPU.
//!
//! Stored per linear (`<p>.q_weight` …): `q_invperm` i32 `[in]`, `q_scale_max` f16 `[groups]`,
//! `q_groups` i16 `[2·groups]` (bits, first packed row), `q_scale` i32 `[groups, out/8]` (4-bit
//! scale codes minus 1), `q_weight` i32 `[packed rows, out]` (per group a little-endian bit stream
//! down each column). `w[o][i] = (q − 2^(b−1)) · ((qs+1)² · q_scale_max/256)` in half precision,
//! for the permuted row `q_invperm[i]`.
//!
//! Differences from exllamav2 (stated in the report): the measurement scores each option by the
//! Hessian-weighted output error of the module's linears (`‖ΔW X‖ / ‖W X‖`, summed over the
//! module) instead of running the module forward; the head stays in the model dtype.

use std::collections::HashMap;

use modeldive_core::{Error, Json, Result};

use super::f16::{f16_bits, f16_value};

fn h(x: f32) -> f32 {
    f16_value(f16_bits(x))
}

/// One quantisation option for a matrix: bit widths, their share of the rows and group sizes.
#[derive(Clone, Debug, PartialEq)]
pub struct QParams {
    pub bits: Vec<u32>,
    pub prop: Vec<f64>,
    pub group: Vec<usize>,
}

impl QParams {
    fn new(group: &[usize], bits: &[u32], prop: &[f64]) -> QParams {
        let group = if group.len() == 1 { vec![group[0]; bits.len()] } else { group.to_vec() };
        QParams { bits: bits.to_vec(), prop: prop.to_vec(), group }
    }
    fn gsz(&self, b: u32) -> usize {
        self.bits.iter().position(|&x| x == b).map(|i| self.group[i]).unwrap_or(32)
    }
    /// Groups per bit width (`AdaptiveGPTQ.configure`).
    pub fn groups(&self, rows: usize) -> Vec<usize> {
        let mut remaining = rows as i64;
        let mut out = Vec::new();
        for (i, &p) in self.prop.iter().enumerate() {
            let gsz = self.group[i];
            let g = ((rows as f64 * p).min(remaining as f64) / gsz as f64).ceil().max(0.0) as usize;
            remaining -= (g * gsz) as i64;
            out.push(g);
        }
        out
    }
    /// `QParams.total_bits` for a `[rows=in, columns=out]` matrix (exllamav2 counts a bias as 16·its last dim).
    pub fn total_bits(&self, rows: usize, cols: usize, bias: bool) -> u64 {
        let bg = self.groups(rows);
        let groups: usize = bg.iter().sum();
        let mut total = 0u64;
        let mut tr = rows;
        for (g, &b) in bg.iter().zip(&self.bits) {
            let r = (self.gsz(b) * g).min(tr);
            tr -= r;
            total += (r * cols) as u64 * b as u64;
        }
        total += groups as u64 * 16 + groups as u64 * 32 + (groups * cols * 4) as u64 + rows as u64 * 32;
        if bias {
            total += 16 * cols as u64;
        }
        total
    }
    pub fn desc(&self) -> String {
        let parts: Vec<String> = self.bits.iter().zip(&self.prop).zip(&self.group).map(|((b, p), g)| format!("{p}:{b}b_{g}g")).collect();
        format!("{} s4", parts.join("/"))
    }
    pub fn to_json(&self) -> Json {
        let mut gs = Json::Object(Vec::new());
        for (b, g) in self.bits.iter().zip(&self.group) {
            gs.insert(b.to_string(), *g as i64);
        }
        modeldive_core::obj! {
            "group_size" => gs,
            "bits" => Json::Array(self.bits.iter().map(|&b| Json::Int(b as i64)).collect()),
            "bits_prop" => Json::Array(self.prop.iter().map(|&p| Json::Float(p)).collect()),
            "scale_bits" => 4,
        }
    }
    pub fn from_json(j: &Json) -> Option<QParams> {
        let bits: Vec<u32> = j.get("bits")?.as_array()?.iter().filter_map(Json::as_i64).map(|b| b as u32).collect();
        let prop: Vec<f64> = j.get("bits_prop")?.as_array()?.iter().filter_map(Json::as_f64).collect();
        let gs = j.get("group_size")?;
        let group: Vec<usize> = match gs {
            Json::Object(_) => bits.iter().map(|b| gs.get(&b.to_string()).and_then(Json::as_i64).unwrap_or(32) as usize).collect(),
            other => vec![other.as_i64().unwrap_or(32) as usize; bits.len()],
        };
        Some(QParams { bits, prop, group })
    }
}

/// exllamav2's `qparams_attn` (q, k, v, o) and `qparams_mlp` (gate, up, down) option tables.
pub fn attn_options() -> Vec<[QParams; 4]> {
    let q = QParams::new;
    let s = |a: QParams| [a.clone(), a.clone(), a.clone(), a];
    vec![
        s(q(&[64], &[3, 2], &[0.05, 0.95])),
        [q(&[64], &[3, 2], &[0.1, 0.9]), q(&[64], &[3, 2], &[0.1, 0.9]), q(&[64], &[3, 2], &[0.25, 0.75]), q(&[64], &[3, 2], &[0.1, 0.9])],
        [q(&[64], &[3, 2], &[0.1, 0.9]), q(&[64], &[3, 2], &[0.1, 0.9]), q(&[128], &[4, 3], &[0.1, 0.9]), q(&[64], &[3, 2], &[0.1, 0.9])],
        [q(&[64], &[3, 2], &[0.1, 0.9]), q(&[64], &[3, 2], &[0.1, 0.9]), q(&[128], &[4, 3], &[0.1, 0.9]), q(&[128], &[4, 3], &[0.1, 0.9])],
        s(q(&[128], &[4, 3], &[0.1, 0.9])),
        [q(&[128], &[4, 3], &[0.1, 0.9]), q(&[128], &[4, 3], &[0.1, 0.9]), q(&[64], &[4, 3], &[0.1, 0.9]), q(&[128], &[4, 3], &[0.1, 0.9])],
        s(q(&[128], &[4], &[1.0])),
        [q(&[128], &[4], &[1.0]), q(&[128], &[4], &[1.0]), q(&[64], &[4], &[1.0]), q(&[128], &[4], &[1.0])],
        [q(&[64], &[4], &[1.0]), q(&[64], &[4], &[1.0]), q(&[32], &[4], &[1.0]), q(&[64], &[4], &[1.0])],
        s(q(&[32], &[4], &[1.0])),
        [q(&[128], &[5, 4], &[0.1, 0.9]), q(&[128], &[5, 4], &[0.1, 0.9]), q(&[64], &[5, 4], &[0.1, 0.9]), q(&[128], &[5, 4], &[0.1, 0.9])],
        [q(&[64], &[5, 4], &[0.1, 0.9]), q(&[64], &[5, 4], &[0.1, 0.9]), q(&[32], &[5, 4], &[0.1, 0.9]), q(&[64], &[5, 4], &[0.1, 0.9])],
        [q(&[64], &[5, 4], &[0.1, 0.9]), q(&[64], &[5, 4], &[0.1, 0.9]), q(&[64], &[5], &[1.0]), q(&[64], &[5, 4], &[0.1, 0.9])],
        [q(&[32], &[5, 4], &[0.1, 0.9]), q(&[32], &[5, 4], &[0.1, 0.9]), q(&[32], &[5], &[1.0]), q(&[32], &[5, 4], &[0.1, 0.9])],
        [q(&[128], &[6, 5], &[0.1, 0.9]), q(&[128], &[6, 5], &[0.1, 0.9]), q(&[128], &[6], &[1.0]), q(&[128], &[6, 5], &[0.1, 0.9])],
        [q(&[32], &[6, 5], &[0.1, 0.9]), q(&[32], &[6, 5], &[0.1, 0.9]), q(&[32], &[6], &[1.0]), q(&[32], &[6, 5], &[0.1, 0.9])],
        s(q(&[128], &[6], &[1.0])),
        [q(&[32], &[6], &[1.0]), q(&[32], &[6], &[1.0]), q(&[32], &[8], &[1.0]), q(&[32], &[6], &[1.0])],
        s(q(&[128], &[8], &[1.0])),
    ]
}

pub fn mlp_options() -> Vec<[QParams; 3]> {
    let q = QParams::new;
    vec![
        [q(&[64], &[3, 2], &[0.05, 0.95]), q(&[64], &[3, 2], &[0.05, 0.95]), q(&[32, 64, 64], &[6, 3, 2], &[0.05, 0.2, 0.75])],
        [q(&[64], &[3, 2], &[0.1, 0.9]), q(&[64], &[3, 2], &[0.25, 0.75]), q(&[32, 64, 64], &[6, 3, 2], &[0.05, 0.2, 0.75])],
        [q(&[64], &[3, 2], &[0.1, 0.9]), q(&[64], &[3, 2], &[0.3, 0.7]), q(&[32], &[5, 3], &[0.05, 0.95])],
        [q(&[64], &[3, 2], &[0.1, 0.9]), q(&[64], &[3, 2], &[0.3, 0.7]), q(&[32], &[5, 4], &[0.05, 0.95])],
        [q(&[128], &[4, 3], &[0.1, 0.9]), q(&[128], &[4, 3], &[0.25, 0.75]), q(&[32, 128, 128], &[8, 4, 3], &[0.05, 0.1, 0.85])],
        [q(&[32], &[4, 3], &[0.1, 0.9]), q(&[32], &[4, 3], &[0.25, 0.75]), q(&[32, 32, 32], &[8, 4, 3], &[0.05, 0.1, 0.85])],
        [q(&[32], &[4, 3], &[0.1, 0.9]), q(&[32], &[4, 3], &[0.25, 0.75]), q(&[32, 128], &[8, 4], &[0.05, 0.95])],
        [q(&[128], &[4], &[1.0]), q(&[32], &[4], &[1.0]), q(&[32, 128], &[8, 4], &[0.05, 0.95])],
        [q(&[32], &[4], &[1.0]), q(&[32], &[4], &[1.0]), q(&[32, 32], &[8, 4], &[0.05, 0.95])],
        [q(&[128], &[5, 4], &[0.1, 0.9]), q(&[128], &[5, 4], &[0.25, 0.75]), q(&[32, 128, 128], &[8, 5, 4], &[0.05, 0.1, 0.85])],
        [q(&[32], &[5, 4], &[0.1, 0.9]), q(&[32], &[5, 4], &[0.25, 0.75]), q(&[32, 32, 32], &[8, 5, 4], &[0.05, 0.1, 0.85])],
        [q(&[128], &[6, 5], &[0.1, 0.9]), q(&[128], &[6, 5], &[0.25, 0.75]), q(&[32, 128, 128], &[8, 6, 5], &[0.05, 0.1, 0.85])],
        [q(&[32], &[6, 5], &[0.1, 0.9]), q(&[32], &[6, 5], &[0.25, 0.75]), q(&[32, 32, 32], &[8, 6, 5], &[0.05, 0.1, 0.85])],
        [q(&[128], &[6], &[1.0]), q(&[128], &[6], &[1.0]), q(&[32, 128], &[8, 6], &[0.05, 0.95])],
        [q(&[128], &[8, 6], &[0.1, 0.9]), q(&[128], &[8, 6], &[0.1, 0.9]), q(&[128], &[8, 6], &[0.15, 0.85])],
        [q(&[128], &[8, 6], &[0.1, 0.9]), q(&[128], &[8, 6], &[0.1, 0.9]), q(&[128], &[8], &[1.0])],
        [q(&[128], &[8], &[1.0]), q(&[128], &[8], &[1.0]), q(&[128], &[8], &[1.0])],
    ]
}

/// The option for a fixed bits per weight without measurement: the cheapest attention / MLP row
/// whose bits per weight reach `bpw` (by the row's own matrix).
pub fn fixed_option(bpw: f64, rows: usize, cols: usize, slot: usize, mlp: bool) -> QParams {
    let list: Vec<QParams> = if mlp { mlp_options().into_iter().map(|r| r[slot.min(2)].clone()).collect() } else { attn_options().into_iter().map(|r| r[slot.min(3)].clone()).collect() };
    let n = (rows * cols) as f64;
    list.iter().find(|q| q.total_bits(rows, cols, false) as f64 / n >= bpw - 1e-9).cloned().unwrap_or_else(|| list.last().unwrap().clone())
}

/// A prepared matrix: act-order permutation, permuted weights `[in, out]`, Hinv's upper factor
/// and the (undamped, permuted) Hessian.
pub struct Prepared {
    pub perm: Vec<usize>,
    pub wt: Vec<f32>,
    pub hinv: Vec<f32>,
    pub hp: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

/// `AdaptiveGPTQ.prepare`: `w` is `[out, in]`, `hs` the Hessian `[in, in]` (any positive scale).
pub fn prepare(w: &[f32], out: usize, inp: usize, hs: Option<&[f32]>) -> Result<Prepared> {
    let hs: Vec<f32> = match hs {
        Some(h) => h.to_vec(),
        None => {
            let mut e = vec![0f32; inp * inp];
            (0..inp).for_each(|i| e[i * inp + i] = 1.0);
            e
        }
    };
    let mut perm: Vec<usize> = (0..inp).collect();
    // torch.argsort(diag, descending=True); ties keep the lower index first (stable).
    perm.sort_by(|&a, &b| hs[b * inp + b].partial_cmp(&hs[a * inp + a]).unwrap_or(std::cmp::Ordering::Equal));
    let mut wt = vec![0f32; inp * out];
    for (j, &p) in perm.iter().enumerate() {
        for o in 0..out {
            wt[j * out + o] = w[o * inp + p];
        }
    }
    let mut hp = vec![0f32; inp * inp];
    for i in 0..inp {
        for j in 0..inp {
            hp[i * inp + j] = hs[perm[i] * inp + perm[j]];
        }
    }
    let mean = (0..inp).map(|i| hp[i * inp + i] as f64).sum::<f64>() / inp as f64;
    let damp = (0.12 * mean as f32).max(1e-5);
    let mut tries = 0;
    let hinv = loop {
        let mut hd: Vec<f64> = hp.iter().map(|&v| v as f64).collect();
        (0..inp).for_each(|i| hd[i * inp + i] += damp as f64 * (tries + 1) as f64);
        if let Some(u) = super::hfquant::inverse_cholesky_upper(&hd, inp) {
            break u;
        }
        tries += 1;
        if tries == 10 {
            return Err(Error::new("EXL2: the Hessian is not invertible"));
        }
    };
    Ok(Prepared { perm, wt, hinv, hp, rows: inp, cols: out })
}

/// One quantised matrix in exllamav2's terms (rows = inputs in act order, columns = outputs).
pub struct Exl2Mat {
    pub codes: Vec<u16>,
    /// Dequantised permuted weights `[in, out]`.
    pub quant: Vec<f32>,
    /// 4-bit scale codes 1..16, `[groups, out]`.
    pub qscale: Vec<u16>,
    pub qscale_max: Vec<f32>,
    /// (bits, rows) per group.
    pub groups: Vec<(u32, usize)>,
}

const NORM: f32 = 3.5;
const MAX_P: f32 = 1.2;
const MIN_P: f32 = 0.70;
const P_GRID: usize = 96;

/// `AdaptiveQuantizer.find_params` on rows `x` (`n × cols`): (scale per column, qscale codes, qscale_max).
fn find_params(x: &[f32], cols: usize, bits: u32) -> (Vec<f32>, Vec<u16>, f32) {
    if cols == 0 || x.is_empty() {
        return (Vec::new(), Vec::new(), 0.0);
    }
    let maxq = ((1u32 << bits) - 1) as f32;
    let qzero = (maxq + 1.0) / 2.0;
    let n = x.len() / cols;
    let mut xmax = vec![0f32; cols];
    for r in 0..n {
        for c in 0..cols {
            xmax[c] = xmax[c].max(x[r * cols + c].abs());
        }
    }
    let half_q = (maxq as f64 / 2.0) as f32;
    let base: Vec<f32> = xmax.iter().map(|&m| (m + 1e-12) / half_q).collect();
    let qmax_t = base.iter().copied().filter(|v| v.is_finite()).fold(0.0f32, f32::max).max(1e-12);
    let qscale_t: Vec<f32> = base.iter().map(|&b| ((b / qmax_t).max(0.0).sqrt() * 16.0).round_ties_even().clamp(1.0, 16.0)).collect();
    let tw: Vec<f32> = qscale_t.iter().map(|&q| (q / 16.0) * (q / 16.0) * qmax_t).collect();
    // quantize_err: Σ |clamp(rint(w/(s·p)), −qzero, maxq−qzero)·s·p − w|^3.5 over the grid of p.
    let (cmin, cmax) = (-qzero, maxq - qzero);
    let errs: Vec<f64> = {
        let mut e = vec![0f64; P_GRID + 1];
        let shared = SharedF64(e.as_mut_ptr());
        let sp = &shared;
        crate::pool::run(P_GRID + 1, |i| {
            let pi = i as f32 / P_GRID as f32;
            let p = MIN_P * (1.0 - pi) + MAX_P * pi;
            let mut acc = 0f64;
            for r in 0..n {
                let row = &x[r * cols..(r + 1) * cols];
                let mut s4 = 0f32;
                for (c, &w) in row.iter().enumerate() {
                    let s = tw[c] * p;
                    if s > 0.0 && s.is_finite() {
                        s4 += ((w / s).round_ties_even().clamp(cmin, cmax) * s - w).abs().powf(NORM);
                    } else {
                        s4 += w.abs().powf(NORM);
                    }
                    if c % 512 == 511 {
                        acc += s4 as f64;
                        s4 = 0.0;
                    }
                }
                acc += s4 as f64;
            }
            unsafe { *sp.0.add(i) = acc };
        });
        e
    };
    let mut best = 0;
    for i in 1..=P_GRID {
        if errs[i] < errs[best] {
            best = i;
        }
    }
    let bf = best as f32 / P_GRID as f32;
    let best_p = MAX_P * bf + MIN_P * (1.0 - bf);
    let qscale_max = qmax_t * best_p;
    let pre = h(h(qscale_max) * h(1.0 / 256.0));
    let scale: Vec<f32> = qscale_t.iter().map(|&q| h(h(q * q) * pre)).collect();
    (scale, qscale_t.iter().map(|&q| q as u16).collect(), qscale_max)
}

struct SharedF64(*mut f64);
unsafe impl Sync for SharedF64 {}
struct SharedF32(*mut f32);
unsafe impl Sync for SharedF32 {}

/// `AdaptiveGPTQ.quantize` with the option `qp`.
pub fn quantize(p: &Prepared, qp: &QParams) -> Exl2Mat {
    let (rows, cols) = (p.rows, p.cols);
    let mut weights = p.wt.clone();
    let mut quant = vec![0f32; rows * cols];
    let mut codes = vec![0u16; rows * cols];
    let mut error = vec![0f32; rows * cols];
    let mut qscale = Vec::new();
    let mut qscale_max = Vec::new();
    let mut groups = Vec::new();
    let bg = qp.groups(rows);
    let mut b = 0usize;
    for (bi, &bits) in qp.bits.iter().enumerate() {
        let maxq = ((1u32 << bits) - 1) as f32;
        let qzero = (maxq + 1.0) / 2.0;
        let hq = h(qzero);
        for _ in 0..bg[bi] {
            let a = b;
            b = (a + qp.group[bi]).min(rows);
            if a >= b {
                break;
            }
            let (scale, qs, qm) = find_params(&weights[a * cols..b * cols], cols, bits);
            qscale.extend(qs);
            qscale_max.push(qm);
            groups.push((bits, b - a));
            for c in a..b {
                let d = p.hinv[c * rows + c];
                for o in 0..cols {
                    let idx = c * cols + o;
                    let w = weights[idx];
                    let s = scale[o];
                    let x = if s > 0.0 && s.is_finite() {
                        ((w / s).round_ties_even() + qzero).clamp(0.0, maxq)
                    } else {
                        qzero.clamp(0.0, maxq)
                    };
                    codes[idx] = x as u16;
                    let q = h((h(x) - hq) * h(s));
                    quant[idx] = q;
                    error[idx] = if d.abs() > 1e-30 && d.is_finite() { (w - q) / d } else { 0.0 };
                }
                // weights[c..b] -= hinv[c, c..b]ᵀ ⊗ error[c]
                let hrow = &p.hinv[c * rows + c..c * rows + b];
                let e = error[c * cols..(c + 1) * cols].to_vec();
                let shared = SharedF32(weights.as_mut_ptr());
                let n = b - c;
                crate::pool::run(n.div_ceil(8), |k| {
                    let wp = &shared;
                    for j in k * 8..((k + 1) * 8).min(n) {
                        let x = hrow[j];
                        let row = unsafe { std::slice::from_raw_parts_mut(wp.0.add((c + j) * cols), cols) };
                        for (v, &ev) in row.iter_mut().zip(&e) {
                            *v -= ev * x;
                        }
                    }
                });
            }
            if b < rows {
                let n2 = rows - b;
                let count = b - a;
                let mut ub = vec![0f32; count * n2];
                for i in 0..count {
                    ub[i * n2..(i + 1) * n2].copy_from_slice(&p.hinv[(a + i) * rows + b..(a + i + 1) * rows]);
                }
                modeldive_analysis::linalg::sgemm(true, false, n2, cols, count, -1.0, &ub, &error[a * cols..b * cols], 1.0, &mut weights[b * cols..]);
            }
        }
    }
    Exl2Mat { codes, quant, qscale, qscale_max, groups }
}

/// `‖ΔW X‖²` and `‖W X‖²` through the Hessian (permuted space).
pub fn output_error(p: &Prepared, m: &Exl2Mat) -> (f64, f64) {
    let (rows, cols) = (p.rows, p.cols);
    let d: Vec<f32> = p.wt.iter().zip(&m.quant).map(|(a, b)| a - b).collect();
    let quad = |v: &[f32]| -> f64 {
        let mut hv = vec![0f32; rows * cols];
        modeldive_analysis::linalg::sgemm(false, false, rows, cols, rows, 1.0, &p.hp, v, 0.0, &mut hv);
        v.iter().zip(&hv).map(|(a, b)| *a as f64 * *b as f64).sum()
    };
    (quad(&d), quad(&p.wt))
}

/// The stored tensors (`AdaptiveGPTQ.pack`), as (suffix, shape, dtype, bytes).
/// Returns an error if `cols` (output channels) is not divisible by 8 (4-bit `q_scale` packs 8 per i32).
pub fn pack(p: &Prepared, m: &Exl2Mat) -> Result<Vec<(String, Vec<u64>, &'static str, Vec<u8>)>> {
    let (rows, cols) = (p.rows, p.cols);
    if !cols.is_multiple_of(8) {
        return Err(Error::new(format!("EXL2 requires output dimension divisible by 8 for 4-bit q_scale packing (got {cols})")));
    }
    let mut invperm = vec![0i32; rows];
    for (j, &q) in p.perm.iter().enumerate() {
        invperm[q] = j as i32;
    }
    let g = m.groups.len();
    let mut qgroups = Vec::with_capacity(g * 4);
    let mut qw: Vec<u32> = Vec::new();
    let mut row = 0;
    let mut out_row = 0usize;
    for &(bits, n) in &m.groups {
        qgroups.extend((bits as i16).to_le_bytes());
        qgroups.extend((out_row as i16).to_le_bytes());
        let qrows = (n * bits as usize).div_ceil(32);
        let mut words = vec![0u32; qrows * cols];
        for i in 0..n {
            let bit = i * bits as usize;
            let (wi, sh) = (bit / 32, bit % 32);
            for c in 0..cols {
                let v = m.codes[(row + i) * cols + c] as u64;
                let wide = v << sh;
                words[wi * cols + c] |= wide as u32;
                if sh + bits as usize > 32 {
                    words[(wi + 1) * cols + c] |= (wide >> 32) as u32;
                }
            }
        }
        qw.extend(words);
        row += n;
        out_row += qrows;
    }
    let mut qs = Vec::with_capacity(g * cols / 2);
    for gi in 0..g {
        for k in 0..cols / 8 {
            let mut word = 0u32;
            for i in 0..8 {
                word |= ((m.qscale[gi * cols + k * 8 + i] - 1) as u32) << (i * 4);
            }
            qs.extend(word.to_le_bytes());
        }
    }
    Ok(vec![
        ("q_invperm".into(), vec![rows as u64], "I32", invperm.iter().flat_map(|v| v.to_le_bytes()).collect()),
        ("q_scale_max".into(), vec![g as u64], "F16", m.qscale_max.iter().flat_map(|&v| f16_bits(v).to_le_bytes()).collect()),
        ("q_groups".into(), vec![2 * g as u64], "I16", qgroups),
        ("q_scale".into(), vec![g as u64, cols as u64 / 8], "I32", qs),
        ("q_weight".into(), vec![out_row as u64, cols as u64], "I32", qw.iter().flat_map(|v| v.to_le_bytes()).collect()),
    ])
}

/// The module a linear belongs to for measurement: ("model.layers.N.self_attn", slot) or ("…mlp", slot).
pub fn module_of(name: &str) -> Option<(String, usize, bool)> {
    let p = name.trim_end_matches(".weight");
    let (parent, leaf) = p.rsplit_once('.')?;
    let attn = ["q_proj", "k_proj", "v_proj", "o_proj"].iter().position(|k| *k == leaf);
    let mlp = ["gate_proj", "up_proj", "down_proj"].iter().position(|k| *k == leaf);
    match (attn, mlp) {
        (Some(i), _) => Some((parent.to_string(), i, false)),
        (_, Some(i)) => Some((parent.to_string(), i, true)),
        _ => None,
    }
}

/// Measured errors of one matrix for its unique options: desc → (error², base², bits).
pub type Measured = HashMap<String, (f64, f64, u64)>;

/// One module's option rows (exllamav2 measurement records: accuracy, total_bits, per-linear params).
pub fn module_records(module: &str, mlp: bool, members: &HashMap<usize, (String, Measured)>) -> Vec<Json> {
    let rows: Vec<Vec<QParams>> = if mlp { mlp_options().into_iter().map(|r| r.to_vec()).collect() } else { attn_options().into_iter().map(|r| r.to_vec()).collect() };
    let names: &[&str] = if mlp { &["gate_proj", "up_proj", "down_proj"] } else { &["q_proj", "k_proj", "v_proj", "o_proj"] };
    let mut out = Vec::new();
    for r in rows {
        let (mut e, mut base, mut bits) = (0f64, 0f64, 0u64);
        let mut rec = modeldive_core::obj! {};
        let mut any = false;
        for (slot, qp) in r.iter().enumerate() {
            let Some((_, m)) = members.get(&slot) else { continue };
            let Some(&(de, db, b)) = m.get(&qp.desc()) else { continue };
            any = true;
            e += de;
            base += db;
            bits += b;
            rec.insert(names[slot], qp.to_json());
        }
        if !any {
            continue;
        }
        let acc = (1.0 - (e / base.max(1e-30)).sqrt()).max(1e-6);
        rec.insert("accuracy", acc);
        rec.insert("total_bits", bits as i64);
        out.push(rec);
    }
    let _ = module;
    out
}

/// SplitMix64, for the annealing (exllamav2 seeds from `std::random_device`).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `sim_anneal`: slots of (bits, error); returns (choice per slot, Σ err^norm, cost, max err).
fn sim_anneal(slots: &[Vec<(u64, f32)>], max_cost: u64, norm: f32, rng: &mut Rng) -> (Vec<usize>, f32, u64, f32) {
    let (t0, cool, tmin, iters) = (2.0f32, 0.995f32, 0.0001f32, 1000);
    let mut idx = vec![0usize; slots.len()];
    let mut cost: i64 = slots.iter().map(|s| s[0].0 as i64).sum();
    let mut sum: f32 = slots.iter().map(|s| s[0].1.powf(norm)).sum();
    let mut temp = t0;
    let outer = ((tmin / temp).ln() / cool.ln()) as i32;
    for _ in 0..outer {
        for _ in 0..iters {
            let i = rng.below(slots.len());
            let n = rng.below(slots[i].len());
            let (nc, ne) = slots[i][n];
            let (oc, oe) = slots[i][idx[i]];
            let dc = nc as i64 - oc as i64;
            let de = ne.powf(norm) - oe.powf(norm);
            // C++ adds the unsigned delta (wrapping) and its `delta_cost < 0` test never holds.
            if (cost + dc) as u64 <= max_cost && (de < 0.0 || rng.unit() < (-de / temp).exp() as f64) {
                idx[i] = n;
                sum += de;
                cost += dc;
            }
        }
        temp *= cool;
    }
    let max_err = idx.iter().enumerate().map(|(i, &k)| slots[i][k].1).fold(0f32, f32::max);
    (idx, sum, cost as u64, max_err)
}

/// `optimize.py`: three parallelised annealing stages over the error norm, then spend any budget left over.
pub fn optimize(slots: &[Vec<(u64, f32)>], budget: u64, seed: u64, progress: &dyn Fn(f64, &str)) -> Vec<usize> {
    let (samples, stages) = (80usize, 3usize);
    let (na, nb) = (1.5f32, 3.5f32);
    let run_stage = |stage: usize, norms: &[f32]| -> Vec<(Vec<usize>, f32, u64, f32)> {
        let mut results: Vec<Option<(Vec<usize>, f32, u64, f32)>> = (0..norms.len()).map(|_| None).collect();
        let ptr = SharedOpt(results.as_mut_ptr());
        let sp = &ptr;
        crate::pool::run(norms.len(), |i| {
            let idx = stage * samples + i;
            let mut rng = Rng(seed ^ 0x5EED ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let res = sim_anneal(slots, budget, norms[i], &mut rng);
            unsafe { *sp.0.add(i) = Some(res) };
        });
        results.into_iter().map(Option::unwrap).collect()
    };
    let mut best_m = f32::INFINITY;
    let mut bestnorm = 2.5f32;
    // Stage 0: coarse sweep over [na, nb].
    progress(0.0, &format!("EXL2 optimising stage 1/{stages}"));
    let norms0: Vec<f32> = (0..samples).map(|i| {
        let t = i as f32 / (samples - 1) as f32;
        (1.0 - t) * na + t * nb
    }).collect();
    for (&norm, (_, _, _, m_)) in norms0.iter().zip(run_stage(0, &norms0)) {
        if m_ < best_m {
            best_m = m_;
            bestnorm = norm;
        }
    }
    // Stage 1: refined sweep around `bestnorm`.
    progress(1.0 / 3.0, &format!("EXL2 optimising stage 2/{stages}"));
    let norm_a = bestnorm - 0.15 / 2.0;
    let norm_b = bestnorm + 0.15 / 2.0;
    let norms1: Vec<f32> = (0..samples).map(|i| {
        let t = i as f32 / (samples - 1) as f32;
        (1.0 - t) * norm_a + t * norm_b
    }).collect();
    for (&norm, (_, _, _, m_)) in norms1.iter().zip(run_stage(1, &norms1)) {
        if m_ < best_m {
            best_m = m_;
            bestnorm = norm;
        }
    }
    // Stage 2: optimise total error at `bestnorm`.
    progress(2.0 / 3.0, &format!("EXL2 optimising stage 3/{stages}"));
    let norms2 = vec![bestnorm; samples];
    let mut best_p = f32::INFINITY;
    let mut best: Option<(Vec<usize>, u64)> = None;
    for (si, p_, c_, _) in run_stage(2, &norms2) {
        if p_ < best_p {
            best_p = p_;
            best = Some((si, c_));
        }
    }
    progress(1.0, "EXL2 optimising complete");
    let (mut si, mut c) = best.unwrap_or_else(|| (vec![0; slots.len()], slots.iter().map(|s| s[0].0).sum()));
    loop {
        let mut repeat = false;
        for i in 0..si.len() {
            if si[i] + 1 < slots[i].len() {
                let dc = slots[i][si[i] + 1].0 as i64 - slots[i][si[i]].0 as i64;
                if (c as i64 + dc) as u64 <= budget {
                    c = (c as i64 + dc) as u64;
                    si[i] += 1;
                    repeat = true;
                }
            }
        }
        if !repeat {
            break;
        }
    }
    si
}

struct SharedOpt(*mut Option<(Vec<usize>, f32, u64, f32)>);
unsafe impl Sync for SharedOpt {}
