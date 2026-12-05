//! llama.cpp's grid ("i-quant") types IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S,
//! ported from ggml's `ggml-quants.c`: the same E8/D4 lattice grids, the same neighbour maps
//! (built the way `iq2xs_init_impl` / `iq3xs_init_impl` build them) and the same
//! importance-weighted scale searches, written with fused multiply-adds wherever clang contracts
//! ggml's C expressions (see `quants.rs`), so the blocks match libggml byte for byte.
//!
//! ggml's newer neighbour cache and "same candidate as before" skip are exact shortcuts of the
//! plain searches ported here (they return the same result by construction).

use super::quants::{fma, make_qp_quants, nearest_int, put_f16, QK_K};
use modeldive_core::readers::iq_tables::*;
use modeldive_core::{Error, Result};
use std::sync::OnceLock;

/// A grid with its map from (clamped) lattice points to grid indices and the neighbour lists of
/// the points that are not on it.
struct Grid<const N: usize> {
    points: Vec<[i8; N]>,
    map: Vec<i32>,
    neighbours: Vec<u16>,
}

impl<const N: usize> Grid<N> {
    /// `bits` per coordinate in the packed index, `nwant` distance shells to keep.
    fn build(kgrid: &[u16], bits: u32, map_size: usize, nwant: usize) -> Grid<N> {
        let mask = (1u16 << bits) - 1;
        let points: Vec<[i8; N]> = kgrid.iter().map(|&g| std::array::from_fn(|i| (2 * ((g >> (bits * i as u32)) & mask) + 1) as i8)).collect();
        let mut map = vec![-1i32; map_size];
        for (i, p) in points.iter().enumerate() {
            let mut index = 0usize;
            for (k, &v) in p.iter().enumerate() {
                index |= (((v - 1) / 2) as usize) << (bits as usize * k);
            }
            map[index] = i as i32;
        }
        let mut neighbours = Vec::new();
        let mut dist: Vec<(i32, i32)> = Vec::with_capacity(points.len());
        for i in 0..map_size {
            if map[i] >= 0 {
                continue;
            }
            let pos: [i32; N] = std::array::from_fn(|k| 2 * ((i >> (bits as usize * k)) & mask as usize) as i32 + 1);
            dist.clear();
            for (j, p) in points.iter().enumerate() {
                let d2: i32 = (0..N).map(|k| (p[k] as i32 - pos[k]) * (p[k] as i32 - pos[k])).sum();
                dist.push((d2, j as i32));
            }
            dist.sort_unstable();
            let start = neighbours.len();
            map[i] = -(start as i32 + 1);
            neighbours.push(0u16);
            let (mut d2, mut nhave, mut n) = (dist[0].0, 1, 0u16);
            for &(d, j) in &dist {
                if d > d2 {
                    if nhave == nwant {
                        break;
                    }
                    d2 = d;
                    nhave += 1;
                }
                neighbours.push(j as u16);
                n += 1;
            }
            neighbours[start] = n;
        }
        Grid { points, map, neighbours }
    }

    fn neighbours_of(&self, u: usize) -> &[u16] {
        let at = (-self.map[u] - 1) as usize;
        let n = self.neighbours[at] as usize;
        &self.neighbours[at + 1..at + 1 + n]
    }

    /// `iq2_find_best_neighbour` / `iq3_find_best_neighbour`: the neighbour closest to
    /// `xval / scale` in the weighted metric; writes its levels into `l`.
    fn best(&self, u: usize, xval: &[f32], weight: &[f32], scale: f32, l: &mut [i8]) -> usize {
        let mut best_d2 = f32::MAX;
        let mut index = usize::MAX;
        for &j in self.neighbours_of(u) {
            let p = &self.points[j as usize];
            let mut d2 = 0f32;
            for i in 0..N {
                let diff = fma(scale, p[i] as f32, -xval[i]);
                d2 = fma(weight[i] * diff, diff, d2);
            }
            if d2 < best_d2 {
                best_d2 = d2;
                index = j as usize;
            }
        }
        for i in 0..N {
            l[i] = (self.points[index][i] - 1) / 2;
        }
        index
    }
}

fn iq2xxs() -> &'static Grid<8> {
    static G: OnceLock<Grid<8>> = OnceLock::new();
    G.get_or_init(|| Grid::build(&KGRID_2BIT_256, 2, 43692, 2))
}
fn iq2xs() -> &'static Grid<8> {
    static G: OnceLock<Grid<8>> = OnceLock::new();
    G.get_or_init(|| Grid::build(&KGRID_2BIT_512, 2, 43692, 2))
}
fn iq2s() -> &'static Grid<8> {
    static G: OnceLock<Grid<8>> = OnceLock::new();
    G.get_or_init(|| Grid::build(&KGRID_2BIT_1024, 2, 43692, 1))
}
fn iq1() -> &'static Grid<8> {
    static G: OnceLock<Grid<8>> = OnceLock::new();
    G.get_or_init(|| Grid::build(&KGRID_1BIT_2048, 2, 43692, 3))
}
fn iq3xxs() -> &'static Grid<4> {
    static G: OnceLock<Grid<4>> = OnceLock::new();
    G.get_or_init(|| Grid::build(&KGRID_256, 3, 4096, 2))
}
fn iq3s() -> &'static Grid<4> {
    static G: OnceLock<Grid<4>> = OnceLock::new();
    G.get_or_init(|| Grid::build(&KGRID_512, 3, 4096, 3))
}

const EPS: f32 = 1e-15;
const EPS_IQ3_XXS: f32 = 1e-8;
const EPS_IQ2_S: f32 = 1e-8;
const EPS_IQ1_M: f32 = 1e-7;
const EPS_IQ1_S: f32 = 1e-12;

fn sum_sq(x: &[f32]) -> f32 {
    x.iter().fold(0f32, |s, &v| fma(v, v, s))
}

/// Importance weights of one sub-block: `qw·sqrt(sigma2 + x²)`, or `fallback(x)` without an imatrix.
fn weights(xb: &[f32], qw: Option<&[f32]>, sigma2: f32, fallback: impl Fn(f32) -> f32, out: &mut [f32]) {
    for i in 0..xb.len() {
        out[i] = match qw {
            Some(q) => q[i] * fma(xb[i], xb[i], sigma2).sqrt(),
            None => fallback(xb[i]),
        };
    }
}

/// |x| of a group of 8 with its sign bits; with `parity` the sign count is made even by flipping
/// the least important value (the IQ2_XXS / IQ2_XS / IQ3_XXS sign encoding of 7 bits).
fn signs8(xb: &[f32], weight: &[f32], parity: bool, xval: &mut [f32]) -> u8 {
    let mut s = 0u8;
    let mut nflip = 0;
    for i in 0..8 {
        if xb[i] >= 0.0 {
            xval[i] = xb[i];
        } else {
            xval[i] = -xb[i];
            nflip += 1;
            s |= 1 << i;
        }
    }
    if parity && nflip % 2 == 1 {
        let mut imin = 0;
        let mut min = weight[0] * xb[0] * xb[0];
        for i in 1..8 {
            let ax = weight[i] * xb[i] * xb[i];
            if ax < min {
                min = ax;
                imin = i;
            }
        }
        xval[imin] = -xval[imin];
        s ^= 1 << imin;
    }
    if parity {
        s & 127
    } else {
        s
    }
}

/// Σw·x·q and Σw·q². clang contracts these into fused multiply-adds in the IQ2 searches but
/// not in the IQ3 ones (its vectoriser splits `fmuladd` there), checked against libggml.
fn sums(weight: &[f32], xval: &[f32], l: &[i8], fused: bool) -> (f32, f32) {
    let (mut sumqx, mut sumq2) = (0f32, 0f32);
    for i in 0..weight.len() {
        let w = weight[i];
        let q = (2 * l[i] as i32 + 1) as f32;
        if fused {
            sumqx = fma(w * xval[i], q, sumqx);
            sumq2 = fma(w * q, q, sumq2);
        } else {
            sumqx += w * xval[i] * q;
            sumq2 += w * q * q;
        }
    }
    (sumqx, sumq2)
}

fn level(id: f32, v: f32, kmax: i32) -> i8 {
    nearest_int(0.5 * fma(id, v, -1.0)).clamp(0, kmax - 1) as i8
}

/// Search shared by the IQ2/IQ3 grid types over one sub-block of `n` values in groups of `G`.
/// Returns the scale and the chosen levels in `l`. `xxs2` is IQ2_XXS's variant (initial scale from
/// `make_qp_quants`, re-snap every group at the end); `requant_all` is IQ3_S's (re-snap every
/// group, not only the off-grid ones).
#[allow(clippy::too_many_arguments)]
fn grid_search<const G: usize>(grid: &Grid<G>, bits: u32, kmax: i32, steps: (i32, f32), xval: &[f32], weight: &[f32], waux: &[f32], l: &mut [i8], init_scale: f32, xxs2: bool, requant_all: bool) -> f32 {
    let n = xval.len();
    let groups = n / G;
    let max = xval.iter().fold(xval[0], |m, &v| m.max(v));
    let mut scale = init_scale;
    let eff_max = if xxs2 { scale * kmax as f32 } else { max };
    let mut best = 0f32;
    let mut on_grid = [!requant_all; 8];
    let mut on_aux = [true; 8];
    let mut laux = [0i8; 32];
    for is in -steps.0..=steps.0 {
        let id = fma(is as f32, steps.1, (2 * kmax - 1) as f32) / eff_max;
        let this_scale = 1.0 / id;
        for k in 0..groups {
            let mut u = 0usize;
            for i in 0..G {
                laux[G * k + i] = level(id, xval[G * k + i], kmax);
                u |= (laux[G * k + i] as usize) << (bits as usize * i);
            }
            on_aux[k] = grid.map[u] >= 0;
            if !on_aux[k] {
                grid.best(u, &xval[G * k..G * k + G], &waux[G * k..G * k + G], this_scale, &mut laux[G * k..G * k + G]);
            }
        }
        let (sumqx, sumq2) = sums(weight, xval, &laux[..n], G == 8);
        if sumq2 > 0.0 && sumqx * sumqx > best * sumq2 {
            scale = sumqx / sumq2;
            best = scale * sumqx;
            l[..n].copy_from_slice(&laux[..n]);
            on_grid[..groups].copy_from_slice(&on_aux[..groups]);
        }
    }
    let off = xxs2 || on_grid[..groups].iter().any(|g| !g);
    if off && scale > 0.0 {
        let id = 1.0 / scale;
        for k in 0..groups {
            if !xxs2 && !requant_all && on_grid[k] {
                continue;
            }
            let mut u = 0usize;
            for i in 0..G {
                let q = level(id, xval[G * k + i], kmax);
                u |= (q as usize) << (bits as usize * i);
                l[G * k + i] = q;
            }
            let gi = if grid.map[u] < 0 { grid.best(u, &xval[G * k..G * k + G], &waux[G * k..G * k + G], scale, &mut l[G * k..G * k + G]) } else { grid.map[u] as usize };
            for i in 0..G {
                l[G * k + i] = (grid.points[gi][i] - 1) / 2;
            }
        }
        let (sumqx, sumq2) = sums(weight, xval, &l[..n], G == 8);
        if sumq2 > 0.0 {
            scale = sumqx / sumq2;
        }
    }
    scale
}

fn grid_index<const G: usize>(grid: &Grid<G>, bits: u32, l: &[i8]) -> usize {
    let mut u = 0usize;
    for i in 0..G {
        u |= (l[i] as usize) << (bits as usize * i);
    }
    let gi = grid.map[u];
    assert!(gi >= 0, "IQ: point {u} not on the grid");
    gi as usize
}

fn sub_scale(id: f32, s: f32, max: i32) -> u32 {
    nearest_int(0.5 * fma(id, s, -1.0)).clamp(0, max) as u32
}

pub fn iq2_xxs(x: &[f32], o: &mut [u8], qw: Option<&[f32]>) -> Result<()> {
    let qw = qw.filter(|q| q.len() >= QK_K).ok_or_else(|| Error::new("IQ2_XXS needs an importance matrix"))?;
    let g = iq2xxs();
    o.fill(0);
    let sigma2 = sum_sq(x) / QK_K as f32;
    let (mut weight, mut waux, mut xval) = ([0f32; 32], [0f32; 32], [0f32; 32]);
    let mut scales = [0f32; 8];
    let mut q2 = [0u32; 16];
    let mut max_scale = 0f32;
    for ib in 0..8 {
        let xb = &x[32 * ib..32 * ib + 32];
        weights(xb, Some(&qw[32 * ib..32 * ib + 32]), sigma2, |_| 0.0, &mut weight);
        for i in 0..32 {
            waux[i] = weight[i].sqrt();
        }
        let mut signs = [0u8; 4];
        for k in 0..4 {
            signs[k] = signs8(&xb[8 * k..8 * k + 8], &weight[8 * k..8 * k + 8], true, &mut xval[8 * k..8 * k + 8]);
        }
        let max = xval.iter().fold(xval[0], |m, &v| m.max(v));
        let mut l = [0i8; 32];
        if max < EPS {
            continue;
        }
        let mut lu = [0u8; 32];
        let s0 = make_qp_quants(4, &xval, &mut lu, &weight);
        if s0 * 3.0 <= 0.0 {
            continue;
        }
        let mut scale = grid_search(g, 2, 3, (6, 0.1), &xval, &weight, &waux, &mut l, s0, true, false);
        if scale < 0.0 {
            scale = -scale;
            signs.iter_mut().for_each(|s| *s = !*s & 127);
        }
        for k in 0..4 {
            let gi = grid_index(g, 2, &l[8 * k..8 * k + 8]);
            q2[2 * ib] |= (gi as u32) << (8 * k);
            q2[2 * ib + 1] |= (signs[k] as u32) << (7 * k);
        }
        scales[ib] = scale;
        max_scale = max_scale.max(scale);
    }
    if max_scale == 0.0 {
        return Ok(());
    }
    let d = max_scale / 31.0;
    put_f16(o, 0, d);
    let id = 1.0 / d;
    for ib in 0..8 {
        q2[2 * ib + 1] |= sub_scale(id, scales[ib], 15) << 28;
    }
    for (i, q) in q2.iter().enumerate() {
        o[2 + 4 * i..6 + 4 * i].copy_from_slice(&q.to_le_bytes());
    }
    Ok(())
}

/// IQ2_XS (`s` = false) and IQ2_S (`s` = true): 16-value sub-blocks, two groups of 8.
pub fn iq2_xs_s(x: &[f32], o: &mut [u8], qw: Option<&[f32]>, s: bool) -> Result<()> {
    let qw = if s {
        qw.filter(|q| q.len() >= QK_K)
    } else {
        Some(qw.filter(|q| q.len() >= QK_K).ok_or_else(|| Error::new("IQ2_XS needs an importance matrix"))?)
    };
    let g = if s { iq2s() } else { iq2xs() };
    o.fill(0);
    let sigma2 = if s { 2.0 * sum_sq(x) / QK_K as f32 } else { sum_sq(x) / QK_K as f32 };
    let (mut weight, mut waux, mut xval) = ([0f32; 16], [0f32; 16], [0f32; 16]);
    let mut scales = [0f32; 16];
    let mut max_scale = 0f32;
    for ib in 0..16 {
        let xb = &x[16 * ib..16 * ib + 16];
        weights(xb, qw.map(|q| &q[16 * ib..16 * ib + 16]), sigma2, |v| fma(v, v, 0.25 * sigma2), &mut weight);
        for i in 0..16 {
            waux[i] = weight[i].sqrt();
        }
        let mut signs = [0u8; 2];
        for k in 0..2 {
            signs[k] = signs8(&xb[8 * k..8 * k + 8], &weight[8 * k..8 * k + 8], !s, &mut xval[8 * k..8 * k + 8]);
        }
        let max = xval.iter().fold(xval[0], |m, &v| m.max(v));
        let mut l = [0i8; 16];
        if max < if s { EPS_IQ2_S } else { EPS } {
            continue;
        }
        let mut scale = grid_search(g, 2, 3, (9, 0.1), &xval, &weight, &waux, &mut l, max / 5.0, false, false);
        if scale < 0.0 {
            scale = -scale;
            signs.iter_mut().for_each(|v| *v = if s { !*v } else { !*v & 127 });
        }
        for k in 0..2 {
            let gi = grid_index(g, 2, &l[8 * k..8 * k + 8]);
            if s {
                let i8 = 2 * ib + k;
                o[2 + i8] = (gi & 255) as u8;
                o[66 + i8 / 4] |= ((gi >> 8) << (2 * (i8 % 4))) as u8;
                o[2 + 32 + i8] = signs[k];
            } else {
                let q = gi as u16 | ((signs[k] as u16) << 9);
                o[2 + 2 * (2 * ib + k)..4 + 2 * (2 * ib + k)].copy_from_slice(&q.to_le_bytes());
            }
        }
        scales[ib] = scale;
        max_scale = max_scale.max(scale);
    }
    if max_scale == 0.0 {
        if !s {
            o[2..66].fill(0);
        }
        return Ok(());
    }
    let d = max_scale / 31.0;
    put_f16(o, 0, if s { d * 0.9875 } else { d });
    let id = 1.0 / d;
    let at = if s { 74 } else { 66 };
    for ib in 0..16 {
        let l = sub_scale(id, scales[ib], 15) as u8;
        if ib % 2 == 0 {
            o[at + ib / 2] = l;
        } else {
            o[at + ib / 2] |= l << 4;
        }
    }
    Ok(())
}

/// IQ3_XXS (`s` = false) and IQ3_S (`s` = true): 32-value sub-blocks on the D4 grids.
pub fn iq3(x: &[f32], o: &mut [u8], qw: Option<&[f32]>, s: bool) {
    let g = if s { iq3s() } else { iq3xxs() };
    o.fill(0);
    let sigma2 = 2.0 * sum_sq(x) / QK_K as f32;
    let (mut weight, mut waux, mut xval) = ([0f32; 32], [0f32; 32], [0f32; 32]);
    let mut scales = [0f32; 8];
    let mut max_scale = 0f32;
    let mut written = 0;
    for ib in 0..8 {
        let xb = &x[32 * ib..32 * ib + 32];
        weights(xb, qw.map(|q| &q[32 * ib..32 * ib + 32]), sigma2, |v| v * v, &mut weight);
        for i in 0..32 {
            waux[i] = weight[i].sqrt();
        }
        let mut signs = [0u8; 4];
        for k in 0..4 {
            signs[k] = signs8(&xb[8 * k..8 * k + 8], &weight[8 * k..8 * k + 8], !s, &mut xval[8 * k..8 * k + 8]);
        }
        let max = xval.iter().fold(xval[0], |m, &v| m.max(v));
        let mut l = [0i8; 32];
        if (s && max == 0.0) || (!s && max < EPS_IQ3_XXS) {
            continue;
        }
        let steps = if s { (9, 0.2) } else { (15, 0.2) };
        let mut scale = grid_search(g, 3, 8, steps, &xval, &weight, &waux, &mut l, max / 15.0, false, s);
        if scale < 0.0 {
            scale = -scale;
            signs.iter_mut().for_each(|v| *v = if s { !*v } else { !*v & 127 });
        }
        // IQ3_S: ggml advances its qs/signs pointers only past sub-blocks it writes, so after an
        // all-zero sub-block the later ones land one slot earlier (qh and scales stay by index).
        let slot = if s { written } else { ib };
        written += 1;
        for k in 0..8 {
            let gi = grid_index(g, 3, &l[4 * k..4 * k + 4]);
            o[2 + 8 * slot + k] = (gi & 255) as u8;
            if s {
                o[66 + ib] |= ((gi >> 8) << k) as u8;
            }
        }
        if s {
            o[74 + 4 * slot..78 + 4 * slot].copy_from_slice(&signs);
        } else {
            let v = signs[0] as u32 | (signs[1] as u32) << 7 | (signs[2] as u32) << 14 | (signs[3] as u32) << 21;
            o[66 + 4 * ib..70 + 4 * ib].copy_from_slice(&v.to_le_bytes());
        }
        scales[ib] = scale;
        max_scale = max_scale.max(scale);
    }
    if max_scale == 0.0 {
        o.fill(0);
        return;
    }
    let d = max_scale / 31.0;
    put_f16(o, 0, d * if s { 1.033 } else { 1.0125 });
    let id = 1.0 / d;
    if s {
        for ib in (0..8).step_by(2) {
            o[106 + ib / 2] = (sub_scale(id, scales[ib], 15) | sub_scale(id, scales[ib + 1], 15) << 4) as u8;
        }
    } else {
        for ib in 0..8 {
            let at = 66 + 4 * ib;
            let v = u32::from_le_bytes(o[at..at + 4].try_into().unwrap()) | sub_scale(id, scales[ib], 15) << 28;
            o[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
}

const X_P: [f32; 3] = [-1.0 + 0.125, 0.125, 1.0 + 0.125];
const X_M: [f32; 3] = [-1.0 - 0.125, -0.125, 1.0 - 0.125];

/// `iq1_find_best_neighbour2`.
fn iq1_best(g: &Grid<8>, u: usize, xval: &[f32], weight: &[f32], scale: f32, xg: &[f32; 3], l: &mut [i8]) -> usize {
    let mut best = f32::MAX;
    let mut index = usize::MAX;
    for &j in g.neighbours_of(u) {
        let p = &g.points[j as usize];
        let mut d2 = 0f32;
        for i in 0..8 {
            let q = xg[((p[i] - 1) / 2) as usize];
            let diff = fma(scale, q, -xval[i]);
            d2 = fma(weight[i] * diff, diff, d2);
        }
        if d2 < best {
            best = d2;
            index = j as usize;
        }
    }
    for i in 0..8 {
        l[i] = (g.points[index][i] - 1) / 2;
    }
    index
}

/// Values sorted ascending with their positions, ordered as ggml's `qsort` of (value, index)
/// pairs orders them on macOS (libc's BSD quicksort): equal values keep that order, which decides
/// IQ1's split of tied values.
fn sorted(xb: &[f32]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..xb.len()).collect();
    bsd_qsort(&mut idx, &|a: &usize, b: &usize| cmp_f32(xb[*a], xb[*b]));
    idx
}

fn cmp_f32(l: f32, r: f32) -> i32 {
    if l < r {
        -1
    } else if l > r {
        1
    } else {
        0
    }
}

/// Insertion sort; with a limit, gives up (false) after that many swaps (Apple's `_isort`).
fn isort<T: Copy>(v: &mut [T], cmp: &dyn Fn(&T, &T) -> i32, limit: usize) -> bool {
    let mut swaps = 0;
    for pm in 1..v.len() {
        let mut pl = pm;
        while pl > 0 && cmp(&v[pl - 1], &v[pl]) > 0 {
            v.swap(pl, pl - 1);
            pl -= 1;
            if limit > 0 {
                swaps += 1;
                if swaps > limit {
                    return false;
                }
            }
        }
    }
    true
}

/// Apple libc's `qsort` (Libc `stdlib/FreeBSD/qsort.c`), element for element, so ties come out
/// in the same order as ggml's on macOS. Checked against libc on 3000 tie-heavy arrays. Its
/// heapsort fallback (depth 2·(fls(n)−1)) cannot trigger for IQ1's 16 and 32 elements in practice;
/// we finish with an insertion sort there instead.
fn bsd_qsort<T: Copy>(v: &mut [T], cmp: &dyn Fn(&T, &T) -> i32) {
    let depth = 2 * (usize::BITS - v.len().leading_zeros()) as i32 - 2;
    apple_qsort(v, cmp, depth);
}

fn apple_qsort<T: Copy>(v: &mut [T], cmp: &dyn Fn(&T, &T) -> i32, mut depth: i32) {
    let (mut a, mut n) = (0usize, v.len());
    loop {
        depth -= 1;
        if depth < 0 {
            isort(&mut v[a..a + n], cmp, 0);
            return;
        }
        if n <= 7 {
            isort(&mut v[a..a + n], cmp, 0);
            return;
        }
        let med3 = |v: &[T], x: usize, y: usize, z: usize| {
            if cmp(&v[x], &v[y]) < 0 {
                if cmp(&v[y], &v[z]) < 0 {
                    y
                } else if cmp(&v[x], &v[z]) < 0 {
                    z
                } else {
                    x
                }
            } else if cmp(&v[y], &v[z]) > 0 {
                y
            } else if cmp(&v[x], &v[z]) < 0 {
                x
            } else {
                z
            }
        };
        let (mut pl, mut pm, mut pn) = (a, a + n / 2, a + n - 1);
        if n > 40 {
            let d = n / 8;
            pl = med3(v, pl, pl + d, pl + 2 * d);
            pm = med3(v, pm - d, pm, pm + d);
            pn = med3(v, pn - 2 * d, pn - d, pn);
        }
        pm = med3(v, pl, pm, pn);
        v.swap(a, pm);
        let (mut pa, mut pb) = (a + 1, a + 1);
        let (mut pc, mut pd) = (a + n - 1, a + n - 1);
        let mut swapped = false;
        loop {
            while pb <= pc {
                let r = cmp(&v[pb], &v[a]);
                if r > 0 {
                    break;
                }
                if r == 0 {
                    swapped = true;
                    v.swap(pa, pb);
                    pa += 1;
                }
                pb += 1;
            }
            while pb <= pc {
                let r = cmp(&v[pc], &v[a]);
                if r < 0 {
                    break;
                }
                if r == 0 {
                    swapped = true;
                    v.swap(pc, pd);
                    pd -= 1;
                }
                pc -= 1;
            }
            if pb > pc {
                break;
            }
            v.swap(pb, pc);
            swapped = true;
            pb += 1;
            pc -= 1;
        }
        let pn = a + n;
        let d1 = (pa - a).min(pb - pa);
        for i in 0..d1 {
            v.swap(a + i, pb - d1 + i);
        }
        let d1 = (pd - pc).min(pn - pd - 1);
        for i in 0..d1 {
            v.swap(pb + i, pn - d1 + i);
        }
        if !swapped && isort(&mut v[a..a + n], cmp, 1 + n / 4) {
            return;
        }
        let (d1, d2) = (pb - pa, pd - pc);
        if d1 <= d2 {
            if d1 > 1 {
                apple_qsort(&mut v[a..a + d1], cmp, depth);
            }
            if d2 > 1 {
                a = pn - d2;
                n = d2;
                continue;
            }
        } else {
            if d2 > 1 {
                apple_qsort(&mut v[pn - d2..pn], cmp, depth);
            }
            if d1 > 1 {
                n = d1;
                continue;
            }
        }
        return;
    }
}

pub fn iq1_s(x: &[f32], o: &mut [u8], qw: Option<&[f32]>) -> Result<()> {
    let qw = qw.filter(|q| q.len() >= QK_K).ok_or_else(|| Error::new("IQ1_S needs an importance matrix"))?;
    let g = iq1();
    o.fill(0);
    let sigma2 = 2.0 * sum_sq(x) / QK_K as f32;
    let mut weight = [0f32; 32];
    let mut scales = [0f32; 8];
    let mut shifts = [1i8; 8];
    let mut max_scale = 0f32;
    for ib in 0..8 {
        let xb = &x[32 * ib..32 * ib + 32];
        weights(xb, Some(&qw[32 * ib..32 * ib + 32]), sigma2, |_| 0.0, &mut weight);
        let max = xb.iter().fold(xb[0].abs(), |m, &v| m.max(v.abs()));
        if max < EPS_IQ1_S {
            continue;
        }
        let idx = sorted(xb);
        let (mut sumx, mut sumw) = ([0f32; 33], [0f32; 33]);
        for j in 0..32 {
            let i = idx[j];
            sumx[j + 1] = fma(weight[i], xb[i], sumx[j]);
            sumw[j + 1] = sumw[j] + weight[i];
        }
        let (mut best, mut scale) = (-f32::MAX, max);
        let (mut b1, mut b2, mut shift) = (-1i32, -1i32, 0i8);
        for i1 in 0..=32 {
            for i2 in i1..=32 {
                for (xs, sh) in [(&X_P, 1i8), (&X_M, -1)] {
                    let (a, b, c) = (sumx[i1] - sumx[0], sumx[i2] - sumx[i1], sumx[32] - sumx[i2]);
                    let sumqx = fma(c, xs[2], fma(a, xs[0], b * xs[1]));
                    let (a, b, c) = (sumw[i1] - sumw[0], sumw[i2] - sumw[i1], sumw[32] - sumw[i2]);
                    let sumq2 = fma(c * xs[2], xs[2], fma(a * xs[0], xs[0], b * xs[1] * xs[1]));
                    if sumq2 > 0.0 && sumqx * sumqx > best * sumq2 {
                        scale = sumqx / sumq2;
                        best = scale * sumqx;
                        b1 = i1 as i32;
                        b2 = i2 as i32;
                        shift = sh;
                    }
                }
            }
        }
        if b1 < 0 || b2 < 0 || shift == 0 {
            continue;
        }
        let mut l = [0i8; 32];
        for j in 0..32 {
            l[idx[j]] = if (j as i32) < b1 { 0 } else if (j as i32) < b2 { 1 } else { 2 };
        }
        if scale < 0.0 {
            l.iter_mut().for_each(|v| *v = 2 - *v);
            scale = -scale;
            shift = -shift;
        }
        let xx = if shift == 1 { &X_P } else { &X_M };
        let mut index = [0usize; 4];
        let mut all_on = true;
        for k in 0..4 {
            let mut u = 0usize;
            for j in 0..8 {
                u |= (l[8 * k + j] as usize) << (2 * j);
            }
            index[k] = if g.map[u] >= 0 {
                g.map[u] as usize
            } else {
                all_on = false;
                iq1_best(g, u, &xb[8 * k..8 * k + 8], &weight[8 * k..8 * k + 8], scale, xx, &mut l[8 * k..8 * k + 8])
            };
        }
        if !all_on {
            let (mut sumqx, mut sumq2) = (0f32, 0f32);
            for k in 0..4 {
                let p = &g.points[index[k]];
                for j in 0..8 {
                    let w = weight[8 * k + j];
                    let q = xx[((p[j] - 1) / 2) as usize];
                    sumqx = fma(w * q, xb[8 * k + j], sumqx);
                    sumq2 = fma(w * q, q, sumq2);
                }
            }
            if sumqx > 0.0 && sumq2 > 0.0 {
                scale = sumqx / sumq2;
            }
        }
        let mut h = 0u16;
        for k in 0..4 {
            o[2 + 4 * ib + k] = (index[k] & 255) as u8;
            h |= ((index[k] >> 8) << (3 * k)) as u16;
        }
        o[34 + 2 * ib..36 + 2 * ib].copy_from_slice(&h.to_le_bytes());
        scales[ib] = scale;
        shifts[ib] = shift;
        max_scale = max_scale.max(scale);
    }
    if max_scale == 0.0 {
        return Ok(());
    }
    let d = max_scale / 15.0;
    put_f16(o, 0, d * 1.125);
    let id = 1.0 / d;
    for ib in 0..8 {
        let mut l = sub_scale(id, scales[ib], 7) as u16;
        if shifts[ib] == -1 {
            l |= 8;
        }
        let at = 34 + 2 * ib;
        let v = u16::from_le_bytes([o[at], o[at + 1]]) | (l << 12);
        o[at..at + 2].copy_from_slice(&v.to_le_bytes());
    }
    Ok(())
}

pub fn iq1_m(x: &[f32], o: &mut [u8], qw: Option<&[f32]>) {
    let g = iq1();
    o.fill(0);
    let sigma2 = 2.0 * sum_sq(x) / QK_K as f32;
    let mut weight = [0f32; 16];
    let mut scales = [0f32; 16];
    let mut shifts = [0usize; 16];
    let mut max_scale = 0f32;
    let pick = |k: usize, best_k: usize| if k == 0 { if best_k < 2 { &X_P } else { &X_M } } else if best_k.is_multiple_of(2) { &X_P } else { &X_M };
    for ib in 0..16 {
        let xb = &x[16 * ib..16 * ib + 16];
        weights(xb, qw.map(|q| &q[16 * ib..16 * ib + 16]), sigma2, |v| v * v, &mut weight);
        let max = xb.iter().fold(xb[0].abs(), |m, &v| m.max(v.abs()));
        if max < EPS_IQ1_M {
            continue;
        }
        let idx = sorted(xb);
        let (mut px, mut pw) = ([[0f32; 17]; 2], [[0f32; 17]; 2]);
        for j in 0..16 {
            let i = idx[j];
            let h = if i < 8 { 0 } else { 1 };
            px[h][j + 1] = fma(weight[i], xb[i], px[h][j]);
            px[1 - h][j + 1] = px[1 - h][j];
            pw[h][j + 1] = pw[h][j] + weight[i];
            pw[1 - h][j + 1] = pw[1 - h][j];
        }
        let txs = [px[0][16], px[1][16]];
        let tws = [pw[0][16], pw[1][16]];
        let (p2, m2) = (X_P[2], X_M[2]);
        let cp1 = fma(X_P[0], X_P[0], -(X_P[1] * X_P[1]));
        let cp2 = fma(X_P[1], X_P[1], -(X_P[2] * X_P[2]));
        let cm1 = fma(X_M[0], X_M[0], -(X_M[1] * X_M[1]));
        let cm2 = fma(X_M[1], X_M[1], -(X_M[2] * X_M[2]));
        let (mut best, mut scale) = (-f32::MAX, max);
        let (mut b1, mut b2, mut best_k) = (-1i32, -1i32, -1i32);
        for i1 in 0..=16 {
            for i2 in i1..=16 {
                let (mut qxp, mut qxm, mut q2p, mut q2m) = ([0f32; 2], [0f32; 2], [0f32; 2], [0f32; 2]);
                for h in 0..2 {
                    let sx = px[h][i1] + px[h][i2];
                    qxp[h] = fma(txs[h], p2, -sx);
                    qxm[h] = fma(txs[h], m2, -sx);
                    q2p[h] = fma(pw[h][i2], cp2, fma(tws[h] * p2, p2, pw[h][i1] * cp1));
                    q2m[h] = fma(pw[h][i2], cm2, fma(tws[h] * m2, m2, pw[h][i1] * cm1));
                }
                let sumqx = [qxp[0] + qxp[1], qxp[0] + qxm[1], qxm[0] + qxp[1], qxm[0] + qxm[1]];
                let sumq2 = [q2p[0] + q2p[1], q2p[0] + q2m[1], q2m[0] + q2p[1], q2m[0] + q2m[1]];
                for k in 0..4 {
                    if sumq2[k] > 0.0 && sumqx[k] * sumqx[k] > best * sumq2[k] {
                        scale = sumqx[k] / sumq2[k];
                        best = scale * sumqx[k];
                        b1 = i1 as i32;
                        b2 = i2 as i32;
                        best_k = k as i32;
                    }
                }
            }
        }
        if b1 < 0 || b2 < 0 || best_k < 0 {
            continue;
        }
        let mut best_k = best_k as usize;
        let mut l = [0i8; 16];
        for j in 0..16 {
            l[idx[j]] = if (j as i32) < b1 { 0 } else if (j as i32) < b2 { 1 } else { 2 };
        }
        if scale < 0.0 {
            l.iter_mut().for_each(|v| *v = 2 - *v);
            scale = -scale;
            best_k = 3 - best_k;
        }
        let mut index = [0usize; 2];
        let mut all_on = true;
        for k in 0..2 {
            let xx = pick(k, best_k);
            let mut u = 0usize;
            for j in 0..8 {
                u |= (l[8 * k + j] as usize) << (2 * j);
            }
            index[k] = if g.map[u] >= 0 {
                g.map[u] as usize
            } else {
                all_on = false;
                iq1_best(g, u, &xb[8 * k..8 * k + 8], &weight[8 * k..8 * k + 8], scale, xx, &mut l[8 * k..8 * k + 8])
            };
        }
        if !all_on {
            let (mut sumqx, mut sumq2) = (0f32, 0f32);
            for k in 0..2 {
                let xx = pick(k, best_k);
                let p = &g.points[index[k]];
                for j in 0..8 {
                    let w = weight[8 * k + j];
                    let q = xx[((p[j] - 1) / 2) as usize];
                    sumqx = fma(w * q, xb[8 * k + j], sumqx);
                    sumq2 = fma(w * q, q, sumq2);
                }
            }
            if sumqx > 0.0 && sumq2 > 0.0 {
                scale = sumqx / sumq2;
            }
        }
        o[2 * ib] = (index[0] & 255) as u8;
        o[2 * ib + 1] = (index[1] & 255) as u8;
        o[32 + ib] = ((index[0] >> 8) | ((index[1] >> 8) << 4)) as u8;
        scales[ib] = scale;
        shifts[ib] = best_k;
        max_scale = max_scale.max(scale);
    }
    if max_scale == 0.0 {
        return;
    }
    const MASKS: [u8; 4] = [0x00, 0x80, 0x08, 0x88];
    let mut sc = [0u16; 4];
    let mut d = max_scale / 15.0;
    let id = 1.0 / d;
    let (mut sumqx, mut sumq2) = (0f32, 0f32);
    for ib in 0..16 {
        let l = sub_scale(id, scales[ib], 7);
        sc[ib / 4] |= (l << (3 * (ib % 4))) as u16;
        o[32 + ib] |= MASKS[shifts[ib]];
        let xb = &x[16 * ib..16 * ib + 16];
        weights(xb, qw.map(|q| &q[16 * ib..16 * ib + 16]), sigma2, |v| v * v, &mut weight);
        for k in 0..2 {
            let xx = pick(k, shifts[ib]);
            let gi = o[2 * ib + k] as usize + (((o[32 + ib] as usize) << (8 - 4 * k)) & 0x700);
            let p = &g.points[gi];
            for j in 0..8 {
                let w = weight[8 * k + j];
                let q = xx[((p[j] - 1) / 2) as usize] * (2 * l + 1) as f32;
                sumqx = fma(w * q, xb[8 * k + j], sumqx);
                sumq2 = fma(w * q, q, sumq2);
            }
        }
    }
    if sumq2 > 0.0 {
        d = sumqx / sumq2;
    }
    let h = super::f16::f16_bits(d * 1.1125);
    sc[0] |= (h & 0x000f) << 12;
    sc[1] |= (h & 0x00f0) << 8;
    sc[2] |= (h & 0x0f00) << 4;
    sc[3] |= h & 0xf000;
    for (i, v) in sc.iter().enumerate() {
        o[48 + 2 * i..50 + 2 * i].copy_from_slice(&v.to_le_bytes());
    }
}
