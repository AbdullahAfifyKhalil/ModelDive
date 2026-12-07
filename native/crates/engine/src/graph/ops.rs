//! The operators of the network runner, on f32 tensors in row-major (NCHW) order.
//!
//! Integer tensors (shapes, indices) are kept as f32 too: every value a shape or an index takes in
//! the networks this runs fits exactly.

use super::{Node, Tensor};
use modeldive_core::{bail, Error, Result};

// ---------------------------------------------------------------------------------------------
// Matrix products

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        order: i32, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: f32, a: *const f32, lda: i32, b: *const f32, ldb: i32, beta: f32, c: *mut f32,
        ldc: i32,
    );
    fn cblas_dgemm(
        order: i32, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: f64, a: *const f64, lda: i32, b: *const f64, ldb: i32, beta: f64, c: *mut f64,
        ldc: i32,
    );
}

thread_local! {
    static PRECISE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` with every matrix product on this thread summed in f64: integer products (quantised
/// convolutions and matmuls) then add up exactly instead of losing bits past 2^24.
pub fn precise<T>(f: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            PRECISE.with(|p| p.set(self.0));
        }
    }
    let _guard = Reset(PRECISE.with(|p| p.replace(true)));
    f()
}

struct Shared(*mut f32);
unsafe impl Sync for Shared {}

/// `C (m × n) = alpha · op(A) · op(B) + beta · C`, row-major. `ta`: A is stored k × m; `tb`: B is
/// stored n × k.
#[allow(clippy::too_many_arguments)]
pub fn gemm(m: usize, n: usize, k: usize, alpha: f32, a: &[f32], lda: usize, ta: bool, b: &[f32], ldb: usize, tb: bool, beta: f32, c: &mut [f32], ldc: usize) {
    if m == 0 || n == 0 {
        return;
    }
    let c_req = (m - 1).checked_mul(ldc).and_then(|v| v.checked_add(n)).expect("gemm c dimensions overflow");
    assert!(ldc >= n && c.len() >= c_req, "gemm c buffer too small or invalid ldc");
    if k == 0 {
        for i in 0..m {
            let row = &mut c[i * ldc..i * ldc + n];
            if beta == 0.0 {
                row.fill(0.0);
            } else {
                for v in row {
                    *v *= beta;
                }
            }
        }
        return;
    }
    let (a_rows, a_cols) = if ta { (k, m) } else { (m, k) };
    let (b_rows, b_cols) = if tb { (n, k) } else { (k, n) };
    let a_req = (a_rows - 1).checked_mul(lda).and_then(|v| v.checked_add(a_cols)).expect("gemm a dimensions overflow");
    let b_req = (b_rows - 1).checked_mul(ldb).and_then(|v| v.checked_add(b_cols)).expect("gemm b dimensions overflow");
    assert!(lda >= a_cols && a.len() >= a_req, "gemm a buffer too small or invalid lda");
    assert!(ldb >= b_cols && b.len() >= b_req, "gemm b buffer too small or invalid ldb");
    #[cfg(target_os = "macos")]
    if m <= i32::MAX as usize
        && n <= i32::MAX as usize
        && k <= i32::MAX as usize
        && lda <= i32::MAX as usize
        && ldb <= i32::MAX as usize
        && ldc <= i32::MAX as usize
    {
        if PRECISE.with(|p| p.get()) {
            let wide = |v: &[f32]| v.iter().map(|&x| x as f64).collect::<Vec<f64>>();
            let (a64, b64) = (wide(&a[..a_req]), wide(&b[..b_req]));
            let mut c64 = wide(&c[..c_req]);
            unsafe {
                cblas_dgemm(101, if ta { 112 } else { 111 }, if tb { 112 } else { 111 }, m as i32, n as i32, k as i32, alpha as f64, a64.as_ptr(), lda as i32, b64.as_ptr(), ldb as i32, beta as f64, c64.as_mut_ptr(), ldc as i32);
            }
            for (o, v) in c[..c_req].iter_mut().zip(c64) {
                *o = v as f32;
            }
            return;
        }
        unsafe {
            cblas_sgemm(101, if ta { 112 } else { 111 }, if tb { 112 } else { 111 }, m as i32, n as i32, k as i32, alpha, a.as_ptr(), lda as i32, b.as_ptr(), ldb as i32, beta, c.as_mut_ptr(), ldc as i32);
        }
        return;
    }
    let precise_mode = PRECISE.with(|p| p.get());
    if !precise_mode {
        // Route non-macOS (and oversized dims) through `modeldive_analysis::linalg::sgemm`
        // (tiled AVX2/NEON SIMD + runtime-loaded CBLAS) instead of scalar triple loops.
        let a_pack: Vec<f32>;
        let a_slice: &[f32] = if lda == a_cols {
            &a[..a_rows * a_cols]
        } else {
            a_pack = (0..a_rows).flat_map(|r| a[r * lda..r * lda + a_cols].iter().copied()).collect();
            &a_pack
        };
        let b_pack: Vec<f32>;
        let b_slice: &[f32] = if ldb == b_cols {
            &b[..b_rows * b_cols]
        } else {
            b_pack = (0..b_rows).flat_map(|r| b[r * ldb..r * ldb + b_cols].iter().copied()).collect();
            &b_pack
        };
        if ldc == n {
            modeldive_analysis::linalg::sgemm(ta, tb, m, n, k, alpha, a_slice, b_slice, beta, &mut c[..m * n]);
        } else {
            let mut c_buf = if beta == 0.0 {
                vec![0f32; m * n]
            } else {
                (0..m).flat_map(|r| c[r * ldc..r * ldc + n].iter().copied()).collect()
            };
            modeldive_analysis::linalg::sgemm(ta, tb, m, n, k, alpha, a_slice, b_slice, beta, &mut c_buf);
            for r in 0..m {
                c[r * ldc..r * ldc + n].copy_from_slice(&c_buf[r * n..(r + 1) * n]);
            }
        }
        return;
    }
    // Precise f64 mode on non-macOS: use `modeldive_analysis::linalg::matmul` (CBLAS dgemm / 64×64 blocked f64).
    let mut a64 = vec![0f64; m * k];
    for i in 0..m {
        for p in 0..k {
            a64[i * k + p] = if ta { a[p * lda + i] } else { a[i * lda + p] } as f64;
        }
    }
    let mut b64 = vec![0f64; k * n];
    for p in 0..k {
        for j in 0..n {
            b64[p * n + j] = if tb { b[j * ldb + p] } else { b[p * ldb + j] } as f64;
        }
    }
    let prod = modeldive_analysis::linalg::matmul(
        &modeldive_analysis::linalg::Matrix { rows: m, cols: k, data: a64 },
        &modeldive_analysis::linalg::Matrix { rows: k, cols: n, data: b64 },
    );
    let (a_f64, b_f64) = (alpha as f64, beta as f64);
    for i in 0..m {
        for j in 0..n {
            let cell = &mut c[i * ldc + j];
            let base = if beta == 0.0 { 0.0 } else { b_f64 * (*cell as f64) };
            *cell = (a_f64 * prod.data[i * n + j] + base) as f32;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Shapes and indexing

pub fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// The most elements one op may allocate from shapes it reads at run time (2^28 floats = 1 GiB).
/// Shape constants come from the model file, so they are untrusted.
pub const MAX_ELEMENTS: usize = 1 << 28;

/// The element count of `shape`, or a typed error when it overflows or is over [`MAX_ELEMENTS`].
pub fn checked_numel(shape: &[usize], op: &str) -> Result<usize> {
    let n = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d));
    match n {
        Some(n) if n <= MAX_ELEMENTS => Ok(n),
        _ => bail!("{op}: an output of shape {shape:?} is over the {MAX_ELEMENTS}-element limit for shapes read from the model"),
    }
}

pub fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

/// An axis given as possibly negative, made a position in `0..rank`.
pub fn axis(a: i64, rank: usize) -> Result<usize> {
    if rank == 0 {
        bail!("axis {a} is outside a tensor of rank 0");
    }
    let r = rank as i64;
    let v = if a < 0 { a + r } else { a };
    if v < 0 || v >= r {
        bail!("axis {a} is outside a tensor of rank {rank}");
    }
    Ok(v as usize)
}

pub fn broadcast_shape(shapes: &[&[usize]]) -> Result<Vec<usize>> {
    let rank = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut out = vec![1usize; rank];
    for s in shapes {
        for (i, &d) in s.iter().enumerate() {
            let o = &mut out[rank - s.len() + i];
            if *o == 1 {
                *o = d;
            } else if d != 1 && d != *o {
                bail!("shapes {:?} cannot be broadcast together", shapes);
            }
        }
    }
    Ok(out)
}

/// Strides of `shape` laid against `out` (aligned at the right), 0 where a dimension broadcasts.
fn broadcast_strides(shape: &[usize], out: &[usize]) -> Vec<usize> {
    let own = strides(shape);
    let lead = out.len() - shape.len();
    (0..out.len()).map(|i| if i < lead || shape[i - lead] == 1 { 0 } else { own[i - lead] }).collect()
}

/// Visit every position of `shape`, with the matching offsets into each of the strided inputs.
fn odometer<const N: usize>(shape: &[usize], strides: [&[usize]; N], mut f: impl FnMut([usize; N])) {
    let total = numel(shape);
    if total == 0 {
        return;
    }
    let rank = shape.len();
    let mut idx = vec![0usize; rank];
    let mut off = [0usize; N];
    for _ in 0..total {
        f(off);
        for d in (0..rank).rev() {
            idx[d] += 1;
            for k in 0..N {
                off[k] += strides[k][d];
            }
            if idx[d] < shape[d] {
                break;
            }
            for k in 0..N {
                off[k] -= strides[k][d] * shape[d];
            }
            idx[d] = 0;
        }
    }
}

/// Fill `n` values in parallel blocks (inline when small): `f(start, block)` writes `block`, the
/// values at `start..start + block.len()`.
pub(super) fn par_fill(n: usize, f: impl Fn(usize, &mut [f32]) + Sync) -> Vec<f32> {
    let mut out = vec![0f32; n];
    const MIN: usize = 1 << 15;
    if n < 2 * MIN {
        f(0, &mut out);
        return out;
    }
    let block = n.div_ceil(crate::pool::size().max(1) * 2).max(MIN);
    let dst = Shared(out.as_mut_ptr());
    crate::pool::run(n.div_ceil(block), |t| {
        let dst = &dst;
        let (s, e) = (t * block, ((t + 1) * block).min(n));
        // Each task owns its own block.
        f(s, unsafe { std::slice::from_raw_parts_mut(dst.0.add(s), e - s) });
    });
    out
}

pub fn binary(a: &Tensor, b: &Tensor, f: impl Fn(f32, f32) -> f32 + Sync) -> Result<Tensor> {
    if a.shape == b.shape {
        return Ok(Tensor::new(a.shape.clone(), par_fill(a.data.len(), |s, o| o.iter_mut().zip(&a.data[s..]).zip(&b.data[s..]).for_each(|((o, x), y)| *o = f(*x, *y)))));
    }
    let out = broadcast_shape(&[&a.shape, &b.shape])?;
    if b.data.len() == 1 && a.shape == out {
        let y = b.data[0];
        return Ok(Tensor::new(out, par_fill(a.data.len(), |s, o| o.iter_mut().zip(&a.data[s..]).for_each(|(o, x)| *o = f(*x, y)))));
    }
    if a.data.len() == 1 && b.shape == out {
        let x = a.data[0];
        return Ok(Tensor::new(out, par_fill(b.data.len(), |s, o| o.iter_mut().zip(&b.data[s..]).for_each(|(o, y)| *o = f(x, *y)))));
    }
    let (sa, sb) = (broadcast_strides(&a.shape, &out), broadcast_strides(&b.shape, &out));
    let rank = out.len();
    let last = out[rank - 1].max(1);
    let (la, lb) = (sa[rank - 1], sb[rank - 1]);
    // Row by row over the last axis (strides 0 or 1 there, so the inner loop vectorises).
    let data = par_fill(numel(&out), |s, o| {
        let mut done = 0;
        while done < o.len() {
            let at = s + done;
            let (row, col) = (at / last, at % last);
            let (mut i, mut j) = (0usize, 0usize);
            let mut r = row;
            for d in (0..rank - 1).rev() {
                let k = r % out[d];
                r /= out[d];
                i += k * sa[d];
                j += k * sb[d];
            }
            let n = (last - col).min(o.len() - done);
            let seg = &mut o[done..done + n];
            match (la, lb) {
                (1, 1) => seg.iter_mut().zip(&a.data[i + col..]).zip(&b.data[j + col..]).for_each(|((o, x), y)| *o = f(*x, *y)),
                (1, 0) => {
                    let y = b.data[j];
                    seg.iter_mut().zip(&a.data[i + col..]).for_each(|(o, x)| *o = f(*x, y))
                }
                (0, 1) => {
                    let x = a.data[i];
                    seg.iter_mut().zip(&b.data[j + col..]).for_each(|(o, y)| *o = f(x, *y))
                }
                _ => seg.iter_mut().enumerate().for_each(|(k, o)| *o = f(a.data[i + (col + k) * la], b.data[j + (col + k) * lb])),
            }
            done += n;
        }
    });
    Ok(Tensor::new(out, data))
}

fn expand_to(x: &Tensor, out: &[usize]) -> Tensor {
    if x.shape == out {
        return x.clone();
    }
    let s = broadcast_strides(&x.shape, out);
    let mut data = Vec::with_capacity(numel(out));
    odometer(out, [&s], |[i]| data.push(x.data[i]));
    Tensor::new(out.to_vec(), data)
}

/// Copy out a strided view: for each output position, the input at `base + Σ idx·stride`.
fn gather_view(x: &Tensor, out: &[usize], base: usize, st: &[isize]) -> Tensor {
    let total = numel(out);
    if total >= 1 << 16 && !out.is_empty() {
        let rank = out.len();
        let last = out[rank - 1].max(1);
        let ls = st[rank - 1];
        let data = par_fill(total, |s, o| {
            let mut done = 0;
            while done < o.len() {
                let at = s + done;
                let (row, col) = (at / last, at % last);
                let mut off = base as isize + col as isize * ls;
                let mut r = row;
                for d in (0..rank - 1).rev() {
                    off += (r % out[d]) as isize * st[d];
                    r /= out[d];
                }
                let n = (last - col).min(o.len() - done);
                for (k, v) in o[done..done + n].iter_mut().enumerate() {
                    *v = x.data[(off + k as isize * ls) as usize];
                }
                done += n;
            }
        });
        return Tensor::new(out.to_vec(), data);
    }
    let mut data = Vec::with_capacity(numel(out));
    let rank = out.len();
    let total = numel(out);
    let mut idx = vec![0usize; rank];
    let mut off = base as isize;
    for _ in 0..total {
        data.push(x.data[off as usize]);
        for d in (0..rank).rev() {
            idx[d] += 1;
            off += st[d];
            if idx[d] < out[d] {
                break;
            }
            off -= st[d] * out[d] as isize;
            idx[d] = 0;
        }
    }
    Tensor::new(out.to_vec(), data)
}

pub fn transpose(x: &Tensor, perm: &[usize]) -> Tensor {
    let own = strides(&x.shape);
    let out: Vec<usize> = perm.iter().map(|&p| x.shape[p]).collect();
    let st: Vec<isize> = perm.iter().map(|&p| own[p] as isize).collect();
    gather_view(x, &out, 0, &st)
}

// ---------------------------------------------------------------------------------------------
// Attributes and inputs

pub(super) fn input<'a>(ins: &'a [Option<&'a Tensor>], i: usize, node: &Node) -> Result<&'a Tensor> {
    ins.get(i).copied().flatten().ok_or_else(|| Error::new(format!("{} ({}) is missing input {}", node.name, node.op, i + 1)))
}

pub(super) fn optional<'a>(ins: &'a [Option<&'a Tensor>], i: usize) -> Option<&'a Tensor> {
    ins.get(i).copied().flatten()
}

/// Spatial settings shared by Conv, ConvTranspose and the pools, for 1-D or 2-D windows.
struct Window {
    k: [usize; 2],
    s: [usize; 2],
    d: [usize; 2],
    /// top, left, bottom, right
    p: [usize; 4],
}

fn window(node: &Node, kernel: [usize; 2], spatial: usize, input: [usize; 2], transposed: bool) -> Window {
    let pick = |v: Option<Vec<i64>>, default: usize| -> [usize; 2] {
        match v {
            Some(v) if spatial == 1 && !v.is_empty() => [1, v[0].max(1) as usize],
            Some(v) if v.len() >= 2 => [v[0].max(1) as usize, v[1].max(1) as usize],
            _ => [default.max(1), default.max(1)],
        }
    };
    let s = pick(node.ints("strides"), 1);
    let d = pick(node.ints("dilations"), 1);
    let mut p = match node.ints("pads") {
        Some(v) if spatial == 1 && v.len() >= 2 => [0, v[0].max(0) as usize, 0, v[1].max(0) as usize],
        Some(v) if v.len() >= 4 => [v[0].max(0) as usize, v[1].max(0) as usize, v[2].max(0) as usize, v[3].max(0) as usize],
        _ => [0; 4],
    };
    let auto = node.str("auto_pad").unwrap_or("NOTSET");
    if (auto == "SAME_UPPER" || auto == "SAME_LOWER") && !transposed {
        for a in 0..2 {
            let out = input[a].div_ceil(s[a]);
            let total = ((out.saturating_sub(1)) * s[a] + d[a] * kernel[a].saturating_sub(1) + 1).saturating_sub(input[a]);
            let small = total / 2;
            let (begin, end) = if auto == "SAME_UPPER" { (small, total - small) } else { (total - small, small) };
            p[a] = begin;
            p[a + 2] = end;
        }
    } else if auto == "VALID" {
        p = [0; 4];
    }
    Window { k: kernel, s, d, p }
}

/// (N, C, H, W) of a 3-D or 4-D tensor, 1-D windows seen as height 1.
fn nchw(x: &Tensor, node: &Node) -> Result<(usize, usize, usize, usize, usize)> {
    match x.shape.len() {
        3 => Ok((x.shape[0], x.shape[1], 1, x.shape[2], 1)),
        4 => Ok((x.shape[0], x.shape[1], x.shape[2], x.shape[3], 2)),
        r => bail!("{} ({}) works on 1-D or 2-D maps; got a tensor of rank {r}", node.name, node.op),
    }
}

fn out_shape(n: usize, c: usize, h: usize, w: usize, spatial: usize) -> Vec<usize> {
    if spatial == 1 {
        vec![n, c, w]
    } else {
        vec![n, c, h, w]
    }
}

// ---------------------------------------------------------------------------------------------
// Convolution

pub fn conv(node: &Node, x: &Tensor, wt: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let (n, c, h, w, spatial) = nchw(x, node)?;
    if wt.shape.len() != spatial + 2 {
        bail!("{} (Conv): weights {:?} do not match a {spatial}-D convolution", node.name, wt.shape);
    }
    let m = wt.shape[0];
    let groups = node.int("group", 1).max(1) as usize;
    let kernel = if spatial == 1 { [1, wt.shape[2]] } else { [wt.shape[2], wt.shape[3]] };
    if kernel[0] == 0 || kernel[1] == 0 || h == 0 || w == 0 || c == 0 {
        bail!("{} (Conv): invalid zero spatial, channel, or kernel dimension", node.name);
    }
    let win = window(node, kernel, spatial, [h, w], false);
    if !c.is_multiple_of(groups) || !m.is_multiple_of(groups) {
        bail!("{} (Conv): channels ({c}, {m}) are not divisible by {groups} groups", node.name);
    }
    let cg = c / groups;
    if wt.shape[1] != cg || cg == 0 {
        bail!("{} (Conv): weights {:?} do not fit an input with {c} channels in {groups} groups", node.name, wt.shape);
    }
    let mg = m / groups;
    let span = |a: usize, size: usize| (size + win.p[a] + win.p[a + 2]).checked_sub(win.d[a] * (win.k[a] - 1) + 1).map(|v| v / win.s[a] + 1);
    let (Some(oh), Some(ow)) = (span(0, h), span(1, w)) else { bail!("{} (Conv): the kernel is larger than the padded input", node.name) };
    let out_len = checked_numel(&[n, m, oh, ow], &node.op)?;
    if let Some(b) = bias {
        if b.data.len() < m {
            bail!("{} (Conv): bias length {} is smaller than {m} output channels", node.name, b.data.len());
        }
    }
    if n == 0 || m == 0 {
        return Ok(Tensor::new(out_shape(n, m, oh, ow, spatial), Vec::new()));
    }
    let (kh, kw) = (win.k[0], win.k[1]);
    let kk = cg.checked_mul(kh).and_then(|v| v.checked_mul(kw)).ok_or_else(|| Error::new(format!("{} (Conv): kernel size overflow", node.name)))?;
    let x_req = n.checked_mul(c).and_then(|v| v.checked_mul(h)).and_then(|v| v.checked_mul(w)).ok_or_else(|| Error::new(format!("{} (Conv): input size overflow", node.name)))?;
    let wt_req = m.checked_mul(kk).ok_or_else(|| Error::new(format!("{} (Conv): weight size overflow", node.name)))?;
    if x.data.len() < x_req || wt.data.len() < wt_req {
        bail!("{} (Conv): input or weight buffer shorter than shape", node.name);
    }
    if groups > 1 && cg <= 16 {
        return Ok(Tensor::new(out_shape(n, m, oh, ow, spatial), grouped_direct(x, wt, bias, &win, (n, c, h, w), (m, groups, oh, ow), out_len)));
    }
    let pp = oh.checked_mul(ow).ok_or_else(|| Error::new(format!("{} (Conv): output plane overflow", node.name)))?;
    let mut out = vec![0f32; out_len];
    let pointwise = kh == 1 && kw == 1 && win.s == [1, 1] && win.p == [0; 4];
    let col_len = if pointwise { 0 } else { checked_numel(&[kk, pp], &node.op)? };
    let mut col = vec![0f32; col_len];
    for b in 0..n {
        for g in 0..groups {
            let xg = &x.data[(b * c + g * cg) * h * w..(b * c + (g + 1) * cg) * h * w];
            let cols: &[f32] = if pointwise {
                xg
            } else {
                let dst = Shared(col.as_mut_ptr());
                crate::pool::run(cg, |ch| {
                    let dst = &dst;
                    for ki in 0..kh {
                        for kj in 0..kw {
                            let row = (ch * kh + ki) * kw + kj;
                            // Each task fills its own rows of the column matrix.
                            let out_row = unsafe { std::slice::from_raw_parts_mut(dst.0.add(row * pp), pp) };
                            for oy in 0..oh {
                                let iy = (oy * win.s[0] + ki * win.d[0]) as isize - win.p[0] as isize;
                                let line = &mut out_row[oy * ow..(oy + 1) * ow];
                                if iy < 0 || iy >= h as isize {
                                    line.fill(0.0);
                                    continue;
                                }
                                let src = &xg[(ch * h + iy as usize) * w..(ch * h + iy as usize + 1) * w];
                                for (ox, v) in line.iter_mut().enumerate() {
                                    let ix = (ox * win.s[1] + kj * win.d[1]) as isize - win.p[1] as isize;
                                    *v = if ix < 0 || ix >= w as isize { 0.0 } else { src[ix as usize] };
                                }
                            }
                        }
                    }
                });
                &col
            };
            let wg = &wt.data[g * mg * kk..(g + 1) * mg * kk];
            let og = &mut out[(b * m + g * mg) * pp..(b * m + (g + 1) * mg) * pp];
            gemm(mg, pp, kk, 1.0, wg, kk, false, cols, pp, false, 0.0, og, pp);
        }
    }
    if let Some(bias) = bias {
        for b in 0..n {
            for ch in 0..m {
                let v = bias.data[ch];
                for o in &mut out[(b * m + ch) * pp..(b * m + ch + 1) * pp] {
                    *o += v;
                }
            }
        }
    }
    Ok(Tensor::new(out_shape(n, m, oh, ow, spatial), out))
}

/// Depthwise and narrow grouped convolution computed straight from the input: one task per
/// output plane, each kernel tap added as a (strided) row update over the valid output span,
/// which the compiler vectorises for stride 1. No column matrix.
fn grouped_direct(x: &Tensor, wt: &Tensor, bias: Option<&Tensor>, win: &Window, (n, c, h, w): (usize, usize, usize, usize), (m, groups, oh, ow): (usize, usize, usize, usize), out_len: usize) -> Vec<f32> {
    let (cg, mg) = (c / groups, m / groups);
    let (kh, kw) = (win.k[0], win.k[1]);
    let (sy, sx, dy, dx, py, px) = (win.s[0], win.s[1], win.d[0], win.d[1], win.p[0] as isize, win.p[1] as isize);
    let pp = oh * ow;
    let mut out = vec![0f32; out_len];
    if out_len == 0 || mg == 0 || cg == 0 {
        return out;
    }
    // The valid output columns for tap kj: ix = ox*sx + kj*dx - px within 0..w.
    let cols: Vec<(usize, usize)> = (0..kw)
        .map(|kj| {
            let off = (kj * dx) as isize - px;
            let lo = if off >= 0 { 0 } else { ((-off) as usize).div_ceil(sx) };
            let hi = if (w as isize) - off <= 0 { 0 } else { (((w as isize - off) as usize).div_ceil(sx)).min(ow) };
            (lo, hi.max(lo))
        })
        .collect();
    let dst = Shared(out.as_mut_ptr());
    crate::pool::run(n * m, |task| {
        let dst = &dst;
        let (b, oc) = (task / m, task % m);
        let g = oc / mg;
        // Each task owns one output plane.
        let plane = unsafe { std::slice::from_raw_parts_mut(dst.0.add(task * pp), pp) };
        plane.fill(bias.map_or(0.0, |t| t.data[oc]));
        for ci in 0..cg {
            let src = &x.data[(b * c + g * cg + ci) * h * w..(b * c + g * cg + ci + 1) * h * w];
            let wk = &wt.data[(oc * cg + ci) * kh * kw..(oc * cg + ci + 1) * kh * kw];
            for oy in 0..oh {
                let line = &mut plane[oy * ow..(oy + 1) * ow];
                for ki in 0..kh {
                    let iy = (oy * sy + ki * dy) as isize - py;
                    if iy < 0 || iy >= h as isize {
                        continue;
                    }
                    let row = &src[iy as usize * w..(iy as usize + 1) * w];
                    for kj in 0..kw {
                        let wv = wk[ki * kw + kj];
                        let (lo, hi) = cols[kj];
                        if lo >= hi {
                            continue;
                        }
                        let first = (lo * sx + kj * dx) as isize - px;
                        if sx == 1 {
                            let s = &row[first as usize..first as usize + (hi - lo)];
                            for (o, v) in line[lo..hi].iter_mut().zip(s) {
                                *o += wv * v;
                            }
                        } else {
                            for (k, o) in line[lo..hi].iter_mut().enumerate() {
                                *o += wv * row[first as usize + k * sx];
                            }
                        }
                    }
                }
            }
        }
    });
    out
}

pub fn conv_transpose(node: &Node, x: &Tensor, wt: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let (n, c, h, w, spatial) = nchw(x, node)?;
    if wt.shape.len() != spatial + 2 {
        bail!("{} (ConvTranspose): weights {:?} do not match a {spatial}-D convolution", node.name, wt.shape);
    }
    let groups = node.int("group", 1).max(1) as usize;
    let mg = wt.shape[1];
    let m = mg.checked_mul(groups).ok_or_else(|| Error::new(format!("{} (ConvTranspose): output channel overflow", node.name)))?;
    let kernel = if spatial == 1 { [1, wt.shape[2]] } else { [wt.shape[2], wt.shape[3]] };
    if c == 0 || h == 0 || w == 0 || kernel[0] == 0 || kernel[1] == 0 {
        bail!("{} (ConvTranspose): invalid zero spatial, channel, or kernel dimension", node.name);
    }
    if !c.is_multiple_of(groups) || wt.shape[0] != c {
        bail!("{} (ConvTranspose): weights {:?} do not fit an input with {c} channels in {groups} groups", node.name, wt.shape);
    }
    let cg = c / groups;
    let mut win = window(node, kernel, spatial, [h, w], true);
    let extra = match node.ints("output_padding") {
        Some(v) if spatial == 1 && !v.is_empty() => [0, v[0].max(0) as usize],
        Some(v) if v.len() >= 2 => [v[0].max(0) as usize, v[1].max(0) as usize],
        _ => [0, 0],
    };
    let full = |a: usize, size: usize| win.s[a] * (size - 1) + extra[a] + (win.k[a] - 1) * win.d[a] + 1;
    let (mut oh, mut ow) = (full(0, h).saturating_sub(win.p[0] + win.p[2]), full(1, w).saturating_sub(win.p[1] + win.p[3]));
    if let Some(shape) = node.ints("output_shape") {
        if shape.len() < spatial {
            bail!("{} (ConvTranspose): output_shape {shape:?} is too short for {spatial}-D", node.name);
        }
        let want = if spatial == 1 {
            [1, shape[shape.len() - 1].max(0) as usize]
        } else {
            [shape[shape.len() - 2].max(0) as usize, shape[shape.len() - 1].max(0) as usize]
        };
        for a in 0..2 {
            let total = full(a, if a == 0 { h } else { w }).saturating_sub(want[a]);
            let upper = node.str("auto_pad") != Some("SAME_LOWER");
            win.p[a] = if upper { total / 2 } else { total - total / 2 };
            win.p[a + 2] = total - win.p[a];
        }
        oh = want[0];
        ow = want[1];
    } else if matches!(node.str("auto_pad"), Some("SAME_UPPER") | Some("SAME_LOWER")) {
        for a in 0..2 {
            let size = if a == 0 { h } else { w };
            let want = size * win.s[a];
            let total = full(a, size).saturating_sub(want);
            let upper = node.str("auto_pad") == Some("SAME_UPPER");
            win.p[a] = if upper { total / 2 } else { total - total / 2 };
            win.p[a + 2] = total - win.p[a];
        }
        oh = h * win.s[0];
        ow = w * win.s[1];
    }
    let out_len = checked_numel(&[n, m, oh, ow], &node.op)?;
    if let Some(b) = bias {
        if b.data.len() < m {
            bail!("{} (ConvTranspose): bias length {} is smaller than {m} output channels", node.name, b.data.len());
        }
    }
    if out_len == 0 {
        return Ok(Tensor::new(out_shape(n, m, oh, ow, spatial), Vec::new()));
    }
    let (kh, kw) = (win.k[0], win.k[1]);
    let kk = mg.checked_mul(kh).and_then(|v| v.checked_mul(kw)).ok_or_else(|| Error::new(format!("{} (ConvTranspose): kernel size overflow", node.name)))?;
    let hw = h.checked_mul(w).ok_or_else(|| Error::new(format!("{} (ConvTranspose): input plane overflow", node.name)))?;
    let x_req = n.checked_mul(c).and_then(|v| v.checked_mul(hw)).ok_or_else(|| Error::new(format!("{} (ConvTranspose): input size overflow", node.name)))?;
    let wt_req = c.checked_mul(kk).ok_or_else(|| Error::new(format!("{} (ConvTranspose): weight size overflow", node.name)))?;
    if x.data.len() < x_req || wt.data.len() < wt_req {
        bail!("{} (ConvTranspose): input or weight buffer shorter than shape", node.name);
    }
    let col_len = checked_numel(&[kk, hw], &node.op)?;
    let mut out = vec![0f32; out_len];
    let mut col = vec![0f32; col_len];
    for b in 0..n {
        for g in 0..groups {
            let xg = &x.data[(b * c + g * cg) * hw..(b * c + (g + 1) * cg) * hw];
            let wg = &wt.data[g * cg * kk..(g + 1) * cg * kk];
            // col (kk × hw) = wgᵀ (kk × cg) · xg (cg × hw)
            gemm(kk, hw, cg, 1.0, wg, kk, true, xg, hw, false, 0.0, &mut col, hw);
            let dst = Shared(out.as_mut_ptr());
            let col = &col;
            crate::pool::run(mg, |mo| {
                let dst = &dst;
                let ch = b * m + g * mg + mo;
                // Each task adds into its own output channel.
                let plane = unsafe { std::slice::from_raw_parts_mut(dst.0.add(ch * oh * ow), oh * ow) };
                for ki in 0..kh {
                    for kj in 0..kw {
                        let row = &col[((mo * kh + ki) * kw + kj) * hw..((mo * kh + ki) * kw + kj + 1) * hw];
                        for iy in 0..h {
                            let oy = (iy * win.s[0] + ki * win.d[0]) as isize - win.p[0] as isize;
                            if oy < 0 || oy >= oh as isize {
                                continue;
                            }
                            for ix in 0..w {
                                let ox = (ix * win.s[1] + kj * win.d[1]) as isize - win.p[1] as isize;
                                if ox >= 0 && ox < ow as isize {
                                    plane[oy as usize * ow + ox as usize] += row[iy * w + ix];
                                }
                            }
                        }
                    }
                }
            });
        }
    }
    if let Some(bias) = bias {
        for b in 0..n {
            for ch in 0..m {
                let v = bias.data[ch];
                for o in &mut out[(b * m + ch) * oh * ow..(b * m + ch + 1) * oh * ow] {
                    *o += v;
                }
            }
        }
    }
    Ok(Tensor::new(out_shape(n, m, oh, ow, spatial), out))
}

pub fn pool(node: &Node, x: &Tensor, max: bool) -> Result<Tensor> {
    Ok(pool_with_indices(node, x, max)?.0)
}

pub fn pool_with_indices(node: &Node, x: &Tensor, max: bool) -> Result<(Tensor, Tensor)> {
    let (n, c, h, w, spatial) = nchw(x, node)?;
    let ks = node.ints("kernel_shape").ok_or_else(|| Error::new(format!("{} ({}) has no kernel_shape", node.name, node.op)))?;
    if ks.len() < spatial {
        bail!("{} ({}): kernel_shape {ks:?} is too short for {spatial}-D", node.name, node.op);
    }
    let kernel = if spatial == 1 {
        [1, ks[0].max(0) as usize]
    } else {
        [ks[0].max(0) as usize, ks[1].max(0) as usize]
    };
    if kernel[0] == 0 || kernel[1] == 0 || h == 0 || w == 0 {
        bail!("{} ({}): invalid zero spatial or kernel dimension", node.name, node.op);
    }
    let win = window(node, kernel, spatial, [h, w], false);
    let ceil = node.int("ceil_mode", 0) == 1;
    let col_major = node.int("storage_order", 0) == 1;
    let span = |a: usize, size: usize| -> usize {
        let room = (size + win.p[a] + win.p[a + 2]) as isize - (win.d[a] * (win.k[a] - 1) + 1) as isize;
        if room < 0 {
            return 1;
        }
        let room = room as usize;
        let mut o = if ceil { room.div_ceil(win.s[a]) + 1 } else { room / win.s[a] + 1 };
        // A last window must start inside the input or its left padding.
        if ceil && (o - 1) * win.s[a] >= size + win.p[a] {
            o -= 1;
        }
        o
    };
    let (oh, ow) = (span(0, h), span(1, w));
    let out_len = checked_numel(&[n, c, oh, ow], &node.op)?;
    let x_req = n.checked_mul(c).and_then(|v| v.checked_mul(h)).and_then(|v| v.checked_mul(w)).ok_or_else(|| Error::new(format!("{} ({}): input size overflow", node.name, node.op)))?;
    if x.data.len() < x_req {
        bail!("{} ({}): input buffer shorter than shape", node.name, node.op);
    }
    let include_pad = node.int("count_include_pad", 0) == 1;
    if out_len == 0 {
        let s = out_shape(n, c, oh, ow, spatial);
        return Ok((Tensor::new(s.clone(), Vec::new()), Tensor::new(s, Vec::new())));
    }
    let mut out = vec![0f32; out_len];
    let mut indices = vec![0f32; out_len];
    let dst = Shared(out.as_mut_ptr());
    let dst_idx = Shared(indices.as_mut_ptr());
    crate::pool::run(n * c, |plane| {
        let dst = &dst;
        let dst_idx = &dst_idx;
        let base_in = plane * h * w;
        let src = &x.data[base_in..base_in + h * w];
        let o = unsafe { std::slice::from_raw_parts_mut(dst.0.add(plane * oh * ow), oh * ow) };
        let oi = unsafe { std::slice::from_raw_parts_mut(dst_idx.0.add(plane * oh * ow), oh * ow) };
        for oy in 0..oh {
            for ox in 0..ow {
                let (mut best, mut best_idx, mut sum, mut count, mut padded) = (f32::NEG_INFINITY, 0usize, 0f32, 0usize, 0usize);
                for ki in 0..win.k[0] {
                    let iy = (oy * win.s[0] + ki * win.d[0]) as isize - win.p[0] as isize;
                    for kj in 0..win.k[1] {
                        let ix = (ox * win.s[1] + kj * win.d[1]) as isize - win.p[1] as isize;
                        if iy >= -(win.p[0] as isize) && iy < (h + win.p[2]) as isize && ix >= -(win.p[1] as isize) && ix < (w + win.p[3]) as isize {
                            padded += 1;
                        }
                        if iy < 0 || ix < 0 || iy >= h as isize || ix >= w as isize {
                            continue;
                        }
                        let (iuy, iux) = (iy as usize, ix as usize);
                        let v = src[iuy * w + iux];
                        if count == 0 || v > best {
                            best = v;
                            best_idx = if col_major { base_in + iux * h + iuy } else { base_in + iuy * w + iux };
                        }
                        sum += v;
                        count += 1;
                    }
                }
                o[oy * ow + ox] = if max { best } else { sum / (if include_pad { padded } else { count }).max(1) as f32 };
                oi[oy * ow + ox] = best_idx as f32;
            }
        }
    });
    let sh = out_shape(n, c, oh, ow, spatial);
    Ok((Tensor::new(sh.clone(), out), Tensor::new(sh, indices)))
}

pub fn global_pool(x: &Tensor, max: bool) -> Tensor {
    let (n, c) = (x.shape[0], x.shape.get(1).copied().unwrap_or(1));
    let per = x.data.len() / (n * c).max(1);
    let data = x.data.chunks(per.max(1)).map(|p| if max { p.iter().cloned().fold(f32::NEG_INFINITY, f32::max) } else { p.iter().sum::<f32>() / per as f32 }).collect();
    let mut shape = vec![n, c];
    shape.extend(std::iter::repeat_n(1, x.shape.len().saturating_sub(2)));
    Tensor::new(shape, data)
}

// ---------------------------------------------------------------------------------------------
// Normalisation

pub fn batch_norm(x: &Tensor, scale: &Tensor, bias: &Tensor, mean: &Tensor, var: &Tensor, eps: f32) -> Tensor {
    let c = x.shape.get(1).copied().unwrap_or(1);
    let per = x.data.len() / (x.shape[0] * c).max(1);
    let mut out = x.data.clone();
    for (i, chunk) in out.chunks_mut(per.max(1)).enumerate() {
        let ch = i % c;
        let k = scale.data[ch] / (var.data[ch] + eps).sqrt();
        let b = bias.data[ch] - mean.data[ch] * k;
        for v in chunk {
            *v = *v * k + b;
        }
    }
    Tensor::new(x.shape.clone(), out)
}

pub fn instance_norm(x: &Tensor, scale: &Tensor, bias: &Tensor, eps: f32) -> Tensor {
    let c = x.shape.get(1).copied().unwrap_or(1);
    let per = x.data.len() / (x.shape[0] * c).max(1);
    let mut out = x.data.clone();
    for (i, chunk) in out.chunks_mut(per.max(1)).enumerate() {
        let ch = i % c;
        let mean = chunk.iter().sum::<f32>() / per as f32;
        let var = chunk.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / per as f32;
        let k = scale.data[ch] / (var + eps).sqrt();
        for v in chunk {
            *v = (*v - mean) * k + bias.data[ch];
        }
    }
    Tensor::new(x.shape.clone(), out)
}

pub fn layer_norm(x: &Tensor, scale: Option<&Tensor>, bias: Option<&Tensor>, ax: usize, eps: f32) -> Tensor {
    let per = numel(&x.shape[ax..]).max(1);
    let mut out = x.data.clone();
    let spread = |t: Option<&Tensor>, d: f32| -> Vec<f32> { (0..per).map(|j| t.map_or(d, |t| t.data[j % t.data.len()])).collect() };
    let (sc, bi) = (spread(scale, 1.0), spread(bias, 0.0));
    let rows = out.len() / per;
    let block = rows.div_ceil(crate::pool::size().max(1) * 4).max(1);
    let dst = Shared(out.as_mut_ptr());
    let total = out.len();
    crate::pool::run(rows.div_ceil(block), |t| {
        let dst = &dst;
        let (r0, r1) = (t * block, ((t + 1) * block).min(rows));
        // Each task owns rows r0..r1.
        let part = unsafe { std::slice::from_raw_parts_mut(dst.0.add(r0 * per), ((r1 - r0) * per).min(total - r0 * per)) };
        for chunk in part.chunks_mut(per) {
            let mean = chunk.iter().sum::<f32>() / per as f32;
            let var = chunk.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / per as f32;
            let inv = 1.0 / (var + eps).sqrt();
            for ((v, s), b) in chunk.iter_mut().zip(&sc).zip(&bi) {
                *v = (*v - mean) * inv * s + b;
            }
        }
    });
    Tensor::new(x.shape.clone(), out)
}

pub fn softmax(x: &Tensor, ax: usize, log: bool) -> Tensor {
    let inner = numel(&x.shape[ax + 1..]);
    let dim = x.shape[ax];
    let outer = numel(&x.shape[..ax]);
    let mut out = x.data.clone();
    for o in 0..outer {
        for i in 0..inner {
            let at = |k: usize| (o * dim + k) * inner + i;
            let top = (0..dim).map(|k| out[at(k)]).fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = (0..dim).map(|k| (out[at(k)] - top).exp()).sum();
            for k in 0..dim {
                let v = out[at(k)] - top;
                out[at(k)] = if log { v - sum.ln() } else { v.exp() / sum };
            }
        }
    }
    Tensor::new(x.shape.clone(), out)
}

// ---------------------------------------------------------------------------------------------
// Products

pub fn gemm_op(node: &Node, a: &Tensor, b: &Tensor, c: Option<&Tensor>) -> Result<Tensor> {
    if a.shape.len() != 2 || b.shape.len() != 2 {
        bail!("{} (Gemm): wants 2-D inputs, got {:?} and {:?}", node.name, a.shape, b.shape);
    }
    let ta = node.int("transA", 0) == 1;
    let tb = node.int("transB", 0) == 1;
    let alpha = node.float("alpha", 1.0);
    let beta = node.float("beta", 1.0);
    let (m, k) = if ta { (a.shape[1], a.shape[0]) } else { (a.shape[0], a.shape[1]) };
    let (kb, n) = if tb { (b.shape[1], b.shape[0]) } else { (b.shape[0], b.shape[1]) };
    if k != kb {
        bail!("{} (Gemm): {:?} and {:?} do not multiply", node.name, a.shape, b.shape);
    }
    checked_numel(&[m, n], "Gemm")?;
    let mut out = match c {
        Some(c) if beta != 0.0 => {
            if broadcast_shape(&[&c.shape, &[m, n]])? != vec![m, n] {
                bail!("{} (Gemm): bias {:?} does not broadcast to [{m}, {n}]", node.name, c.shape);
            }
            expand_to(c, &[m, n]).data
        }
        _ => vec![0f32; m * n],
    };
    gemm(m, n, k, alpha, &a.data, a.shape[1], ta, &b.data, b.shape[1], tb, if c.is_some() { beta } else { 0.0 }, &mut out, n);
    Ok(Tensor::new(vec![m, n], out))
}

pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.shape.is_empty() || b.shape.is_empty() {
        bail!("MatMul: scalar inputs {:?} and {:?} are not supported", a.shape, b.shape);
    }
    let mut sa = a.shape.clone();
    let mut sb = b.shape.clone();
    let (pa, pb) = (sa.len() == 1, sb.len() == 1);
    if pa {
        sa.insert(0, 1);
    }
    if pb {
        sb.push(1);
    }
    let (m, k) = (sa[sa.len() - 2], sa[sa.len() - 1]);
    let (kb, n) = (sb[sb.len() - 2], sb[sb.len() - 1]);
    if k != kb {
        bail!("MatMul: {:?} and {:?} do not multiply", a.shape, b.shape);
    }
    let batch = broadcast_shape(&[&sa[..sa.len() - 2], &sb[..sb.len() - 2]])?;
    let count = numel(&batch);
    if sb.len() == 2 && count > 1 && sa.len() > 2 {
        // A shared right matrix: all of A's rows in one product.
        let mut out = vec![0f32; count * m * n];
        gemm(count * m, n, k, 1.0, &a.data, k, false, &b.data, n, false, 0.0, &mut out, n);
        let mut shape = batch;
        shape.push(m);
        if !pb {
            shape.push(n);
        }
        return Ok(Tensor::new(shape, out));
    }
    let ea = broadcast_strides(&sa[..sa.len() - 2], &batch);
    let eb = broadcast_strides(&sb[..sb.len() - 2], &batch);
    let mut offsets = Vec::with_capacity(count);
    odometer(&batch, [&ea, &eb], |[i, j]| offsets.push((i, j)));
    if batch.is_empty() {
        offsets = vec![(0, 0)];
    }
    let mut out = vec![0f32; count.max(1) * m * n];
    for (bi, (i, j)) in offsets.into_iter().enumerate() {
        gemm(m, n, k, 1.0, &a.data[i * m * k..(i + 1) * m * k], k, false, &b.data[j * k * n..(j + 1) * k * n], n, false, 0.0, &mut out[bi * m * n..(bi + 1) * m * n], n);
    }
    let mut shape = batch;
    if !pa {
        shape.push(m);
    }
    if !pb {
        shape.push(n);
    }
    Ok(Tensor::new(shape, out))
}

// ---------------------------------------------------------------------------------------------
// Moving data

pub fn concat(parts: &[&Tensor], ax: usize) -> Result<Tensor> {
    let first = parts[0];
    if ax >= first.shape.len() {
        bail!("Concat: axis {ax} out of range for rank {}", first.shape.len());
    }
    let mut sum_ax: usize = 0;
    for p in parts {
        if p.shape.len() != first.shape.len() {
            bail!("Concat: inputs have different ranks");
        }
        for (d, (&a, &b)) in first.shape.iter().zip(&p.shape).enumerate() {
            if d != ax && a != b {
                bail!("Concat: input shapes {:?} and {:?} differ on axis {d}", first.shape, p.shape);
            }
        }
        sum_ax = sum_ax.checked_add(p.shape[ax]).ok_or_else(|| Error::new("Concat: output dimension overflow"))?;
    }
    let outer = numel(&first.shape[..ax]);
    let mut shape = first.shape.clone();
    shape[ax] = sum_ax;
    let total = checked_numel(&shape, "Concat")?;
    let mut data = Vec::with_capacity(total);
    for o in 0..outer {
        for p in parts {
            let run = numel(&p.shape[ax..]);
            let start = o.checked_mul(run).ok_or_else(|| Error::new("Concat: index overflow"))?;
            let end = start.checked_add(run).ok_or_else(|| Error::new("Concat: index overflow"))?;
            let slice = p.data.get(start..end).ok_or_else(|| Error::new("Concat: tensor data shorter than shape"))?;
            data.extend_from_slice(slice);
        }
    }
    Ok(Tensor::new(shape, data))
}

pub fn reshape(x: &Tensor, spec: &[i64], allow_zero: bool) -> Result<Tensor> {
    let mut shape: Vec<i64> = spec.iter().enumerate().map(|(i, &d)| if d == 0 && !allow_zero { x.shape.get(i).map_or(0, |&v| v as i64) } else { d }).collect();
    let known: i64 = shape
        .iter()
        .filter(|&&d| d != -1)
        .try_fold(1i64, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::new(format!("Reshape: shape {spec:?} overflows")))?;
    if let Some(slot) = shape.iter().position(|&d| d == -1) {
        shape[slot] = if known == 0 { 0 } else { x.data.len() as i64 / known };
    }
    if shape.iter().any(|&d| d < 0) {
        bail!("Reshape: {:?} cannot become {:?}", x.shape, spec);
    }
    let shape: Vec<usize> = shape.into_iter().map(|d| d as usize).collect();
    if checked_numel(&shape, "Reshape")? != x.data.len() {
        bail!("Reshape: {:?} cannot become {:?}", x.shape, spec);
    }
    Ok(Tensor::new(shape, x.data.clone()))
}

pub fn slice(x: &Tensor, starts: &[i64], ends: &[i64], axes: Option<Vec<i64>>, steps: Option<Vec<i64>>) -> Result<Tensor> {
    let rank = x.shape.len();
    let axes: Vec<usize> = match axes {
        Some(a) => a.iter().map(|&a| axis(a, rank)).collect::<Result<_>>()?,
        None => (0..starts.len()).collect(),
    };
    let mut begin = vec![0isize; rank];
    let mut step = vec![1isize; rank];
    let mut out = x.shape.clone();
    for (i, &ax) in axes.iter().enumerate() {
        let dim = x.shape[ax] as i64;
        let st = steps.as_ref().and_then(|s| s.get(i)).copied().unwrap_or(1);
        if st == 0 {
            bail!("Slice: a step of 0");
        }
        let fix = |v: i64| if v < 0 { v + dim } else { v };
        let (s, e) = (fix(starts[i].max(-i64::MAX)), fix(ends[i].max(-i64::MAX)));
        let (s, e) = if st > 0 { (s.clamp(0, dim), e.clamp(0, dim)) } else { (s.clamp(0, dim - 1), e.clamp(-1, dim - 1)) };
        let up = |a: i64, b: i64| (a + b - 1) / b;
        let len = if st > 0 { up((e - s).max(0), st) } else { up((s - e).max(0), -st) };
        begin[ax] = s as isize;
        step[ax] = st as isize;
        out[ax] = len as usize;
    }
    let own = strides(&x.shape);
    let base: isize = (0..rank).map(|d| begin[d] * own[d] as isize).sum();
    let st: Vec<isize> = (0..rank).map(|d| step[d] * own[d] as isize).collect();
    if numel(&out) == 0 {
        return Ok(Tensor::new(out, Vec::new()));
    }
    Ok(gather_view(x, &out, base as usize, &st))
}

pub fn gather(x: &Tensor, idx: &Tensor, ax: usize) -> Result<Tensor> {
    let dim = x.shape[ax];
    let outer = numel(&x.shape[..ax]);
    let inner = numel(&x.shape[ax + 1..]);
    let mut shape: Vec<usize> = x.shape[..ax].to_vec();
    shape.extend_from_slice(&idx.shape);
    shape.extend_from_slice(&x.shape[ax + 1..]);
    let mut data = Vec::with_capacity(numel(&shape));
    for o in 0..outer {
        for &i in &idx.data {
            let mut i = i as i64;
            if i < 0 {
                i += dim as i64;
            }
            if i < 0 || i as usize >= dim {
                bail!("Gather: index {i} is outside 0..{dim}");
            }
            let at = (o * dim + i as usize) * inner;
            data.extend_from_slice(&x.data[at..at + inner]);
        }
    }
    Ok(Tensor::new(shape, data))
}

/// TF `GatherV2` with `batch_dims = b`: the first b axes of `x` and `idx` pair up, and each pair
/// gathers along `ax` (≥ b) on its own.
pub fn gather_batched(x: &Tensor, idx: &Tensor, ax: usize, b: usize) -> Result<Tensor> {
    if b > ax || b > idx.shape.len() || x.shape[..b] != idx.shape[..b] {
        bail!("Gather: batch_dims {b} with shapes {:?} and {:?} (axis {ax})", x.shape, idx.shape);
    }
    let batches = numel(&x.shape[..b]);
    let xs: Vec<usize> = x.shape[b..].to_vec();
    let is: Vec<usize> = idx.shape[b..].to_vec();
    let (xn, inn) = (numel(&xs), numel(&is));
    let mut data = Vec::new();
    let mut part_shape = Vec::new();
    for k in 0..batches {
        let xp = Tensor::new(xs.clone(), x.data[k * xn..(k + 1) * xn].to_vec());
        let ip = Tensor::new(is.clone(), idx.data[k * inn..(k + 1) * inn].to_vec());
        let g = gather(&xp, &ip, ax - b)?;
        part_shape = g.shape;
        data.extend_from_slice(&g.data);
        checked_numel(&[data.len()], "Gather")?;
    }
    let mut shape = x.shape[..b].to_vec();
    shape.extend(part_shape);
    Ok(Tensor::new(shape, data))
}

pub fn pad(x: &Tensor, pads: &[i64], mode: &str, value: f32) -> Result<Tensor> {
    let rank = x.shape.len();
    if pads.len() != 2 * rank {
        bail!("Pad: {} pads for a tensor of rank {rank}", pads.len());
    }
    let out: Vec<usize> = (0..rank).map(|d| (x.shape[d] as i64).saturating_add(pads[d]).saturating_add(pads[d + rank]).max(0) as usize).collect();
    checked_numel(&out, "Pad")?;
    let own = strides(&x.shape);
    let total = numel(&out);
    let mut data = Vec::with_capacity(total);
    let mut idx = vec![0usize; rank];
    for _ in 0..total {
        let mut off = 0usize;
        let mut inside = true;
        for d in 0..rank {
            let n = x.shape[d] as i64;
            let mut s = idx[d] as i64 - pads[d];
            if s < 0 || s >= n {
                match mode {
                    "edge" => s = s.clamp(0, n - 1),
                    "reflect" if n > 1 => {
                        let period = 2 * (n - 1);
                        s = s.rem_euclid(period);
                        if s >= n {
                            s = period - s;
                        }
                    }
                    "reflect" => s = 0,
                    // TF MirrorPad SYMMETRIC: the edge value repeats (… b a | a b c | c b …).
                    "symmetric" => {
                        let period = 2 * n;
                        s = s.rem_euclid(period.max(1));
                        if s >= n {
                            s = period - 1 - s;
                        }
                    }
                    // ONNX opset 19 wrap mode: periodic wrap-around.
                    "wrap" => {
                        s = s.rem_euclid(n.max(1));
                    }
                    _ => inside = false,
                }
            }
            if !inside {
                break;
            }
            off += s as usize * own[d];
        }
        data.push(if inside { x.data[off] } else { value });
        for d in (0..rank).rev() {
            idx[d] += 1;
            if idx[d] < out[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Ok(Tensor::new(out, data))
}

pub fn resize(node: &Node, x: &Tensor, scales: Option<Vec<f32>>, sizes: Option<Vec<i64>>, roi: Option<Vec<f32>>, upsample: bool) -> Result<Tensor> {
    let rank = x.shape.len();
    // Opset 18: scales / sizes may cover only the listed axes.
    let axes: Vec<usize> = match node.ints("axes") {
        Some(a) => a.into_iter().map(|v| axis(v, rank)).collect::<Result<_>>()?,
        None => (0..rank).collect(),
    };
    let spread = |v: Vec<f32>, fill: f32| -> Vec<f32> {
        if v.len() == rank {
            return v;
        }
        let mut full = vec![fill; rank];
        for (i, &a) in axes.iter().enumerate() {
            if let Some(&x) = v.get(i) {
                full[a] = x;
            }
        }
        full
    };
    let (out, scale): (Vec<usize>, Vec<f32>) = match (sizes.filter(|s| !s.is_empty()), scales.filter(|s| !s.is_empty())) {
        (Some(s), _) => {
            let mut want = spread(s.iter().map(|&v| v as f32).collect(), f32::NAN);
            for d in 0..rank {
                if want[d].is_nan() {
                    want[d] = x.shape[d] as f32;
                }
            }
            // keep_aspect_ratio_policy: one scale for all the listed axes.
            let policy = node.str("keep_aspect_ratio_policy").unwrap_or("stretch");
            if policy != "stretch" {
                let ratios = axes.iter().map(|&d| want[d] / x.shape[d] as f32);
                let r = if policy == "not_larger" { ratios.fold(f32::INFINITY, f32::min) } else { ratios.fold(0f32, f32::max) };
                for &d in &axes {
                    want[d] = (x.shape[d] as f32 * r).round();
                }
                let out: Vec<usize> = want.iter().map(|&v| v as usize).collect();
                let scale = (0..rank).map(|d| if axes.contains(&d) { r } else { 1.0 }).collect();
                (out, scale)
            } else {
                let out: Vec<usize> = want.iter().map(|&v| v as usize).collect();
                let scale = (0..rank).map(|d| out[d] as f32 / x.shape[d] as f32).collect();
                (out, scale)
            }
        }
        (None, Some(s)) => {
            let s = spread(s, 1.0);
            ((0..rank).map(|d| (x.shape[d] as f32 * s[d]).floor() as usize).collect(), s)
        }
        _ => bail!("{} ({}) has neither scales nor sizes", node.name, node.op),
    };
    let total = checked_numel(&out, &node.op)?;
    if rank == 0 || rank > 8 || total == 0 || x.shape.contains(&0) {
        bail!("{} ({}): cannot resize a tensor of rank {rank} ({:?} -> {:?})", node.name, node.op, x.shape, out);
    }
    if scale.iter().any(|&s| !s.is_finite() || s <= 0.0) {
        bail!("{} ({}): invalid resize scale {:?}", node.name, node.op, scale);
    }
    let mode = node.str("mode").unwrap_or("nearest");
    let linear = mode.contains("linear");
    let cubic = mode == "cubic";
    if !linear && !cubic && mode != "nearest" {
        bail!("{} ({}): mode {mode} is not supported", node.name, node.op);
    }
    let antialias = node.int("antialias", 0) == 1 && mode != "nearest";
    let transform = node.str("coordinate_transformation_mode").unwrap_or(if upsample { "asymmetric" } else { "half_pixel" });
    // tf_crop_and_resize: the region of interest per axis, as fractions [starts…, ends…].
    let crop: Option<Vec<(f32, f32)>> = if transform == "tf_crop_and_resize" {
        let r = roi.ok_or_else(|| Error::new(format!("{} ({}): tf_crop_and_resize needs a region of interest", node.name, node.op)))?;
        let full: Vec<(f32, f32)> = if r.len() == 2 * rank {
            (0..rank).map(|d| (r[d], r[rank + d])).collect()
        } else if r.len() == 2 * axes.len() {
            let mut f = vec![(0.0, 1.0); rank];
            for (i, &a) in axes.iter().enumerate() {
                f[a] = (r[i], r[axes.len() + i]);
            }
            f
        } else {
            bail!("{} ({}): the region of interest has {} values for {rank} axes", node.name, node.op, r.len());
        };
        Some(full)
    } else {
        None
    };
    let extrapolation = node.float("extrapolation_value", 0.0);
    let nearest_mode = node.str("nearest_mode").unwrap_or(if upsample { "floor" } else { "round_prefer_floor" });
    let a = node.float("cubic_coeff_a", -0.75);
    let exclude = node.int("exclude_outside", 0) == 1;
    // For each axis and output index: the input indices read and their weights.
    let taps: Vec<Vec<Vec<(usize, f32)>>> = (0..rank)
        .map(|d| {
            let (n_in, n_out, s) = (x.shape[d], out[d], scale[d]);
            (0..n_out)
                .map(|o| {
                    if n_in == n_out && (s - 1.0).abs() < 1e-12 && crop.is_none() {
                        return vec![(o, 1.0)];
                    }
                    let of = o as f32;
                    if let Some(c) = &crop {
                        let (a0, a1) = c[d];
                        let span = (n_in - 1) as f32;
                        let src = if n_out > 1 { a0 * span + of * (a1 - a0) * span / (n_out - 1) as f32 } else { 0.5 * (a0 + a1) * span };
                        if src < 0.0 || src > span {
                            return vec![(usize::MAX, 1.0)];
                        }
                        return taps_at(src, n_in, linear, cubic, a, exclude, nearest_mode);
                    }
                    let src = match transform {
                        "align_corners" => if n_out > 1 { of * (n_in - 1) as f32 / (n_out - 1) as f32 } else { 0.0 },
                        "asymmetric" => of / s,
                        "pytorch_half_pixel" => if n_out > 1 { (of + 0.5) / s - 0.5 } else { 0.0 },
                        "tf_half_pixel_for_nn" => (of + 0.5) / s,
                        "half_pixel_symmetric" => {
                            // In double precision: an f32 offset of 0.5000003 tips exact .5 ties
                            // the other way than onnxruntime in nearest mode.
                            let (s, of) = (s as f64, of as f64);
                            let adj = n_out as f64 / (s * n_in as f64);
                            let centre = n_in as f64 / 2.0;
                            (centre * (1.0 - adj) + (of + 0.5) / s - 0.5) as f32
                        }
                        _ => (of + 0.5) / s - 0.5,
                    };
                    if antialias && s < 1.0 {
                        // The filter widened by 1/scale, weights renormalised (onnxruntime's antialiased resize).
                        let support = if cubic { 2.0 } else { 1.0 } / s;
                        let lo = (src - support).floor() as isize + 1;
                        let hi = (src + support).ceil() as isize;
                        let mut list = Vec::new();
                        let mut total = 0f32;
                        for i in lo..hi.max(lo) {
                            let t = (i as f32 - src).abs() * s;
                            let w = if cubic {
                                if t < 1.0 { ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0 } else if t < 2.0 { ((a * t - 5.0 * a) * t + 8.0 * a) * t - 4.0 * a } else { 0.0 }
                            } else {
                                (1.0 - t).max(0.0)
                            };
                            let inside = i >= 0 && i < n_in as isize;
                            if w == 0.0 || (exclude && !inside) {
                                continue;
                            }
                            // Taps past the edge read the edge pixel (onnxruntime), unless excluded.
                            total += w;
                            list.push((i.clamp(0, n_in as isize - 1) as usize, w));
                        }
                        if total != 0.0 {
                            list.iter_mut().for_each(|p| p.1 /= total);
                        }
                        if list.is_empty() {
                            list.push(((src.round().max(0.0) as usize).min(n_in - 1), 1.0));
                        }
                        return list;
                    }
                    if linear {
                        let src = src.clamp(0.0, (n_in - 1) as f32);
                        let lo = src.floor() as usize;
                        let hi = (lo + 1).min(n_in - 1);
                        let t = src - lo as f32;
                        if hi == lo { vec![(lo, 1.0)] } else { vec![(lo, 1.0 - t), (hi, t)] }
                    } else if cubic {
                        let base = src.floor();
                        let t = src - base;
                        let w = [
                            ((a * (t + 1.0) - 5.0 * a) * (t + 1.0) + 8.0 * a) * (t + 1.0) - 4.0 * a,
                            ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0,
                            ((a + 2.0) * (1.0 - t) - (a + 3.0)) * (1.0 - t) * (1.0 - t) + 1.0,
                            ((a * (2.0 - t) - 5.0 * a) * (2.0 - t) + 8.0 * a) * (2.0 - t) - 4.0 * a,
                        ];
                        let mut list: Vec<(usize, f32)> = Vec::new();
                        let mut total = 0f32;
                        for (k, &wk) in w.iter().enumerate() {
                            let i = base as isize - 1 + k as isize;
                            let inside = i >= 0 && i < n_in as isize;
                            if exclude && !inside {
                                continue;
                            }
                            total += wk;
                            list.push((i.clamp(0, n_in as isize - 1) as usize, wk));
                        }
                        if exclude && total != 0.0 {
                            list.iter_mut().for_each(|p| p.1 /= total);
                        }
                        list
                    } else {
                        let i = match nearest_mode {
                            "floor" => src.floor(),
                            "ceil" => src.ceil(),
                            "round_prefer_ceil" => (src + 0.5).floor(),
                            _ => if src.fract() == 0.5 { src.floor() } else { src.round() },
                        };
                        let i = (i.max(0.0) as usize).min(n_in - 1);
                        vec![(i, 1.0)]
                    }
                })
                .collect()
        })
        .collect();
    let own = strides(&x.shape);
    let moving: Vec<usize> = (0..rank).filter(|&d| taps[d].iter().any(|t| t.len() > 1)).collect();
    let nm = moving.len();
    let last = out[rank - 1];
    let rows = total / last;
    let mut data = vec![0f32; total];
    // Rows of the last axis, in blocks spread over the cores; no allocation per element.
    let block = rows.div_ceil(crate::pool::size().max(1) * 4).max(1);
    let dst = Shared(data.as_mut_ptr());
    crate::pool::run(rows.div_ceil(block), |task| {
        let dst = &dst;
        let (r0, r1) = (task * block, ((task + 1) * block).min(rows));
        // Each task owns rows r0..r1.
        let part = unsafe { std::slice::from_raw_parts_mut(dst.0.add(r0 * last), (r1 - r0) * last) };
        let mut idx = [0usize; 8];
        for (k, row) in (r0..r1).enumerate() {
            let mut r = row;
            for d in (0..rank - 1).rev() {
                idx[d] = r % out[d];
                r /= out[d];
            }
            for xo in 0..last {
                idx[rank - 1] = xo;
                let mut base = 0usize;
                let mut lists: [&[(usize, f32)]; 8] = [&[]; 8];
                let mut outside = false;
                for d in 0..rank {
                    let t = &taps[d][idx[d]];
                    if t[0].0 == usize::MAX {
                        outside = true;
                    } else if !moving.contains(&d) {
                        base += t[0].0 * own[d];
                    }
                }
                if outside {
                    part[k * last + xo] = extrapolation;
                    continue;
                }
                for (j, &d) in moving.iter().enumerate() {
                    lists[j] = &taps[d][idx[d]];
                }
                let v = if nm == 0 {
                    x.data[base]
                } else {
                    let mut pick = [0usize; 8];
                    let mut acc = 0f32;
                    'outer: loop {
                        let mut off = base;
                        let mut wgt = 1f32;
                        for j in 0..nm {
                            let (i, w) = lists[j][pick[j]];
                            off += i * own[moving[j]];
                            wgt *= w;
                        }
                        if wgt != 0.0 {
                            acc += wgt * x.data[off];
                        }
                        for j in (0..nm).rev() {
                            pick[j] += 1;
                            if pick[j] < lists[j].len() {
                                continue 'outer;
                            }
                            pick[j] = 0;
                        }
                        break;
                    }
                    acc
                };
                part[k * last + xo] = v;
            }
        }
    });
    Ok(Tensor::new(out, data))
}

/// Resize taps at a source coordinate (used by tf_crop_and_resize, where the coordinate is
/// already inside the input).
fn taps_at(src: f32, n_in: usize, linear: bool, cubic: bool, a: f32, exclude: bool, nearest_mode: &str) -> Vec<(usize, f32)> {
    if linear {
        let lo = src.floor() as usize;
        let hi = (lo + 1).min(n_in - 1);
        let t = src - lo as f32;
        return if hi == lo { vec![(lo, 1.0)] } else { vec![(lo, 1.0 - t), (hi, t)] };
    }
    if cubic {
        let base = src.floor();
        let t = src - base;
        let w = [
            ((a * (t + 1.0) - 5.0 * a) * (t + 1.0) + 8.0 * a) * (t + 1.0) - 4.0 * a,
            ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0,
            ((a + 2.0) * (1.0 - t) - (a + 3.0)) * (1.0 - t) * (1.0 - t) + 1.0,
            ((a * (2.0 - t) - 5.0 * a) * (2.0 - t) + 8.0 * a) * (2.0 - t) - 4.0 * a,
        ];
        let mut list = Vec::new();
        let mut total = 0f32;
        for (k, &wk) in w.iter().enumerate() {
            let i = base as isize - 1 + k as isize;
            let inside = i >= 0 && i < n_in as isize;
            if exclude && !inside {
                continue;
            }
            total += wk;
            list.push((i.clamp(0, n_in as isize - 1) as usize, wk));
        }
        if exclude && total != 0.0 {
            list.iter_mut().for_each(|p| p.1 /= total);
        }
        return list;
    }
    let i = match nearest_mode {
        "floor" => src.floor(),
        "ceil" => src.ceil(),
        "round_prefer_ceil" => (src + 0.5).floor(),
        _ => if src.fract() == 0.5 { src.floor() } else { src.round() },
    };
    vec![((i.max(0.0) as usize).min(n_in - 1), 1.0)]
}

#[derive(Clone, Copy)]
pub enum Reduce {
    Mean,
    Sum,
    Max,
    Min,
    Prod,
    SumSquare,
    L2,
}

pub fn reduce(x: &Tensor, axes: &[usize], keep: bool, how: Reduce) -> Tensor {
    let rank = x.shape.len();
    let kept: Vec<usize> = (0..rank).map(|d| if axes.contains(&d) { 1 } else { x.shape[d] }).collect();
    let n_out = numel(&kept);
    let (init, count) = match how {
        Reduce::Max => (f32::NEG_INFINITY, 0),
        Reduce::Min => (f32::INFINITY, 0),
        Reduce::Prod => (1.0, 0),
        _ => (0.0, 0),
    };
    let _ = count;
    let mut acc = vec![init; n_out];
    let out_strides = broadcast_strides(&kept, &x.shape);
    let mut i = 0;
    odometer(&x.shape, [&out_strides], |[o]| {
        let v = x.data[i];
        i += 1;
        let a = &mut acc[o];
        match how {
            Reduce::Max => *a = a.max(v),
            Reduce::Min => *a = a.min(v),
            Reduce::Prod => *a *= v,
            Reduce::SumSquare | Reduce::L2 => *a += v * v,
            _ => *a += v,
        }
    });
    let per = (x.data.len() / n_out.max(1)).max(1) as f32;
    if matches!(how, Reduce::Mean) {
        acc.iter_mut().for_each(|a| *a /= per);
    }
    if matches!(how, Reduce::L2) {
        acc.iter_mut().for_each(|a| *a = a.sqrt());
    }
    let shape = if keep { kept } else { (0..rank).filter(|d| !axes.contains(d)).map(|d| x.shape[d]).collect() };
    Tensor::new(shape, acc)
}

pub fn argmax(x: &Tensor, ax: usize, keep: bool, last: bool, min: bool) -> Tensor {
    let dim = x.shape[ax];
    let inner = numel(&x.shape[ax + 1..]);
    let outer = numel(&x.shape[..ax]);
    let mut data = Vec::with_capacity(outer * inner);
    for o in 0..outer {
        for i in 0..inner {
            let mut best = 0usize;
            for k in 1..dim {
                let (v, b) = (x.data[(o * dim + k) * inner + i], x.data[(o * dim + best) * inner + i]);
                let better = if min { v < b || (last && v == b) } else { v > b || (last && v == b) };
                if better {
                    best = k;
                }
            }
            data.push(best as f32);
        }
    }
    let mut shape = x.shape.clone();
    if keep {
        shape[ax] = 1;
    } else {
        shape.remove(ax);
    }
    Tensor::new(shape, data)
}

pub fn where_op(cond: &Tensor, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let out = broadcast_shape(&[&cond.shape, &a.shape, &b.shape])?;
    let (sc, sa, sb) = (broadcast_strides(&cond.shape, &out), broadcast_strides(&a.shape, &out), broadcast_strides(&b.shape, &out));
    let mut data = Vec::with_capacity(numel(&out));
    odometer(&out, [&sc, &sa, &sb], |[c, i, j]| data.push(if cond.data[c] != 0.0 { a.data[i] } else { b.data[j] }));
    Ok(Tensor::new(out, data))
}

pub fn expand(x: &Tensor, shape: &[usize]) -> Result<Tensor> {
    let out = broadcast_shape(&[&x.shape, shape])?;
    checked_numel(&out, "Expand")?;
    Ok(expand_to(x, &out))
}

pub fn tile(x: &Tensor, repeats: &[i64]) -> Result<Tensor> {
    let out: Vec<usize> = x.shape.iter().zip(repeats).map(|(d, r)| d.saturating_mul((*r).max(0) as usize)).collect();
    let own = strides(&x.shape);
    let total = checked_numel(&out, "Tile")?;
    let mut data = Vec::with_capacity(total);
    let mut idx = vec![0usize; out.len()];
    for _ in 0..total {
        let off: usize = (0..out.len()).map(|d| (idx[d] % x.shape[d]) * own[d]).sum();
        data.push(x.data[off]);
        for d in (0..out.len()).rev() {
            idx[d] += 1;
            if idx[d] < out[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Ok(Tensor::new(out, data))
}

pub fn split(x: &Tensor, ax: usize, sizes: &[usize]) -> Result<Vec<Tensor>> {
    if sizes.iter().sum::<usize>() != x.shape[ax] {
        bail!("Split: parts {:?} do not add up to {}", sizes, x.shape[ax]);
    }
    let mut start = 0i64;
    sizes
        .iter()
        .map(|&s| {
            let t = slice(x, &[start], &[start + s as i64], Some(vec![ax as i64]), None);
            start += s as i64;
            t
        })
        .collect()
}

pub fn depth_to_space(x: &Tensor, block: usize, crd: bool) -> Result<Tensor> {
    let [n, c, h, w] = x.shape[..] else { bail!("DepthToSpace needs a 4-D input") };
    let cb = c / (block * block);
    let (shape6, perm) = if crd { (vec![n, cb, block, block, h, w], [0, 1, 4, 2, 5, 3]) } else { (vec![n, block, block, cb, h, w], [0, 3, 4, 1, 5, 2]) };
    let t = transpose(&Tensor::new(shape6, x.data.clone()), &perm);
    Ok(Tensor::new(vec![n, cb, h * block, w * block], t.data))
}

pub fn space_to_depth(x: &Tensor, block: usize) -> Result<Tensor> {
    space_to_depth_mode(x, block, false)
}

pub fn space_to_depth_mode(x: &Tensor, block: usize, crd: bool) -> Result<Tensor> {
    let [n, c, h, w] = x.shape[..] else { bail!("SpaceToDepth needs a 4-D input") };
    if block == 0 || !h.is_multiple_of(block) || !w.is_multiple_of(block) {
        bail!("SpaceToDepth: {h}×{w} is not divisible by blocksize {block}");
    }
    let perm = if crd { [0, 1, 3, 5, 2, 4] } else { [0, 3, 5, 1, 2, 4] };
    let t = transpose(&Tensor::new(vec![n, c, h / block, block, w / block, block], x.data.clone()), &perm);
    Ok(Tensor::new(vec![n, c * block * block, h / block, w / block], t.data))
}

// ---------------------------------------------------------------------------------------------
// Element-wise

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

pub fn unary(node: &Node, x: &Tensor) -> Option<Tensor> {
    let alpha = |d: f32| node.float("alpha", d);
    let f: Box<dyn Fn(f32) -> f32 + Sync> = match node.op.as_str() {
        "Relu" => Box::new(|v: f32| v.max(0.0)),
        "LeakyRelu" => {
            let a = alpha(0.01);
            Box::new(move |v| if v >= 0.0 { v } else { a * v })
        }
        "Sigmoid" => Box::new(sigmoid),
        "Tanh" => Box::new(f32::tanh),
        "Elu" => {
            let a = alpha(1.0);
            Box::new(move |v| if v >= 0.0 { v } else { a * (v.exp() - 1.0) })
        }
        "Celu" => {
            let a = alpha(1.0);
            Box::new(move |v| v.max(0.0) + (a * ((v / a).exp() - 1.0)).min(0.0))
        }
        "Selu" => {
            let (a, g) = (alpha(1.673_263_2), node.float("gamma", 1.050_701));
            Box::new(move |v| g * if v > 0.0 { v } else { a * (v.exp() - 1.0) })
        }
        "Gelu" => {
            if node.str("approximate") == Some("tanh") {
                Box::new(|v: f32| 0.5 * v * (1.0 + (0.797_884_6 * (v + 0.044_715 * v * v * v)).tanh()))
            } else {
                Box::new(|v: f32| 0.5 * v * (1.0 + crate::ops::erf(v / std::f32::consts::SQRT_2)))
            }
        }
        "HardSigmoid" => {
            let (a, b) = (alpha(0.2), node.float("beta", 0.5));
            Box::new(move |v| (a * v + b).clamp(0.0, 1.0))
        }
        "HardSwish" => Box::new(|v: f32| v * (v / 6.0 + 0.5).clamp(0.0, 1.0)),
        "Mish" => Box::new(|v: f32| v * softplus(v).tanh()),
        "Softplus" => Box::new(softplus),
        "Softsign" => Box::new(|v: f32| v / (1.0 + v.abs())),
        "Sqrt" => Box::new(f32::sqrt),
        "Exp" => Box::new(f32::exp),
        "Expm1" => Box::new(f32::exp_m1),
        "Log" => Box::new(f32::ln),
        "Log1p" => Box::new(f32::ln_1p),
        "Neg" => Box::new(|v: f32| -v),
        "Abs" => Box::new(f32::abs),
        "Erf" => Box::new(crate::ops::erf),
        "Reciprocal" => Box::new(|v: f32| 1.0 / v),
        "Floor" => Box::new(f32::floor),
        "Ceil" => Box::new(f32::ceil),
        "Round" => Box::new(|v: f32| {
            let r = v.round();
            if (v - v.trunc()).abs() == 0.5 { 2.0 * (v / 2.0).round() } else { r }
        }),
        "Sin" => Box::new(f32::sin),
        "Cos" => Box::new(f32::cos),
        "Sign" => Box::new(|v: f32| if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 }),
        "Not" => Box::new(|v: f32| if v == 0.0 { 1.0 } else { 0.0 }),
        "IsNaN" => Box::new(|v: f32| if v.is_nan() { 1.0 } else { 0.0 }),
        "ThresholdedRelu" => {
            let a = alpha(1.0);
            Box::new(move |v| if v > a { v } else { 0.0 })
        }
        _ => return None,
    };
    if x.items.is_some() || numel(&x.shape) != x.data.len() {
        return None;
    }
    Some(Tensor::new(x.shape.clone(), par_fill(x.data.len(), |s, o| o.iter_mut().zip(&x.data[s..]).for_each(|(o, v)| *o = f(*v)))))
}

pub fn binary_fn(op: &str) -> Option<fn(f32, f32) -> f32> {
    Some(match op {
        "Add" | "Sum" => |a, b| a + b,
        "Sub" => |a, b| a - b,
        "Mul" => |a, b| a * b,
        "Div" => |a, b| a / b,
        "Pow" => |a: f32, b: f32| if b == 2.0 { a * a } else { a.powf(b) },
        "Max" => f32::max,
        "Min" => f32::min,
        "PRelu" => |a, s| if a < 0.0 { a * s } else { a },
        "Equal" => |a, b| (a == b) as u8 as f32,
        "Less" => |a, b| (a < b) as u8 as f32,
        "LessOrEqual" => |a, b| (a <= b) as u8 as f32,
        "Greater" => |a, b| (a > b) as u8 as f32,
        "GreaterOrEqual" => |a, b| (a >= b) as u8 as f32,
        "And" => |a, b| (a != 0.0 && b != 0.0) as u8 as f32,
        "Or" => |a, b| (a != 0.0 || b != 0.0) as u8 as f32,
        "Xor" => |a, b| ((a != 0.0) != (b != 0.0)) as u8 as f32,
        "Mod" => |a: f32, b: f32| a - b * (a / b).floor(),
        _ => return None,
    })
}

/// Map a `dtypes` string ("float32", "int8", …) to its ONNX TensorProto DataType code.
pub fn dtype_code(name: &str) -> Option<i64> {
    Some(match name {
        "float32" | "float" | "F32" => 1,
        "uint8" | "U8" => 2,
        "int8" | "I8" => 3,
        "uint16" | "U16" => 4,
        "int16" | "I16" => 5,
        "int32" | "I32" => 6,
        "int64" | "I64" => 7,
        "string" => 8,
        "bool" | "BOOL" => 9,
        "float16" | "F16" => 10,
        "float64" | "double" | "F64" => 11,
        "uint32" | "U32" => 12,
        "uint64" | "U64" => 13,
        "bfloat16" | "BF16" => 16,
        "float8e4m3fn" | "f8e4m3fn" | "F8_E4M3" => 17,
        "float8e4m3fnuz" | "f8e4m3fnuz" => 18,
        "float8e5m2" | "f8e5m2" | "F8_E5M2" => 19,
        "float8e5m2fnuz" | "f8e5m2fnuz" => 20,
        "uint4" => 21,
        "int4" => 22,
        "float4e2m1" => 23,
        "uint2" => 25,
        "int2" => 26,
        _ => return None,
    })
}

/// Round-to-nearest-even conversion to IEEE 754 float16 and back to f32.
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 | ((mant >> 13) as u16) } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1u32 << shift) - 1);
        let mut q = m >> shift;
        if rem > half || (rem == half && (q & 1) == 1) {
            q += 1;
        }
        return sign | (q as u16);
    }
    let rem = mant & 0x1FFF;
    let mut out = (sign as u32) | ((e as u32) << 10) | (mant >> 13);
    if rem > 0x1000 || (rem == 0x1000 && (out & 1) == 1) {
        out += 1;
    }
    out as u16
}

/// Convert IEEE 754 float16 bits to f32.
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127i32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | ((e as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

/// Round-to-nearest-even conversion to bfloat16 bits.
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// The ONNX element types that hold whole numbers (plus opset 19–28 float/int types).
pub fn cast(x: &Tensor, to: i64) -> Tensor {
    cast_with(x, to, true, "up")
}

pub fn cast_with(x: &Tensor, to: i64, saturate: bool, round_mode: &str) -> Tensor {
    let quant_f8_e4m3 = |v: f32| -> f32 {
        if v.is_nan() {
            return f32::NAN;
        }
        let max_val = 448.0f32;
        if v.abs() > max_val {
            return if saturate { v.signum() * max_val } else { f32::NAN };
        }
        // Representable E4M3FN values have bias 7, 3 mantissa bits.
        if v == 0.0 {
            return v;
        }
        let s = v.signum();
        let a = v.abs();
        let e = a.log2().floor() as i32;
        if e < -6 {
            let step = 2.0f32.powi(-9);
            let q = (a / step).round_ties_even().min(7.0);
            s * q * step
        } else {
            let step = 2.0f32.powi(e - 3);
            let q = (a / step).round_ties_even();
            (s * q * step).clamp(-max_val, max_val)
        }
    };
    let quant_f8_e5m2 = |v: f32| -> f32 {
        if v.is_nan() || v.is_infinite() {
            return if v.is_infinite() && saturate { v.signum() * 57344.0 } else { v };
        }
        let max_val = 57344.0f32;
        if v.abs() > max_val {
            return if saturate { v.signum() * max_val } else { v.signum() * f32::INFINITY };
        }
        if v == 0.0 {
            return v;
        }
        let s = v.signum();
        let a = v.abs();
        let e = a.log2().floor() as i32;
        if e < -14 {
            let step = 2.0f32.powi(-16);
            let q = (a / step).round_ties_even().min(3.0);
            s * q * step
        } else {
            let step = 2.0f32.powi(e - 2);
            let q = (a / step).round_ties_even();
            (s * q * step).clamp(-max_val, max_val)
        }
    };
    let round_float = |v: f32| -> f32 {
        match round_mode {
            "down" => v.floor(),
            "nearest" => v.round_ties_even(),
            _ => v,
        }
    };
    let data: Vec<f32> = x
        .data
        .iter()
        .map(|&v| match to {
            9 => (v != 0.0) as u8 as f32,
            2 => (v.trunc() as i64 as u8) as f32,
            3 => (v.trunc() as i64 as i8) as f32,
            4 => (v.trunc() as i64 as u16) as f32,
            5 => (v.trunc() as i64 as i16) as f32,
            6 => (v.trunc() as i64 as i32) as f32,
            7 => (v.trunc() as i64) as f32,
            12 => (v.trunc() as i64 as u32) as f32,
            13 => (v.trunc().max(0.0) as u64) as f32,
            10 => f16_bits_to_f32(f32_to_f16_bits(v)),
            16 => f32::from_bits((f32_to_bf16_bits(v) as u32) << 16),
            17 | 18 => quant_f8_e4m3(v),
            19 | 20 => quant_f8_e5m2(v),
            21 => v.trunc().clamp(0.0, 15.0),
            22 => v.trunc().clamp(-8.0, 7.0),
            25 => v.trunc().clamp(0.0, 3.0),
            26 => v.trunc().clamp(-2.0, 1.0),
            23 => {
                // FLOAT4E2M1: 16 discrete values {±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}
                const TABLE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
                let a = v.abs().min(6.0);
                let mut best = 0.0f32;
                let mut best_d = f32::INFINITY;
                for &c in &TABLE {
                    let d = (a - c).abs();
                    if d < best_d {
                        best_d = d;
                        best = c;
                    }
                }
                v.signum() * best
            }
            _ => round_float(v),
        })
        .collect();
    Tensor::new(x.shape.clone(), data)
}
