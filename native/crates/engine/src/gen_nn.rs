//! Channel-major (C × H × W) picture tensors and the layers GANs and flows use: convolutions
//! (plain, transposed, per-sample modulated), batch / activation norms, `upfirdn2d` resampling,
//! squeeze / unsqueeze, and small dense matrix helpers (LU products, inverses, log-determinants).

use crate::linear::Linear;

/// A C × H × W map, channel-major (PyTorch's layout for one sample).
#[derive(Debug, Clone, PartialEq)]
pub struct Chw {
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
}

impl Chw {
    pub fn zeros(c: usize, h: usize, w: usize) -> Chw {
        Chw { c, h, w, data: vec![0.0; c * h * w] }
    }
    pub fn new(c: usize, h: usize, w: usize, data: Vec<f32>) -> Chw {
        debug_assert_eq!(data.len(), c * h * w);
        Chw { c, h, w, data }
    }
    pub fn plane(&self, ch: usize) -> &[f32] {
        &self.data[ch * self.h * self.w..(ch + 1) * self.h * self.w]
    }
    /// The first `n` channels and the rest.
    pub fn split(&self, n: usize) -> (Chw, Chw) {
        let hw = self.h * self.w;
        (Chw::new(n, self.h, self.w, self.data[..n * hw].to_vec()), Chw::new(self.c - n, self.h, self.w, self.data[n * hw..].to_vec()))
    }
    pub fn cat(&self, o: &Chw) -> Chw {
        let mut d = self.data.clone();
        d.extend_from_slice(&o.data);
        Chw::new(self.c + o.c, self.h, self.w, d)
    }
    /// Per-channel `x · a[c] + b[c]`.
    pub fn affine(&mut self, a: &[f32], b: &[f32]) {
        let hw = self.h * self.w;
        for c in 0..self.c {
            for v in &mut self.data[c * hw..(c + 1) * hw] {
                *v = *v * a[c] + b[c];
            }
        }
    }
}

/// A convolution's weights (`out × in × k × k`, or `in × out × k × k` when transposed).
#[derive(Debug, Clone)]
pub struct Conv {
    pub cin: usize,
    pub cout: usize,
    pub k: usize,
    pub stride: usize,
    pub pad: usize,
    pub transposed: bool,
    pub w: Vec<f32>,
    pub b: Option<Vec<f32>>,
}

impl Conv {
    pub fn forward(&self, x: &Chw) -> Chw {
        if self.transposed {
            conv_transpose2d(x, &self.w, self.cout, self.k, self.stride, self.pad, self.b.as_deref())
        } else {
            conv2d(x, &self.w, self.cout, self.k, self.stride, [self.pad; 4], self.b.as_deref())
        }
    }
    pub fn params(&self) -> usize {
        self.w.len() + self.b.as_ref().map_or(0, Vec::len)
    }
}

/// A 2-D convolution (cross-correlation as in PyTorch): weights `cout × cin × k × k`, padding
/// top, left, bottom, right.
pub fn conv2d(x: &Chw, w: &[f32], cout: usize, k: usize, stride: usize, pad: [usize; 4], b: Option<&[f32]>) -> Chw {
    let cin = x.c;
    let [pt, pl, pb, pr] = pad;
    let oh = (x.h + pt + pb - k) / stride + 1;
    let ow = (x.w + pl + pr - k) / stride + 1;
    let kk = cin * k * k;
    let n = oh * ow;
    let mut col = vec![0f32; n * kk];
    for oy in 0..oh {
        for ox in 0..ow {
            let row = &mut col[(oy * ow + ox) * kk..][..kk];
            for ci in 0..cin {
                let plane = &x.data[ci * x.h * x.w..];
                for ky in 0..k {
                    let iy = (oy * stride + ky) as isize - pt as isize;
                    if iy < 0 || iy >= x.h as isize {
                        continue;
                    }
                    for kx in 0..k {
                        let ix = (ox * stride + kx) as isize - pl as isize;
                        if ix >= 0 && ix < x.w as isize {
                            row[(ci * k + ky) * k + kx] = plane[iy as usize * x.w + ix as usize];
                        }
                    }
                }
            }
        }
    }
    let lin = Linear::from_f32(cout, kk, w.to_vec());
    let y = lin.forward(&col, n);
    let mut out = Chw::zeros(cout, oh, ow);
    for p in 0..n {
        for co in 0..cout {
            out.data[co * n + p] = y[p * cout + co] + b.map_or(0.0, |b| b[co]);
        }
    }
    out
}

/// A transposed convolution: weights `cin × cout × k × k`, output size `(h−1)·s − 2p + k`.
pub fn conv_transpose2d(x: &Chw, w: &[f32], cout: usize, k: usize, stride: usize, pad: usize, b: Option<&[f32]>) -> Chw {
    let cin = x.c;
    let hw = x.h * x.w;
    // cols[p, co·k·k] = Σ_ci x[ci, p] · w[ci, co, ky, kx]
    let ck = cout * k * k;
    let mut wt = vec![0f32; ck * cin];
    for ci in 0..cin {
        for j in 0..ck {
            wt[j * cin + ci] = w[ci * ck + j];
        }
    }
    let mut xt = vec![0f32; hw * cin];
    for ci in 0..cin {
        for p in 0..hw {
            xt[p * cin + ci] = x.data[ci * hw + p];
        }
    }
    let cols = Linear::from_f32(ck, cin, wt).forward(&xt, hw);
    let full_h = (x.h - 1) * stride + k;
    let full_w = (x.w - 1) * stride + k;
    let oh = full_h - 2 * pad;
    let ow = full_w - 2 * pad;
    let mut out = Chw::zeros(cout, oh, ow);
    for iy in 0..x.h {
        for ix in 0..x.w {
            let col = &cols[(iy * x.w + ix) * ck..][..ck];
            for co in 0..cout {
                for ky in 0..k {
                    let oy = (iy * stride + ky) as isize - pad as isize;
                    if oy < 0 || oy >= oh as isize {
                        continue;
                    }
                    for kx in 0..k {
                        let ox = (ix * stride + kx) as isize - pad as isize;
                        if ox >= 0 && ox < ow as isize {
                            out.data[(co * oh + oy as usize) * ow + ox as usize] += col[(co * k + ky) * k + kx];
                        }
                    }
                }
            }
        }
    }
    if let Some(b) = b {
        let n = oh * ow;
        for co in 0..cout {
            for v in &mut out.data[co * n..(co + 1) * n] {
                *v += b[co];
            }
        }
    }
    out
}

/// `upfirdn2d`: upsample by zero insertion, pad (negative crops), filter with the flipped
/// kernel `kh × kw`, downsample (StyleGAN2's resampling, as in its native PyTorch path).
#[allow(clippy::too_many_arguments)]
pub fn upfirdn2d(x: &Chw, kernel: &[f32], kh: usize, kw: usize, up: usize, down: usize, pad: [isize; 4]) -> Chw {
    let [px0, px1, py0, py1] = pad;
    let uh = (x.h * up) as isize;
    let uw = (x.w * up) as isize;
    let ph = uh + py0 + py1;
    let pw = uw + px0 + px1;
    let fh = (ph - kh as isize + 1).max(0) as usize;
    let fw = (pw - kw as isize + 1).max(0) as usize;
    let oh = (ph - kh as isize + down as isize) as usize / down;
    let ow = (pw - kw as isize + down as isize) as usize / down;
    let mut out = Chw::zeros(x.c, oh, ow);
    // padded(y, x) = upsampled(y − py0, x − px0) (zero outside); out(y, x) = Σ padded(y+i, x+j)·flip(k)(i, j)
    let at = |c: usize, y: isize, xx: isize| -> f32 {
        let (uy, ux) = (y - py0, xx - px0);
        if uy < 0 || ux < 0 || uy >= uh || ux >= uw || uy % up as isize != 0 || ux % up as isize != 0 {
            0.0
        } else {
            x.data[(c * x.h + (uy / up as isize) as usize) * x.w + (ux / up as isize) as usize]
        }
    };
    for c in 0..x.c {
        for oy in 0..oh {
            let fy = oy * down;
            if fy >= fh {
                continue;
            }
            for ox in 0..ow {
                let fx = ox * down;
                if fx >= fw {
                    continue;
                }
                let mut s = 0.0;
                for i in 0..kh {
                    for j in 0..kw {
                        let kv = kernel[(kh - 1 - i) * kw + (kw - 1 - j)];
                        if kv != 0.0 {
                            s += at(c, (fy + i) as isize, (fx + j) as isize) * kv;
                        }
                    }
                }
                out.data[(c * oh + oy) * ow + ox] = s;
            }
        }
    }
    out
}

/// The separable 2-D kernel StyleGAN builds from a 1-D one (`make_kernel`), normalised to sum 1.
pub fn make_kernel(k: &[f32]) -> Vec<f32> {
    let n = k.len();
    let mut out = vec![0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = k[i] * k[j];
        }
    }
    let s: f32 = out.iter().sum();
    out.iter_mut().for_each(|v| *v /= s);
    out
}

pub fn leaky(v: f32, slope: f32) -> f32 {
    if v >= 0.0 {
        v
    } else {
        v * slope
    }
}

pub fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// `y = W x + b` for one vector (W is `out × in`).
pub fn matvec(w: &[f32], b: Option<&[f32]>, x: &[f32], out: usize) -> Vec<f32> {
    let inp = x.len();
    (0..out).map(|o| w[o * inp..(o + 1) * inp].iter().zip(x).map(|(a, b)| a * b).sum::<f32>() + b.map_or(0.0, |b| b[o])).collect()
}

/// Glow's squeeze: C×H×W → 4C × H/2 × W/2 with channel `c·4 + dy·2 + dx`.
pub fn squeeze(x: &Chw) -> Chw {
    let (h2, w2) = (x.h / 2, x.w / 2);
    let mut o = Chw::zeros(x.c * 4, h2, w2);
    for c in 0..x.c {
        for y in 0..x.h {
            for xx in 0..x.w {
                let oc = c * 4 + (y % 2) * 2 + xx % 2;
                o.data[(oc * h2 + y / 2) * w2 + xx / 2] = x.data[(c * x.h + y) * x.w + xx];
            }
        }
    }
    o
}

pub fn unsqueeze(x: &Chw) -> Chw {
    let (h, w) = (x.h * 2, x.w * 2);
    let c = x.c / 4;
    let mut o = Chw::zeros(c, h, w);
    for cc in 0..c {
        for y in 0..h {
            for xx in 0..w {
                let ic = cc * 4 + (y % 2) * 2 + xx % 2;
                o.data[(cc * h + y) * w + xx] = x.data[(ic * x.h + y / 2) * x.w + xx / 2];
            }
        }
    }
    o
}

/// A 1×1 convolution with a `c × c` matrix.
pub fn conv1x1(x: &Chw, m: &[f64]) -> Chw {
    let hw = x.h * x.w;
    let c = x.c;
    let mut o = Chw::zeros(c, x.h, x.w);
    for co in 0..c {
        for ci in 0..c {
            let a = m[co * c + ci] as f32;
            if a == 0.0 {
                continue;
            }
            let src = &x.data[ci * hw..(ci + 1) * hw];
            let dst = &mut o.data[co * hw..(co + 1) * hw];
            for (d, s) in dst.iter_mut().zip(src) {
                *d += a * s;
            }
        }
    }
    o
}

pub fn matmul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut o = vec![0f64; n * n];
    for i in 0..n {
        for k in 0..n {
            let v = a[i * n + k];
            for j in 0..n {
                o[i * n + j] += v * b[k * n + j];
            }
        }
    }
    o
}

/// Inverse and log|det| of an `n × n` matrix (Gauss–Jordan with partial pivoting, f64).
pub fn inverse(a: &[f64], n: usize) -> (Vec<f64>, f64) {
    let mut m = a.to_vec();
    let mut inv = vec![0f64; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }
    let mut logdet = 0.0;
    for col in 0..n {
        let piv = (col..n).max_by(|&x, &y| m[x * n + col].abs().total_cmp(&m[y * n + col].abs())).unwrap_or(col);
        if piv != col {
            for j in 0..n {
                m.swap(col * n + j, piv * n + j);
                inv.swap(col * n + j, piv * n + j);
            }
        }
        let p = m[col * n + col];
        logdet += p.abs().ln();
        for j in 0..n {
            m[col * n + j] /= p;
            inv[col * n + j] /= p;
        }
        for r in 0..n {
            if r != col {
                let f = m[r * n + col];
                if f != 0.0 {
                    for j in 0..n {
                        m[r * n + j] -= f * m[col * n + j];
                        inv[r * n + j] -= f * inv[col * n + j];
                    }
                }
            }
        }
    }
    (inv, logdet)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squeeze_round_trip() {
        let x = Chw::new(2, 4, 4, (0..32).map(|v| v as f32).collect());
        assert_eq!(unsqueeze(&squeeze(&x)), x);
    }

    #[test]
    fn inverse_is_inverse() {
        let a = [2.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 4.0];
        let (inv, ld) = inverse(&a, 3);
        let p = matmul(&a, &inv, 3);
        for i in 0..3 {
            for j in 0..3 {
                assert!((p[i * 3 + j] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12);
            }
        }
        assert!((ld - 18f64.ln()).abs() < 1e-12);
    }
}
