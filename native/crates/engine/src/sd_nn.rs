//! The image-shaped pieces latent diffusion is built from: feature maps kept pixel-major
//! (`h·w × channels`, so 1×1 convolutions, linear projections and attention read them as
//! token rows with no copies), 3×3 convolutions as a column matrix times the stored weights
//! (built a band of rows at a time to bound memory), group norm, SiLU, nearest 2× upsampling.

use modeldive_core::{bail, Result, Source};

use crate::linear::Linear;

/// A feature map: `h × w` pixels, `c` channels each, pixel-major.
#[derive(Clone, Debug)]
pub struct Map {
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
}

impl Map {
    pub fn new(c: usize, h: usize, w: usize) -> Map {
        Map { c, h, w, data: vec![0.0; c * h * w] }
    }

    /// From channel-major (NCHW, one picture) values.
    pub fn from_planar(c: usize, h: usize, w: usize, v: &[f32]) -> Map {
        let mut m = Map::new(c, h, w);
        for ch in 0..c {
            for p in 0..h * w {
                m.data[p * c + ch] = v[ch * h * w + p];
            }
        }
        m
    }

    pub fn to_planar(&self) -> Vec<f32> {
        let (c, n) = (self.c, self.h * self.w);
        let mut v = vec![0f32; c * n];
        for p in 0..n {
            for ch in 0..c {
                v[ch * n + p] = self.data[p * c + ch];
            }
        }
        v
    }

    pub fn pixels(&self) -> usize {
        self.h * self.w
    }

    /// Channels of `self` then of `other`, pixel by pixel.
    pub fn concat(&self, other: &Map) -> Map {
        let c = self.c + other.c;
        let mut m = Map::new(c, self.h, self.w);
        for p in 0..self.pixels() {
            m.data[p * c..p * c + self.c].copy_from_slice(&self.data[p * self.c..(p + 1) * self.c]);
            m.data[p * c + self.c..(p + 1) * c].copy_from_slice(&other.data[p * other.c..(p + 1) * other.c]);
        }
        m
    }

    pub fn upsample2(&self) -> Map {
        let (c, h, w) = (self.c, self.h, self.w);
        let mut m = Map::new(c, h * 2, w * 2);
        for y in 0..h * 2 {
            for x in 0..w * 2 {
                let s = ((y / 2) * w + x / 2) * c;
                let d = (y * w * 2 + x) * c;
                m.data[d..d + c].copy_from_slice(&self.data[s..s + c]);
            }
        }
        m
    }

    pub fn add(&mut self, other: &Map) {
        for (a, b) in self.data.iter_mut().zip(&other.data) {
            *a += b;
        }
    }
}

pub fn silu(v: &mut [f32]) {
    for x in v {
        *x /= 1.0 + (-*x).exp();
    }
}

/// A 2-D convolution kept as its stored matrix (`out × in·k·k`, weight order).
pub struct Conv {
    pub w: Linear,
    pub cin: usize,
    pub cout: usize,
    pub k: usize,
    pub stride: usize,
    /// Padding: top, left, bottom, right.
    pub pad: [usize; 4],
}

impl Conv {
    pub fn load(s: &dyn Source, name: &str, stride: usize, pad: [usize; 4]) -> Result<Conv> {
        if stride == 0 {
            bail!("{name}: convolution stride must be at least 1");
        }
        let info = s.info(&format!("{name}.weight"))?;
        let shape: Vec<usize> = info.shape.iter().map(|&d| d as usize).collect();
        let (cout, cin, k) = match shape.as_slice() {
            [o, i, k, k2] if k == k2 && *k > 0 => (*o, *i, *k),
            [o, i] => (*o, *i, 1),
            _ => bail!("{name}: a {shape:?} weight is not a square convolution"),
        };
        let w = Linear::load(s, &format!("{name}.weight"), Some(&format!("{name}.bias")))?;
        Ok(Conv { w, cin, cout, k, stride, pad })
    }

    /// The same-size 3×3 (padding 1) or 1×1 convolution most layers use.
    pub fn same(s: &dyn Source, name: &str) -> Result<Conv> {
        let info = s.info(&format!("{name}.weight"))?;
        let k = info.shape.get(2).copied().unwrap_or(1) as usize;
        Conv::load(s, name, 1, [k / 2; 4])
    }

    pub fn bytes(&self) -> usize {
        self.w.bytes()
    }

    pub fn forward(&self, x: &Map) -> Result<Map> {
        if x.c != self.cin {
            bail!("A convolution expecting {} channels got {}", self.cin, x.c);
        }
        let (k, s) = (self.k, self.stride);
        if s == 0 || k == 0 {
            bail!("Invalid convolution kernel ({k}) or stride ({s})");
        }
        let [pt, pl, pb, pr] = self.pad;
        if x.h + pt + pb < k || x.w + pl + pr < k {
            bail!("The picture is smaller than the convolution");
        }
        let oh = (x.h + pt + pb - k) / s + 1;
        let ow = (x.w + pl + pr - k) / s + 1;
        if k == 1 && s == 1 && self.pad == [0; 4] {
            return Ok(Map { c: self.cout, h: oh, w: ow, data: self.w.forward(&x.data, x.pixels()) });
        }
        let kk = self.cin * k * k;
        let mut out = Map::new(self.cout, oh, ow);
        // Bands of output rows, so the column matrix stays near 64 MB.
        let band = ((16usize << 20) / (kk * ow).max(1)).clamp(1, oh);
        let mut col = vec![0f32; band * ow * kk];
        let mut y0 = 0;
        while y0 < oh {
            crate::stop::check()?;
            let rows = band.min(oh - y0);
            let n = rows * ow;
            let dst = Shared(col.as_mut_ptr());
            let cin = self.cin;
            crate::pool::run(rows, |r| {
                let dst = &dst;
                let oy = y0 + r;
                for ox in 0..ow {
                    // Each task writes its own rows of the column matrix.
                    let row = unsafe { std::slice::from_raw_parts_mut(dst.0.add((r * ow + ox) * kk), kk) };
                    for ki in 0..k {
                        let iy = (oy * s + ki) as isize - pt as isize;
                        for kj in 0..k {
                            let ix = (ox * s + kj) as isize - pl as isize;
                            let tap = ki * k + kj;
                            if iy < 0 || iy >= x.h as isize || ix < 0 || ix >= x.w as isize {
                                for ci in 0..cin {
                                    row[ci * k * k + tap] = 0.0;
                                }
                            } else {
                                let src = &x.data[(iy as usize * x.w + ix as usize) * cin..][..cin];
                                for (ci, v) in src.iter().enumerate() {
                                    row[ci * k * k + tap] = *v;
                                }
                            }
                        }
                    }
                }
            });
            let y = self.w.forward(&col[..n * kk], n);
            out.data[y0 * ow * self.cout..(y0 * ow + n) * self.cout].copy_from_slice(&y);
            y0 += rows;
        }
        Ok(out)
    }
}

struct Shared(*mut f32);
unsafe impl Sync for Shared {}
struct SharedF64(*mut (f64, f64));
unsafe impl Sync for SharedF64 {}

/// Group norm over a pixel-major map, with its affine weights.
pub struct GroupNorm {
    pub groups: usize,
    pub eps: f32,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl GroupNorm {
    pub fn load(s: &dyn Source, name: &str, groups: usize, eps: f32) -> Result<GroupNorm> {
        let weight = crate::linear::vector(s, &format!("{name}.weight"))?;
        let bias = crate::linear::vector(s, &format!("{name}.bias"))?;
        if groups == 0 || !weight.len().is_multiple_of(groups) || bias.len() != weight.len() {
            bail!("{name}: {} channels do not split into {groups} groups", weight.len());
        }
        Ok(GroupNorm { groups, eps, weight, bias })
    }

    /// Normalise (and optionally apply SiLU) into a new map.
    pub fn forward(&self, x: &Map, silu_after: bool) -> Map {
        let c = x.c;
        assert!(
            self.groups > 0 && c > 0 && c.is_multiple_of(self.groups) && c == self.weight.len() && c == self.bias.len(),
            "GroupNorm: {c} channels do not match {} groups / weight({}) / bias({})",
            self.groups,
            self.weight.len(),
            self.bias.len()
        );
        let cg = c / self.groups;
        let n = x.pixels();
        if n == 0 {
            return x.clone();
        }
        let mut out = x.clone();
        // Statistics per group in f64: these sums run over many thousands of values.
        let stats: Vec<(f32, f32)> = {
            // Partial sums over bands of pixels in parallel, added in band order.
            let bands = crate::pool::size().clamp(1, n.max(1));
            let per = n.div_ceil(bands);
            let mut part = vec![(0f64, 0f64); bands * self.groups];
            let dst_part = SharedF64(part.as_mut_ptr());
            let groups = self.groups;
            crate::pool::run(bands, |b| {
                let dst_part = &dst_part;
                let sums = unsafe { std::slice::from_raw_parts_mut(dst_part.0.add(b * groups), groups) };
                for p in b * per..((b + 1) * per).min(n) {
                    let row = &x.data[p * c..(p + 1) * c];
                    for (g, s) in sums.iter_mut().enumerate() {
                        for &v in &row[g * cg..(g + 1) * cg] {
                            s.0 += v as f64;
                            s.1 += (v as f64) * (v as f64);
                        }
                    }
                }
            });
            let mut sums = vec![(0f64, 0f64); self.groups];
            for b in 0..bands {
                for (s, p) in sums.iter_mut().zip(&part[b * groups..(b + 1) * groups]) {
                    s.0 += p.0;
                    s.1 += p.1;
                }
            }
            let count = (n * cg).max(1) as f64;
            sums.iter()
                .map(|&(s, q)| {
                    let mean = s / count;
                    let var = (q / count - mean * mean).max(0.0);
                    (mean as f32, (1.0 / (var + self.eps as f64).sqrt()) as f32)
                })
                .collect()
        };
        let dst = Shared(out.data.as_mut_ptr());
        let chunk = 256;
        crate::pool::run(n.div_ceil(chunk), |b| {
            let dst = &dst;
            for p in b * chunk..((b + 1) * chunk).min(n) {
                let row = unsafe { std::slice::from_raw_parts_mut(dst.0.add(p * c), c) };
                for (ch, v) in row.iter_mut().enumerate() {
                    let (m, r) = stats[ch / cg];
                    let mut y = (*v - m) * r * self.weight[ch] + self.bias[ch];
                    if silu_after {
                        y /= 1.0 + (-y).exp();
                    }
                    *v = y;
                }
            }
        });
        out
    }
}

/// Whether a tensor exists.
pub fn has(s: &dyn Source, name: &str) -> bool {
    s.info(name).is_ok()
}
