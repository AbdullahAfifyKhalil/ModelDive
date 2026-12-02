//! Embedding space, the extra layouts and comparisons (round four):
//! - **UMAP layout**: `analysis::manifold::umap` fitted on an even sample of the galaxy's 20 PCA
//!   coordinates, every other token placed by inverse-distance weighting over its nearest fitted
//!   tokens found with the own HNSW index (`analysis::ann`). Quality = neighbours kept (of each
//!   sampled token's 10 nearest in 20-D, the share still among its 10 nearest in 3-D), shown for
//!   PCA and UMAP side by side so the user sees which layout is more faithful.
//! - **Two-model comparison**: a second loaded session's embedding table, PCA'd on its own, its
//!   3-D coordinates aligned to the first model's by orthogonal Procrustes over the token ids both
//!   share (same id = same token only when the tokenizers agree, which is checked by decoding).
//! - **Steering**: the vector row(a) − row(b), scaled, added to the residual after a layer
//!   (`Controls::steer`), and the prompt re-run so its trail can be compared with the plain one.

use modeldive_analysis::{ann, manifold};
use modeldive_engine::model::{Controls, Record, Trace};

use super::space3d_embed::{Galaxy, DIMS};
use crate::Engine;

/// A 3-D layout of every token (three numbers per id, in galaxy units) and how to place more.
#[derive(Clone, Debug, Default)]
pub struct Layout {
    pub xyz: Vec<f32>,
    /// The fitted sample: 20-D coordinates and their 3-D places (for placing residual states).
    pub fit_x: Vec<f32>,
    pub fit_y: Vec<f32>,
    /// Neighbours kept (k = 10) on the sample: PCA's first three axes, then this layout.
    pub kept_pca: f32,
    pub kept: f32,
}

impl Layout {
    pub fn pos(&self, id: usize) -> [f32; 3] {
        let i = id * 3;
        if i + 2 < self.xyz.len() {
            [self.xyz[i], self.xyz[i + 1], self.xyz[i + 2]]
        } else {
            [0.0; 3]
        }
    }
    /// Place 20-D PCA coordinates (a residual state) by its nearest fitted tokens.
    pub fn place(&self, x20: &[f32]) -> [f32; 3] {
        let m = self.fit_x.len() / DIMS;
        let y = manifold::place(&self.fit_x, &self.fit_y, m, DIMS, 3, x20, 8);
        [y.first().copied().unwrap_or(0.0), y.get(1).copied().unwrap_or(0.0), y.get(2).copied().unwrap_or(0.0)]
    }
}

/// Fit the UMAP layout on `sample` tokens of `g` and place the rest through an HNSW index.
pub fn umap(g: &Galaxy, sample: usize) -> Layout {
    let n = g.vocab;
    let m = sample.min(n).max(2);
    let mut fit_x = vec![0f32; m * DIMS];
    for (s, row) in fit_x.chunks_mut(DIMS).enumerate() {
        let id = s * n / m;
        row.copy_from_slice(&g.coords[id * DIMS..(id + 1) * DIMS]);
    }
    let o = manifold::UmapOptions { dims: 3, seed: 7, ..Default::default() };
    let mut y = manifold::umap(&fit_x, m, DIMS, o, &mut |_, _| true);
    // Same convention as the PCA galaxy: 99 % of the sample within radius 1.5, centred.
    let mut c = [0f32; 3];
    for p in y.chunks(3) {
        for k in 0..3 {
            c[k] += p[k] / m as f32;
        }
    }
    let mut r: Vec<f32> = y.chunks(3).map(|p| ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2)).sqrt()).collect();
    r.sort_by(f32::total_cmp);
    let s = 1.5 / r.get(r.len() * 99 / 100).copied().unwrap_or(1.0).max(1e-9);
    for p in y.chunks_mut(3) {
        for k in 0..3 {
            p[k] = (p[k] - c[k]) * s;
        }
    }
    let pca3: Vec<f32> = fit_x.chunks(DIMS).flat_map(|r| [r[0], r[1], r[2]]).collect();
    let kept_pca = manifold::neighbours_kept(&fit_x, DIMS, &pca3, 3, m, 10);
    let kept = manifold::neighbours_kept(&fit_x, DIMS, &y, 3, m, 10);
    let xyz = place_all(&fit_x, &y, m, &g.coords, n);
    Layout { xyz, fit_x, fit_y: y, kept_pca, kept }
}

/// Every token's 3-D place: inverse-distance weights over its 8 nearest fitted tokens (HNSW).
fn place_all(fit_x: &[f32], fit_y: &[f32], m: usize, coords: &[f32], n: usize) -> Vec<f32> {
    let h = ann::Hnsw::build(fit_x, m, DIMS, &ann::Options::default());
    let threads = std::thread::available_parallelism().map_or(4, |v| v.get()).clamp(1, 16);
    let chunk = n.div_ceil(threads);
    let parts: Vec<Vec<f32>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let h = &h;
                s.spawn(move || {
                    let mut out = Vec::with_capacity(chunk * 3);
                    for id in t * chunk..((t + 1) * chunk).min(n) {
                        let q = &coords[id * DIMS..(id + 1) * DIMS];
                        let nn = h.search(q, 8, 32, None);
                        let (mut acc, mut ws) = ([0f32; 3], 0f32);
                        for (j, d2) in nn {
                            let w = 1.0 / (d2.sqrt() + 1e-6);
                            ws += w;
                            for k in 0..3 {
                                acc[k] += w * fit_y[j as usize * 3 + k];
                            }
                        }
                        out.extend(acc.map(|v| v / ws.max(1e-12)));
                    }
                    out
                })
            })
            .collect();
        hs.into_iter().filter_map(|h| h.join().ok()).collect()
    });
    parts.concat()
}

/// Rotation `r` (row-major 3×3) minimising Σ‖r·b − a‖² (orthogonal Procrustes), by the polar
/// factor of Σ a bᵀ (Newton iteration R ← (R + R⁻ᵀ)/2, which converges for a non-singular start).
pub fn procrustes(a: &[[f32; 3]], b: &[[f32; 3]]) -> [[f32; 3]; 3] {
    let mut m = [[0f64; 3]; 3];
    for (p, q) in a.iter().zip(b) {
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += p[i] as f64 * q[j] as f64;
            }
        }
    }
    let norm: f64 = m.iter().flatten().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
    for row in m.iter_mut() {
        for v in row.iter_mut() {
            *v /= norm;
        }
    }
    let det = |m: &[[f64; 3]; 3]| m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if det(&m).abs() < 1e-12 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let mut r = m;
    for _ in 0..60 {
        let d = det(&r);
        // inverse transpose = cofactor matrix / det
        let mut c = [[0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let (i1, i2) = ((i + 1) % 3, (i + 2) % 3);
                let (j1, j2) = ((j + 1) % 3, (j + 2) % 3);
                c[i][j] = (r[i1][j1] * r[i2][j2] - r[i1][j2] * r[i2][j1]) / d;
            }
        }
        let mut diff = 0f64;
        for i in 0..3 {
            for j in 0..3 {
                let v = 0.5 * (r[i][j] + c[i][j]);
                diff += (v - r[i][j]).abs();
                r[i][j] = v;
            }
        }
        if diff < 1e-10 {
            break;
        }
    }
    r.map(|row| row.map(|v| v as f32))
}

pub fn apply(r: &[[f32; 3]; 3], p: [f32; 3]) -> [f32; 3] {
    [0, 1, 2].map(|i| r[i][0] * p[0] + r[i][1] * p[1] + r[i][2] * p[2])
}

/// A second model's tokens aligned onto the first galaxy.
#[derive(Clone, Debug, Default)]
pub struct Compare {
    pub name: String,
    /// (token id, aligned 3-D place) for an even sample of the shared ids.
    pub stars: Vec<(u32, [f32; 3])>,
    /// Mean distance between a shared token's two places, in galaxy units, after alignment.
    pub mean_shift: f32,
    /// Mean distance of the first galaxy's sampled tokens from their centroid (the scale the shift
    /// reads against: unrelated places would differ by about √2 of it).
    pub spread: f32,
    /// Shared ids whose text decodes the same in both tokenizers (share of those checked).
    pub same_text: f32,
    pub shared: usize,
}

/// Fit the second model's galaxy and align it to `g` over the shared ids (up to `show` drawn).
pub fn compare(a: &Engine, g: &Galaxy, b: &Engine, name: &str, gb: &Galaxy, show: usize) -> Compare {
    let shared = g.vocab.min(gb.vocab);
    let step = (shared / 4000).max(1);
    let ids: Vec<usize> = (0..shared).step_by(step).collect();
    let same = ids.iter().filter(|&&i| a.tokenizer.decode(&[i as u32], false) == b.tokenizer.decode(&[i as u32], false)).count();
    let pa: Vec<[f32; 3]> = ids.iter().map(|&i| g.pos(i)).collect();
    let pb: Vec<[f32; 3]> = ids.iter().map(|&i| gb.pos(i)).collect();
    let r = procrustes(&pa, &pb);
    let shift = pa.iter().zip(&pb).map(|(p, q)| {
        let q = apply(&r, *q);
        ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
    }).sum::<f32>() / ids.len().max(1) as f32;
    let n = pa.len().max(1) as f32;
    let c = [0, 1, 2].map(|k| pa.iter().map(|p| p[k]).sum::<f32>() / n);
    let spread = pa.iter().map(|p| ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2)).sqrt()).sum::<f32>() / n;
    let sstep = (shared / show.max(1)).max(1);
    let stars = (0..shared).step_by(sstep).map(|i| (i as u32, apply(&r, gb.pos(i)))).collect();
    Compare { name: name.to_string(), stars, mean_shift: shift, spread, same_text: same as f32 / ids.len().max(1) as f32, shared }
}

/// A steering intervention: (token a − token b) × strength added after `layer`.
#[derive(Clone, Debug, PartialEq)]
pub struct Steer {
    pub a: u32,
    pub b: u32,
    pub layer: usize,
    pub strength: f32,
    /// A free 3-D turn of the direction (dragging the arrow's tip): the tip's move in galaxy
    /// units, and the same move in the embedding space through the PCA axes (empty = none).
    pub moved: [f32; 3],
    pub extra: Vec<f32>,
}

/// The prompt's per-token residual states with the steering vector applied, and the new next token.
pub fn steered(e: &Engine, ids: &[u32], s: &Steer) -> Result<(Vec<Vec<Vec<f32>>>, u32), String> {
    let d = e.model.hidden;
    let row = |id: u32| {
        let mut v = vec![0f32; e.model.embed.cols];
        e.model.embed.row((id as usize).min(e.model.embed.rows - 1), &mut v);
        v
    };
    let (va, vb) = (row(s.a), row(s.b));
    let mut dir: Vec<f32> = va.iter().zip(&vb).map(|(x, y)| x - y).collect();
    if s.extra.len() == dir.len() {
        dir.iter_mut().zip(&s.extra).for_each(|(d, x)| *d += x);
    }
    let n = dir.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
    let mut probe = e.model.new_cache();
    let mut t0 = Trace::default();
    e.model.forward(ids, &mut probe, &Controls::default(), Record { states: true, ..Default::default() }, &mut t0).map_err(|x| x.to_string())?;
    // Scale to the residual's own size at that layer, so strength 1 ≈ one residual norm.
    let layer = s.layer.min(t0.states.len().saturating_sub(2));
    let st = &t0.states[layer + 1];
    let rn = (st.iter().map(|x| x * x).sum::<f32>() / ids.len().max(1) as f32).sqrt();
    let v: Vec<f32> = dir.iter().map(|x| x / n * rn * s.strength).collect();
    let c = Controls { steer: Some((layer, v)), ..Default::default() };
    let mut cache = e.model.new_cache();
    let mut t = Trace::default();
    let lg = e.model.forward(ids, &mut cache, &c, Record { states: true, ..Default::default() }, &mut t).map_err(|x| x.to_string())?;
    let vv = e.model.vocab;
    let last = &lg[(ids.len() - 1) * vv..ids.len() * vv];
    let next = (0..vv).max_by(|a, b| last[*a].total_cmp(&last[*b])).unwrap_or(0) as u32;
    Ok(((0..ids.len()).map(|k| t.states.iter().map(|x| x[k * d..(k + 1) * d].to_vec()).collect()).collect(), next))
}

/// Inverse of `xr::spaces::flat`, so a `cloud` node lands exactly where the galaxy puts a token.
pub fn unflat(p: [f32; 3]) -> [f32; 3] {
    [p[0] / 0.12, p[2] / 0.12, (p[1] + 0.25) / 0.05]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procrustes_recovers_a_rotation() {
        let (c, s) = (0.6f32.cos(), 0.6f32.sin());
        let rot = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
        let a: Vec<[f32; 3]> = (0..50).map(|i| [(i as f32 * 0.37).sin(), (i as f32 * 0.71).cos(), i as f32 * 0.03]).collect();
        // b = rotᵀ a, so the best r maps b back to a.
        let b: Vec<[f32; 3]> = a.iter().map(|p| [0, 1, 2].map(|j| rot[0][j] * p[0] + rot[1][j] * p[1] + rot[2][j] * p[2])).collect();
        let r = procrustes(&a, &b);
        for (p, q) in a.iter().zip(&b) {
            let q = apply(&r, *q);
            for k in 0..3 {
                assert!((p[k] - q[k]).abs() < 1e-3, "{p:?} {q:?}");
            }
        }
    }

    #[test]
    fn unflat_inverts_flat() {
        let g = [0.3, -0.7, 1.1];
        let back = unflat(crate::xr::spaces::flat(g));
        for k in 0..3 {
            assert!((back[k] - g[k]).abs() < 1e-5);
        }
    }

    #[test]
    fn umap_layout_keeps_more_neighbours_than_pca_on_clusters() {
        // Six tight clusters in 20-D spread along axes 4..9 (invisible to the first three).
        let n = 1200;
        let mut coords = vec![0f32; n * DIMS];
        let mut rng = manifold::Rng::new(3);
        for i in 0..n {
            let c = i % 6;
            for k in 0..DIMS {
                coords[i * DIMS + k] = rng.normal() * 0.05 + if k == 4 + c { 3.0 } else { 0.0 } + if k < 3 { rng.normal() } else { 0.0 };
            }
        }
        let g = Galaxy { vocab: n, hidden: DIMS, coords, scale: 1.0, ..Default::default() };
        let l = umap(&g, 600);
        assert_eq!(l.xyz.len(), n * 3);
        assert!(l.kept > l.kept_pca, "umap {} vs pca {}", l.kept, l.kept_pca);
    }
}
