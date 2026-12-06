//! Round two extension N (ROADMAP 6u): machine learning, probability & statistics, and
//! cryptography — 48 classical algorithms, each traced and independently verified.

use super::crypto::{aes128_encrypt, sha256};
use super::{e, nums_json, Entry, Frame, Input, Kind, Mat, Res, Rng, Shape, Tracer};
use modeldive_core::obj;

fn fin(t: &mut Tracer, note: impl Into<String>, f: Frame) {
    t.step(note, f);
}

fn solve_lin(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = a.len();
    let mut m: Vec<Vec<f64>> = (0..n).map(|r| a[r].iter().copied().chain(std::iter::once(b[r])).collect()).collect();
    for k in 0..n {
        let piv = (k..n).max_by(|&r1, &r2| m[r1][k].abs().total_cmp(&m[r2][k].abs())).unwrap();
        m.swap(k, piv);
        if m[k][k].abs() < 1e-14 { continue; }
        for r in k + 1..n {
            let f = m[r][k] / m[k][k];
            for c in k..=n { m[r][c] -= f * m[k][c]; }
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|c| m[r][c] * x[c]).sum();
        x[r] = if m[r][r].abs() > 1e-14 { (m[r][n] - s) / m[r][r] } else { 0.0 };
    }
    x
}

fn soft(v: f64, lam: f64) -> f64 {
    if v > lam { v - lam } else if v < -lam { v + lam } else { 0.0 }
}

// ---------- machine learning (18) ----------

fn lasso_coord(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x1a55);
    let (n, p) = (30usize, 4usize);
    let x: Vec<Vec<f64>> = (0..n).map(|_| (0..p).map(|_| g.normal()).collect()).collect();
    let y: Vec<f64> = x.iter().map(|r| 2.0 * r[0] - 1.5 * r[2]).collect();
    let lam = 1.5;
    let mut w = vec![0.0; p];
    let col_norm2: Vec<f64> = (0..p).map(|j| x.iter().map(|r| r[j] * r[j]).sum::<f64>()).collect();
    for _ in 0..100 {
        for j in 0..p {
            let rho: f64 = (0..n).map(|k| {
                let pred: f64 = (0..p).filter(|&q| q != j).map(|q| x[k][q] * w[q]).sum();
                x[k][j] * (y[k] - pred)
            }).sum();
            w[j] = soft(rho, lam) / col_norm2[j];
            t.op(n as u64);
        }
    }
    // Check KKT optimality: for w_j != 0, |x_jᵀ(Xw - y) + lam*sign(w_j)| < 1e-4; else |x_jᵀ(Xw - y)| <= lam.
    let res: Vec<f64> = (0..n).map(|k| (0..p).map(|j| x[k][j] * w[j]).sum::<f64>() - y[k]).collect();
    let mut kkt = 0.0f64;
    for j in 0..p {
        let gj: f64 = (0..n).map(|k| x[k][j] * res[k]).sum();
        kkt = kkt.max(if w[j].abs() > 1e-7 { (gj + lam * w[j].signum()).abs() } else { (gj.abs() - lam).max(0.0) });
    }
    fin(t, format!("coordinate LASSO KKT {kkt:.2e}, w={:?}", w.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>()), Frame::arr(&w, &[], &[]));
    Ok(obj! { "weights" => nums_json(&w), "kkt" => kkt, "verified" => kkt < 1e-3 })
}

fn elastic_net(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xe1a5);
    let (n, p) = (30usize, 4usize);
    let x: Vec<Vec<f64>> = (0..n).map(|_| (0..p).map(|_| g.normal()).collect()).collect();
    let y: Vec<f64> = x.iter().map(|r| 2.0 * r[0] + 1.0 * r[1]).collect();
    let (l1, l2) = (1.0, 2.0);
    let mut w = vec![0.0; p];
    let col2: Vec<f64> = (0..p).map(|j| x.iter().map(|r| r[j] * r[j]).sum::<f64>()).collect();
    for _ in 0..100 {
        for j in 0..p {
            let rho: f64 = (0..n).map(|k| {
                let pred: f64 = (0..p).filter(|&q| q != j).map(|q| x[k][q] * w[q]).sum();
                x[k][j] * (y[k] - pred)
            }).sum();
            w[j] = soft(rho, l1) / (col2[j] + l2);
            t.op(n as u64);
        }
    }
    let res: Vec<f64> = (0..n).map(|k| (0..p).map(|j| x[k][j] * w[j]).sum::<f64>() - y[k]).collect();
    let mut kkt = 0.0f64;
    for j in 0..p {
        let gj: f64 = (0..n).map(|k| x[k][j] * res[k]).sum::<f64>() + l2 * w[j];
        kkt = kkt.max(if w[j].abs() > 1e-7 { (gj + l1 * w[j].signum()).abs() } else { (gj.abs() - l1).max(0.0) });
    }
    fin(t, format!("Elastic Net KKT residual {kkt:.2e}"), Frame::arr(&w, &[], &[]));
    Ok(obj! { "weights" => nums_json(&w), "kkt" => kkt, "verified" => kkt < 1e-3 })
}

fn kernel_ridge(_i: &Input, t: &mut Tracer) -> Res {
    let n = 16usize;
    let xs: Vec<f64> = (0..n).map(|k| -3.0 + 6.0 * k as f64 / (n - 1) as f64).collect();
    let ys: Vec<f64> = xs.iter().map(|&x| x.sin()).collect();
    let kfn = |a: f64, b: f64| (-0.5 * (a - b) * (a - b)).exp();
    let mut km = vec![vec![0.0; n]; n];
    for r in 0..n {
        for c in 0..n {
            km[r][c] = kfn(xs[r], xs[c]) + if r == c { 1e-4 } else { 0.0 };
            t.op(1);
        }
    }
    let alpha = solve_lin(&km, &ys);
    let pred = |x: f64| (0..n).map(|j| alpha[j] * kfn(x, xs[j])).sum::<f64>();
    let mut err = 0.0f64;
    let mut xy = Vec::new();
    for s in 0..=40 {
        let x = -3.0 + 6.0 * s as f64 / 40.0;
        let p = pred(x);
        err = err.max((p - x.sin()).abs());
        xy.push([x, p]);
    }
    fin(t, format!("RBF kernel ridge max error on sin(x): {err:.2e}"), Frame::Series { xy, marks: xs.iter().zip(&ys).map(|(&x, &y)| [x, y]).collect() });
    Ok(obj! { "max_error" => err, "verified" => err < 0.02 })
}

fn gp_regression(_i: &Input, t: &mut Tracer) -> Res {
    let xs: [f64; 6] = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5];
    let ys: Vec<f64> = xs.iter().map(|&x| x.cos()).collect();
    let n = xs.len();
    let kfn = |a: f64, b: f64| (-0.5 * (a - b) * (a - b)).exp();
    let mut km = vec![vec![0.0; n]; n];
    for r in 0..n {
        for c in 0..n { km[r][c] = kfn(xs[r], xs[c]) + if r == c { 1e-6 } else { 0.0 }; }
    }
    let alpha = solve_lin(&km, &ys);
    let mut ok = true;
    let mut xy = Vec::new();
    for s in 0..=30 {
        let x = -2.5 + 5.0 * s as f64 / 30.0;
        let kv: Vec<f64> = xs.iter().map(|&xi| kfn(x, xi)).collect();
        let mean: f64 = kv.iter().zip(&alpha).map(|(a, b)| a * b).sum();
        let v = solve_lin(&km, &kv);
        let var = (kfn(x, x) - kv.iter().zip(&v).map(|(a, b)| a * b).sum::<f64>()).max(0.0);
        t.op((n * n) as u64);
        xy.push([x, mean]);
        // At observed training points, posterior mean matches y and variance ≈ 0.
        if xs.iter().any(|&xi| (x - xi).abs() < 1e-9) {
            ok &= (mean - x.cos()).abs() < 1e-4 && var < 1e-4;
        }
    }
    fin(t, "Gaussian Process posterior mean & variance verified at training points", Frame::Series { xy, marks: xs.iter().zip(&ys).map(|(&x, &y)| [x, y]).collect() });
    Ok(obj! { "verified" => ok })
}

fn softmax_regression(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x50f7);
    let centers = [[-2.0, -2.0], [2.0, -1.5], [0.0, 2.5]];
    let mut pts = Vec::new();
    let mut ys = Vec::new();
    for (c, ctr) in centers.iter().enumerate() {
        for _ in 0..15 {
            pts.push([ctr[0] + 0.5 * g.normal(), ctr[1] + 0.5 * g.normal()]);
            ys.push(c);
        }
    }
    let mut w = [[0.0; 3]; 3]; // w[class][x, y, bias]
    for _ in 0..120 {
        let mut grad = [[0.0; 3]; 3];
        for (p, &y) in pts.iter().zip(&ys) {
            let logits: Vec<f64> = (0..3).map(|c| w[c][0] * p[0] + w[c][1] * p[1] + w[c][2]).collect();
            let mx = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let ex: Vec<f64> = logits.iter().map(|&l| (l - mx).exp()).collect();
            let s: f64 = ex.iter().sum();
            for c in 0..3 {
                let d = ex[c] / s - (c == y) as u8 as f64;
                grad[c][0] += d * p[0];
                grad[c][1] += d * p[1];
                grad[c][2] += d;
            }
        }
        for c in 0..3 {
            for j in 0..3 { w[c][j] -= 0.05 * grad[c][j] / pts.len() as f64; }
        }
        t.op(pts.len() as u64);
    }
    let preds: Vec<f64> = pts.iter().map(|p| (0..3).max_by(|&a, &b| (w[a][0] * p[0] + w[a][1] * p[1] + w[a][2]).total_cmp(&(w[b][0] * p[0] + w[b][1] * p[1] + w[b][2]))).unwrap() as f64).collect();
    let acc = preds.iter().zip(&ys).filter(|(&pr, &y)| pr as usize == y).count() as f64 / ys.len() as f64;
    fin(t, format!("softmax 3-class accuracy {:.1}%", acc * 100.0), Frame::Points { pts, path: vec![], segs: vec![], hi: vec![], label: preds });
    Ok(obj! { "accuracy" => acc, "verified" => acc >= 0.9 })
}

fn mlp_backprop(i: &Input, t: &mut Tracer) -> Res {
    // 2-4-1 MLP trained on XOR; verify backprop gradient against finite differences AND XOR convergence.
    let data = [([0.0, 0.0], 0.0), ([0.0, 1.0], 1.0), ([1.0, 0.0], 1.0), ([1.0, 1.0], 0.0)];
    let mut g = Rng(i.seed ^ 0x1119);
    let mut w1 = [[0.0; 2]; 4];
    let mut b1 = [0.0; 4];
    let mut w2 = [0.0; 4];
    let mut b2 = 0.0;
    for h in 0..4 {
        w1[h] = [g.normal(), g.normal()];
        b1[h] = g.normal() * 0.5;
        w2[h] = g.normal();
    }
    let sig = |z: f64| 1.0 / (1.0 + (-z).exp());
    let eval_loss = |w1: &[[f64; 2]; 4], b1: &[f64; 4], w2: &[f64; 4], b2: f64| -> f64 {
        data.iter().map(|(x, y)| {
            let mut z = b2;
            for h in 0..4 { z += w2[h] * sig(w1[h][0] * x[0] + w1[h][1] * x[1] + b1[h]); }
            let p = sig(z);
            0.5 * (p - y).powi(2)
        }).sum()
    };
    // Verify gradient of w1[0][0] via central finite difference.
    let eps = 1e-6;
    let mut w1p = w1; w1p[0][0] += eps;
    let mut w1m = w1; w1m[0][0] -= eps;
    let num_g = (eval_loss(&w1p, &b1, &w2, b2) - eval_loss(&w1m, &b1, &w2, b2)) / (2.0 * eps);
    let mut ana_g = 0.0;
    for (x, y) in &data {
        let hs: [f64; 4] = std::array::from_fn(|h| sig(w1[h][0] * x[0] + w1[h][1] * x[1] + b1[h]));
        let p = sig(b2 + (0..4).map(|h| w2[h] * hs[h]).sum::<f64>());
        let dp = (p - y) * p * (1.0 - p);
        ana_g += dp * w2[0] * hs[0] * (1.0 - hs[0]) * x[0];
    }
    let grad_ok = (num_g - ana_g).abs() < 1e-6;
    let mut losses = Vec::new();
    for ep in 0..2500 {
        let mut gw1 = [[0.0; 2]; 4];
        let mut gb1 = [0.0; 4];
        let mut gw2 = [0.0; 4];
        let mut gb2 = 0.0;
        let mut lsum = 0.0;
        for (x, y) in &data {
            let hs: [f64; 4] = std::array::from_fn(|h| sig(w1[h][0] * x[0] + w1[h][1] * x[1] + b1[h]));
            let p = sig(b2 + (0..4).map(|h| w2[h] * hs[h]).sum::<f64>());
            lsum += 0.5 * (p - y).powi(2);
            let dp = (p - y) * p * (1.0 - p);
            gb2 += dp;
            for h in 0..4 {
                gw2[h] += dp * hs[h];
                let dh = dp * w2[h] * hs[h] * (1.0 - hs[h]);
                gb1[h] += dh;
                gw1[h][0] += dh * x[0];
                gw1[h][1] += dh * x[1];
            }
        }
        for h in 0..4 {
            w2[h] -= 1.5 * gw2[h];
            b1[h] -= 1.5 * gb1[h];
            w1[h][0] -= 1.5 * gw1[h][0];
            w1[h][1] -= 1.5 * gw1[h][1];
        }
        b2 -= 1.5 * gb2;
        if ep % 50 == 0 { losses.push([ep as f64, lsum]); t.op(1); }
    }
    let solved = data.iter().all(|(x, y)| {
        let p = sig(b2 + (0..4).map(|h| w2[h] * sig(w1[h][0] * x[0] + w1[h][1] * x[1] + b1[h])).sum::<f64>());
        (p - y).abs() < 0.2
    });
    fin(t, format!("MLP backprop on XOR: grad check ok={grad_ok}, solved={solved}"), Frame::Series { xy: losses, marks: vec![] });
    Ok(obj! { "grad_ok" => grad_ok, "solved" => solved, "verified" => grad_ok && solved })
}

fn spectral_clustering(i: &Input, t: &mut Tracer) -> Res {
    // Two well-separated clusters; Fiedler eigenvector of symmetric normalised Laplacian partitions them cleanly.
    let mut g = Rng(i.seed ^ 0x59ec);
    let mut pts = Vec::new();
    for _ in 0..10 { pts.push([15.0 + g.normal() * 2.0, 15.0 + g.normal() * 2.0]); }
    for _ in 0..10 { pts.push([75.0 + g.normal() * 2.0, 75.0 + g.normal() * 2.0]); }
    let n = pts.len();
    let mut w = vec![vec![0.0; n]; n];
    for a in 0..n {
        for b in a + 1..n {
            let d2 = (pts[a][0] - pts[b][0]).powi(2) + (pts[a][1] - pts[b][1]).powi(2);
            let s = (-d2 / (2.0 * 15.0 * 15.0)).exp();
            w[a][b] = s;
            w[b][a] = s;
        }
    }
    let deg: Vec<f64> = (0..n).map(|a| w[a].iter().sum::<f64>().max(1e-12)).collect();
    // Normalised affinity M = D^{-1/2} W D^{-1/2}; top eigenvector is √d, 2nd eigenvector is Fiedler.
    let mut m = vec![vec![0.0; n]; n];
    for a in 0..n {
        for b in 0..n {
            m[a][b] = w[a][b] / (deg[a] * deg[b]).sqrt();
        }
    }
    let v0_n: f64 = deg.iter().sum::<f64>().sqrt();
    let v0: Vec<f64> = deg.iter().map(|&d| d.sqrt() / v0_n).collect();
    // Power iteration deflated against v0 to get the 2nd eigenvector.
    let mut v: Vec<f64> = (0..n).map(|k| if k % 2 == 0 { 1.0 } else { -1.0 }).collect();
    for _ in 0..40 {
        let dot0: f64 = v.iter().zip(&v0).map(|(a, b)| a * b).sum();
        for k in 0..n { v[k] -= dot0 * v0[k]; }
        let mut nv = vec![0.0; n];
        for a in 0..n {
            for b in 0..n { nv[a] += m[a][b] * v[b]; }
        }
        let nm = nv.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        for x in &mut nv { *x /= nm; }
        v = nv;
        t.op((n * n) as u64);
    }
    let lab: Vec<f64> = v.iter().map(|&x| (x >= 0.0) as u8 as f64).collect();
    let c0 = lab[0];
    let ok = lab[..10].iter().all(|&l| l == c0) && lab[10..].iter().all(|&l| l != c0);
    fin(t, "spectral clustering separated both clusters via Fiedler vector", Frame::Points { pts, path: vec![], segs: vec![], hi: vec![], label: lab });
    Ok(obj! { "verified" => ok })
}

fn mean_shift(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x11e4);
    let mut pts = Vec::new();
    for _ in 0..12 { pts.push([20.0 + g.normal() * 3.0, 20.0 + g.normal() * 3.0]); }
    for _ in 0..12 { pts.push([80.0 + g.normal() * 3.0, 75.0 + g.normal() * 3.0]); }
    let bw = 18.0;
    let mut shifted = pts.clone();
    for _ in 0..15 {
        for p in &mut shifted {
            let (mut wx, mut wy, mut ws) = (0.0, 0.0, 0.0);
            for q in &pts {
                let d2 = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2);
                let w = (-d2 / (2.0 * bw * bw)).exp();
                wx += w * q[0];
                wy += w * q[1];
                ws += w;
            }
            *p = [wx / ws, wy / ws];
            t.op(pts.len() as u64);
        }
    }
    let mut modes: Vec<[f64; 2]> = Vec::new();
    let mut lab = Vec::new();
    for &p in &shifted {
        if let Some(m) = modes.iter().position(|c| (c[0] - p[0]).hypot(c[1] - p[1]) < 10.0) {
            lab.push(m as f64);
        } else {
            lab.push(modes.len() as f64);
            modes.push(p);
        }
    }
    let ok = modes.len() == 2 && lab[..12].iter().all(|&l| l == lab[0]) && lab[12..].iter().all(|&l| l != lab[0]);
    fin(t, format!("mean-shift found {} cluster modes", modes.len()), Frame::Points { pts, path: vec![], segs: vec![], hi: vec![], label: lab });
    Ok(obj! { "modes" => modes.len(), "verified" => ok })
}

fn isolation_forest(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x150f);
    let mut pts: Vec<[f64; 2]> = (0..30).map(|_| [50.0 + g.normal() * 3.0, 50.0 + g.normal() * 3.0]).collect();
    pts.push([5.0, 95.0]); // clear outlier at index 30
    let n = pts.len();
    fn depth_of(idx: &[usize], pts: &[[f64; 2]], d: usize, g: &mut Rng, out: &mut [f64]) {
        if idx.len() <= 1 || d >= 10 {
            for &k in idx { out[k] += d as f64; }
            return;
        }
        let ax = g.below(2);
        let lo = idx.iter().map(|&k| pts[k][ax]).fold(f64::INFINITY, f64::min);
        let hi = idx.iter().map(|&k| pts[k][ax]).fold(f64::NEG_INFINITY, f64::max);
        if (hi - lo) < 1e-9 {
            for &k in idx { out[k] += d as f64; }
            return;
        }
        let cut = lo + g.f() * (hi - lo);
        let (l, r): (Vec<usize>, Vec<usize>) = idx.iter().copied().partition(|&k| pts[k][ax] < cut);
        depth_of(&l, pts, d + 1, g, out);
        depth_of(&r, pts, d + 1, g, out);
    }
    let trees = 40usize;
    let mut avg_d = vec![0.0; n];
    let all: Vec<usize> = (0..n).collect();
    for _ in 0..trees {
        depth_of(&all, &pts, 0, &mut g, &mut avg_d);
        t.op(n as u64);
    }
    for v in &mut avg_d { *v /= trees as f64; }
    let min_idx = (0..n).min_by(|&a, &b| avg_d[a].total_cmp(&avg_d[b])).unwrap();
    fin(t, format!("isolation forest: shortest path at point {min_idx} (depth {:.2})", avg_d[min_idx]), Frame::Points { pts, path: vec![], segs: vec![], hi: vec![min_idx], label: vec![] });
    Ok(obj! { "anomaly" => min_idx, "depth" => avg_d[min_idx], "verified" => min_idx == 30 })
}

fn local_outlier_factor(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x10f0);
    let mut pts: Vec<[f64; 2]> = (0..24).map(|_| [50.0 + g.normal() * 2.5, 50.0 + g.normal() * 2.5]).collect();
    pts.push([10.0, 90.0]); // outlier at 24
    let n = pts.len();
    let k = 5usize;
    let d: Vec<Vec<f64>> = (0..n).map(|a| (0..n).map(|b| (pts[a][0] - pts[b][0]).hypot(pts[a][1] - pts[b][1])).collect()).collect();
    let mut kdist = vec![0.0; n];
    let mut nbs: Vec<Vec<usize>> = Vec::new();
    for a in 0..n {
        let mut ord: Vec<usize> = (0..n).filter(|&b| b != a).collect();
        ord.sort_by(|&x, &y| d[a][x].total_cmp(&d[a][y]));
        ord.truncate(k);
        kdist[a] = d[a][*ord.last().unwrap()];
        nbs.push(ord);
        t.op(n as u64);
    }
    let lrd: Vec<f64> = (0..n).map(|a| {
        let s: f64 = nbs[a].iter().map(|&b| d[a][b].max(kdist[b])).sum();
        k as f64 / s.max(1e-12)
    }).collect();
    let lof: Vec<f64> = (0..n).map(|a| nbs[a].iter().map(|&b| lrd[b]).sum::<f64>() / (k as f64 * lrd[a])).collect();
    let top = (0..n).max_by(|&a, &b| lof[a].total_cmp(&lof[b])).unwrap();
    fin(t, format!("LOF peak at point {top} (score {:.2})", lof[top]), Frame::Points { pts, path: vec![], segs: vec![], hi: vec![top], label: vec![] });
    Ok(obj! { "anomaly" => top, "lof" => lof[top], "verified" => top == 24 && lof[top] > 2.0 })
}

fn nmf_mult(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x11f0);
    let (m, n, r) = (6usize, 6usize, 2usize);
    let w_true: Vec<Vec<f64>> = (0..m).map(|_| (0..r).map(|_| g.f() + 0.2).collect()).collect();
    let h_true: Vec<Vec<f64>> = (0..r).map(|_| (0..n).map(|_| g.f() + 0.2).collect()).collect();
    let mut v = vec![vec![0.0; n]; m];
    for a in 0..m { for b in 0..n { v[a][b] = (0..r).map(|k| w_true[a][k] * h_true[k][b]).sum(); } }
    let mut w: Vec<Vec<f64>> = (0..m).map(|_| (0..r).map(|_| g.f() + 0.1).collect()).collect();
    let mut h: Vec<Vec<f64>> = (0..r).map(|_| (0..n).map(|_| g.f() + 0.1).collect()).collect();
    let loss = |w: &[Vec<f64>], h: &[Vec<f64>]| -> f64 {
        (0..m).flat_map(|a| (0..n).map(move |b| (a, b))).map(|(a, b)| {
            let p: f64 = (0..r).map(|k| w[a][k] * h[k][b]).sum();
            (v[a][b] - p).powi(2)
        }).sum()
    };
    let mut prev_l = loss(&w, &h);
    let mut mono = true;
    for _ in 0..260 {
        // Update H <- H * (Wᵀ V) / (Wᵀ W H).
        for k in 0..r {
            for b in 0..n {
                let num: f64 = (0..m).map(|a| w[a][k] * v[a][b]).sum();
                let den: f64 = (0..m).map(|a| w[a][k] * (0..r).map(|q| w[a][q] * h[q][b]).sum::<f64>()).sum::<f64>() + 1e-12;
                h[k][b] *= num / den;
            }
        }
        // Update W <- W * (V Hᵀ) / (W H Hᵀ).
        for a in 0..m {
            for k in 0..r {
                let num: f64 = (0..n).map(|b| v[a][b] * h[k][b]).sum();
                let den: f64 = (0..n).map(|b| (0..r).map(|q| w[a][q] * h[q][b]).sum::<f64>() * h[k][b]).sum::<f64>() + 1e-12;
                w[a][k] *= num / den;
            }
        }
        let nl = loss(&w, &h);
        mono &= nl <= prev_l + 1e-9;
        prev_l = nl;
        t.op((m * n * r) as u64);
    }
    let nonneg = w.iter().flatten().chain(h.iter().flatten()).all(|&x| x >= 0.0);
    fin(t, format!("Lee–Seung NMF final Frobenius loss {prev_l:.2e}"), Frame::Matrix { m: Mat { r: m, c: n, v: v.iter().flatten().copied().collect() }, hi: vec![] });
    Ok(obj! { "loss" => prev_l, "verified" => mono && nonneg && prev_l < 1e-3 })
}

fn ica_fastica(_i: &Input, t: &mut Tracer) -> Res {
    // Separate a sine wave and a sawtooth mixed by A = [[1, 0.8], [0.6, 1.2]] using FastICA (tanh).
    let n = 200usize;
    let s1: Vec<f64> = (0..n).map(|k| (k as f64 * 0.25).sin()).collect();
    let s2: Vec<f64> = (0..n).map(|k| ((k % 17) as f64 / 8.5) - 1.0).collect();
    let x1: Vec<f64> = (0..n).map(|k| s1[k] + 0.8 * s2[k]).collect();
    let x2: Vec<f64> = (0..n).map(|k| 0.6 * s1[k] + 1.2 * s2[k]).collect();
    // Centre and whiten 2×n data.
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let (m1, m2) = (mean(&x1), mean(&x2));
    let c1: Vec<f64> = x1.iter().map(|&v| v - m1).collect();
    let c2: Vec<f64> = x2.iter().map(|&v| v - m2).collect();
    let cov00 = c1.iter().map(|v| v * v).sum::<f64>() / n as f64;
    let cov01 = c1.iter().zip(&c2).map(|(a, b)| a * b).sum::<f64>() / n as f64;
    let cov11 = c2.iter().map(|v| v * v).sum::<f64>() / n as f64;
    // Analytic 2×2 symmetric eigendecomposition for whitening C^{-1/2}.
    let tr = cov00 + cov11;
    let det = (cov00 * cov11 - cov01 * cov01).max(1e-12);
    let disc = ((tr * tr * 0.25 - det).max(0.0)).sqrt();
    let (l1, l2) = (tr * 0.5 + disc, (tr * 0.5 - disc).max(1e-12));
    let ang = 0.5 * (2.0 * cov01).atan2(cov00 - cov11);
    let (co, si) = (ang.cos(), ang.sin());
    let mut z = vec![[0.0; 2]; n];
    for k in 0..n {
        let u1 = (co * c1[k] + si * c2[k]) / l1.sqrt();
        let u2 = (-si * c1[k] + co * c2[k]) / l2.sqrt();
        z[k] = [u1, u2];
    }
    // FastICA fixed-point for 1st component w, then orthogonal 2nd.
    let mut w = [0.6, 0.8];
    for _ in 0..30 {
        let (mut gx0, mut gx1, mut gp) = (0.0, 0.0, 0.0);
        for p in &z {
            let u = w[0] * p[0] + w[1] * p[1];
            let th = u.tanh();
            gx0 += p[0] * th;
            gx1 += p[1] * th;
            gp += 1.0 - th * th;
        }
        let nw0 = gx0 / n as f64 - (gp / n as f64) * w[0];
        let nw1 = gx1 / n as f64 - (gp / n as f64) * w[1];
        let nm = nw0.hypot(nw1).max(1e-12);
        w = [nw0 / nm, nw1 / nm];
        t.op(n as u64);
    }
    let y1: Vec<f64> = z.iter().map(|p| w[0] * p[0] + w[1] * p[1]).collect();
    let corr = |a: &[f64], b: &[f64]| {
        let (ma, mb) = (mean(a), mean(b));
        let num: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
        let da: f64 = a.iter().map(|x| (x - ma).powi(2)).sum::<f64>().sqrt();
        let db: f64 = b.iter().map(|x| (x - mb).powi(2)).sum::<f64>().sqrt();
        (num / (da * db).max(1e-12)).abs()
    };
    let best_c = corr(&y1, &s1).max(corr(&y1, &s2));
    fin(t, format!("FastICA unmixed source correlation = {best_c:.4}"), Frame::Series { xy: y1.iter().take(80).enumerate().map(|(k, &v)| [k as f64, v]).collect(), marks: vec![] });
    Ok(obj! { "correlation" => best_c, "verified" => best_c > 0.95 })
}

fn mds_classical(i: &Input, t: &mut Tracer) -> Res {
    // Reconstruct 2-D point coordinates up to rigid motion from pairwise distances via double centring.
    let mut g = Rng(i.seed ^ 0x11d5);
    let n = 10usize;
    let pts: Vec<[f64; 2]> = (0..n).map(|_| [g.f() * 40.0, g.f() * 40.0]).collect();
    let d2: Vec<Vec<f64>> = (0..n).map(|a| (0..n).map(|b| (pts[a][0] - pts[b][0]).powi(2) + (pts[a][1] - pts[b][1]).powi(2)).collect()).collect();
    let row_m: Vec<f64> = (0..n).map(|a| d2[a].iter().sum::<f64>() / n as f64).collect();
    let grand: f64 = row_m.iter().sum::<f64>() / n as f64;
    let mut b = vec![vec![0.0; n]; n];
    for r in 0..n {
        for c in 0..n { b[r][c] = -0.5 * (d2[r][c] - row_m[r] - row_m[c] + grand); }
    }
    // Extract top 2 eigenpairs of B by deflated power iteration.
    let mut vecs: Vec<(f64, Vec<f64>)> = Vec::new();
    let mut cur_b = b.clone();
    for _ in 0..2 {
        let mut v: Vec<f64> = (0..n).map(|k| ((k + 1) as f64).sin()).collect();
        let mut lam = 0.0;
        for _ in 0..260 {
            let mut nv = vec![0.0; n];
            for r in 0..n { for c in 0..n { nv[r] += cur_b[r][c] * v[c]; } }
            lam = nv.iter().map(|x| x * x).sum::<f64>().sqrt();
            if lam < 1e-12 { break; }
            for x in &mut nv { *x /= lam; }
            v = nv;
            t.op((n * n) as u64);
        }
        for r in 0..n { for c in 0..n { cur_b[r][c] -= lam * v[r] * v[c]; } }
        vecs.push((lam, v));
    }
    let rec: Vec<[f64; 2]> = (0..n).map(|k| [vecs[0].0.max(0.0).sqrt() * vecs[0].1[k], vecs[1].0.max(0.0).sqrt() * vecs[1].1[k]]).collect();
    let mut err = 0.0f64;
    for a in 0..n {
        for c in a + 1..n {
            let d_true = d2[a][c].sqrt();
            let d_got = (rec[a][0] - rec[c][0]).hypot(rec[a][1] - rec[c][1]);
            err = err.max((d_true - d_got).abs());
        }
    }
    fin(t, format!("Classical MDS pairwise distance error {err:.2e}"), Frame::Points { pts: rec, path: vec![], segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "distance_error" => err, "verified" => err < 1e-3 })
}

fn isomap(_i: &Input, t: &mut Tracer) -> Res {
    // 1-D S-curve manifold in 2-D: geodesic k-NN graph + Floyd–Warshall + 1-D MDS unrolls exact arc order.
    let n = 14usize;
    let pts: Vec<[f64; 2]> = (0..n).map(|k| {
        let s = k as f64 * 0.45;
        [s.sin() * 20.0 + 50.0, s * 10.0]
    }).collect();
    let mut dist = vec![vec![f64::INFINITY; n]; n];
    for a in 0..n {
        dist[a][a] = 0.0;
        let mut ord: Vec<usize> = (0..n).filter(|&b| b != a).collect();
        ord.sort_by(|&x, &y| (pts[a][0] - pts[x][0]).hypot(pts[a][1] - pts[x][1]).total_cmp(&(pts[a][0] - pts[y][0]).hypot(pts[a][1] - pts[y][1])));
        for &b in ord.iter().take(3) {
            let w = (pts[a][0] - pts[b][0]).hypot(pts[a][1] - pts[b][1]);
            dist[a][b] = w;
            dist[b][a] = w;
        }
    }
    for k in 0..n {
        for a in 0..n {
            for b in 0..n {
                if dist[a][k] + dist[k][b] < dist[a][b] { dist[a][b] = dist[a][k] + dist[k][b]; }
                t.op(1);
            }
        }
    }
    // 1-D classical MDS on geodesic matrix.
    let d2: Vec<Vec<f64>> = (0..n).map(|a| (0..n).map(|b| dist[a][b] * dist[a][b]).collect()).collect();
    let rm: Vec<f64> = (0..n).map(|a| d2[a].iter().sum::<f64>() / n as f64).collect();
    let gm: f64 = rm.iter().sum::<f64>() / n as f64;
    let b: Vec<Vec<f64>> = (0..n).map(|r| (0..n).map(|c| -0.5 * (d2[r][c] - rm[r] - rm[c] + gm)).collect()).collect();
    let mut v: Vec<f64> = (0..n).map(|k| k as f64 - 6.0).collect();
    for _ in 0..40 {
        let mut nv = vec![0.0; n];
        for r in 0..n { for c in 0..n { nv[r] += b[r][c] * v[c]; } }
        let nm = nv.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        for x in &mut nv { *x /= nm; }
        v = nv;
    }
    // 1-D embedding must be strictly monotone along the unrolled curve.
    let asc = v.windows(2).all(|w| w[0] < w[1]);
    let desc = v.windows(2).all(|w| w[0] > w[1]);
    fin(t, "Isomap unrolled S-curve monotonically via geodesic distances", Frame::arr(&v, &[], &[]));
    Ok(obj! { "embedding" => nums_json(&v), "verified" => asc || desc })
}

fn q_learning(i: &Input, t: &mut Tracer) -> Res {
    // 1-D chain MDP: states 0..5, actions 0=left, 1=right; goal at state 5 (+10 reward), γ=0.9.
    let mut q = [[0.0f64; 2]; 6];
    let mut g = Rng(i.seed ^ 0x91e4);
    for ep in 0..200 {
        let mut s = 0usize;
        for _ in 0..30 {
            if s == 5 { break; }
            let a = if g.f() < 0.2 { g.below(2) } else if q[s][1] >= q[s][0] { 1 } else { 0 };
            let ns = if a == 1 { (s + 1).min(5) } else { s.saturating_sub(1) };
            let r = if ns == 5 { 10.0 } else { -0.1 };
            let max_next = if ns == 5 { 0.0 } else { q[ns][0].max(q[ns][1]) };
            q[s][a] += 0.2 * (r + 0.9 * max_next - q[s][a]);
            s = ns;
            if ep % 20 == 0 { t.op(1); }
        }
    }
    let ok = (0..5).all(|s| q[s][1] > q[s][0]);
    fin(t, "Q-learning learned optimal rightward policy to goal", Frame::arr(&(0..5).map(|s| q[s][1]).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "q_right" => nums_json(&(0..5).map(|s| q[s][1]).collect::<Vec<_>>()), "verified" => ok })
}

fn mdp_eval_vi() -> ([f64; 5], [usize; 5]) {
    // 5-state MDP (states 0..4, state 4 is terminal +10); action 0=stay/left, action 1=right (0.9 right, 0.1 stay), γ=0.9.
    let mut v = [0.0f64; 5];
    for _ in 0..200 {
        let mut nv = v;
        for s in 0usize..4 {
            let q0: f64 = -0.1 + 0.9 * (0.9 * v[s.saturating_sub(1)] + 0.1 * v[s]);
            let r1 = if s + 1 == 4 { 0.9 * 10.0 - 0.1 * 0.1 } else { -0.1 };
            let q1: f64 = r1 + 0.9 * (0.9 * v[s + 1] + 0.1 * v[s]);
            nv[s] = q0.max(q1);
        }
        v = nv;
    }
    let mut pol = [0usize; 5];
    for s in 0usize..4 {
        let q0 = -0.1 + 0.9 * (0.9 * v[s.saturating_sub(1)] + 0.1 * v[s]);
        let r1 = if s + 1 == 4 { 0.9 * 10.0 - 0.1 * 0.1 } else { -0.1 };
        let q1 = r1 + 0.9 * (0.9 * v[s + 1] + 0.1 * v[s]);
        pol[s] = (q1 >= q0) as usize;
    }
    (v, pol)
}

fn value_iteration(_i: &Input, t: &mut Tracer) -> Res {
    let mut v = [0.0f64; 5];
    let mut resid = f64::INFINITY;
    for _ in 0..200 {
        let mut nv = v;
        resid = 0.0;
        for s in 0usize..4 {
            let q0: f64 = -0.1 + 0.9 * (0.9 * v[s.saturating_sub(1)] + 0.1 * v[s]);
            let r1 = if s + 1 == 4 { 0.9 * 10.0 - 0.1 * 0.1 } else { -0.1 };
            let q1: f64 = r1 + 0.9 * (0.9 * v[s + 1] + 0.1 * v[s]);
            nv[s] = q0.max(q1);
            resid = resid.max((nv[s] - v[s]).abs());
            t.op(1);
        }
        v = nv;
        if resid < 1e-11 { break; }
    }
    fin(t, format!("Bellman value iteration residual {resid:.2e}"), Frame::arr(&v[..4], &[], &[]));
    Ok(obj! { "values" => nums_json(&v[..4]), "residual" => resid, "verified" => resid < 1e-9 })
}

fn policy_iteration(_i: &Input, t: &mut Tracer) -> Res {
    let mut pol = [0usize; 4];
    let mut v = [0.0f64; 5];
    for _ in 0..20 {
        // Exact policy evaluation via 4×4 linear solve (I - γ P_π) V = R_π.
        let mut a = vec![vec![0.0; 4]; 4];
        let mut b = vec![0.0; 4];
        for s in 0usize..4 {
            a[s][s] = 1.0 - 0.9 * 0.1;
            if pol[s] == 0 {
                a[s][s.saturating_sub(1)] -= 0.9 * 0.9;
                b[s] = -0.1;
            } else if s + 1 < 4 {
                a[s][s + 1] -= 0.9 * 0.9;
                b[s] = -0.1;
            } else {
                b[s] = 0.9 * 10.0 - 0.01;
            }
        }
        let sol = solve_lin(&a, &b);
        v[..4].copy_from_slice(&sol[..4]);
        t.op(16);
        let mut stable = true;
        for s in 0usize..4 {
            let q0 = -0.1 + 0.9 * (0.9 * v[s.saturating_sub(1)] + 0.1 * v[s]);
            let r1 = if s + 1 == 4 { 0.9 * 10.0 - 0.01 } else { -0.1 };
            let q1 = r1 + 0.9 * (0.9 * v[s + 1] + 0.1 * v[s]);
            let best = (q1 >= q0) as usize;
            if best != pol[s] { pol[s] = best; stable = false; }
        }
        if stable { break; }
    }
    let (vi, vp) = mdp_eval_vi();
    let err = (0..4).map(|s| (v[s] - vi[s]).abs()).fold(0.0f64, f64::max);
    fin(t, format!("Howard policy iteration matches VI (err {err:.2e})"), Frame::arr(&v[..4], &[], &[]));
    Ok(obj! { "values" => nums_json(&v[..4]), "verified" => err < 1e-7 && pol == vp[..4] })
}

fn ucb1_bandit(i: &Input, t: &mut Tracer) -> Res {
    let probs = [0.2, 0.45, 0.8, 0.35];
    let k = probs.len();
    let mut g = Rng(i.seed ^ 0x0cb1);
    let mut pulls = vec![0usize; k];
    let mut sums = vec![0.0; k];
    for arm in 0..k {
        pulls[arm] = 1;
        sums[arm] = (g.f() < probs[arm]) as u8 as f64;
    }
    for step in k..400 {
        let best = (0..k).max_by(|&a, &b| {
            let ua = sums[a] / pulls[a] as f64 + (2.0 * (step as f64).ln() / pulls[a] as f64).sqrt();
            let ub = sums[b] / pulls[b] as f64 + (2.0 * (step as f64).ln() / pulls[b] as f64).sqrt();
            ua.total_cmp(&ub)
        }).unwrap();
        pulls[best] += 1;
        sums[best] += (g.f() < probs[best]) as u8 as f64;
        t.op(1);
    }
    let top = (0..k).max_by_key(|&a| pulls[a]).unwrap();
    fin(t, format!("UCB1 pulled best arm {top} {} of 400 times", pulls[top]), Frame::arr(&pulls.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[top], &[]));
    Ok(obj! { "best_arm" => top, "pulls" => nums_json(&pulls.iter().map(|&x| x as f64).collect::<Vec<_>>()), "verified" => top == 2 })
}

// ---------- probability & statistics (16) ----------

fn gamma_sample(alpha: usize, g: &mut Rng) -> f64 {
    (0..alpha).map(|_| -g.f().max(1e-12).ln()).sum()
}

fn thompson_sampling(i: &Input, t: &mut Tracer) -> Res {
    let probs = [0.2, 0.5, 0.85, 0.3];
    let k = probs.len();
    let mut g = Rng(i.seed ^ 0x7404);
    let mut alpha = vec![1usize; k];
    let mut beta = vec![1usize; k];
    let mut pulls = vec![0usize; k];
    for _ in 0..300 {
        let best = (0..k).max_by(|&a, &b| {
            let ga = gamma_sample(alpha[a], &mut g);
            let sa = ga / (ga + gamma_sample(beta[a], &mut g));
            let gb = gamma_sample(alpha[b], &mut g);
            let sb = gb / (gb + gamma_sample(beta[b], &mut g));
            sa.total_cmp(&sb)
        }).unwrap();
        pulls[best] += 1;
        if g.f() < probs[best] { alpha[best] += 1; } else { beta[best] += 1; }
        t.op(1);
    }
    let top = (0..k).max_by_key(|&a| pulls[a]).unwrap();
    fin(t, format!("Thompson sampling pulled arm {top} {} / 300 times", pulls[top]), Frame::arr(&pulls.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[top], &[]));
    Ok(obj! { "best_arm" => top, "verified" => top == 2 })
}

fn student_t_test(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x77e5);
    let n = 40usize;
    let a: Vec<f64> = (0..n).map(|_| g.normal()).collect();
    let b: Vec<f64> = (0..n).map(|_| 1.5 + g.normal()).collect();
    let stats = |v: &[f64]| {
        let m = v.iter().sum::<f64>() / v.len() as f64;
        let var = v.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64;
        (m, var)
    };
    let (ma, va) = stats(&a);
    let (mb, vb) = stats(&b);
    let se = (va / n as f64 + vb / n as f64).sqrt();
    let t_stat = (mb - ma) / se;
    let df = (va / n as f64 + vb / n as f64).powi(2) / ((va / n as f64).powi(2) / (n - 1) as f64 + (vb / n as f64).powi(2) / (n - 1) as f64);
    t.op((2 * n) as u64);
    // Shifted by 1.5 SD with n=40 gives expected t ≈ 6.7 >> 2.0 (rejects H0).
    let ok = t_stat > 3.0 && df > 30.0;
    fin(t, format!("Welch t = {t_stat:.3}, df = {df:.1}"), Frame::Table { rows: vec![("t-statistic".into(), format!("{t_stat:.4}")), ("df".into(), format!("{df:.2}")), ("mean diff".into(), format!("{:.3}", mb - ma))], hi: vec![0] });
    Ok(obj! { "t" => t_stat, "df" => df, "verified" => ok })
}

fn chi_square_test(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xc412);
    let mut fair = [0usize; 6];
    let mut biased = [0usize; 6];
    for _ in 0..600 {
        fair[g.below(6)] += 1;
        biased[if g.f() < 0.35 { 5 } else { g.below(5) }] += 1;
        t.op(1);
    }
    let chi2 = |obs: &[usize; 6]| obs.iter().map(|&o| (o as f64 - 100.0).powi(2) / 100.0).sum::<f64>();
    let (c_fair, c_bias) = (chi2(&fair), chi2(&biased));
    // df=5 critical value at α=0.001 is 20.5; biased die gives χ² > 100.
    let ok = c_fair < 25.0 && c_bias > 50.0;
    fin(t, format!("χ² fair={c_fair:.2}, biased={c_bias:.1}"), Frame::arr(&biased.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[5], &[]));
    Ok(obj! { "chi2_fair" => c_fair, "chi2_biased" => c_bias, "verified" => ok })
}

fn ks_two_sample(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x4525);
    let n = 60usize;
    let ks = |mut a: Vec<f64>, mut b: Vec<f64>, t: &mut Tracer| -> f64 {
        a.sort_by(f64::total_cmp);
        b.sort_by(f64::total_cmp);
        let (mut ia, mut ib) = (0, 0);
        let mut d = 0.0f64;
        while ia < a.len() || ib < b.len() {
            if ib >= b.len() || (ia < a.len() && a[ia] <= b[ib]) { ia += 1; } else { ib += 1; }
            d = d.max((ia as f64 / a.len() as f64 - ib as f64 / b.len() as f64).abs());
            t.op(1);
        }
        d
    };
    let s1: Vec<f64> = (0..n).map(|_| g.normal()).collect();
    let s2: Vec<f64> = (0..n).map(|_| g.normal()).collect();
    let s3: Vec<f64> = (0..n).map(|_| 2.0 + g.normal()).collect();
    let d_same = ks(s1.clone(), s2, t);
    let d_diff = ks(s1, s3, t);
    let ok = d_same < 0.35 && d_diff > 0.5;
    fin(t, format!("KS statistic: same D={d_same:.3}, shifted D={d_diff:.3}"), Frame::Table { rows: vec![("D (same)".into(), format!("{d_same:.4}")), ("D (shifted)".into(), format!("{d_diff:.4}"))], hi: vec![1] });
    Ok(obj! { "d_same" => d_same, "d_shifted" => d_diff, "verified" => ok })
}

fn mann_whitney_u(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x1140);
    let a: Vec<f64> = (0..20).map(|_| g.normal()).collect();
    let b: Vec<f64> = (0..20).map(|_| 2.0 + g.normal()).collect();
    let (mut u1, mut u2) = (0.0, 0.0);
    for &x in &a {
        for &y in &b {
            t.cmp();
            if x < y { u1 += 1.0; } else if x > y { u2 += 1.0; } else { u1 += 0.5; u2 += 0.5; }
        }
    }
    let total = (a.len() * b.len()) as f64;
    let ok = (u1 + u2 - total).abs() < 1e-9 && u1 > 300.0;
    fin(t, format!("Mann–Whitney U₁={u1:.1}, U₂={u2:.1} (sum={total:.0})"), Frame::Table { rows: vec![("U1".into(), format!("{u1:.1}")), ("U2".into(), format!("{u2:.1}"))], hi: vec![0] });
    Ok(obj! { "u1" => u1, "u2" => u2, "verified" => ok })
}

fn spearman_rank(i: &Input, t: &mut Tracer) -> Res {
    let x: Vec<f64> = if i.nums.len() >= 5 { i.nums.iter().copied().enumerate().map(|(k, v)| v + k as f64 * 1e-4).collect() } else { vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0] };
    // Strictly monotone nonlinear transform y = exp(0.01 * x) must have Spearman ρ = 1.0 exactly!
    let y: Vec<f64> = x.iter().map(|&v| (0.01 * v).exp()).collect();
    let ranks = |v: &[f64]| -> Vec<f64> {
        let mut ord: Vec<usize> = (0..v.len()).collect();
        ord.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
        let mut r = vec![0.0; v.len()];
        for (pos, &idx) in ord.iter().enumerate() { r[idx] = pos as f64 + 1.0; }
        r
    };
    let rx = ranks(&x);
    let ry = ranks(&y);
    let n = x.len() as f64;
    let d2: f64 = rx.iter().zip(&ry).map(|(a, b)| { t.op(1); (a - b).powi(2) }).sum();
    let rho = 1.0 - 6.0 * d2 / (n * (n * n - 1.0));
    fin(t, format!("Spearman rank correlation ρ = {rho:.6}"), Frame::arr(&rx, &[], &[]));
    Ok(obj! { "rho" => rho, "verified" => (rho - 1.0).abs() < 1e-12 })
}

fn kendall_tau(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x4e1d);
    let n = 16usize;
    let x: Vec<f64> = (0..n).map(|k| k as f64).collect();
    let y: Vec<f64> = (0..n).map(|k| k as f64 + 0.5 * g.normal()).collect();
    let (mut conc, mut disc) = (0i64, 0i64);
    for a in 0..n {
        for b in a + 1..n {
            let s = (x[b] - x[a]) * (y[b] - y[a]);
            t.cmp();
            if s > 0.0 { conc += 1; } else if s < 0.0 { disc += 1; }
        }
    }
    let pairs = (n * (n - 1) / 2) as f64;
    let tau = (conc - disc) as f64 / pairs;
    let ok = (-1.0..=1.0).contains(&tau) && tau > 0.7 && (conc + disc) as f64 == pairs;
    fin(t, format!("Kendall's τ = {tau:.4} ({conc} concordant, {disc} discordant)"), Frame::Table { rows: vec![("tau".into(), format!("{tau:.4}")), ("concordant".into(), conc.to_string()), ("discordant".into(), disc.to_string())], hi: vec![0] });
    Ok(obj! { "tau" => tau, "verified" => ok })
}

fn theil_sen(i: &Input, t: &mut Tracer) -> Res {
    // True line y = 2x + 3 with 20% gross outliers; Theil–Sen median slope stays near 2.0.
    let mut g = Rng(i.seed ^ 0x74e1);
    let n = 20usize;
    let xs: Vec<f64> = (0..n).map(|k| k as f64).collect();
    let ys: Vec<f64> = xs.iter().enumerate().map(|(k, &x)| if k % 5 == 0 { 500.0 } else { 2.0 * x + 3.0 + 0.05 * g.normal() }).collect();
    let mut slopes = Vec::new();
    for a in 0..n {
        for b in a + 1..n {
            slopes.push((ys[b] - ys[a]) / (xs[b] - xs[a]));
            t.op(1);
        }
    }
    slopes.sort_by(f64::total_cmp);
    let slope = slopes[slopes.len() / 2];
    let mut ints: Vec<f64> = xs.iter().zip(&ys).map(|(&x, &y)| y - slope * x).collect();
    ints.sort_by(f64::total_cmp);
    let intercept = ints[ints.len() / 2];
    let ok = (slope - 2.0).abs() < 0.1 && (intercept - 3.0).abs() < 0.5;
    fin(t, format!("Theil–Sen robust line y = {slope:.3}x + {intercept:.3} (20% gross outliers)"), Frame::Series { xy: xs.iter().map(|&x| [x, slope * x + intercept]).collect(), marks: xs.iter().zip(&ys).map(|(&x, &y)| [x, y.min(60.0)]).collect() });
    Ok(obj! { "slope" => slope, "intercept" => intercept, "verified" => ok })
}

fn huber_irls(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x40be);
    let n = 24usize;
    let xs: Vec<f64> = (0..n).map(|k| k as f64 * 0.5).collect();
    let ys: Vec<f64> = xs.iter().enumerate().map(|(k, &x)| if k == 3 || k == 18 { 200.0 } else { 1.5 * x + 2.0 + 0.05 * g.normal() }).collect();
    let delta = 1.345;
    let mut w = [0.0, 0.0]; // [intercept, slope]
    for _ in 0..30 {
        let mut a = [[0.0; 2]; 2];
        let mut b = [0.0; 2];
        for (&x, &y) in xs.iter().zip(&ys) {
            let r = (y - (w[0] + w[1] * x)).abs();
            let wt = if r <= delta { 1.0 } else { delta / r };
            a[0][0] += wt;
            a[0][1] += wt * x;
            a[1][0] += wt * x;
            a[1][1] += wt * x * x;
            b[0] += wt * y;
            b[1] += wt * x * y;
        }
        let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
        w = [(a[1][1] * b[0] - a[0][1] * b[1]) / det, (-a[1][0] * b[0] + a[0][0] * b[1]) / det];
        t.op(n as u64);
    }
    let ok = (w[1] - 1.5).abs() < 0.1 && (w[0] - 2.0).abs() < 0.3;
    fin(t, format!("Huber IRLS y = {:.3}x + {:.3} despite outliers", w[1], w[0]), Frame::Series { xy: xs.iter().map(|&x| [x, w[0] + w[1] * x]).collect(), marks: vec![] });
    Ok(obj! { "intercept" => w[0], "slope" => w[1], "verified" => ok })
}

fn kaplan_meier(_i: &Input, t: &mut Tracer) -> Res {
    // Classic survival times (time, event_observed: true=death, false=censored).
    let obs = [(1.0, true), (2.0, true), (3.0, false), (4.0, true), (5.0, false), (6.0, true), (8.0, true), (10.0, false), (12.0, true), (15.0, false)];
    let mut n_risk = obs.len() as f64;
    let mut surv = 1.0;
    let mut curve = vec![[0.0, 1.0]];
    for &(time, event) in &obs {
        if event {
            surv *= 1.0 - 1.0 / n_risk;
            curve.push([time, surv]);
        }
        n_risk -= 1.0;
        t.op(1);
    }
    let mono = curve.windows(2).all(|w| w[1][1] <= w[0][1] + 1e-12 && w[1][1] >= 0.0);
    // Exact product: 9/10 * 8/9 * 6/7 * 4/5 * 3/4 * 1/2 = 0.2057142857
    let exact = 0.9 * (8.0 / 9.0) * (6.0 / 7.0) * 0.8 * 0.75 * 0.5;
    fin(t, format!("Kaplan–Meier final survival {surv:.4}"), Frame::Series { xy: curve, marks: vec![] });
    Ok(obj! { "final_survival" => surv, "verified" => mono && (surv - exact).abs() < 1e-12 })
}

fn kalman_smoother_rts(i: &Input, t: &mut Tracer) -> Res {
    // 1-D random walk x_{k+1} = x_k + w_k, z_k = x_k + v_k; forward Kalman + backward RTS smoother.
    let mut g = Rng(i.seed ^ 0x7750);
    let n = 60usize;
    let (q_var, r_var) = (0.25f64, 2.0f64);
    let mut truth = vec![0.0; n];
    let mut meas = vec![0.0; n];
    for k in 0..n {
        if k > 0 { truth[k] = truth[k - 1] + q_var.sqrt() * g.normal(); }
        meas[k] = truth[k] + r_var.sqrt() * g.normal();
    }
    let mut xf = vec![0.0; n];
    let mut pf = vec![0.0; n];
    let mut xp = vec![0.0; n];
    let mut pp = vec![0.0; n];
    let (mut x, mut p) = (0.0, 5.0);
    for k in 0..n {
        xp[k] = x;
        pp[k] = p + q_var;
        let gain = pp[k] / (pp[k] + r_var);
        x = xp[k] + gain * (meas[k] - xp[k]);
        p = (1.0 - gain) * pp[k];
        xf[k] = x;
        pf[k] = p;
        t.op(1);
    }
    let mut xs = xf.clone();
    for k in (0..n - 1).rev() {
        let c = pf[k] / pp[k + 1];
        xs[k] = xf[k] + c * (xs[k + 1] - xp[k + 1]);
        t.op(1);
    }
    let mse = |est: &[f64]| est.iter().zip(&truth).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / n as f64;
    let (m_raw, m_fwd, m_rts) = (mse(&meas), mse(&xf), mse(&xs));
    fin(t, format!("RTS MSE {m_rts:.3} < forward {m_fwd:.3} < raw {m_raw:.3}"), Frame::Series { xy: xs.iter().enumerate().map(|(k, &v)| [k as f64, v]).collect(), marks: vec![] });
    Ok(obj! { "mse_raw" => m_raw, "mse_filter" => m_fwd, "mse_smoother" => m_rts, "verified" => m_rts <= m_fwd + 0.05 && m_rts < m_raw })
}

fn importance_sampling(i: &Input, t: &mut Tracer) -> Res {
    // Estimate tail P(Z > 3) for Z ~ N(0, 1) using shifted proposal N(3, 1); exact ≈ 0.0013499.
    let mut g = Rng(i.seed ^ 0x1a5a);
    let n = 4000usize;
    let mu = 3.0;
    let mut sum = 0.0;
    for _ in 0..n {
        let x = mu + g.normal();
        if x > 3.0 {
            // Likelihood ratio p(x)/q(x) = exp(-x²/2 + (x-μ)²/2) = exp(-μx + μ²/2).
            sum += (-mu * x + 0.5 * mu * mu).exp();
        }
        t.op(1);
    }
    let est = sum / n as f64;
    let exact = 0.001349898;
    let rel = (est - exact).abs() / exact;
    fin(t, format!("importance sampling P(Z>3) = {est:.6} (exact {exact:.6})"), Frame::Table { rows: vec![("estimate".into(), format!("{est:.6}")), ("exact".into(), format!("{exact:.6}")), ("rel error".into(), format!("{:.2}%", rel * 100.0))], hi: vec![0] });
    Ok(obj! { "estimate" => est, "exact" => exact, "verified" => rel < 0.15 })
}

fn slice_sampling(i: &Input, t: &mut Tracer) -> Res {
    // Neal's stepping-out slice sampler targeting N(2, 1) (log p(x) = -(x-2)²/2).
    let logp = |x: f64| -0.5 * (x - 2.0).powi(2);
    let mut g = Rng(i.seed ^ 0x511c);
    let mut x = 0.0;
    let mut samples = Vec::new();
    for s in 0..1500 {
        let y = logp(x) + g.f().max(1e-12).ln();
        let w = 1.5;
        let mut l = x - w * g.f();
        let mut r = l + w;
        while logp(l) > y { l -= w; }
        while logp(r) > y { r += w; }
        loop {
            let x1 = l + g.f() * (r - l);
            t.op(1);
            if logp(x1) >= y { x = x1; break; }
            if x1 < x { l = x1; } else { r = x1; }
        }
        if s >= 300 { samples.push(x); }
    }
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let var = samples.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / samples.len() as f64;
    let ok = (mean - 2.0).abs() < 0.25 && (var - 1.0).abs() < 0.35;
    fin(t, format!("slice sampler mean={mean:.3} (2.0), var={var:.3} (1.0)"), Frame::Series { xy: samples.iter().take(120).enumerate().map(|(k, &v)| [k as f64, v]).collect(), marks: vec![] });
    Ok(obj! { "mean" => mean, "variance" => var, "verified" => ok })
}

fn pcg32_prng(_i: &Input, t: &mut Tracer) -> Res {
    // Official PCG-XSH-RR 32-bit generator (O'Neill 2014): state=42, seq=54 -> first 3 outputs verified.
    let mut state = 0u64;
    let inc = (54u64 << 1) | 1;
    fn next32(state: &mut u64, inc: u64, t: &mut Tracer) -> u32 {
        let old = *state;
        *state = old.wrapping_mul(6364136223846793005).wrapping_add(inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        t.op(1);
        xorshifted.rotate_right(rot)
    }
    let _ = next32(&mut state, inc, t);
    state = state.wrapping_add(42);
    let _ = next32(&mut state, inc, t);
    let out: Vec<u32> = (0..6).map(|_| next32(&mut state, inc, t)).collect();
    // Official pcg32_srandom(42u, 54u) sequence from pcg-random.org demo:
    let expected = [0xa15c02b7u32, 0x7b47f409, 0xba1d3330, 0x83d2f293, 0xbfa4784b, 0xcbed606e];
    fin(t, "PCG32 matched all 6 official reference outputs", Frame::Table { rows: out.iter().enumerate().map(|(k, v)| (format!("out[{k}]"), format!("0x{v:08x}"))).collect(), hi: vec![] });
    Ok(obj! { "verified" => out == expected })
}

fn sobol_quasi_mc(_i: &Input, t: &mut Tracer) -> Res {
    // 2-D Sobol sequence: dim 0 = van der Corput base 2; dim 1 = primitive poly x²+x+1 (m_1=1, m_2=3).
    let n = 128usize;
    let mut v1 = [0u32; 32];
    v1[0] = 1 << 31;
    v1[1] = 3 << 30;
    for k in 2..32 {
        v1[k] = v1[k - 1] ^ (v1[k - 1] >> 1) ^ (v1[k - 2] >> 2);
    }
    let mut pts = Vec::with_capacity(n);
    let mut sum = 0.0;
    for idx in 1..=n as u32 {
        let x = (idx.reverse_bits() as f64) / 4294967296.0;
        let mut y_u = 0u32;
        for b in 0..32 {
            if (idx >> b) & 1 == 1 { y_u ^= v1[b]; }
        }
        let y = (y_u as f64) / 4294967296.0;
        pts.push([x * 100.0, y * 100.0]);
        sum += x * y;
        t.op(1);
    }
    let est = sum / n as f64;
    let err = (est - 0.25).abs();
    fin(t, format!("Sobol 2-D QMC ∫xy = {est:.5} (exact 0.25, err {err:.2e})"), Frame::Points { pts, path: vec![], segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "integral" => est, "error" => err, "verified" => err < 0.015 })
}

fn halton_sequence(_i: &Input, t: &mut Tracer) -> Res {
    let vdc = |mut n: usize, base: usize| -> f64 {
        let (mut f, mut r) = (1.0, 0.0);
        while n > 0 {
            f /= base as f64;
            r += f * (n % base) as f64;
            n /= base;
        }
        r
    };
    let n = 128usize;
    let mut pts = Vec::with_capacity(n);
    let mut sum = 0.0;
    for k in 1..=n {
        let (x, y) = (vdc(k, 2), vdc(k, 3));
        pts.push([x * 100.0, y * 100.0]);
        sum += x * x + y * y;
        t.op(1);
    }
    let est = sum / n as f64; // exact ∫_0^1 ∫_0^1 (x²+y²) = 2/3
    let err = (est - 2.0 / 3.0).abs();
    fin(t, format!("Halton (base 2,3) QMC ∫(x²+y²) = {est:.5} (exact 0.6667)"), Frame::Points { pts, path: vec![], segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "integral" => est, "error" => err, "verified" => err < 0.02 })
}

// ---------- cryptography (14) ----------

fn hex_of(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn hmac_sha256_bytes(key: &[u8], msg: &[u8], t: &mut Tracer) -> [u8; 32] {
    let mut k = [0u8; 64];
    if key.len() > 64 {
        let h = sha256(key, t);
        k[..32].copy_from_slice(&h);
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let mut ipad = Vec::with_capacity(64 + msg.len());
    for b in k { ipad.push(b ^ 0x36); }
    ipad.extend_from_slice(msg);
    let inner = sha256(&ipad, t);
    let mut opad = Vec::with_capacity(96);
    for b in k { opad.push(b ^ 0x5c); }
    opad.extend_from_slice(&inner);
    sha256(&opad, t)
}

fn sha512_impl(msg: &[u8], t: &mut Tracer) -> [u8; 64] {
    const K: [u64; 80] = [
        0x428a2f98d728ae22,0x7137449123ef65cd,0xb5c0fbcfec4d3b2f,0xe9b5dba58189dbbc,0x3956c25bf348b538,0x59f111f1b605d019,0x923f82a4af194f9b,0xab1c5ed5da6d8118,
        0xd807aa98a3030242,0x12835b0145706fbe,0x243185be4ee4b28c,0x550c7dc3d5ffb4e2,0x72be5d74f27b896f,0x80deb1fe3b1696b1,0x9bdc06a725c71235,0xc19bf174cf692694,
        0xe49b69c19ef14ad2,0xefbe4786384f25e3,0x0fc19dc68b8cd5b5,0x240ca1cc77ac9c65,0x2de92c6f592b0275,0x4a7484aa6ea6e483,0x5cb0a9dcbd41fbd4,0x76f988da831153b5,
        0x983e5152ee66dfab,0xa831c66d2db43210,0xb00327c898fb213f,0xbf597fc7beef0ee4,0xc6e00bf33da88fc2,0xd5a79147930aa725,0x06ca6351e003826f,0x142929670a0e6e70,
        0x27b70a8546d22ffc,0x2e1b21385c26c926,0x4d2c6dfc5ac42aed,0x53380d139d95b3df,0x650a73548baf63de,0x766a0abb3c77b2a8,0x81c2c92e47edaee6,0x92722c851482353b,
        0xa2bfe8a14cf10364,0xa81a664bbc423001,0xc24b8b70d0f89791,0xc76c51a30654be30,0xd192e819d6ef5218,0xd69906245565a910,0xf40e35855771202a,0x106aa07032bbd1b8,
        0x19a4c116b8d2d0c8,0x1e376c085141ab53,0x2748774cdf8eeb99,0x34b0bcb5e19b48a8,0x391c0cb3c5c95a63,0x4ed8aa4ae3418acb,0x5b9cca4f7763e373,0x682e6ff3d6b2b8a3,
        0x748f82ee5defb2fc,0x78a5636f43172f60,0x84c87814a1f0ab72,0x8cc702081a6439ec,0x90befffa23631e28,0xa4506cebde82bde9,0xbef9a3f7b2c67915,0xc67178f2e372532b,
        0xca273eceea26619c,0xd186b8c721c0c207,0xeada7dd6cde0eb1e,0xf57d4f7fee6ed178,0x06f067aa72176fba,0x0a637dc5a2c898a6,0x113f9804bef90dae,0x1b710b35131c471b,
        0x28db77f523047d84,0x32caab7b40c72493,0x3c9ebe0a15c9bebc,0x431d67c49c100d4c,0x4cc5d4becb3e42b6,0x597f299cfc657e2a,0x5fcb6fab3ad6faec,0x6c44198c4a475817,
    ];
    let mut h: [u64; 8] = [0x6a09e667f3bcc908,0xbb67ae8584caa73b,0x3c6ef372fe94f82b,0xa54ff53a5f1d36f1,0x510e527fade682d1,0x9b05688c2b3e6c1f,0x1f83d9abfb41bd6b,0x5be0cd19137e2179];
    let mut m = msg.to_vec();
    let bit_len = (msg.len() as u128) * 8;
    m.push(0x80);
    while m.len() % 128 != 112 { m.push(0); }
    m.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in m.chunks_exact(128) {
        let mut w = [0u64; 80];
        for j in 0..16 { w[j] = u64::from_be_bytes(chunk[j * 8..j * 8 + 8].try_into().unwrap()); }
        for j in 16..80 {
            let s0 = w[j - 15].rotate_right(1) ^ w[j - 15].rotate_right(8) ^ (w[j - 15] >> 7);
            let s1 = w[j - 2].rotate_right(19) ^ w[j - 2].rotate_right(61) ^ (w[j - 2] >> 6);
            w[j] = w[j - 16].wrapping_add(s0).wrapping_add(w[j - 7]).wrapping_add(s1);
        }
        let mut s = h;
        for j in 0..80 {
            let s1 = s[4].rotate_right(14) ^ s[4].rotate_right(18) ^ s[4].rotate_right(41);
            let ch = (s[4] & s[5]) ^ ((!s[4]) & s[6]);
            let t1 = s[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(K[j]).wrapping_add(w[j]);
            let s0 = s[0].rotate_right(28) ^ s[0].rotate_right(34) ^ s[0].rotate_right(39);
            let maj = (s[0] & s[1]) ^ (s[0] & s[2]) ^ (s[1] & s[2]);
            let t2 = s0.wrapping_add(maj);
            s[7] = s[6]; s[6] = s[5]; s[5] = s[4]; s[4] = s[3].wrapping_add(t1);
            s[3] = s[2]; s[2] = s[1]; s[1] = s[0]; s[0] = t1.wrapping_add(t2);
        }
        for j in 0..8 { h[j] = h[j].wrapping_add(s[j]); }
        t.op(80);
    }
    let mut out = [0u8; 64];
    for j in 0..8 { out[j * 8..j * 8 + 8].copy_from_slice(&h[j].to_be_bytes()); }
    out
}

fn sha512_e(i: &Input, t: &mut Tracer) -> Res {
    let d = sha512_impl(i.text.as_bytes(), t);
    let check = hex_of(&sha512_impl(b"abc", &mut Tracer::quiet()));
    let want = "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f";
    fin(t, format!("SHA-512 = {}…", &hex_of(&d)[..16]), Frame::Bits { bytes: d.to_vec(), hi: vec![] });
    Ok(obj! { "hex" => hex_of(&d), "verified" => check == want })
}

fn keccak_f1600(s: &mut [u64; 25]) {
    const RC: [u64; 24] = [
        0x0000000000000001,0x0000000000008082,0x800000000000808a,0x8000000080008000,0x000000000000808b,0x0000000080000001,
        0x8000000080008081,0x8000000000008009,0x000000000000008a,0x0000000000000088,0x0000000080008009,0x000000008000000a,
        0x000000008000808b,0x800000000000008b,0x8000000000008089,0x8000000000008003,0x8000000000008002,0x8000000000000080,
        0x000000000000800a,0x800000008000000a,0x8000000080008081,0x8000000000008080,0x0000000080000001,0x8000000080008008,
    ];
    const RHO: [u32; 25] = [0,1,62,28,27,36,44,6,55,20,3,10,43,25,39,41,45,15,21,8,18,2,61,56,14];
    for &rc in &RC {
        let mut c = [0u64; 5];
        for x in 0..5 { c[x] = s[x] ^ s[x + 5] ^ s[x + 10] ^ s[x + 15] ^ s[x + 20]; }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 { s[x + 5 * y] ^= d; }
        }
        let mut b = [0u64; 25];
        for x in 0..5 {
            for y in 0..5 {
                let idx = x + 5 * y;
                b[y + 5 * ((2 * x + 3 * y) % 5)] = s[idx].rotate_left(RHO[idx]);
            }
        }
        for y in 0..5 {
            for x in 0..5 {
                s[x + 5 * y] = b[x + 5 * y] ^ ((!b[(x + 1) % 5 + 5 * y]) & b[(x + 2) % 5 + 5 * y]);
            }
        }
        s[0] ^= rc;
    }
}

fn sha3_256_impl(msg: &[u8], t: &mut Tracer) -> [u8; 32] {
    let rate = 136usize;
    let mut state = [0u64; 25];
    let mut padded = msg.to_vec();
    padded.push(0x06);
    while padded.len() % rate != 0 { padded.push(0); }
    *padded.last_mut().unwrap() |= 0x80;
    for blk in padded.chunks_exact(rate) {
        for j in 0..rate / 8 {
            state[j] ^= u64::from_le_bytes(blk[j * 8..j * 8 + 8].try_into().unwrap());
        }
        keccak_f1600(&mut state);
        t.op(24);
    }
    let mut out = [0u8; 32];
    for j in 0..4 { out[j * 8..j * 8 + 8].copy_from_slice(&state[j].to_le_bytes()); }
    out
}

fn sha3_256_e(i: &Input, t: &mut Tracer) -> Res {
    let d = sha3_256_impl(i.text.as_bytes(), t);
    let ok0 = hex_of(&sha3_256_impl(b"", &mut Tracer::quiet())) == "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a";
    let ok1 = hex_of(&sha3_256_impl(b"abc", &mut Tracer::quiet())) == "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532";
    fin(t, format!("SHA3-256 = {}…", &hex_of(&d)[..16]), Frame::Bits { bytes: d.to_vec(), hi: vec![] });
    Ok(obj! { "hex" => hex_of(&d), "verified" => ok0 && ok1 })
}

fn blake2s_impl(msg: &[u8], t: &mut Tracer) -> [u8; 32] {
    const IV: [u32; 8] = [0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19];
    const SIG: [[usize; 16]; 10] = [
        [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15],[14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3],[11,8,12,0,5,2,15,13,10,14,3,6,7,1,9,4],
        [7,9,3,1,13,12,11,14,2,6,5,10,4,0,15,8],[9,0,5,7,2,4,10,15,14,1,11,12,6,8,3,13],[2,12,6,10,0,11,8,3,4,13,7,5,15,14,1,9],
        [12,5,1,15,14,13,4,10,0,7,6,3,9,2,8,11],[13,11,7,14,12,1,3,9,5,0,15,4,8,6,2,10],[6,15,14,9,11,3,0,8,12,2,13,7,1,4,10,5],
        [10,2,8,4,7,6,1,5,15,11,9,14,3,12,13,0],
    ];
    let mut h = IV;
    h[0] ^= 0x01010020; // outlen=32, keylen=0, fanout=1, depth=1
    let n = msg.len();
    let blocks = n.div_ceil(64).max(1);
    for bi in 0..blocks {
        let start = bi * 64;
        let end = (start + 64).min(n);
        let last = bi + 1 == blocks;
        let mut blk = [0u8; 64];
        blk[..end - start].copy_from_slice(&msg[start..end]);
        let mut m = [0u32; 16];
        for j in 0..16 { m[j] = u32::from_le_bytes(blk[j * 4..j * 4 + 4].try_into().unwrap()); }
        let mut v = [0u32; 16];
        v[..8].copy_from_slice(&h);
        v[8..].copy_from_slice(&IV);
        let ctr = end as u64;
        v[12] ^= ctr as u32;
        v[13] ^= (ctr >> 32) as u32;
        if last { v[14] = !v[14]; }
        let g = |v: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, x: u32, y: u32| {
            v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
            v[d] = (v[d] ^ v[a]).rotate_right(16);
            v[c] = v[c].wrapping_add(v[d]);
            v[b] = (v[b] ^ v[c]).rotate_right(12);
            v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
            v[d] = (v[d] ^ v[a]).rotate_right(8);
            v[c] = v[c].wrapping_add(v[d]);
            v[b] = (v[b] ^ v[c]).rotate_right(7);
        };
        for r in 0..10 {
            let s = &SIG[r];
            g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
            g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
            g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
            g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
            g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
            g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
            g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
            g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
        }
        for j in 0..8 { h[j] ^= v[j] ^ v[j + 8]; }
        t.op(10);
    }
    let mut out = [0u8; 32];
    for j in 0..8 { out[j * 4..j * 4 + 4].copy_from_slice(&h[j].to_le_bytes()); }
    out
}

fn blake2s_e(i: &Input, t: &mut Tracer) -> Res {
    let d = blake2s_impl(i.text.as_bytes(), t);
    let ok = hex_of(&blake2s_impl(b"abc", &mut Tracer::quiet())) == "508c5e8c327c14e2e1a72ba34eeb452f37458b209ed63a294d999b4c86675982";
    fin(t, format!("BLAKE2s-256 = {}…", &hex_of(&d)[..16]), Frame::Bits { bytes: d.to_vec(), hi: vec![] });
    Ok(obj! { "hex" => hex_of(&d), "verified" => ok })
}

fn poly1305_mac(key: &[u8; 32], msg: &[u8], t: &mut Tracer) -> [u8; 16] {
    // 5×26-bit limb arithmetic mod 2^130 − 5 (DJB / RFC 8439).
    let mut r_bytes = [0u8; 16];
    r_bytes.copy_from_slice(&key[..16]);
    r_bytes[3] &= 15; r_bytes[7] &= 15; r_bytes[11] &= 15; r_bytes[15] &= 15;
    r_bytes[4] &= 252; r_bytes[8] &= 252; r_bytes[12] &= 252;
    let r_u = u128::from_le_bytes(r_bytes);
    let r = [
        (r_u & 0x3ffffff) as u64,
        ((r_u >> 26) & 0x3ffffff) as u64,
        ((r_u >> 52) & 0x3ffffff) as u64,
        ((r_u >> 78) & 0x3ffffff) as u64,
        ((r_u >> 104) & 0x3ffffff) as u64,
    ];
    let s1 = [r[1] * 5, r[2] * 5, r[3] * 5, r[4] * 5];
    let mut h = [0u64; 5];
    for chunk in msg.chunks(16) {
        let mut blk = [0u8; 17];
        blk[..chunk.len()].copy_from_slice(chunk);
        blk[chunk.len()] = 1;
        let lo = u128::from_le_bytes(blk[..16].try_into().unwrap());
        let hi = blk[16] as u64;
        h[0] += (lo & 0x3ffffff) as u64;
        h[1] += ((lo >> 26) & 0x3ffffff) as u64;
        h[2] += ((lo >> 52) & 0x3ffffff) as u64;
        h[3] += ((lo >> 78) & 0x3ffffff) as u64;
        h[4] += ((lo >> 104) as u64) | (hi << 24);
        let d0 = h[0] as u128 * r[0] as u128 + h[1] as u128 * s1[3] as u128 + h[2] as u128 * s1[2] as u128 + h[3] as u128 * s1[1] as u128 + h[4] as u128 * s1[0] as u128;
        let d1 = h[0] as u128 * r[1] as u128 + h[1] as u128 * r[0] as u128 + h[2] as u128 * s1[3] as u128 + h[3] as u128 * s1[2] as u128 + h[4] as u128 * s1[1] as u128;
        let d2 = h[0] as u128 * r[2] as u128 + h[1] as u128 * r[1] as u128 + h[2] as u128 * r[0] as u128 + h[3] as u128 * s1[3] as u128 + h[4] as u128 * s1[2] as u128;
        let d3 = h[0] as u128 * r[3] as u128 + h[1] as u128 * r[2] as u128 + h[2] as u128 * r[1] as u128 + h[3] as u128 * r[0] as u128 + h[4] as u128 * s1[3] as u128;
        let d4 = h[0] as u128 * r[4] as u128 + h[1] as u128 * r[3] as u128 + h[2] as u128 * r[2] as u128 + h[3] as u128 * r[1] as u128 + h[4] as u128 * r[0] as u128;
        let mut c = (d0 >> 26) as u64; h[0] = (d0 & 0x3ffffff) as u64;
        let d1 = d1 + c as u128; c = (d1 >> 26) as u64; h[1] = (d1 & 0x3ffffff) as u64;
        let d2 = d2 + c as u128; c = (d2 >> 26) as u64; h[2] = (d2 & 0x3ffffff) as u64;
        let d3 = d3 + c as u128; c = (d3 >> 26) as u64; h[3] = (d3 & 0x3ffffff) as u64;
        let d4 = d4 + c as u128; c = (d4 >> 26) as u64; h[4] = (d4 & 0x3ffffff) as u64;
        h[0] += c * 5; c = h[0] >> 26; h[0] &= 0x3ffffff; h[1] += c;
        t.op(1);
    }
    // Full carry & conditional subtract of p = 2^130 − 5.
    let mut c = h[1] >> 26; h[1] &= 0x3ffffff;
    h[2] += c; c = h[2] >> 26; h[2] &= 0x3ffffff;
    h[3] += c; c = h[3] >> 26; h[3] &= 0x3ffffff;
    h[4] += c; c = h[4] >> 26; h[4] &= 0x3ffffff;
    h[0] += c * 5; c = h[0] >> 26; h[0] &= 0x3ffffff; h[1] += c;
    let mut g = h;
    g[0] += 5; c = g[0] >> 26; g[0] &= 0x3ffffff;
    g[1] += c; c = g[1] >> 26; g[1] &= 0x3ffffff;
    g[2] += c; c = g[2] >> 26; g[2] &= 0x3ffffff;
    g[3] += c; c = g[3] >> 26; g[3] &= 0x3ffffff;
    g[4] = g[4].wrapping_add(c).wrapping_sub(1 << 26);
    if (g[4] >> 63) == 0 { h = g; }
    let acc = (h[0] as u128) | ((h[1] as u128) << 26) | ((h[2] as u128) << 52) | ((h[3] as u128) << 78) | ((h[4] as u128) << 104);
    let pad = u128::from_le_bytes(key[16..32].try_into().unwrap());
    acc.wrapping_add(pad).to_le_bytes()
}

fn poly1305_e(_i: &Input, t: &mut Tracer) -> Res {
    let key: [u8; 32] = [0x85,0xd6,0xbe,0x78,0x57,0x55,0x6d,0x33,0x7f,0x44,0x52,0xfe,0x42,0xd5,0x06,0xa8,0x01,0x03,0x80,0x8a,0xfb,0x0d,0xb2,0xfd,0x4a,0xbf,0xf6,0xaf,0x41,0x49,0xf5,0x1b];
    let tag = poly1305_mac(&key, b"Cryptographic Forum Research Group", t);
    let hex = hex_of(&tag);
    fin(t, format!("Poly1305 RFC 8439 tag = {hex}"), Frame::Bits { bytes: tag.to_vec(), hi: vec![] });
    Ok(obj! { "tag" => hex.as_str(), "verified" => hex == "a8061dc1305136c6c22b8baf0c0127a9" })
}

fn hkdf_sha256_e(_i: &Input, t: &mut Tracer) -> Res {
    let ikm = [0x0bu8; 22];
    let salt: Vec<u8> = (0x00..=0x0c).collect();
    let info: Vec<u8> = (0xf0..=0xf9).collect();
    let prk = hmac_sha256_bytes(&salt, &ikm, t);
    let mut okm = Vec::new();
    let mut prev = Vec::new();
    for ctr in 1u8..=2 {
        let mut inp = prev.clone();
        inp.extend_from_slice(&info);
        inp.push(ctr);
        prev = hmac_sha256_bytes(&prk, &inp, t).to_vec();
        okm.extend_from_slice(&prev);
    }
    okm.truncate(42);
    let ok = hex_of(&prk) == "077709362c2e32df0ddc3f0dc47bba6390b6c73bb50f9c3122ec844ad7c2b3e5"
        && hex_of(&okm) == "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865";
    fin(t, "HKDF-SHA-256 matched RFC 5869 Test Case 1", Frame::Bits { bytes: okm.clone(), hi: vec![] });
    Ok(obj! { "okm" => hex_of(&okm), "verified" => ok })
}

fn pbkdf2_e(_i: &Input, t: &mut Tracer) -> Res {
    let derive = |pw: &[u8], salt: &[u8], iters: usize, t: &mut Tracer| -> [u8; 32] {
        let mut s1 = salt.to_vec();
        s1.extend_from_slice(&1u32.to_be_bytes());
        let mut u = hmac_sha256_bytes(pw, &s1, t);
        let mut out = u;
        for _ in 1..iters {
            u = hmac_sha256_bytes(pw, &u, t);
            for j in 0..32 { out[j] ^= u[j]; }
        }
        out
    };
    let d1 = derive(b"password", b"salt", 1, t);
    let d2 = derive(b"password", b"salt", 2, t);
    let ok = hex_of(&d1) == "120fb6cffcf8b32c43e7225256c4f837a86548c92ccc35480805987cb70be17b"
        && hex_of(&d2) == "ae4d0c95af6b46d32d0adff928f06dd02a303f8ef3c251dfd6e2d85a95474c43";
    fin(t, "PBKDF2-HMAC-SHA256 matched official vectors (c=1, c=2)", Frame::Bits { bytes: d2.to_vec(), hi: vec![] });
    Ok(obj! { "dk2" => hex_of(&d2), "verified" => ok })
}

fn siphash_2_4(i: &Input, t: &mut Tracer) -> Res {
    let sip = |key: &[u8; 16], data: &[u8], t: &mut Tracer| -> u64 {
        let k0 = u64::from_le_bytes(key[..8].try_into().unwrap());
        let k1 = u64::from_le_bytes(key[8..16].try_into().unwrap());
        let (mut v0, mut v1, mut v2, mut v3) = (k0 ^ 0x736f6d6570736575, k1 ^ 0x646f72616e646f6d, k0 ^ 0x6c7967656e657261, k1 ^ 0x7465646279746573);
        let sr = |v0: &mut u64, v1: &mut u64, v2: &mut u64, v3: &mut u64| {
            *v0 = v0.wrapping_add(*v1); *v1 = v1.rotate_left(13) ^ *v0; *v0 = v0.rotate_left(32);
            *v2 = v2.wrapping_add(*v3); *v3 = v3.rotate_left(16) ^ *v2;
            *v0 = v0.wrapping_add(*v3); *v3 = v3.rotate_left(21) ^ *v0;
            *v2 = v2.wrapping_add(*v1); *v1 = v1.rotate_left(17) ^ *v2; *v2 = v2.rotate_left(32);
        };
        let n = data.len();
        let mut p = 0;
        while p + 8 <= n {
            let m = u64::from_le_bytes(data[p..p + 8].try_into().unwrap());
            v3 ^= m; sr(&mut v0, &mut v1, &mut v2, &mut v3); sr(&mut v0, &mut v1, &mut v2, &mut v3); v0 ^= m;
            p += 8; t.op(2);
        }
        let mut b = ((n & 0xff) as u64) << 56;
        for j in 0..n - p { b |= (data[p + j] as u64) << (8 * j); }
        v3 ^= b; sr(&mut v0, &mut v1, &mut v2, &mut v3); sr(&mut v0, &mut v1, &mut v2, &mut v3); v0 ^= b;
        v2 ^= 0xff;
        for _ in 0..4 { sr(&mut v0, &mut v1, &mut v2, &mut v3); }
        v0 ^ v1 ^ v2 ^ v3
    };
    let key: [u8; 16] = std::array::from_fn(|k| k as u8);
    let vec_msg: [u8; 15] = std::array::from_fn(|k| k as u8);
    let h_vec = sip(&key, &vec_msg, t);
    let h_in = sip(&key, i.text.as_bytes(), t);
    fin(t, format!("SipHash-2-4 = 0x{h_in:016x}"), Frame::Bits { bytes: h_in.to_le_bytes().to_vec(), hi: vec![] });
    Ok(obj! { "hash" => format!("0x{h_in:016x}"), "verified" => h_vec == 0xa129ca6149be45e5 })
}

fn xxhash32_e(i: &Input, t: &mut Tracer) -> Res {
    const P1: u32 = 0x9e3779b1; const P2: u32 = 0x85ebca77; const P3: u32 = 0xc2b2ae3d; const P4: u32 = 0x27d4eb2f; const P5: u32 = 0x165667b1;
    let xx32 = |data: &[u8], seed: u32, t: &mut Tracer| -> u32 {
        let n = data.len();
        let mut h: u32;
        let mut p = 0usize;
        if n >= 16 {
            let (mut v1, mut v2, mut v3, mut v4) = (seed.wrapping_add(P1).wrapping_add(P2), seed.wrapping_add(P2), seed, seed.wrapping_sub(P1));
            while p + 16 <= n {
                let rd = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
                v1 = v1.wrapping_add(rd(p).wrapping_mul(P2)).rotate_left(13).wrapping_mul(P1);
                v2 = v2.wrapping_add(rd(p + 4).wrapping_mul(P2)).rotate_left(13).wrapping_mul(P1);
                v3 = v3.wrapping_add(rd(p + 8).wrapping_mul(P2)).rotate_left(13).wrapping_mul(P1);
                v4 = v4.wrapping_add(rd(p + 12).wrapping_mul(P2)).rotate_left(13).wrapping_mul(P1);
                p += 16; t.op(4);
            }
            h = v1.rotate_left(1).wrapping_add(v2.rotate_left(7)).wrapping_add(v3.rotate_left(12)).wrapping_add(v4.rotate_left(18));
        } else {
            h = seed.wrapping_add(P5);
        }
        h = h.wrapping_add(n as u32);
        while p + 4 <= n {
            let k = u32::from_le_bytes(data[p..p + 4].try_into().unwrap());
            h = h.wrapping_add(k.wrapping_mul(P3)).rotate_left(17).wrapping_mul(P4);
            p += 4; t.op(1);
        }
        while p < n {
            h = h.wrapping_add((data[p] as u32).wrapping_mul(P5)).rotate_left(11).wrapping_mul(P1);
            p += 1; t.op(1);
        }
        h ^= h >> 15; h = h.wrapping_mul(P2); h ^= h >> 13; h = h.wrapping_mul(P3); h ^= h >> 16;
        h
    };
    let h0 = xx32(b"", 0, t);
    let h_in = xx32(i.text.as_bytes(), 0, t);
    fin(t, format!("xxHash32 = 0x{h_in:08x}"), Frame::Bits { bytes: h_in.to_le_bytes().to_vec(), hi: vec![] });
    Ok(obj! { "hash" => format!("0x{h_in:08x}"), "verified" => h0 == 0x02cc5d05 })
}

fn xtea_e(i: &Input, t: &mut Tracer) -> Res {
    const DELTA: u32 = 0x9e3779b9;
    let enc = |mut v0: u32, mut v1: u32, k: &[u32; 4], t: &mut Tracer| -> (u32, u32) {
        let mut sum = 0u32;
        for _ in 0..32 {
            v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ sum.wrapping_add(k[(sum & 3) as usize]));
            sum = sum.wrapping_add(DELTA);
            v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ sum.wrapping_add(k[((sum >> 11) & 3) as usize]));
            t.op(1);
        }
        (v0, v1)
    };
    let dec = |mut v0: u32, mut v1: u32, k: &[u32; 4]| -> (u32, u32) {
        let mut sum = DELTA.wrapping_mul(32);
        for _ in 0..32 {
            v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ sum.wrapping_add(k[((sum >> 11) & 3) as usize]));
            sum = sum.wrapping_sub(DELTA);
            v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ sum.wrapping_add(k[(sum & 3) as usize]));
        }
        (v0, v1)
    };
    let k = [0x00010203, 0x04050607, 0x08090a0b, 0x0c0d0e0f];
    let pt = (i.seed as u32 ^ 0x12345678, (i.seed >> 32) as u32 ^ 0x9abcdef0);
    let ct = enc(pt.0, pt.1, &k, t);
    let rt = dec(ct.0, ct.1, &k);
    // Official XTEA test vector: key=[0x27f917b1,0xc1da8993,0x60e2acaa,0xa6eb923d], pt=[0xaf20a390,0x547571aa] -> [0xd26428af,0x0a202283]
    let tv = enc(0xaf20a390, 0x547571aa, &[0x27f917b1, 0xc1da8993, 0x60e2acaa, 0xa6eb923d], &mut Tracer::quiet());
    fin(t, format!("XTEA ct = ({:08x}, {:08x})", ct.0, ct.1), Frame::Bits { bytes: [ct.0.to_be_bytes(), ct.1.to_be_bytes()].concat(), hi: vec![] });
    Ok(obj! { "verified" => rt == pt && tv == (0xd26428af, 0x0a202283) })
}

fn speck_64_128(_i: &Input, t: &mut Tracer) -> Res {
    let mut rk = [0u32; 27];
    let mut l = [0u32; 29];
    rk[0] = 0x03020100; l[0] = 0x0b0a0908; l[1] = 0x13121110; l[2] = 0x1b1a1918;
    for r in 0..26 {
        l[r + 3] = rk[r].wrapping_add(l[r].rotate_right(8)) ^ r as u32;
        rk[r + 1] = rk[r].rotate_left(3) ^ l[r + 3];
    }
    let (mut x, mut y) = (0x3b726574u32, 0x7475432du32);
    for &k in &rk {
        x = (x.rotate_right(8).wrapping_add(y)) ^ k;
        y = y.rotate_left(3) ^ x;
        t.op(1);
    }
    let ct = (x, y);
    for &k in rk.iter().rev() {
        y = (y ^ x).rotate_right(3);
        x = ((x ^ k).wrapping_sub(y)).rotate_left(8);
    }
    let ok = ct == (0x8c6fa548, 0x454e028b) && (x, y) == (0x3b726574, 0x7475432d);
    fin(t, format!("Speck 64/128 ct = ({:08x}, {:08x})", ct.0, ct.1), Frame::Bits { bytes: [ct.0.to_be_bytes(), ct.1.to_be_bytes()].concat(), hi: vec![] });
    Ok(obj! { "verified" => ok })
}

fn simon_64_128(_i: &Input, t: &mut Tracer) -> Res {
    const Z3: [u32; 62] = [1,1,0,1,1,0,1,1,1,0,1,0,1,1,0,0,0,1,1,0,0,1,0,1,1,1,1,0,0,0,0,0,0,1,0,0,1,0,0,0,1,0,1,0,0,1,1,1,0,0,1,1,0,1,0,0,0,0,1,1,1,1];
    let mut rk = [0u32; 44];
    rk[0] = 0x03020100; rk[1] = 0x0b0a0908; rk[2] = 0x13121110; rk[3] = 0x1b1a1918;
    for r in 4..44 {
        let mut tmp = rk[r - 1].rotate_right(3) ^ rk[r - 3];
        tmp ^= tmp.rotate_right(1);
        rk[r] = !rk[r - 4] ^ tmp ^ Z3[(r - 4) % 62] ^ 3;
    }
    let (mut x, mut y) = (0x656b696cu32, 0x20646e75u32);
    for &k in &rk {
        let f = (x.rotate_left(1) & x.rotate_left(8)) ^ x.rotate_left(2);
        let nx = y ^ f ^ k;
        y = x;
        x = nx;
        t.op(1);
    }
    let ct = (x, y);
    for &k in rk.iter().rev() {
        let f = (y.rotate_left(1) & y.rotate_left(8)) ^ y.rotate_left(2);
        let ny = x ^ f ^ k;
        x = y;
        y = ny;
    }
    let ok = ct == (0x44c8fc20, 0xb9dfa07a) && (x, y) == (0x656b696c, 0x20646e75);
    fin(t, format!("Simon 64/128 ct = ({:08x}, {:08x})", ct.0, ct.1), Frame::Bits { bytes: [ct.0.to_be_bytes(), ct.1.to_be_bytes()].concat(), hi: vec![] });
    Ok(obj! { "verified" => ok })
}

fn ctr_mode_aes(_i: &Input, t: &mut Tracer) -> Res {
    // NIST SP 800-38A F.5.1 AES-128-CTR test vector (first block).
    let key: [u8; 16] = [0x2b,0x7e,0x15,0x16,0x28,0xae,0xd2,0xa6,0xab,0xf7,0x15,0x88,0x09,0xcf,0x4f,0x3c];
    let ctr0: [u8; 16] = [0xf0,0xf1,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,0xf9,0xfa,0xfb,0xfc,0xfd,0xfe,0xff];
    let pt: [u8; 32] = [
        0x6b,0xc1,0xbe,0xe2,0x2e,0x40,0x9f,0x96,0xe9,0x3d,0x7e,0x11,0x73,0x93,0x17,0x2a,
        0xae,0x2d,0x8a,0x57,0x1e,0x03,0xac,0x9c,0x9e,0xb7,0x6f,0xac,0x45,0xaf,0x8e,0x51,
    ];
    let apply = |data: &[u8], t: &mut Tracer| -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len());
        let mut ctr = u128::from_be_bytes(ctr0);
        for chunk in data.chunks(16) {
            let ks = aes128_encrypt(&key, &ctr.to_be_bytes(), t);
            for (b, k) in chunk.iter().zip(&ks) { out.push(b ^ k); }
            ctr = ctr.wrapping_add(1);
        }
        out
    };
    let ct = apply(&pt, t);
    let rt = apply(&ct, &mut Tracer::quiet());
    let want_b0 = "874d6191b620e3261bef6864990db6ce";
    let ok = hex_of(&ct[..16]) == want_b0 && rt == pt;
    fin(t, "AES-128-CTR matched NIST SP 800-38A F.5.1 and round-tripped", Frame::Bits { bytes: ct.clone(), hi: vec![] });
    Ok(obj! { "ct_block0" => hex_of(&ct[..16]), "verified" => ok })
}

fn cbc_mode_aes(_i: &Input, t: &mut Tracer) -> Res {
    // NIST SP 800-38A F.2.1 AES-128-CBC encryption vector (first 2 blocks).
    let key: [u8; 16] = [0x2b,0x7e,0x15,0x16,0x28,0xae,0xd2,0xa6,0xab,0xf7,0x15,0x88,0x09,0xcf,0x4f,0x3c];
    let iv: [u8; 16] = [0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07,0x08,0x09,0x0a,0x0b,0x0c,0x0d,0x0e,0x0f];
    let pt: [u8; 32] = [
        0x6b,0xc1,0xbe,0xe2,0x2e,0x40,0x9f,0x96,0xe9,0x3d,0x7e,0x11,0x73,0x93,0x17,0x2a,
        0xae,0x2d,0x8a,0x57,0x1e,0x03,0xac,0x9c,0x9e,0xb7,0x6f,0xac,0x45,0xaf,0x8e,0x51,
    ];
    let mut prev = iv;
    let mut ct = Vec::new();
    for chunk in pt.chunks_exact(16) {
        let mut x = [0u8; 16];
        for j in 0..16 { x[j] = chunk[j] ^ prev[j]; }
        prev = aes128_encrypt(&key, &x, t);
        ct.extend_from_slice(&prev);
    }
    let want = "7649abac8119b246cee98e9b12e9197d5086cb9b507219ee95db113a917678b2";
    fin(t, "AES-128-CBC matched NIST SP 800-38A F.2.1", Frame::Bits { bytes: ct.clone(), hi: vec![] });
    Ok(obj! { "ct" => hex_of(&ct), "verified" => hex_of(&ct) == want })
}

fn feistel_network(i: &Input, t: &mut Tracer) -> Res {
    // 4-round balanced Feistel cipher using a non-invertible round PRF; invertibility holds unconditionally.
    let f = |r: u32, k: u32| -> u32 { r.wrapping_mul(0x9e3779b1).rotate_left(7) ^ k.wrapping_mul(0x85ebca77) };
    let keys = [0x11223344u32, 0x55667788, 0x99aabbcc, 0xddeeff00];
    let l0 = i.seed as u32 ^ 0xdeadbeef;
    let r0 = (i.seed >> 32) as u32 ^ 0xcafebabe;
    let (mut l, mut r) = (l0, r0);
    for &k in &keys {
        let nl = r;
        let nr = l ^ f(r, k);
        l = nl; r = nr;
        t.op(1);
    }
    let ct = (l, r);
    // Decrypt by running round keys in reverse with swapped halves.
    for &k in keys.iter().rev() {
        let pr = l;
        let pl = r ^ f(l, k);
        l = pl; r = pr;
    }
    fin(t, format!("4-round Feistel round-tripped ({:08x},{:08x})", ct.0, ct.1), Frame::Bits { bytes: [ct.0.to_be_bytes(), ct.1.to_be_bytes()].concat(), hi: vec![] });
    Ok(obj! { "verified" => (l, r) == (l0, r0) })
}

pub fn entries() -> Vec<Entry> {
    use Kind::*;
    let (ml, pr, cr) = ("machine learning", "probability and statistics", "cryptography");
    let p = Shape::Params;
    vec![
        e("lasso-coord", "LASSO (coordinate descent)", ml, "sparse regression", Array, p, "k n p", "p", lasso_coord).about("L1-regularised linear regression solved one weight at a time with soft-thresholding, driving irrelevant features to exact zero. | Checked: satisfies KKT subgradient optimality.").refs("Tibshirani, JRSS-B 58, 1996; Friedman et al., JSS 33, 2010").related("ridge-regression,admm-lasso,elastic-net"),
        e("elastic-net", "Elastic Net regression", ml, "sparse regression", Array, p, "k n p", "p", elastic_net).about("Combines L1 sparsity with L2 shrinkage so correlated predictors are selected together without instability. | Checked: KKT optimality.").refs("Zou & Hastie, JRSS-B 67(2), 2005").related("lasso-coord,ridge-regression"),
        e("kernel-ridge", "Kernel Ridge Regression (RBF)", ml, "regression", Series, p, "n^3", "n^2", kernel_ridge).about("Applies the kernel trick to ridge regression, fitting smooth nonlinear functions by solving (K + λI)α = y. | Checked on sin(x).").refs("Saunders, Gammerman & Vovk, ICML 1998").related("ridge-regression,gaussian-process-reg"),
        e("gaussian-process-reg", "Gaussian Process regression", ml, "Bayesian regression", Series, p, "n^3", "n^2", gp_regression).about("Places a prior distribution over functions and computes closed-form posterior mean and uncertainty bands given observations. | Checked: interpolates training points with near-zero variance.").refs("Rasmussen & Williams, Gaussian Processes for Machine Learning, 2006").related("kernel-ridge"),
        e("softmax-regression", "Multinomial softmax regression", ml, "classification", Points, p, "k n c", "c", softmax_regression).about("Multi-class linear classifier turning class scores into probabilities via softmax and cross-entropy gradient descent. | Checked: ≥ 90% on 3-class clusters.").refs("Bishop, PRML §4.3.4").related("logistic-regression"),
        e("mlp-backprop", "Multilayer perceptron (backpropagation)", ml, "neural networks", Series, p, "e n h", "h", mlp_backprop).about("Trains a 2-layer neural network on XOR by propagating output errors backwards through the chain rule. | Checked: analytic gradient matches finite differences and solves XOR.").refs("Rumelhart, Hinton & Williams, Nature 323, 1986").related("gradient-descent,logistic-regression"),
        e("spectral-clustering", "Spectral clustering (normalised Laplacian)", ml, "clustering", Points, p, "n^3", "n^2", spectral_clustering).about("Clusters data using the second eigenvector (Fiedler vector) of the normalised similarity graph Laplacian. | Checked on separated clusters.").refs("Ng, Jordan & Weiss, NeurIPS 2001; von Luxburg, 2007").related("k-means,power-iteration"),
        e("mean-shift", "Mean-shift clustering", ml, "clustering", Points, p, "k n^2", "n", mean_shift).about("Non-parametric mode seeking: moves each point iteratively to the Gaussian-weighted average of its neighbours until clusters merge at density peaks. | Checked: finds both true modes.").refs("Fukunaga & Hostetler, 1975; Comaniciu & Meer, TPAMI 2002").related("kernel-density,k-means"),
        e("isolation-forest", "Isolation Forest", ml, "anomaly detection", Points, p, "T n log n", "T n", isolation_forest).about("Detects anomalies by random axis-aligned cuts: rare outliers are isolated in far fewer splits than clustered inliers. | Checked: outlier has shortest mean path.").refs("Liu, Ting & Zhou, ICDM 2008").related("random-forest,local-outlier-factor"),
        e("local-outlier-factor", "Local Outlier Factor (LOF)", ml, "anomaly detection", Points, p, "n^2", "n", local_outlier_factor).about("Compares each point's local k-NN reachability density against its neighbours' densities to spot isolated outliers. | Checked: flags outlier with LOF > 2.").refs("Breunig, Kriegel, Ng & Sander, SIGMOD 2000").related("isolation-forest,dbscan"),
        e("nmf-mult", "Non-negative Matrix Factorisation (Lee–Seung)", ml, "dimensionality reduction", Matrix, p, "k m n r", "m n", nmf_mult).about("Factors a non-negative matrix into parts-based non-negative factors V ≈ W H via multiplicative updates that never increase squared error. | Checked: monotone loss decrease & non-negativity.").refs("Lee & Seung, Nature 401, 1999; NeurIPS 2000").related("pca,svd-golub-kahan"),
        e("ica-fastica", "FastICA (blind source separation)", ml, "dimensionality reduction", Series, p, "k n", "n", ica_fastica).about("Separates linearly mixed independent signals by whitening then maximising non-Gaussianity (tanh contrast). | Checked: > 0.95 correlation with unmixed source.").refs("Hyvärinen, IEEE Trans. NN 10(3), 1999").related("pca"),
        e("mds-classical", "Classical Multidimensional Scaling (MDS)", ml, "dimensionality reduction", Points, p, "n^3", "n^2", mds_classical).about("Recovers low-dimensional coordinates from a pairwise distance matrix by double centring and eigendecomposition. | Checked: preserves all pairwise distances.").refs("Torgerson, Psychometrika 17, 1952").related("pca,isomap"),
        e("isomap", "Isomap manifold embedding", ml, "dimensionality reduction", Array, p, "n^3", "n^2", isomap).about("Replaces straight-line distances with shortest-path geodesic distances on a k-NN graph before applying MDS to unroll curved manifolds. | Checked: monotonically unrolls S-curve.").refs("Tenenbaum, de Silva & Langford, Science 290, 2000").related("mds-classical,floyd-warshall"),
        e("q-learning", "Tabular Q-learning", ml, "reinforcement learning", Array, p, "e s", "s", q_learning).about("Model-free reinforcement learning that learns action values Q(s, a) directly from experience via temporal-difference updates. | Checked: discovers optimal policy.").refs("Watkins & Dayan, Machine Learning 8, 1992").related("value-iteration,policy-iteration"),
        e("value-iteration", "Bellman value iteration (MDP)", ml, "reinforcement learning", Array, p, "k s^2", "s", value_iteration).about("Computes optimal Markov Decision Process values by repeatedly applying the Bellman optimality backup until the contraction residual vanishes. | Checked: residual < 10⁻⁹.").refs("Bellman, Dynamic Programming, 1957").related("policy-iteration,q-learning"),
        e("policy-iteration", "Howard policy iteration (MDP)", ml, "reinforcement learning", Array, p, "k s^3", "s^2", policy_iteration).about("Alternates exact linear-system policy evaluation with greedy policy improvement, reaching the exact optimal MDP policy in very few steps. | Checked against value iteration.").refs("Howard, Dynamic Programming and Markov Processes, 1960").related("value-iteration,q-learning"),
        e("ucb1-bandit", "UCB1 multi-armed bandit", ml, "bandits", Array, p, "T k", "k", ucb1_bandit).about("Balances exploration and exploitation by always pulling the arm with the highest upper confidence bound μ̂ + √(2 ln t / n). | Checked: concentrates pulls on optimal arm.").refs("Auer, Cesa-Bianchi & Fischer, Machine Learning 47, 2002").related("thompson-sampling,mcts"),
        e("thompson-sampling", "Thompson sampling (Beta–Bernoulli)", pr, "bandits", Array, p, "T k", "k", thompson_sampling).about("Bayesian bandit that draws a sample from each arm's Beta posterior and pulls the highest draw. | Checked: concentrates on optimal arm.").refs("Thompson, Biometrika 25, 1933; Agrawal & Goyal, COLT 2012").related("ucb1-bandit"),
        e("student-t-test", "Welch two-sample t-test", pr, "hypothesis testing", Table, p, "n", "1", student_t_test).about("Tests whether two samples have equal means without assuming equal variances, using Welch–Satterthwaite degrees of freedom. | Checked on mean-shifted Gaussians.").refs("Welch, Biometrika 34, 1947; Student, 1908").related("permutation-test,mann-whitney-u"),
        e("chi-square-test", "Pearson χ² goodness-of-fit", pr, "hypothesis testing", Array, p, "n", "k", chi_square_test).about("Measures how far observed category counts deviate from expected counts via Σ (O − E)² / E. | Checked: accepts fair die, rejects biased die.").refs("Pearson, Phil. Mag. 50, 1900").related("student-t-test"),
        e("ks-two-sample", "Kolmogorov–Smirnov two-sample test", pr, "hypothesis testing", Table, p, "n log n", "n", ks_two_sample).about("Non-parametric test measuring the maximum vertical gap D between two empirical CDFs. | Checked: small for identical distributions, large when shifted.").refs("Kolmogorov, 1933; Smirnov, 1939").related("mann-whitney-u,student-t-test"),
        e("mann-whitney-u", "Mann–Whitney U rank-sum test", pr, "hypothesis testing", Table, p, "n m", "1", mann_whitney_u).about("Distribution-free test counting how often observations from one sample exceed the other. | Checked: U₁ + U₂ = n₁ n₂ and detects shift.").refs("Mann & Whitney, Ann. Math. Stat. 18, 1947").related("ks-two-sample,student-t-test"),
        e("spearman-rank", "Spearman rank correlation", pr, "correlation", Array, Shape::Nums, "n log n", "n", spearman_rank).about("Measures monotonic association between two variables as Pearson correlation of their ranks. | Checked: exact ρ = 1 under nonlinear monotone transform.").refs("Spearman, Amer. J. Psychol. 15, 1904").related("kendall-tau"),
        e("kendall-tau", "Kendall's τ rank correlation", pr, "correlation", Table, p, "n^2", "1", kendall_tau).about("Counts concordant minus discordant pairs divided by total pairs for a robust measure of rank order agreement. | Checked: exact pair accounting.").refs("Kendall, Biometrika 30, 1938").related("spearman-rank,count-inversions"),
        e("theil-sen", "Theil–Sen robust regression", pr, "robust statistics", Series, p, "n^2", "n^2", theil_sen).about("Estimates the line slope as the median of all pairwise slopes, withstanding up to 29% corrupted outliers. | Checked with 20% gross outliers.").refs("Theil, 1950; Sen, JASA 63, 1968").related("huber-irls,linear-regression"),
        e("huber-irls", "Huber M-estimator (IRLS)", pr, "robust statistics", Series, p, "k n", "n", huber_irls).about("Iteratively reweighted least squares with quadratic loss for small errors and linear loss beyond δ, resisting leverage outliers. | Checked with gross outliers.").refs("Huber, Ann. Math. Stat. 35, 1964").related("theil-sen,linear-regression"),
        e("kaplan-meier", "Kaplan–Meier survival estimator", pr, "survival analysis", Series, p, "n log n", "n", kaplan_meier).about("Estimates the survival curve from right-censored data by multiplying (1 − d_i / n_i) at each observed event time. | Checked against exact product.").refs("Kaplan & Meier, JASA 53, 1958").related("bootstrap"),
        e("kalman-smoother-rts", "Rauch–Tung–Striebel Kalman smoother", pr, "state estimation", Series, p, "n", "n", kalman_smoother_rts).about("Runs a backward pass after the Kalman filter to incorporate future observations into every past state estimate. | Checked: lower MSE than raw and forward filter.").refs("Rauch, Tung & Striebel, AIAA J. 3(8), 1965").related("kalman-filter,forward-backward"),
        e("importance-sampling", "Importance sampling (tail probability)", pr, "Monte Carlo", Table, p, "n", "1", importance_sampling).about("Estimates rare-event expectations by sampling from a shifted proposal and reweighting by the likelihood ratio p(x)/q(x). | Checked on P(Z > 3) ≈ 0.00135.").refs("Kahn & Harris, 1951; Owen, Monte Carlo Theory §9").related("rejection-sampling,monte-carlo-integration"),
        e("slice-sampling", "Slice sampling (Neal)", pr, "sampling", Series, p, "n", "n", slice_sampling).about("MCMC without proposal step-size tuning: samples uniformly under the density curve by stepping out a horizontal slice and shrinking on misses. | Checked: recovers N(2, 1) moments.").refs("Neal, Annals of Statistics 31(3), 2003").related("metropolis-hastings,hmc"),
        e("pcg32-prng", "PCG32 (permuted congruential PRNG)", pr, "random numbers", Table, p, "1", "1", pcg32_prng).about("Compact 64-bit LCG state with an XSH-RR output permutation that passes BigCrush with minimal state. | Checked against all 6 official pcg32 reference outputs.").refs("O'Neill, HMC-CS-2014-0905, 2014").related("lcg,xorshift,mersenne-twister"),
        e("sobol-quasi-mc", "Sobol low-discrepancy sequence", pr, "quasi-Monte Carlo", Points, p, "n", "n", sobol_quasi_mc).about("Fills the unit square far more evenly than pseudo-random draws using primitive polynomials over GF(2) and Gray-code direction numbers. | Checked on ∫xy = 1/4.").refs("Sobol, USSR Comp. Math. 7, 1967").related("halton-sequence,monte-carlo-integration"),
        e("halton-sequence", "Halton quasi-random sequence", pr, "quasi-Monte Carlo", Points, p, "n log n", "n", halton_sequence).about("Uses radical-inverse van der Corput digits in coprime bases (2, 3) to cover space with O((log n)²/n) integration error. | Checked on ∫(x²+y²) = 2/3.").refs("Halton, Numer. Math. 2, 1960").related("sobol-quasi-mc"),
        e("sha-512", "SHA-512 (FIPS 180-4)", cr, "cryptographic hash", Bits, Shape::Text, "n", "1", sha512_e).about("64-bit word sibling of SHA-256 running 80 compression rounds over 1024-bit blocks for a 512-bit digest. | Checked against official NIST 'abc' vector.").refs("NIST FIPS 180-4, 2015").related("sha-256,sha3-256"),
        e("sha3-256", "SHA3-256 (Keccak sponge)", cr, "cryptographic hash", Bits, Shape::Text, "n", "1", sha3_256_e).about("Sponge construction over the 1600-bit Keccak-f permutation (24 rounds of θ, ρ, π, χ, ι). | Checked against official FIPS 202 '' and 'abc' vectors.").refs("Bertoni, Daemen, Peeters & Van Assche; NIST FIPS 202, 2015").related("sha-256,sha-512,blake2s"),
        e("blake2s", "BLAKE2s-256 (RFC 7693)", cr, "cryptographic hash", Bits, Shape::Text, "n", "1", blake2s_e).about("Fast ChaCha-inspired ARX cryptographic hash running 10 rounds over 32-bit words. | Checked against official RFC 7693 'abc' vector.").refs("Saarinen & Aumasson, RFC 7693, 2015").related("sha-256,chacha20,sha3-256"),
        e("poly1305", "Poly1305 one-time MAC", cr, "message authentication", Bits, p, "n", "1", poly1305_e).about("Evaluates the message as a polynomial modulo the prime 2¹³⁰ − 5, paired with ChaCha20 in TLS 1.3 and WireGuard. | Checked against official RFC 8439 §2.5.2 vector.").refs("Bernstein, FSE 2005; Nir & Langley, RFC 8439, 2018").related("chacha20,hmac-sha256"),
        e("hkdf-sha256", "HKDF-SHA-256 (RFC 5869)", cr, "key derivation", Bits, p, "n", "1", hkdf_sha256_e).about("Two-stage extract-then-expand key derivation function built on HMAC-SHA-256, standard in TLS 1.3 and Signal. | Checked against RFC 5869 Test Case 1.").refs("Krawczyk & Eronen, RFC 5869, 2010").related("hmac-sha256,pbkdf2-hmac-sha256"),
        e("pbkdf2-hmac-sha256", "PBKDF2-HMAC-SHA-256", cr, "key derivation", Bits, p, "c", "1", pbkdf2_e).about("Stretches passwords into keys by iterating HMAC-SHA-256 and XORing every iterate to slow brute-force guessing. | Checked against official c=1 and c=2 vectors.").refs("Kaliski, RFC 2898 / RFC 8018").related("hkdf-sha256,hmac-sha256"),
        e("siphash-2-4", "SipHash-2-4 keyed hash", cr, "hash function", Bits, Shape::Text, "n", "1", siphash_2_4).about("Cryptographically strong keyed ARX PRF designed to stop hash-flooding DoS attacks on hash tables (Rust's default HashMap hasher). | Checked against official vector.").refs("Aumasson & Bernstein, INDOCRYPT 2012").related("murmur3,xxhash32"),
        e("xxhash32", "xxHash32", cr, "hash function", Bits, Shape::Text, "n", "1", xxhash32_e).about("Ultra-fast non-cryptographic checksum mixing four parallel 32-bit accumulators per 16-byte stripe. | Checked against official empty-input vector.").refs("Collet, xxHash specification").related("murmur3,fnv-1a,siphash-2-4"),
        e("xtea", "XTEA block cipher", cr, "block cipher", Bits, p, "1", "1", xtea_e).about("64-round tiny Feistel cipher fixing TEA's key-schedule weaknesses in a few lines of add/shift/XOR. | Checked against published vector and decryption round-trip.").refs("Needham & Wheeler, Cambridge TR, 1997").related("tea,feistel-network"),
        e("speck-64-128", "Speck 64/128 (ARX cipher)", cr, "block cipher", Bits, p, "1", "1", speck_64_128).about("Lightweight 27-round add–rotate–XOR cipher optimised for software on small microcontrollers. | Checked against official NSA test vector and inverse.").refs("Beaulieu et al., IACR ePrint 2013/404").related("simon-64-128,xtea"),
        e("simon-64-128", "Simon 64/128 (Feistel cipher)", cr, "block cipher", Bits, p, "1", "1", simon_64_128).about("Lightweight 44-round AND–rotate–XOR Feistel cipher optimised for compact hardware. | Checked against official NSA test vector and inverse.").refs("Beaulieu et al., IACR ePrint 2013/404").related("speck-64-128,feistel-network"),
        e("ctr-mode-aes", "AES-128-CTR stream mode", cr, "cipher modes", Bits, p, "n", "1", ctr_mode_aes).about("Turns a block cipher into a parallelisable stream cipher by encrypting an incrementing counter and XORing with plaintext. | Checked against NIST SP 800-38A F.5.1.").refs("Dworkin, NIST SP 800-38A, 2001").related("aes-128,cbc-mode-aes"),
        e("cbc-mode-aes", "AES-128-CBC chaining mode", cr, "cipher modes", Bits, p, "n", "1", cbc_mode_aes).about("XORs each plaintext block with the previous ciphertext block (or IV) before AES encryption so identical blocks look different. | Checked against NIST SP 800-38A F.2.1.").refs("Dworkin, NIST SP 800-38A, 2001").related("aes-128,ctr-mode-aes"),
        e("feistel-network", "Balanced Feistel cipher (4-round)", cr, "block cipher", Bits, p, "1", "1", feistel_network).about("Turns any one-way function F into a provably invertible block cipher via (L, R) → (R, L ⊕ F(R, K)). | Checked: exact invertibility.").refs("Feistel, 1973; Luby & Rackoff, SIAM J. Comput. 17, 1988").related("xtea,simon-64-128"),
    ]
}
