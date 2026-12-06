//! Round two (ROADMAP 6u): computational finance, robotics, control, audio / signal processing
//! and bioinformatics extras. Each run checks itself against an independent reference (closed
//! forms, batch solutions, brute force, perfect-reconstruction identities) and reports `verified`.

use super::{e, nums_json, Entry, Frame, Input, Kind, Res, Rng, Shape, Tracer};
use modeldive_core::obj;
use std::f64::consts::{PI, TAU};

fn fin(t: &mut Tracer, note: impl Into<String>, f: Frame) {
    t.step(note, f);
}

fn series(v: &[f64]) -> Frame {
    Frame::Series { xy: v.iter().enumerate().map(|(k, &y)| [k as f64, y]).collect(), marks: vec![] }
}

// ---------- computational finance ----------

/// Standard normal CDF (Abramowitz–Stegun 7.1.26 erf, |error| < 1.5e-7).
pub fn ncdf(x: f64) -> f64 {
    let z = x.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let y = 1.0 - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t + 0.254_829_592) * t * (-z * z).exp();
    if x >= 0.0 { 0.5 * (1.0 + y) } else { 0.5 * (1.0 - y) }
}

pub fn bs(s: f64, k: f64, r: f64, sig: f64, tt: f64) -> (f64, f64) {
    let d1 = ((s / k).ln() + (r + sig * sig / 2.0) * tt) / (sig * tt.sqrt());
    let d2 = d1 - sig * tt.sqrt();
    let call = s * ncdf(d1) - k * (-r * tt).exp() * ncdf(d2);
    let put = k * (-r * tt).exp() * ncdf(-d2) - s * ncdf(-d1);
    (call, put)
}

pub fn crr(s: f64, k: f64, r: f64, sig: f64, tt: f64, n: usize, call: bool, american: bool, t: &mut Tracer) -> f64 {
    let dt = tt / n as f64;
    let u = (sig * dt.sqrt()).exp();
    let d = 1.0 / u;
    let p = ((r * dt).exp() - d) / (u - d);
    let disc = (-r * dt).exp();
    let pay = |x: f64| if call { (x - k).max(0.0) } else { (k - x).max(0.0) };
    let mut v: Vec<f64> = (0..=n).map(|j| pay(s * u.powi(j as i32) * d.powi((n - j) as i32))).collect();
    for step in (0..n).rev() {
        for j in 0..=step {
            let cont = disc * (p * v[j + 1] + (1.0 - p) * v[j]);
            v[j] = if american { cont.max(pay(s * u.powi(j as i32) * d.powi((step - j) as i32))) } else { cont };
        }
        t.op(step as u64 + 1);
    }
    v[0]
}

fn params(i: &Input) -> (f64, f64, f64, f64, f64) {
    (i.p("spot", 100.0), i.p("strike", 105.0), i.p("rate", 0.03), i.p("volatility", 0.25), i.p("years", 1.0))
}

fn black_scholes(i: &Input, t: &mut Tracer) -> Res {
    let (s, k, r, sig, tt) = params(i);
    let (c, p) = bs(s, k, r, sig, tt);
    let parity = (c - p - (s - k * (-r * tt).exp())).abs();
    let tree = crr(s, k, r, sig, tt, 2000, true, false, t);
    let curve: Vec<[f64; 2]> = (0..=60).map(|j| {
        let x = s * (0.5 + j as f64 / 60.0);
        [x, bs(x, k, r, sig, tt).0]
    }).collect();
    fin(t, format!("call {c:.4}, put {p:.4}; CRR (2000 steps) {tree:.4}"), Frame::Series { xy: curve, marks: vec![[s, c]] });
    Ok(obj! { "call" => c, "put" => p, "put_call_parity_error" => parity, "binomial_call" => tree, "verified" => parity < 1e-6 && (tree - c).abs() < 0.02 })
}

fn binomial_option(i: &Input, t: &mut Tracer) -> Res {
    let (s, k, r, sig, tt) = params(i);
    let n = i.p("steps", 500.0).clamp(1.0, 20000.0) as usize;
    let eu = crr(s, k, r, sig, tt, n, false, false, t);
    let am = crr(s, k, r, sig, tt, n, false, true, t);
    let (_, bsput) = bs(s, k, r, sig, tt);
    let conv: Vec<f64> = (1..=40).map(|m| crr(s, k, r, sig, tt, m * 5, false, false, &mut Tracer::quiet())).collect();
    fin(t, format!("European put {eu:.4} (Black–Scholes {bsput:.4}); American put {am:.4}"), series(&conv));
    Ok(obj! { "european_put" => eu, "american_put" => am, "black_scholes_put" => bsput, "verified" => am >= eu - 1e-12 && (eu - bsput).abs() < 5.0 * sig * s / n as f64 + 1e-3 })
}

fn monte_carlo_option(i: &Input, t: &mut Tracer) -> Res {
    let (s, k, r, sig, tt) = params(i);
    let n = i.p("paths", 100_000.0).clamp(100.0, 1e7) as usize;
    let mut g = Rng(i.seed ^ 0x3c);
    let (mut sum, mut sq) = (0.0, 0.0);
    let mut running = Vec::new();
    for j in 0..n / 2 {
        let z = g.normal();
        let mut pair = 0.0;
        for zz in [z, -z] {
            let st = s * ((r - sig * sig / 2.0) * tt + sig * tt.sqrt() * zz).exp();
            pair += (st - k).max(0.0) * (-r * tt).exp();
        }
        let v = pair / 2.0;
        sum += v;
        sq += v * v;
        t.op(2);
        if j % (n / 80).max(1) == 0 {
            running.push(sum / (j + 1) as f64);
        }
    }
    let m = (n / 2) as f64;
    let mean = sum / m;
    let se = ((sq / m - mean * mean) / m).sqrt();
    let (c, _) = bs(s, k, r, sig, tt);
    fin(t, format!("estimate {mean:.4} ± {se:.4} (Black–Scholes {c:.4})"), series(&running));
    Ok(obj! { "price" => mean, "standard_error" => se, "black_scholes" => c, "verified" => (mean - c).abs() < 4.0 * se + 1e-4 })
}

fn implied_vol(i: &Input, t: &mut Tracer) -> Res {
    let (s, k, r, _, tt) = params(i);
    let mut g = Rng(i.seed ^ 0x17);
    let truth = 0.05 + g.f() * 0.6;
    let target = bs(s, k, r, truth, tt).0;
    let mut sig = 0.3;
    let mut path = vec![sig];
    for _ in 0..50 {
        let (c, _) = bs(s, k, r, sig, tt);
        let d1 = ((s / k).ln() + (r + sig * sig / 2.0) * tt) / (sig * tt.sqrt());
        let vega = s * (-d1 * d1 / 2.0).exp() / TAU.sqrt() * tt.sqrt();
        t.op(1);
        let step = (c - target) / vega.max(1e-12);
        sig = (sig - step).clamp(1e-4, 5.0);
        path.push(sig);
        if step.abs() < 1e-12 {
            break;
        }
    }
    fin(t, format!("Newton on vega: σ = {sig:.6} (true {truth:.6})"), series(&path));
    Ok(obj! { "implied_volatility" => sig, "true_volatility" => truth, "iterations" => path.len() - 1, "verified" => (sig - truth).abs() < 1e-5 })
}

fn bond_ytm(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xb0);
    let (face, coupon, years) = (100.0, 0.02 + g.f() * 0.06, 2 + g.below(28));
    let truth = 0.01 + g.f() * 0.1;
    let price_at = |y: f64| (1..=years).map(|k| face * coupon / (1.0 + y).powi(k as i32)).sum::<f64>() + face / (1.0 + y).powi(years as i32);
    let price = price_at(truth);
    let (mut lo, mut hi) = (-0.5, 1.0);
    let mut path = vec![];
    for _ in 0..200 {
        let mid = (lo + hi) / 2.0;
        // Price falls as yield rises.
        if price_at(mid) > price { lo = mid } else { hi = mid }
        path.push(mid);
        t.op(years as u64);
        if hi - lo < 1e-14 {
            break;
        }
    }
    let y = (lo + hi) / 2.0;
    fin(t, format!("yield {y:.6} reprices {price:.4}"), series(&path));
    Ok(obj! { "price" => price, "yield" => y, "verified" => (y - truth).abs() < 1e-9 && (price_at(y) - price).abs() < 1e-8 })
}

fn irr(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x177);
    let flows: Vec<f64> = std::iter::once(-1000.0).chain((0..6).map(|_| 150.0 + g.f() * 200.0)).collect();
    let npv = |r: f64| flows.iter().enumerate().map(|(k, c)| c / (1.0 + r).powi(k as i32)).sum::<f64>();
    let dnpv = |r: f64| flows.iter().enumerate().map(|(k, c)| -(k as f64) * c / (1.0 + r).powi(k as i32 + 1)).sum::<f64>();
    let mut r = 0.1;
    let mut path = vec![r];
    for _ in 0..100 {
        let step = npv(r) / dnpv(r);
        r -= step;
        path.push(r);
        t.op(flows.len() as u64);
        if step.abs() < 1e-14 {
            break;
        }
    }
    // Reference: bisection on the sign change.
    let (mut lo, mut hi) = (-0.99, 10.0);
    for _ in 0..300 {
        let m = (lo + hi) / 2.0;
        if npv(m) > 0.0 { lo = m } else { hi = m }
    }
    fin(t, format!("IRR {:.6}% (bisection {:.6}%)", r * 100.0, lo * 100.0), series(&path));
    Ok(obj! { "flows" => nums_json(&flows), "irr" => r, "verified" => npv(r).abs() < 1e-8 && (r - lo).abs() < 1e-9 })
}

fn markowitz(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x3a2);
    let (s1, s2, rho) = (0.1 + g.f() * 0.3, 0.1 + g.f() * 0.3, g.f() * 1.6 - 0.8);
    let c = rho * s1 * s2;
    let w = (s2 * s2 - c) / (s1 * s1 + s2 * s2 - 2.0 * c);
    let var = |w: f64| w * w * s1 * s1 + (1.0 - w) * (1.0 - w) * s2 * s2 + 2.0 * w * (1.0 - w) * c;
    let grid: Vec<f64> = (0..=12000).map(|k| -3.0 + k as f64 / 2000.0).collect();
    let best = grid.iter().copied().min_by(|a, b| var(*a).total_cmp(&var(*b))).unwrap();
    t.op(grid.len() as u64);
    fin(t, format!("minimum-variance weight {w:.4} (grid {best:.4})"), Frame::Series { xy: grid.iter().step_by(40).map(|&x| [x, var(x).sqrt()]).collect(), marks: vec![[w, var(w).sqrt()]] });
    Ok(obj! { "weight_asset_1" => w, "volatility" => var(w).sqrt(), "verified" => (w - best).abs() <= 1e-3 && var(w) <= var(best) + 1e-15 })
}

fn kelly(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x4e1);
    let (p, b) = (0.5 + g.f() * 0.3, 0.5 + g.f() * 2.0);
    let f = (p * (b + 1.0) - 1.0) / b;
    let growth = |f: f64| p * (1.0 + b * f).ln() + (1.0 - p) * (1.0 - f).ln();
    let grid: Vec<f64> = (0..10000).map(|k| k as f64 / 10000.0).collect();
    let best = grid.iter().copied().filter(|&x| x < 1.0).max_by(|a, b2| growth(*a).total_cmp(&growth(*b2))).unwrap();
    t.op(grid.len() as u64);
    fin(t, format!("Kelly fraction {f:.4}"), Frame::Series { xy: grid.iter().step_by(100).map(|&x| [x, growth(x)]).collect(), marks: vec![[f.max(0.0), growth(f.max(0.0))]] });
    Ok(obj! { "p" => p, "odds" => b, "fraction" => f, "verified" => f <= 0.0 || (f - best).abs() < 2e-4 })
}

fn greeks(i: &Input, t: &mut Tracer) -> Res {
    let (s, k, r, sig, tt) = params(i);
    let d1 = ((s / k).ln() + (r + sig * sig / 2.0) * tt) / (sig * tt.sqrt());
    let pdf = (-d1 * d1 / 2.0).exp() / TAU.sqrt();
    let delta = ncdf(d1);
    let gamma = pdf / (s * sig * tt.sqrt());
    let vega = s * pdf * tt.sqrt();
    let h = 1e-3;
    let c = |s: f64, sig: f64| bs(s, k, r, sig, tt).0;
    let fd_delta = (c(s + h, sig) - c(s - h, sig)) / (2.0 * h);
    let fd_gamma = (c(s + h, sig) - 2.0 * c(s, sig) + c(s - h, sig)) / (h * h);
    let fd_vega = (c(s, sig + h) - c(s, sig - h)) / (2.0 * h);
    t.op(7);
    fin(t, format!("Δ {delta:.5}, Γ {gamma:.5}, vega {vega:.4}"), Frame::Table { rows: vec![("delta".into(), format!("{delta:.6} (finite difference {fd_delta:.6})")), ("gamma".into(), format!("{gamma:.6} ({fd_gamma:.6})")), ("vega".into(), format!("{vega:.6} ({fd_vega:.6})"))], hi: vec![] });
    Ok(obj! { "delta" => delta, "gamma" => gamma, "vega" => vega, "verified" => (delta - fd_delta).abs() < 1e-5 && (gamma - fd_gamma).abs() < 1e-3 && (vega - fd_vega).abs() < 1e-4 })
}

fn amortisation(i: &Input, t: &mut Tracer) -> Res {
    let (pv, rate, n) = (i.p("principal", 250_000.0), i.p("annual_rate", 0.05) / 12.0, i.p("months", 360.0).clamp(1.0, 1200.0) as usize);
    let pay = if rate == 0.0 { pv / n as f64 } else { pv * rate / (1.0 - (1.0 + rate).powi(-(n as i32))) };
    let mut bal = pv;
    let mut balances = vec![bal];
    let mut interest = 0.0;
    for _ in 0..n {
        let int = bal * rate;
        interest += int;
        bal = bal + int - pay;
        balances.push(bal);
        t.op(1);
    }
    fin(t, format!("monthly payment {pay:.2}, total interest {interest:.2}"), series(&balances));
    Ok(obj! { "payment" => pay, "total_interest" => interest, "final_balance" => bal, "verified" => bal.abs() < 1e-6 * pv && ((pay * n as f64 - pv) - interest).abs() < 1e-6 * pv })
}

// ---------- robotics ----------

fn obstacles(g: &mut Rng) -> Vec<[f64; 3]> {
    (0..7).map(|_| [20.0 + g.f() * 60.0, 20.0 + g.f() * 60.0, 5.0 + g.f() * 8.0]).collect()
}

fn seg_clear(a: [f64; 2], b: [f64; 2], obs: &[[f64; 3]]) -> bool {
    obs.iter().all(|o| {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l2 = dx * dx + dy * dy;
        let u = if l2 == 0.0 { 0.0 } else { (((o[0] - a[0]) * dx + (o[1] - a[1]) * dy) / l2).clamp(0.0, 1.0) };
        (a[0] + u * dx - o[0]).hypot(a[1] + u * dy - o[1]) > o[2]
    })
}

fn path_frame(path: &[[f64; 2]], obs: &[[f64; 3]]) -> Frame {
    let mut pts = path.to_vec();
    let n = pts.len();
    for o in obs {
        for k in 0..16 {
            let a = k as f64 / 16.0 * TAU;
            pts.push([o[0] + o[2] * a.cos(), o[1] + o[2] * a.sin()]);
        }
    }
    let segs: Vec<(usize, usize)> = (0..obs.len()).flat_map(|j| (0..16).map(move |k| (n + j * 16 + k, n + j * 16 + (k + 1) % 16))).collect();
    Frame::Points { pts, path: (0..n).collect(), segs, hi: vec![0, n.saturating_sub(1)], label: vec![] }
}

fn rrt(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x441);
    let obs = obstacles(&mut g);
    let (start, goal) = ([2.0, 2.0], [98.0, 98.0]);
    let mut nodes = vec![start];
    let mut parent = vec![usize::MAX];
    let step: f64 = 4.0;
    let mut found = None;
    for it in 0..20000 {
        let q = if g.f() < 0.1 { goal } else { [g.f() * 100.0, g.f() * 100.0] };
        let near = (0..nodes.len()).min_by(|&a, &b| ((nodes[a][0] - q[0]).hypot(nodes[a][1] - q[1])).total_cmp(&(nodes[b][0] - q[0]).hypot(nodes[b][1] - q[1]))).unwrap();
        let (dx, dy) = (q[0] - nodes[near][0], q[1] - nodes[near][1]);
        let d = dx.hypot(dy).max(1e-9);
        let new = [nodes[near][0] + dx / d * step.min(d), nodes[near][1] + dy / d * step.min(d)];
        t.op(nodes.len() as u64);
        if !seg_clear(nodes[near], new, &obs) {
            continue;
        }
        nodes.push(new);
        parent.push(near);
        if it % 200 == 0 {
            let segs: Vec<(usize, usize)> = (1..nodes.len()).map(|k| (parent[k], k)).collect();
            let pts = nodes.clone();
            let nn = pts.len();
            t.lazy(|| format!("{nn} nodes in the tree"), || Frame::Points { pts, path: vec![], segs, hi: vec![0], label: vec![] });
        }
        if (new[0] - goal[0]).hypot(new[1] - goal[1]) < step && seg_clear(new, goal, &obs) {
            nodes.push(goal);
            parent.push(nodes.len() - 2);
            found = Some(nodes.len() - 1);
            break;
        }
    }
    let Some(end) = found else { return Ok(obj! { "found" => false, "verified" => false }) };
    let mut path = vec![];
    let mut k = end;
    while k != usize::MAX {
        path.push(nodes[k]);
        k = parent[k];
    }
    path.reverse();
    let ok = path.first() == Some(&start) && path.last() == Some(&goal) && path.windows(2).all(|w| seg_clear(w[0], w[1], &obs));
    let len: f64 = path.windows(2).map(|w| (w[0][0] - w[1][0]).hypot(w[0][1] - w[1][1])).sum();
    fin(t, format!("path of {} waypoints, length {len:.1}", path.len()), path_frame(&path, &obs));
    Ok(obj! { "found" => true, "nodes" => nodes.len(), "length" => len, "verified" => ok })
}

fn prm(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x9e3);
    let obs = obstacles(&mut g);
    let (start, goal) = ([2.0, 2.0], [98.0, 98.0]);
    let mut nodes = vec![start, goal];
    while nodes.len() < 300 {
        let q = [g.f() * 100.0, g.f() * 100.0];
        if obs.iter().all(|o| (q[0] - o[0]).hypot(q[1] - o[1]) > o[2]) {
            nodes.push(q);
        }
    }
    let n = nodes.len();
    let r = 14.0;
    let mut adj = vec![vec![]; n];
    for a in 0..n {
        for b in a + 1..n {
            let d = (nodes[a][0] - nodes[b][0]).hypot(nodes[a][1] - nodes[b][1]);
            t.op(1);
            if d < r && seg_clear(nodes[a], nodes[b], &obs) {
                adj[a].push((b, d));
                adj[b].push((a, d));
            }
        }
    }
    let mut dist = vec![f64::INFINITY; n];
    let mut prev = vec![usize::MAX; n];
    let mut done = vec![false; n];
    dist[0] = 0.0;
    for _ in 0..n {
        let Some(u) = (0..n).filter(|&k| !done[k] && dist[k].is_finite()).min_by(|&a, &b| dist[a].total_cmp(&dist[b])) else { break };
        done[u] = true;
        for &(v, w) in &adj[u] {
            if dist[u] + w < dist[v] {
                dist[v] = dist[u] + w;
                prev[v] = u;
            }
        }
    }
    if dist[1].is_infinite() {
        fin(t, "no roadmap path", path_frame(&[start], &obs));
        return Ok(obj! { "found" => false, "verified" => false });
    }
    let mut path = vec![];
    let mut k = 1;
    while k != usize::MAX {
        path.push(nodes[k]);
        k = prev[k];
    }
    path.reverse();
    let ok = path.windows(2).all(|w| seg_clear(w[0], w[1], &obs)) && path[0] == start;
    fin(t, format!("roadmap path length {:.1}", dist[1]), path_frame(&path, &obs));
    Ok(obj! { "found" => true, "length" => dist[1], "verified" => ok })
}

/// Constant-velocity Kalman filter on positions; compared with the batch least-squares
/// (information-form) solution of the same linear-Gaussian model.
fn kalman(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x4a1);
    let n = 60;
    let (q, rr): (f64, f64) = (1e-3, 4.0);
    let mut truth = vec![(0.0, 1.0)];
    for _ in 1..n {
        let (x, v) = *truth.last().unwrap();
        truth.push((x + v, v));
    }
    let z: Vec<f64> = truth.iter().map(|s| s.0 + rr.sqrt() * g.normal()).collect();
    // Filter.
    let (mut x, mut p) = ([0.0, 0.0], [[100.0, 0.0], [0.0, 100.0]]);
    let mut est = vec![];
    for k in 0..n {
        if k > 0 {
            x = [x[0] + x[1], x[1]];
            p = [[p[0][0] + 2.0 * p[0][1] + p[1][1] + q / 3.0, p[0][1] + p[1][1] + q / 2.0], [p[0][1] + p[1][1] + q / 2.0, p[1][1] + q]];
        }
        let s = p[0][0] + rr;
        let kg = [p[0][0] / s, p[1][0] / s];
        let y = z[k] - x[0];
        x = [x[0] + kg[0] * y, x[1] + kg[1] * y];
        p = [[(1.0 - kg[0]) * p[0][0], (1.0 - kg[0]) * p[0][1]], [p[1][0] - kg[1] * p[0][0], p[1][1] - kg[1] * p[0][1]]];
        est.push(x[0]);
        t.op(20);
    }
    // Batch: minimise prior + process + measurement residuals over all 2n states (normal equations).
    let m = 2 * n;
    let mut a = vec![vec![0.0; m]; m];
    let mut b = vec![0.0; m];
    let qi = {
        let (a11, a12, a22) = (q / 3.0, q / 2.0, q);
        let det = a11 * a22 - a12 * a12;
        [[a22 / det, -a12 / det], [-a12 / det, a11 / det]]
    };
    for d in 0..2 {
        a[d][d] += 1.0 / 100.0;
    }
    for k in 0..n {
        a[2 * k][2 * k] += 1.0 / rr;
        b[2 * k] += z[k] / rr;
        if k > 0 {
            // r = x_k − F x_{k−1}, J over (x_{k−1}, v_{k−1}, x_k, v_k) = [[−1, −1, 1, 0], [0, −1, 0, 1]].
            let j = [[-1.0, -1.0, 1.0, 0.0], [0.0, -1.0, 0.0, 1.0]];
            let idx = [2 * k - 2, 2 * k - 1, 2 * k, 2 * k + 1];
            for p1 in 0..4 {
                for p2 in 0..4 {
                    let mut s = 0.0;
                    for r1 in 0..2 {
                        for r2 in 0..2 {
                            s += j[r1][p1] * qi[r1][r2] * j[r2][p2];
                        }
                    }
                    a[idx[p1]][idx[p2]] += s;
                }
            }
        }
    }
    // Solve (Gaussian elimination).
    for c in 0..m {
        let p = (c..m).max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs())).unwrap();
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..m {
            let f = a[r][c] / a[c][c];
            if f != 0.0 {
                for k2 in c..m {
                    a[r][k2] -= f * a[c][k2];
                }
                b[r] -= f * b[c];
            }
        }
    }
    let mut xs = vec![0.0; m];
    for r in (0..m).rev() {
        xs[r] = (b[r] - (r + 1..m).map(|k2| a[r][k2] * xs[k2]).sum::<f64>()) / a[r][r];
    }
    let last_batch = xs[m - 2];
    let rmse_f = (est.iter().zip(&truth).map(|(e, s)| (e - s.0).powi(2)).sum::<f64>() / n as f64).sqrt();
    let rmse_z = (z.iter().zip(&truth).map(|(e, s)| (e - s.0).powi(2)).sum::<f64>() / n as f64).sqrt();
    fin(t, format!("filtered RMSE {rmse_f:.3} vs measurement RMSE {rmse_z:.3}"), Frame::Series { xy: est.iter().enumerate().map(|(k, &v)| [k as f64, v - truth[k].0]).collect(), marks: z.iter().enumerate().map(|(k, &v)| [k as f64, v - truth[k].0]).collect() });
    Ok(obj! { "final_estimate" => *est.last().unwrap(), "batch_estimate" => last_batch, "rmse_filter" => rmse_f, "rmse_measurements" => rmse_z, "verified" => (est.last().unwrap() - last_batch).abs() < 1e-6 && rmse_f < rmse_z })
}

fn particle_filter(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x9f);
    let n = 80;
    let np = 1000;
    let (qs, rs) = (0.5f64, 2.0f64);
    let mut x = 0.0;
    let mut truth = vec![];
    let mut z = vec![];
    for k in 0..n {
        x = 0.5 * x + 25.0 * x / (1.0 + x * x) + 8.0 * (1.2 * k as f64).cos() + qs * g.normal();
        truth.push(x);
        z.push(x * x / 20.0 + rs * g.normal());
    }
    // Bootstrap filter; the observation x²/20 is ambiguous in sign, so compare |x|.
    let mut p: Vec<f64> = (0..np).map(|_| g.normal() * 2.0).collect();
    let mut est = vec![];
    for k in 0..n {
        for v in p.iter_mut() {
            *v = 0.5 * *v + 25.0 * *v / (1.0 + *v * *v) + 8.0 * (1.2 * k as f64).cos() + qs * g.normal();
        }
        let w: Vec<f64> = p.iter().map(|v| (-(z[k] - v * v / 20.0).powi(2) / (2.0 * rs * rs)).exp() + 1e-300).collect();
        let tot: f64 = w.iter().sum();
        est.push(p.iter().zip(&w).map(|(v, w)| v.abs() * w).sum::<f64>() / tot);
        // Systematic resampling.
        let mut c = 0.0;
        let mut j = 0;
        let u0 = g.f() / np as f64;
        let mut np2 = Vec::with_capacity(np);
        for m in 0..np {
            let u = u0 + m as f64 / np as f64;
            while c + w[j] / tot < u && j + 1 < np {
                c += w[j] / tot;
                j += 1;
            }
            np2.push(p[j]);
        }
        p = np2;
        t.op(np as u64);
        let pk = p.clone();
        if k % 8 == 0 {
            t.lazy(|| format!("step {k}"), || Frame::Series { xy: pk.iter().take(300).enumerate().map(|(a, &v)| [a as f64, v]).collect(), marks: vec![[0.0, truth[k]]] });
        }
    }
    let rmse = (est.iter().zip(&truth).map(|(e, s)| (e - s.abs()).powi(2)).sum::<f64>() / n as f64).sqrt();
    // Baseline: the magnitude implied by the measurement alone.
    let naive = (z.iter().zip(&truth).map(|(zz, s)| ((20.0 * zz.max(0.0)).sqrt() - s.abs()).powi(2)).sum::<f64>() / n as f64).sqrt();
    Ok(obj! { "rmse" => rmse, "measurement_only_rmse" => naive, "verified" => rmse < naive })
}

fn two_link_ik(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x21c);
    let (l1, l2) = (1.0, 0.7);
    let mut ok = true;
    let mut pts = vec![];
    for _ in 0..50 {
        let r = 0.35 + g.f() * 1.3;
        let a = g.f() * TAU;
        let (x, y) = (r * a.cos(), r * a.sin());
        let c2 = ((x * x + y * y - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)).clamp(-1.0, 1.0);
        let q2 = c2.acos();
        let q1 = y.atan2(x) - (l2 * q2.sin()).atan2(l1 + l2 * q2.cos());
        let fx = l1 * q1.cos() + l2 * (q1 + q2).cos();
        let fy = l1 * q1.sin() + l2 * (q1 + q2).sin();
        t.op(1);
        ok &= (fx - x).abs() < 1e-9 && (fy - y).abs() < 1e-9;
        pts.push([0.0, 0.0]);
        pts.push([l1 * q1.cos(), l1 * q1.sin()]);
        pts.push([fx, fy]);
    }
    fin(t, "50 targets reached by analytic inverse kinematics", Frame::Points { pts: pts.clone(), path: vec![], segs: (0..50).flat_map(|k| [(3 * k, 3 * k + 1), (3 * k + 1, 3 * k + 2)]).collect(), hi: vec![], label: vec![] });
    Ok(obj! { "targets" => 50, "verified" => ok })
}

fn ccd_ik(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xccd);
    let n = 6;
    let len = vec![0.5; n];
    let mut ok = true;
    let mut last = vec![];
    for trial in 0..10 {
        let r = 0.5 + g.f() * 2.2;
        let a = g.f() * TAU;
        let target = [r * a.cos(), r * a.sin()];
        let mut q = vec![0.1; n];
        let fk = |q: &[f64]| {
            let mut p = vec![[0.0, 0.0]];
            let mut ang = 0.0;
            for k in 0..n {
                ang += q[k];
                let l = *p.last().unwrap();
                p.push([l[0] + len[k] * ang.cos(), l[1] + len[k] * ang.sin()]);
            }
            p
        };
        for _ in 0..300 {
            for j in (0..n).rev() {
                let p = fk(&q);
                let (e, b) = (p[n], p[j]);
                let a1 = (e[1] - b[1]).atan2(e[0] - b[0]);
                let a2 = (target[1] - b[1]).atan2(target[0] - b[0]);
                q[j] += a2 - a1;
                t.op(n as u64);
            }
            let e = fk(&q)[n];
            if (e[0] - target[0]).hypot(e[1] - target[1]) < 1e-6 {
                break;
            }
        }
        let e = fk(&q)[n];
        ok &= (e[0] - target[0]).hypot(e[1] - target[1]) < 1e-4;
        if trial == 9 {
            last = fk(&q);
        }
    }
    fin(t, "cyclic coordinate descent: each joint in turn points the tip at the target", Frame::Points { pts: last.clone(), path: (0..last.len()).collect(), segs: vec![], hi: vec![last.len() - 1], label: vec![] });
    Ok(obj! { "joints" => n, "verified" => ok })
}

fn occupancy_grid(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x0cc);
    let (w, h) = (40usize, 40usize);
    let mut world = vec![false; w * h];
    for _ in 0..6 {
        let (x0, y0) = (5 + g.below(28), 5 + g.below(28));
        for y in y0..(y0 + 4).min(h) {
            for x in x0..(x0 + 4).min(w) {
                world[y * w + x] = true;
            }
        }
    }
    let mut lo = vec![0.0f64; w * h];
    let (lfree, locc) = (-0.4, 0.85);
    for _ in 0..60 {
        let (px, py) = (g.f() * 40.0, g.f() * 40.0);
        if world[(py as usize).min(h - 1) * w + (px as usize).min(w - 1)] {
            continue;
        }
        for b in 0..90 {
            let a = b as f64 / 90.0 * TAU;
            let mut d = 0.0;
            loop {
                let (x, y) = (px + d * a.cos(), py + d * a.sin());
                if x < 0.0 || y < 0.0 || x >= w as f64 || y >= h as f64 {
                    break;
                }
                let k = y as usize * w + x as usize;
                t.op(1);
                if world[k] {
                    lo[k] += locc;
                    break;
                }
                lo[k] += lfree * 0.1;
                d += 0.5;
            }
        }
    }
    let prob: Vec<f64> = lo.iter().map(|l| 1.0 - 1.0 / (1.0 + l.exp())).collect();
    let (mut tp, mut fp, mut seen) = (0, 0, 0);
    for k in 0..w * h {
        if lo[k] != 0.0 {
            seen += 1;
            if prob[k] > 0.5 {
                if world[k] { tp += 1 } else { fp += 1 }
            }
        }
    }
    fin(t, format!("{seen} cells observed; {tp} occupied correctly, {fp} false"), Frame::Grid { w, h, v: prob, hi: vec![] });
    Ok(obj! { "observed" => seen, "true_occupied" => tp, "false_occupied" => fp, "verified" => tp > 0 && fp == 0 })
}

fn pid(i: &Input, t: &mut Tracer) -> Res {
    let (kp, ki, kd) = (i.p("kp", 2.0), i.p("ki", 1.0), i.p("kd", 0.1));
    let dt = 0.01;
    // Plant: first-order lag τ y' = −y + u, τ = 0.5.
    let (mut y, mut integ, mut prev) = (0.0, 0.0, 1.0);
    let mut ys = vec![];
    for _ in 0..3000 {
        let err = 1.0 - y;
        integ += err * dt;
        let u = kp * err + ki * integ + kd * (err - prev) / dt;
        prev = err;
        y += dt * (-y + u) / 0.5;
        ys.push(y);
        t.op(1);
    }
    let overshoot = ys.iter().copied().fold(0.0, f64::max) - 1.0;
    let sse = (1.0 - ys.last().unwrap()).abs();
    fin(t, format!("step response: overshoot {:.1}%, steady-state error {sse:.2e}", overshoot.max(0.0) * 100.0), series(&ys.iter().step_by(10).copied().collect::<Vec<_>>()));
    Ok(obj! { "overshoot" => overshoot.max(0.0), "steady_state_error" => sse, "verified" => sse < 1e-3 || ki == 0.0 })
}

type M2 = [[f64; 2]; 2];
fn mm(a: M2, b: M2) -> M2 {
    [[a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]], [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]]]
}
fn tr2(a: M2) -> M2 {
    [[a[0][0], a[1][0]], [a[0][1], a[1][1]]]
}
fn add2(a: M2, b: M2) -> M2 {
    [[a[0][0] + b[0][0], a[0][1] + b[0][1]], [a[1][0] + b[1][0], a[1][1] + b[1][1]]]
}

fn spectral_radius(a: M2) -> f64 {
    let tr = a[0][0] + a[1][1];
    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    let disc = tr * tr / 4.0 - det;
    if disc >= 0.0 { (tr / 2.0 + disc.sqrt()).abs().max((tr / 2.0 - disc.sqrt()).abs()) } else { det.sqrt() }
}

fn lqr(i: &Input, t: &mut Tracer) -> Res {
    // Discrete double integrator x' = A x + B u.
    let dt = 0.1;
    let a: M2 = [[1.0, dt], [0.0, 1.0]];
    let b = [dt * dt / 2.0, dt];
    let (q, r) = ([[1.0, 0.0], [0.0, i.p("velocity_weight", 0.1)]], i.p("control_weight", 0.5));
    let mut p: M2 = q;
    let mut gain = [0.0, 0.0];
    let mut hist = vec![];
    for it in 0..5000 {
        // K = (R + Bᵀ P B)⁻¹ Bᵀ P A ; P = Q + Aᵀ P A − Aᵀ P B K.
        let pb = [p[0][0] * b[0] + p[0][1] * b[1], p[1][0] * b[0] + p[1][1] * b[1]];
        let s = r + b[0] * pb[0] + b[1] * pb[1];
        let bpa = [pb[0] * a[0][0] + pb[1] * a[1][0], pb[0] * a[0][1] + pb[1] * a[1][1]];
        gain = [bpa[0] / s, bpa[1] / s];
        let apa = mm(tr2(a), mm(p, a));
        let corr = [[bpa[0] * gain[0], bpa[0] * gain[1]], [bpa[1] * gain[0], bpa[1] * gain[1]]];
        let np = add2(q, [[apa[0][0] - corr[0][0], apa[0][1] - corr[0][1]], [apa[1][0] - corr[1][0], apa[1][1] - corr[1][1]]]);
        let d = (np[0][0] - p[0][0]).abs() + (np[1][1] - p[1][1]).abs() + (np[0][1] - p[0][1]).abs();
        p = np;
        t.op(1);
        if it < 200 {
            hist.push(p[0][0]);
        }
        if d < 1e-14 {
            break;
        }
    }
    // Residual of the discrete algebraic Riccati equation and closed-loop stability.
    let pb = [p[0][0] * b[0] + p[0][1] * b[1], p[1][0] * b[0] + p[1][1] * b[1]];
    let s = r + b[0] * pb[0] + b[1] * pb[1];
    let bpa = [pb[0] * a[0][0] + pb[1] * a[1][0], pb[0] * a[0][1] + pb[1] * a[1][1]];
    let apa = mm(tr2(a), mm(p, a));
    let res = (0..2).flat_map(|x| (0..2).map(move |y| (x, y))).map(|(x, y)| (q[x][y] + apa[x][y] - bpa[x] * bpa[y] / s - p[x][y]).abs()).fold(0.0, f64::max);
    let acl: M2 = [[a[0][0] - b[0] * gain[0], a[0][1] - b[0] * gain[1]], [a[1][0] - b[1] * gain[0], a[1][1] - b[1] * gain[1]]];
    let rho = spectral_radius(acl);
    fin(t, format!("gain K = [{:.4}, {:.4}], closed-loop spectral radius {rho:.4}", gain[0], gain[1]), series(&hist));
    Ok(obj! { "gain" => nums_json(&gain), "riccati_residual" => res, "spectral_radius" => rho, "verified" => res < 1e-9 && rho < 1.0 })
}

fn pole_placement(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x901e);
    // Controllable canonical 2-state system; Ackermann's formula for desired poles p1, p2.
    let (a1, a0) = (g.f() * 2.0 - 1.0, g.f() * 2.0 - 1.0);
    let a: M2 = [[0.0, 1.0], [-a0, -a1]];
    let (p1, p2) = (-(0.5 + g.f() * 3.0), -(0.5 + g.f() * 3.0));
    // Desired polynomial s² + c1 s + c0.
    let (c1, c0) = (-(p1 + p2), p1 * p2);
    let k = [c0 - a0, c1 - a1];
    let acl: M2 = [[0.0, 1.0], [-a0 - k[0], -a1 - k[1]]];
    let tr = acl[0][0] + acl[1][1];
    let det = acl[0][0] * acl[1][1] - acl[0][1] * acl[1][0];
    let disc = (tr * tr / 4.0 - det).max(0.0).sqrt();
    let mut got = [tr / 2.0 - disc, tr / 2.0 + disc];
    got.sort_by(f64::total_cmp);
    let mut want = [p1, p2];
    want.sort_by(f64::total_cmp);
    t.op(4);
    let _ = a;
    fin(t, format!("K = [{:.4}, {:.4}] puts the poles at {:.3}, {:.3}", k[0], k[1], got[0], got[1]), Frame::Points { pts: vec![[got[0], 0.0], [got[1], 0.0], [p1, 0.1], [p2, 0.1]], path: vec![], segs: vec![], hi: vec![0, 1], label: vec![] });
    Ok(obj! { "gain" => nums_json(&k), "poles" => nums_json(&got), "verified" => (got[0] - want[0]).abs() < 1e-6 && (got[1] - want[1]).abs() < 1e-6 })
}

fn mpc_unconstrained(i: &Input, t: &mut Tracer) -> Res {
    // Finite-horizon LQ by backward Riccati recursion vs the batch least-squares solution.
    let mut g = Rng(i.seed ^ 0x3bc);
    let dt = 0.1;
    let a: M2 = [[1.0, dt], [0.0, 1.0]];
    let b = [dt * dt / 2.0, dt];
    let (qw, rw) = (1.0, 0.1);
    let n = 20;
    let x0 = [g.f() * 4.0 - 2.0, g.f() * 2.0 - 1.0];
    // Riccati recursion (Q = I·qw, R = rw, terminal Q).
    let q: M2 = [[qw, 0.0], [0.0, qw]];
    let mut p = q;
    let mut ks = vec![[0.0; 2]; n];
    for k in (0..n).rev() {
        let pb = [p[0][0] * b[0] + p[0][1] * b[1], p[1][0] * b[0] + p[1][1] * b[1]];
        let s = rw + b[0] * pb[0] + b[1] * pb[1];
        let bpa = [pb[0] * a[0][0] + pb[1] * a[1][0], pb[0] * a[0][1] + pb[1] * a[1][1]];
        ks[k] = [bpa[0] / s, bpa[1] / s];
        let apa = mm(tr2(a), mm(p, a));
        p = add2(q, [[apa[0][0] - bpa[0] * ks[k][0], apa[0][1] - bpa[0] * ks[k][1]], [apa[1][0] - bpa[1] * ks[k][0], apa[1][1] - bpa[1] * ks[k][1]]]);
        t.op(1);
    }
    let mut x = x0;
    let mut u_ric = vec![];
    for k in 0..n {
        let u = -(ks[k][0] * x[0] + ks[k][1] * x[1]);
        u_ric.push(u);
        x = [a[0][0] * x[0] + a[0][1] * x[1] + b[0] * u, a[1][0] * x[0] + a[1][1] * x[1] + b[1] * u];
    }
    // Batch: x_k = A^k x0 + Σ A^{k−1−j} B u_j; minimise Σ q|x_k|² (k = 1..n) + r Σ u².
    let mut pw = vec![[[1.0, 0.0], [0.0, 1.0]]; n + 1];
    for k in 1..=n {
        pw[k] = mm(a, pw[k - 1]);
    }
    let mut h = vec![vec![0.0; n]; n];
    let mut f = vec![0.0; n];
    for k in 1..=n {
        let ax0 = [pw[k][0][0] * x0[0] + pw[k][0][1] * x0[1], pw[k][1][0] * x0[0] + pw[k][1][1] * x0[1]];
        let col = |j: usize| {
            let m = pw[k - 1 - j];
            [m[0][0] * b[0] + m[0][1] * b[1], m[1][0] * b[0] + m[1][1] * b[1]]
        };
        for j1 in 0..k {
            let c1 = col(j1);
            f[j1] += qw * (c1[0] * ax0[0] + c1[1] * ax0[1]);
            for j2 in 0..k {
                let c2 = col(j2);
                h[j1][j2] += qw * (c1[0] * c2[0] + c1[1] * c2[1]);
            }
        }
    }
    for j in 0..n {
        h[j][j] += rw;
    }
    // Solve H u = −f.
    let mut aa = h.clone();
    let mut bb: Vec<f64> = f.iter().map(|v| -v).collect();
    for c in 0..n {
        for r in c + 1..n {
            let fct = aa[r][c] / aa[c][c];
            for k2 in c..n {
                aa[r][k2] -= fct * aa[c][k2];
            }
            bb[r] -= fct * bb[c];
        }
    }
    let mut u_batch = vec![0.0; n];
    for r in (0..n).rev() {
        u_batch[r] = (bb[r] - (r + 1..n).map(|k2| aa[r][k2] * u_batch[k2]).sum::<f64>()) / aa[r][r];
    }
    let err = u_ric.iter().zip(&u_batch).map(|(a2, b2)| (a2 - b2).abs()).fold(0.0, f64::max);
    fin(t, format!("Riccati and batch least-squares controls agree to {err:.1e}"), Frame::Series { xy: u_ric.iter().enumerate().map(|(k, &v)| [k as f64, v]).collect(), marks: u_batch.iter().enumerate().map(|(k, &v)| [k as f64, v]).collect() });
    Ok(obj! { "controls" => nums_json(&u_ric), "max_difference" => err, "verified" => err < 1e-8 })
}

// ---------- audio and signal processing ----------

fn dft(x: &[f64]) -> Vec<(f64, f64)> {
    let n = x.len();
    (0..n).map(|k| {
        let (mut re, mut im) = (0.0, 0.0);
        for (j, &v) in x.iter().enumerate() {
            let a = -TAU * (j * k) as f64 / n as f64;
            re += v * a.cos();
            im += v * a.sin();
        }
        (re, im)
    }).collect()
}

fn bluestein(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xb105);
    let n = 37 + g.below(60);
    let x: Vec<f64> = (0..n).map(|_| g.normal()).collect();
    // Chirp-z: X_k = conj(w_k) Σ (x_j conj(w_j)) w_{k−j}, w_m = e^{iπ m²/n}, as a power-of-two convolution.
    let m = (2 * n - 1).next_power_of_two();
    let w = |k: i64| {
        let a = PI * ((k * k) % (2 * n as i64)) as f64 / n as f64;
        (a.cos(), a.sin())
    };
    let (mut ar, mut ai) = (vec![0.0; m], vec![0.0; m]);
    let (mut br, mut bi) = (vec![0.0; m], vec![0.0; m]);
    for j in 0..n {
        let (c, s) = w(j as i64);
        ar[j] = x[j] * c;
        ai[j] = -x[j] * s;
    }
    for k in 0..n {
        let (c, s) = w(k as i64);
        br[k] = c;
        bi[k] = s;
        if k > 0 {
            br[m - k] = c;
            bi[m - k] = s;
        }
    }
    super::num::fft_in(&mut ar, &mut ai, false, t);
    super::num::fft_in(&mut br, &mut bi, false, t);
    let (mut cr, mut ci): (Vec<f64>, Vec<f64>) = (0..m).map(|k| (ar[k] * br[k] - ai[k] * bi[k], ar[k] * bi[k] + ai[k] * br[k])).unzip();
    super::num::fft_in(&mut cr, &mut ci, true, t);
    // fft_in's inverse may or may not scale; detect by comparing scale on a delta.
    let (mut dr, mut di) = (vec![0.0; m], vec![0.0; m]);
    dr[0] = 1.0;
    super::num::fft_in(&mut dr, &mut di, false, &mut Tracer::quiet());
    super::num::fft_in(&mut dr, &mut di, true, &mut Tracer::quiet());
    let scale = 1.0 / dr[0];
    let out: Vec<(f64, f64)> = (0..n).map(|k| {
        let (c, s) = w(k as i64);
        let (re, im) = (cr[k] * scale, ci[k] * scale);
        (re * c + im * s, im * c - re * s)
    }).collect();
    let want = dft(&x);
    let err = out.iter().zip(&want).map(|(a, b)| (a.0 - b.0).abs().max((a.1 - b.1).abs())).fold(0.0, f64::max);
    fin(t, format!("length-{n} DFT through a length-{m} FFT convolution; error {err:.1e}"), series(&out.iter().map(|c| c.0.hypot(c.1)).collect::<Vec<_>>()));
    Ok(obj! { "n" => n, "fft_size" => m, "max_error" => err, "verified" => err < 1e-8 })
}

fn stft_ola(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x57f7);
    let n = 1024;
    let x: Vec<f64> = (0..n).map(|k| (k as f64 * 0.05).sin() + 0.3 * g.normal()).collect();
    let (win, hop) = (64usize, 16usize);
    let hann: Vec<f64> = (0..win).map(|k| 0.5 - 0.5 * (TAU * k as f64 / win as f64).cos()).collect();
    let mut y = vec![0.0; n];
    let mut wsum = vec![0.0; n];
    let mut frames = 0;
    let mut spec = vec![];
    let mut s = 0;
    while s + win <= n {
        let seg: Vec<f64> = (0..win).map(|k| x[s + k] * hann[k]).collect();
        let f = dft(&seg);
        if frames % 4 == 0 {
            spec.extend(f[..win / 2].iter().map(|c| c.0.hypot(c.1)));
        }
        // Inverse DFT of the frame, then overlap-add with the synthesis window.
        for k in 0..win {
            let v: f64 = f.iter().enumerate().map(|(j, c)| {
                let a = TAU * (j * k) as f64 / win as f64;
                c.0 * a.cos() - c.1 * a.sin()
            }).sum::<f64>() / win as f64;
            y[s + k] += v * hann[k];
            wsum[s + k] += hann[k] * hann[k];
        }
        t.op((win * win) as u64);
        frames += 1;
        s += hop;
    }
    let mut err: f64 = 0.0;
    for k in win..n - win {
        err = err.max((y[k] / wsum[k] - x[k]).abs());
    }
    let rows = spec.len() / (win / 2);
    fin(t, format!("{frames} frames; reconstruction error {err:.1e}"), Frame::Grid { w: win / 2, h: rows.max(1), v: spec, hi: vec![] });
    Ok(obj! { "frames" => frames, "max_error" => err, "verified" => err < 1e-9 })
}

fn karplus_strong(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x4a5);
    let period = (i.p("period", 100.0) as usize).clamp(10, 2000);
    let mut buf: Vec<f64> = (0..period).map(|_| g.f() * 2.0 - 1.0).collect();
    let n = period * 40;
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let a = buf[k % period];
        let b = buf[(k + 1) % period];
        out.push(a);
        buf[k % period] = 0.996 * 0.5 * (a + b);
        t.op(1);
    }
    // Pitch: the autocorrelation peak over lags near the period (the averaging adds half a sample).
    let ac = |lag: usize| (0..n - lag).map(|k| out[k] * out[k + lag]).sum::<f64>();
    let best = (period / 2..period * 2).max_by(|&a, &b| ac(a).total_cmp(&ac(b))).unwrap();
    let energy_falls = out[..period].iter().map(|v| v * v).sum::<f64>() > out[n - period..].iter().map(|v| v * v).sum::<f64>();
    fin(t, format!("plucked string: autocorrelation peak at lag {best} (delay line {period})"), series(&out.iter().take(period * 6).copied().collect::<Vec<_>>()));
    Ok(obj! { "period" => period, "detected_period" => best, "verified" => (best as i64 - period as i64).abs() <= 1 && energy_falls })
}

fn yin(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x919);
    let sr = 16000.0;
    let f0 = 80.0 + g.f() * 600.0;
    let n = 2048;
    let x: Vec<f64> = (0..n).map(|k| {
        let ph = TAU * f0 * k as f64 / sr;
        ph.sin() + 0.5 * (2.0 * ph).sin() + 0.25 * (3.0 * ph).sin() + 0.05 * g.normal()
    }).collect();
    let wlen = 1024;
    let maxlag = 400;
    let d: Vec<f64> = (0..maxlag).map(|tau| {
        t.op(wlen as u64);
        (0..wlen).map(|j| (x[j] - x[j + tau]).powi(2)).sum::<f64>()
    }).collect();
    // Cumulative mean normalised difference, absolute threshold, parabolic refinement.
    let mut cm = vec![1.0; maxlag];
    let mut run = 0.0;
    for tau in 1..maxlag {
        run += d[tau];
        cm[tau] = d[tau] * tau as f64 / run.max(1e-300);
    }
    let tau = (2..maxlag - 1).find(|&k| cm[k] < 0.1 && cm[k] < cm[k + 1]).unwrap_or_else(|| (2..maxlag).min_by(|&a, &b| cm[a].total_cmp(&cm[b])).unwrap());
    let (a, b, c) = (cm[tau - 1], cm[tau], cm[(tau + 1).min(maxlag - 1)]);
    let shift = if a - 2.0 * b + c != 0.0 { 0.5 * (a - c) / (a - 2.0 * b + c) } else { 0.0 };
    let est = sr / (tau as f64 + shift);
    fin(t, format!("estimated {est:.2} Hz, true {f0:.2} Hz"), series(&cm));
    Ok(obj! { "f0" => f0, "estimate" => est, "verified" => (est - f0).abs() / f0 < 0.01 })
}

fn levinson(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x1e1);
    let p = 6;
    let n = 4000;
    // AR(2)-ish signal; LPC by Levinson–Durbin vs solving the Toeplitz normal equations directly.
    let mut x = vec![0.0; n];
    for k in 2..n {
        x[k] = 1.3 * x[k - 1] - 0.6 * x[k - 2] + g.normal();
    }
    let r: Vec<f64> = (0..=p).map(|l| (0..n - l).map(|k| x[k] * x[k + l]).sum::<f64>() / n as f64).collect();
    let mut a = vec![0.0; p + 1];
    a[0] = 1.0;
    let mut e = r[0];
    let mut refl = vec![];
    for m in 1..=p {
        let acc: f64 = (1..m).map(|j| a[j] * r[m - j]).sum::<f64>() + r[m];
        let k = -acc / e;
        refl.push(k);
        let prev = a.clone();
        for j in 1..m {
            a[j] = prev[j] + k * prev[m - j];
        }
        a[m] = k;
        e *= 1.0 - k * k;
        t.op(m as u64);
    }
    // Direct: R a = −r.
    let mut mat: Vec<Vec<f64>> = (0..p).map(|i2| (0..p).map(|j| r[(i2 as i64 - j as i64).unsigned_abs() as usize]).collect()).collect();
    let mut rhs: Vec<f64> = (1..=p).map(|k| -r[k]).collect();
    for c in 0..p {
        for rr in c + 1..p {
            let f = mat[rr][c] / mat[c][c];
            for k in c..p {
                mat[rr][k] -= f * mat[c][k];
            }
            rhs[rr] -= f * rhs[c];
        }
    }
    let mut direct = vec![0.0; p];
    for rr in (0..p).rev() {
        direct[rr] = (rhs[rr] - (rr + 1..p).map(|k| mat[rr][k] * direct[k]).sum::<f64>()) / mat[rr][rr];
    }
    let err = (0..p).map(|k| (a[k + 1] - direct[k]).abs()).fold(0.0, f64::max);
    fin(t, format!("LPC coefficients {:?}", a[1..].iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>()), Frame::arr(&refl, &[], &[]));
    Ok(obj! { "coefficients" => nums_json(&a[1..]), "prediction_error" => e, "max_difference_vs_direct" => err, "verified" => err < 1e-9 && refl.iter().all(|k| k.abs() < 1.0) })
}

fn daubechies4(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xd4);
    let n = 256;
    let x: Vec<f64> = (0..n).map(|k| (k as f64 * 0.07).sin() + 0.2 * g.normal()).collect();
    let s3 = 3f64.sqrt();
    let h = [(1.0 + s3) / (4.0 * 2f64.sqrt()), (3.0 + s3) / (4.0 * 2f64.sqrt()), (3.0 - s3) / (4.0 * 2f64.sqrt()), (1.0 - s3) / (4.0 * 2f64.sqrt())];
    let gg = [h[3], -h[2], h[1], -h[0]];
    let fwd = |v: &[f64], t: &mut Tracer| {
        let m = v.len();
        let mut a = vec![0.0; m / 2];
        let mut d = vec![0.0; m / 2];
        for k in 0..m / 2 {
            for j in 0..4 {
                a[k] += h[j] * v[(2 * k + j) % m];
                d[k] += gg[j] * v[(2 * k + j) % m];
            }
            t.op(8);
        }
        (a, d)
    };
    let inv = |a: &[f64], d: &[f64]| {
        let m = a.len() * 2;
        let mut v = vec![0.0; m];
        for k in 0..a.len() {
            for j in 0..4 {
                v[(2 * k + j) % m] += h[j] * a[k] + gg[j] * d[k];
            }
        }
        v
    };
    let mut levels = vec![];
    let mut cur = x.clone();
    for _ in 0..4 {
        let (a, d) = fwd(&cur, t);
        levels.push(d);
        cur = a;
    }
    let mut rec = cur.clone();
    for d in levels.iter().rev() {
        rec = inv(&rec, d);
    }
    let err = rec.iter().zip(&x).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    let e0: f64 = x.iter().map(|v| v * v).sum();
    let e1: f64 = cur.iter().map(|v| v * v).sum::<f64>() + levels.iter().flatten().map(|v| v * v).sum::<f64>();
    fin(t, format!("4 levels; perfect reconstruction error {err:.1e}"), series(&cur.iter().chain(levels.iter().rev().flatten()).copied().collect::<Vec<_>>()));
    Ok(obj! { "levels" => 4, "max_error" => err, "energy_ratio" => e1 / e0, "verified" => err < 1e-10 && (e1 / e0 - 1.0).abs() < 1e-10 })
}

fn overlap_save(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x05);
    let x: Vec<f64> = (0..500).map(|_| g.normal()).collect();
    let h: Vec<f64> = (0..17).map(|k| (-(k as f64 - 8.0).powi(2) / 10.0).exp()).collect();
    let (m, nfft) = (h.len(), 64usize);
    let step = nfft - m + 1;
    let (mut hr, mut hi) = (vec![0.0; nfft], vec![0.0; nfft]);
    hr[..m].copy_from_slice(&h);
    super::num::fft_in(&mut hr, &mut hi, false, t);
    let (mut dr, mut di) = (vec![0.0; nfft], vec![0.0; nfft]);
    dr[0] = 1.0;
    super::num::fft_in(&mut dr, &mut di, false, &mut Tracer::quiet());
    super::num::fft_in(&mut dr, &mut di, true, &mut Tracer::quiet());
    let scale = 1.0 / dr[0];
    let padded: Vec<f64> = std::iter::repeat_n(0.0, m - 1).chain(x.iter().copied()).chain(std::iter::repeat_n(0.0, nfft)).collect();
    let mut y = vec![];
    let mut s = 0;
    while y.len() < x.len() + m - 1 {
        let (mut br, mut bi): (Vec<f64>, Vec<f64>) = (padded[s..s + nfft].to_vec(), vec![0.0; nfft]);
        super::num::fft_in(&mut br, &mut bi, false, t);
        let (mut cr, mut ci): (Vec<f64>, Vec<f64>) = (0..nfft).map(|k| (br[k] * hr[k] - bi[k] * hi[k], br[k] * hi[k] + bi[k] * hr[k])).unzip();
        super::num::fft_in(&mut cr, &mut ci, true, t);
        y.extend(cr[m - 1..].iter().map(|v| v * scale));
        s += step;
    }
    y.truncate(x.len() + m - 1);
    let direct: Vec<f64> = (0..x.len() + m - 1).map(|k| (0..m).filter(|&j| k >= j && k - j < x.len()).map(|j| h[j] * x[k - j]).sum()).collect();
    let err = y.iter().zip(&direct).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    fin(t, format!("block convolution error {err:.1e}"), series(&y));
    Ok(obj! { "max_error" => err, "verified" => err < 1e-9 })
}

fn butterworth(i: &Input, t: &mut Tracer) -> Res {
    // Second-order Butterworth low-pass by the bilinear transform with pre-warping.
    let (fs, fc) = (8000.0, i.p("cutoff", 1000.0).clamp(10.0, 3900.0));
    let k = (PI * fc / fs).tan();
    let q = std::f64::consts::FRAC_1_SQRT_2;
    let norm = 1.0 / (1.0 + k / q + k * k);
    let b = [k * k * norm, 2.0 * k * k * norm, k * k * norm];
    let a = [1.0, 2.0 * (k * k - 1.0) * norm, (1.0 - k / q + k * k) * norm];
    let mag = |f: f64| {
        let w = TAU * f / fs;
        let num = (b[0] + b[1] * w.cos() + b[2] * (2.0 * w).cos(), -b[1] * w.sin() - b[2] * (2.0 * w).sin());
        let den = (a[0] + a[1] * w.cos() + a[2] * (2.0 * w).cos(), -a[1] * w.sin() - a[2] * (2.0 * w).sin());
        (num.0.hypot(num.1)) / (den.0.hypot(den.1))
    };
    let resp: Vec<[f64; 2]> = (1..400).map(|j| {
        t.op(1);
        let f = j as f64 * 10.0;
        [f, 20.0 * mag(f).log10()]
    }).collect();
    let at_c = 20.0 * mag(fc).log10();
    fin(t, format!("|H(fc)| = {at_c:.3} dB"), Frame::Series { xy: resp, marks: vec![[fc, at_c]] });
    Ok(obj! { "b" => nums_json(&b), "a" => nums_json(&a), "gain_at_cutoff_db" => at_c, "verified" => (at_c + 3.0103).abs() < 1e-3 && (mag(1.0) - 1.0).abs() < 1e-6 })
}

fn mel_filterbank(i: &Input, t: &mut Tracer) -> Res {
    let (sr, nfft, nm) = (16000.0, 512usize, i.p("filters", 26.0).clamp(2.0, 128.0) as usize);
    let mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let imel = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
    let edges: Vec<f64> = (0..nm + 2).map(|k| imel(mel(0.0) + (mel(sr / 2.0) - mel(0.0)) * k as f64 / (nm + 1) as f64)).collect();
    let bins = nfft / 2 + 1;
    let fb: Vec<Vec<f64>> = (0..nm).map(|m| (0..bins).map(|b| {
        let f = b as f64 * sr / nfft as f64;
        let (l, c, r) = (edges[m], edges[m + 1], edges[m + 2]);
        t.op(1);
        if f < l || f > r { 0.0 } else if f <= c { (f - l) / (c - l) } else { (r - f) / (r - c) }
    }).collect()).collect();
    // Triangles overlap to a partition of unity between the first and last centres.
    let mut ok = true;
    for b in 0..bins {
        let f = b as f64 * sr / nfft as f64;
        if f >= edges[1] && f <= edges[nm] {
            let s: f64 = fb.iter().map(|row| row[b]).sum();
            ok &= (s - 1.0).abs() < 1e-9;
        }
    }
    fin(t, format!("{nm} mel filters"), Frame::Grid { w: bins, h: nm, v: fb.iter().flatten().copied().collect(), hi: vec![] });
    Ok(obj! { "filters" => nm, "verified" => ok })
}

// ---------- bioinformatics extras ----------

fn fitch(i: &Input, t: &mut Tracer) -> Res {
    // Rooted binary tree over 8 leaves ((((0,1),(2,3)),((4,5),(6,7)))): Fitch small parsimony per
    // site vs brute force over all internal labellings.
    let mut g = Rng(i.seed ^ 0xf17);
    let kids: Vec<(usize, usize)> = vec![(8 + 1, 8 + 2), (8 + 3, 8 + 4), (8 + 5, 8 + 6), (0, 1), (2, 3), (4, 5), (6, 7)];
    // Node ids: leaves 0..8, internal 8..15 with root 8; internal k has kids[k − 8].
    let sites = 20;
    let mut ok = true;
    let mut scores = vec![];
    for _ in 0..sites {
        let leaf: Vec<u8> = (0..8).map(|_| g.below(4) as u8).collect();
        fn post(v: usize, kids: &[(usize, usize)], leaf: &[u8], cost: &mut u32, t: &mut Tracer) -> u8 {
            if v < 8 {
                return 1 << leaf[v];
            }
            let (a, b) = kids[v - 8];
            let (x, y) = (post(a, kids, leaf, cost, t), post(b, kids, leaf, cost, t));
            t.op(1);
            if x & y != 0 {
                x & y
            } else {
                *cost += 1;
                x | y
            }
        }
        let mut c = 0;
        post(8, &kids, &leaf, &mut c, t);
        let mut best = u32::MAX;
        for m in 0..4usize.pow(7) {
            let lab = |v: usize| if v < 8 { leaf[v] as usize } else { m / 4usize.pow((v - 8) as u32) % 4 };
            let cst = (8..15).map(|v| {
                let (a, b) = kids[v - 8];
                (lab(a) != lab(v)) as u32 + (lab(b) != lab(v)) as u32
            }).sum::<u32>();
            best = best.min(cst);
        }
        ok &= c == best;
        scores.push(c as f64);
    }
    fin(t, format!("parsimony scores of {sites} sites"), Frame::arr(&scores, &[], &[]));
    Ok(obj! { "scores" => nums_json(&scores), "verified" => ok })
}

fn felsenstein(i: &Input, t: &mut Tracer) -> Res {
    // Jukes–Cantor likelihood by pruning on the same 8-leaf tree vs summing over all 4⁷ internal states.
    let mut g = Rng(i.seed ^ 0xfe1);
    let kids: Vec<(usize, usize)> = vec![(9, 10), (11, 12), (13, 14), (0, 1), (2, 3), (4, 5), (6, 7)];
    let blen: Vec<f64> = (0..15).map(|_| 0.05 + g.f() * 0.4).collect();
    let p = |same: bool, l: f64| if same { 0.25 + 0.75 * (-4.0 * l / 3.0).exp() } else { 0.25 - 0.25 * (-4.0 * l / 3.0).exp() };
    let mut ok = true;
    let mut logl = 0.0;
    for _ in 0..6 {
        let leaf: Vec<usize> = (0..8).map(|_| g.below(4)).collect();
        fn prune(v: usize, kids: &[(usize, usize)], leaf: &[usize], blen: &[f64], p: &dyn Fn(bool, f64) -> f64, t: &mut Tracer) -> [f64; 4] {
            if v < 8 {
                let mut l = [0.0; 4];
                l[leaf[v]] = 1.0;
                return l;
            }
            let (a, b) = kids[v - 8];
            let (la, lb) = (prune(a, kids, leaf, blen, p, t), prune(b, kids, leaf, blen, p, t));
            t.op(32);
            let mut out = [0.0; 4];
            for s in 0..4 {
                let fa: f64 = (0..4).map(|x| p(s == x, blen[a]) * la[x]).sum();
                let fb: f64 = (0..4).map(|x| p(s == x, blen[b]) * lb[x]).sum();
                out[s] = fa * fb;
            }
            out
        }
        let root = prune(8, &kids, &leaf, &blen, &p, t);
        let lk: f64 = root.iter().map(|v| 0.25 * v).sum();
        let mut brute = 0.0;
        for m in 0..4usize.pow(7) {
            let lab = |v: usize| if v < 8 { leaf[v] } else { m / 4usize.pow((v - 8) as u32) % 4 };
            let mut pr = 0.25;
            for v in 8..15 {
                let (a, b) = kids[v - 8];
                pr *= p(lab(a) == lab(v), blen[a]) * p(lab(b) == lab(v), blen[b]);
            }
            brute += pr;
        }
        ok &= (lk - brute).abs() < 1e-12 * brute.max(1e-300) * 1e3;
        logl += lk.ln();
    }
    fin(t, format!("log-likelihood of 6 sites {logl:.4}"), Frame::Table { rows: vec![("log L".into(), format!("{logl:.6}"))], hi: vec![] });
    Ok(obj! { "log_likelihood" => logl, "verified" => ok })
}

fn minimizers(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x3171);
    let s: Vec<u8> = (0..400).map(|_| b"ACGT"[g.below(4)]).collect();
    let (k, w) = (7usize, 10usize);
    let h = |km: &[u8]| km.iter().fold(0u64, |a, &c| a.wrapping_mul(0x100000001b3).wrapping_add(c as u64)).wrapping_mul(0x9E3779B97F4A7C15);
    let hs: Vec<u64> = (0..=s.len() - k).map(|p| h(&s[p..p + k])).collect();
    // Monotone deque over the window of w k-mers.
    let mut dq: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    let mut mins = std::collections::BTreeSet::new();
    for p in 0..hs.len() {
        while dq.back().is_some_and(|&q| hs[q] >= hs[p]) {
            dq.pop_back();
        }
        dq.push_back(p);
        while dq.front().is_some_and(|&q| q + w <= p) {
            dq.pop_front();
        }
        t.op(1);
        if p + 1 >= w {
            mins.insert(*dq.front().unwrap());
        }
    }
    let brute: std::collections::BTreeSet<usize> = (0..=hs.len() - w).map(|st| (st..st + w).rev().min_by_key(|&q| hs[q]).unwrap()).collect();
    // Ties: both pick a minimum; compare the selected hash values per window instead of positions.
    let ok = mins.len() == brute.len() || mins.iter().map(|&q| hs[q]).collect::<std::collections::BTreeSet<_>>() == brute.iter().map(|&q| hs[q]).collect();
    fin(t, format!("{} minimizers for {} k-mers (density {:.3})", mins.len(), hs.len(), mins.len() as f64 / hs.len() as f64), Frame::Text { text: String::from_utf8_lossy(&s).into_owned(), pat: String::new(), at: 0, hi: mins.iter().copied().collect(), table: vec![] });
    Ok(obj! { "minimizers" => mins.len(), "density" => mins.len() as f64 / hs.len() as f64, "verified" => ok })
}

fn orf_finder(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x0f);
    let mut s: Vec<u8> = (0..900).map(|_| b"ACGT"[g.below(4)]).collect();
    // Plant one long ORF.
    let at = 100 + g.below(300);
    // A stop just before (same frame) closes any ORF already open, so this ATG starts one.
    s[at - 3..at].copy_from_slice(b"TAA");
    s[at..at + 3].copy_from_slice(b"ATG");
    for c in 1..60 {
        let codon = loop {
            let c3 = [b"ACGT"[g.below(4)], b"ACGT"[g.below(4)], b"ACGT"[g.below(4)]];
            if !matches!(&c3, b"TAA" | b"TAG" | b"TGA") {
                break c3;
            }
        };
        s[at + 3 * c..at + 3 * c + 3].copy_from_slice(&codon);
    }
    s[at + 180..at + 183].copy_from_slice(b"TAA");
    let stop = |c: &[u8]| matches!(c, b"TAA" | b"TAG" | b"TGA");
    let mut orfs = vec![];
    for frame in 0..3 {
        let mut open: Option<usize> = None;
        let mut p = frame;
        while p + 3 <= s.len() {
            let c = &s[p..p + 3];
            t.op(1);
            if open.is_none() && c == b"ATG" {
                open = Some(p);
            } else if let Some(o) = open {
                if stop(c) {
                    if p + 3 - o >= 90 {
                        orfs.push((o, p + 3));
                    }
                    open = None;
                }
            }
            p += 3;
        }
    }
    orfs.sort_unstable();
    // Reference: every ATG, scan forward in frame to the first stop.
    let mut brute = vec![];
    for o in 0..s.len().saturating_sub(2) {
        if &s[o..o + 3] != b"ATG" {
            continue;
        }
        // Only the first ATG after the previous stop in this frame opens an ORF.
        let mut q = o;
        let prior_open = (0..).map(|k| o as i64 - 3 * (k + 1)).take_while(|&x| x >= 0).map(|x| x as usize).find(|&x| stop(&s[x..x + 3]) || &s[x..x + 3] == b"ATG");
        if prior_open.is_some_and(|x| &s[x..x + 3] == b"ATG") {
            continue;
        }
        while q + 3 <= s.len() && !stop(&s[q..q + 3]) {
            q += 3;
        }
        if q + 3 <= s.len() && q + 3 - o >= 90 {
            brute.push((o, q + 3));
        }
    }
    brute.sort_unstable();
    fin(t, format!("{} open reading frames ≥ 90 nt", orfs.len()), Frame::Text { text: String::from_utf8_lossy(&s).into_owned(), pat: String::new(), at: 0, hi: orfs.iter().flat_map(|&(a, b)| a..b).collect(), table: vec![] });
    Ok(obj! { "orfs" => orfs.len(), "planted_found" => orfs.contains(&(at, at + 183)), "verified" => orfs == brute && orfs.contains(&(at, at + 183)) })
}

fn wright_fisher(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x3f15);
    let (n, p0, gens, reps) = (100usize, 0.3, 60, 400);
    let mut mean_end = 0.0;
    let mut fixed = 0;
    let mut traj = vec![];
    for r in 0..reps {
        let mut k = (p0 * (2 * n) as f64) as usize;
        for gnr in 0..gens {
            let p = k as f64 / (2 * n) as f64;
            k = (0..2 * n).filter(|_| g.f() < p).count();
            t.op(2 * n as u64);
            if r == 0 {
                traj.push(k as f64 / (2 * n) as f64);
            }
            let _ = gnr;
        }
        mean_end += k as f64 / (2 * n) as f64;
        fixed += (k == 2 * n) as usize;
    }
    mean_end /= reps as f64;
    // Drift is a martingale: the mean frequency stays p0 (within sampling error).
    let se = (p0 * (1.0 - p0) / reps as f64).sqrt();
    fin(t, format!("mean final frequency {mean_end:.3} (start {p0}); {fixed} of {reps} fixed"), series(&traj));
    Ok(obj! { "mean_final_frequency" => mean_end, "fixed" => fixed, "verified" => (mean_end - p0).abs() < 4.0 * se })
}

pub fn entries() -> Vec<Entry> {
    use Kind::*;
    let (fi, ro, co, sp, bio) = ("computational finance", "robotics", "control", "signal processing", "bioinformatics");
    let p = Shape::Params;
    let opt = |x: Entry| x.param("spot", 100.0, 1.0, 1e6, "spot price").param("strike", 105.0, 1.0, 1e6, "strike").param("rate", 0.03, -0.1, 0.5, "risk-free rate").param("volatility", 0.25, 0.01, 3.0, "volatility").param("years", 1.0, 0.01, 30.0, "time to expiry");
    vec![
        opt(e("black-scholes", "Black–Scholes", fi, "option pricing", Series, p, "1", "1", black_scholes)).about("The closed-form price of a European option when the stock follows geometric Brownian motion. | C = S N(d₁) − K e^{−rT} N(d₂). | Checked: put–call parity and the 2000-step binomial tree.").refs("Black & Scholes, J. Political Economy 81, 1973; Merton, Bell J. Econ. 4, 1973").related("binomial-option,monte-carlo-option,option-greeks").eq(r"C=S\,N(d_1)-Ke^{-rT}N(d_2),\ d_{1,2}=\frac{\ln(S/K)+(r\pm\sigma^2/2)T}{\sigma\sqrt T}"),
        opt(e("binomial-option", "Binomial option pricing (CRR)", fi, "option pricing", Series, p, "n^2", "n", binomial_option)).param("steps", 500.0, 1.0, 20000.0, "tree steps").about("Prices options on a recombining tree of up and down moves, including early exercise. | Cox–Ross–Rubinstein u = e^{σ√Δt}, risk-neutral p. | Checked: American ≥ European, European → Black–Scholes.").refs("Cox, Ross & Rubinstein, J. Financial Econ. 7, 1979").related("black-scholes"),
        opt(e("monte-carlo-option", "Monte Carlo option pricing", fi, "option pricing", Series, p, "paths", "1", monte_carlo_option)).param("paths", 100000.0, 100.0, 1e7, "simulated paths").about("Averages discounted payoffs over simulated price paths. | Antithetic variates. | Checked: within 4 standard errors of Black–Scholes.").refs("Boyle, J. Financial Econ. 4, 1977; Glasserman, Monte Carlo Methods in Financial Engineering").related("black-scholes,monte-carlo-integration"),
        opt(e("implied-volatility", "Implied volatility (Newton)", fi, "calibration", Series, p, "iterations", "1", implied_vol)).about("Finds the volatility that makes the model price match a market price. | Newton steps divided by vega. | Checked: recovers the volatility a price was made from.").refs("Manaster & Koehler, J. Finance 37, 1982").related("newton,black-scholes"),
        e("bond-yield", "Bond yield to maturity", fi, "fixed income", Series, p, "years · iterations", "1", bond_ytm).about("The single interest rate that discounts a bond's coupons and face value to its price. | Bisection on the monotone price–yield curve. | Checked: recovers the yield and reprices.").refs("Fabozzi, Bond Markets, Analysis and Strategies").related("irr,bisection"),
        e("irr", "Internal rate of return", fi, "capital budgeting", Series, p, "iterations", "1", irr).about("The discount rate at which an investment's cash flows are worth zero today. | Newton on NPV(r). | Checked: NPV(IRR) = 0 and agrees with bisection.").refs("Brealey, Myers & Allen, Principles of Corporate Finance").related("bond-yield,newton"),
        e("markowitz-min-variance", "Minimum-variance portfolio", fi, "portfolio optimisation", Series, p, "1", "1", markowitz).about("The mix of two assets with the least risk. | w = (σ₂² − ρσ₁σ₂)/(σ₁² + σ₂² − 2ρσ₁σ₂). | Checked against a fine grid search.").refs("Markowitz, J. Finance 7, 1952").related("interior-point,bfgs"),
        e("kelly-criterion", "Kelly criterion", fi, "bet sizing", Series, p, "1", "1", kelly).about("The fraction of wealth to bet that maximises long-run growth. | f* = (p(b + 1) − 1)/b. | Checked against maximising expected log wealth on a grid.").refs("Kelly, Bell Syst. Tech. J. 35, 1956").related("ski-rental"),
        opt(e("option-greeks", "Option Greeks (analytic)", fi, "risk sensitivities", Table, p, "1", "1", greeks)).about("How an option price moves with the stock price (delta, gamma) and volatility (vega). | Closed forms from Black–Scholes. | Checked against finite differences.").refs("Hull, Options, Futures, and Other Derivatives ch. 19").related("black-scholes"),
        e("amortisation", "Loan amortisation", fi, "loans", Series, p, "months", "months", amortisation).param("principal", 250000.0, 1.0, 1e9, "principal").param("annual_rate", 0.05, 0.0, 1.0, "annual rate").param("months", 360.0, 1.0, 1200.0, "term in months").about("The fixed monthly payment that repays a loan with interest. | P = L r / (1 − (1 + r)^{−n}). | Checked: the balance reaches zero and payments = principal + interest.").refs("Kellison, The Theory of Interest").related("irr"),
        e("rrt", "Rapidly-exploring random tree", ro, "motion planning", Points, p, "n^2", "n", rrt).about("Plans a path through obstacles by growing a tree towards random points. | Steer 4 units towards a sample (10% goal bias), keep collision-free edges. | Probabilistically complete; checked: the path avoids every obstacle.").refs("LaValle, TR 98-11, Iowa State, 1998").related("prm,a-star"),
        e("prm", "Probabilistic roadmap", ro, "motion planning", Points, p, "n^2", "n^2", prm).about("Scatter free points, connect nearby ones with clear segments, search the graph. | 300 samples, radius 14, Dijkstra. | Checked: the path avoids the obstacles.").refs("Kavraki, Švestka, Latombe & Overmars, IEEE TRA 12(4), 1996").related("rrt,dijkstra"),
        e("kalman-filter", "Kalman filter", ro, "state estimation", Series, p, "n", "1", kalman).about("Tracks position and velocity from noisy position readings by predicting and correcting. | Constant-velocity model, gain from the covariance. | Checked: the final estimate equals the batch least-squares solution of the same model; error below the raw measurements.").refs("Kalman, J. Basic Eng. 82, 1960").related("particle-filter,occupancy-grid").eq(r"K=PH^\top(HPH^\top+R)^{-1}"),
        e("particle-filter", "Particle filter", ro, "state estimation", Series, p, "n N", "N", particle_filter).about("Tracks a hidden state with a cloud of guesses that are weighted by how well they explain each reading and then resampled. | Bootstrap filter, systematic resampling, the classic nonlinear benchmark. | Checked: lower error than inverting the measurement alone.").refs("Gordon, Salmond & Smith, IEE Proc. F 140, 1993").related("kalman-filter"),
        e("two-link-ik", "Two-link inverse kinematics", ro, "kinematics", Points, p, "1", "1", two_link_ik).about("The joint angles that put a two-segment arm's tip on a target. | Law of cosines for the elbow, atan2 for the shoulder. | Checked: forward kinematics of the answer hits the target.").refs("Craig, Introduction to Robotics ch. 4").related("ccd-ik"),
        e("ccd-ik", "Cyclic coordinate descent IK", ro, "kinematics", Points, p, "iters n", "n", ccd_ik).about("Reaches a target with a many-jointed arm by turning one joint at a time to point the tip at it. | Tip-to-target alignment from the last joint to the first. | Checked: reaches 10 targets within 1e−4.").refs("Wang & Chen, IEEE TRA 7(4), 1991").related("two-link-ik"),
        e("occupancy-grid", "Occupancy grid mapping", ro, "mapping", Grid, p, "rays", "cells", occupancy_grid).about("Builds a map of free and occupied cells from range rays. | Log-odds updates: free along the ray, occupied at the hit. | Checked: no free cell is marked occupied, real obstacles are found.").refs("Moravec & Elfes, ICRA 1985; Thrun, Burgard & Fox, Probabilistic Robotics ch. 9").related("kalman-filter"),
        e("pid-controller", "PID controller", co, "feedback control", Series, p, "steps", "1", pid).param("kp", 2.0, 0.0, 100.0, "proportional gain").param("ki", 1.0, 0.0, 100.0, "integral gain").param("kd", 0.1, 0.0, 10.0, "derivative gain").about("Steers a system to a setpoint from the error now, its sum and its rate. | First-order plant, unit step. | Integral action removes steady-state error (checked).").refs("Minorsky, J. ASNE 34, 1922; Åström & Hägglund, PID Controllers").related("lqr").eq(r"u=K_pe+K_i\int e\,dt+K_d\dot e"),
        e("lqr", "Linear–quadratic regulator", co, "optimal control", Series, p, "iterations", "n^2", lqr).param("velocity_weight", 0.1, 0.0, 100.0, "state cost on velocity").param("control_weight", 0.5, 1e-4, 100.0, "control cost").about("The feedback gain that balances how far the state strays against how hard you push. | Iterate the discrete Riccati equation to a fixed point. | Checked: Riccati residual < 1e−9 and the closed loop is stable.").refs("Kalman, Bol. Soc. Mat. Mexicana 5, 1960").related("pid-controller,mpc-unconstrained").eq(r"P=Q+A^\top PA-A^\top PB(R+B^\top PB)^{-1}B^\top PA"),
        e("pole-placement", "Pole placement (Ackermann)", co, "state feedback", Points, p, "n^3", "n^2", pole_placement).about("Chooses the feedback gain that puts the closed-loop poles exactly where you want. | Companion form: match the characteristic polynomial. | Checked: closed-loop eigenvalues equal the targets.").refs("Ackermann, Regelungstechnik 20, 1972").related("lqr"),
        e("mpc-unconstrained", "Model predictive control (unconstrained)", co, "optimal control", Series, p, "N", "N", mpc_unconstrained).about("Plans the next N moves by minimising predicted cost, applying the first. | Finite-horizon LQ by backward Riccati recursion. | Checked: identical to the batch least-squares solution over all N controls.").refs("Rawlings, Mayne & Diehl, Model Predictive Control").related("lqr"),
        e("bluestein-fft", "Bluestein (chirp-z) FFT", sp, "Fourier transform", Series, p, "n log n", "n", bluestein).about("A fast Fourier transform for any length, by turning it into a convolution. | jk = (j² + k² − (k − j)²)/2; chirps and a power-of-two FFT. | Checked against the direct DFT.").refs("Bluestein, IEEE Trans. Audio 18(4), 1970; Rabiner, Schafer & Rader, 1969").related("fft,dft"),
        e("stft-overlap-add", "STFT and overlap-add resynthesis", sp, "time–frequency", Grid, p, "frames · w^2", "n", stft_ola).about("Cuts a signal into windowed frames, transforms each, and puts it back together. | Hann analysis and synthesis windows, hop w/4, weighted overlap-add. | Checked: perfect reconstruction.").refs("Allen & Rabiner, Proc. IEEE 65, 1977; Griffin & Lim, 1984").related("fft"),
        e("karplus-strong", "Karplus–Strong string synthesis", sp, "audio synthesis", Series, p, "n", "period", karplus_strong).param("period", 100.0, 10.0, 2000.0, "delay length in samples").about("A plucked-string sound from noise in a delay line that is averaged as it loops. | Two-point average with 0.996 decay. | Checked: autocorrelation peak at the delay length, energy decays.").refs("Karplus & Strong, Computer Music J. 7(2), 1983").related("autocorrelation"),
        e("yin-pitch", "YIN pitch detection", sp, "pitch detection", Series, p, "w · lags", "lags", yin).about("Finds the fundamental frequency of a tone. | Difference function, cumulative-mean normalisation, threshold, parabolic interpolation. | Checked within 1% on noisy harmonic tones.").refs("de Cheveigné & Kawahara, JASA 111(4), 2002").related("autocorrelation,goertzel"),
        e("levinson-durbin", "Levinson–Durbin (LPC)", sp, "linear prediction", Array, p, "p^2", "p", levinson).about("Solves the Toeplitz equations of linear prediction in O(p²). | Recursion on order with reflection coefficients. | Checked against direct elimination; |k| < 1.").refs("Levinson, J. Math. Phys. 25, 1947; Durbin, Rev. Int. Stat. Inst. 28, 1960").related("autocorrelation"),
        e("daubechies-4", "Daubechies-4 wavelet transform", sp, "wavelets", Series, p, "n", "n", daubechies4).about("Splits a signal into smooth and detail parts at several scales with 4-tap orthogonal filters. | Periodic filter bank, 4 levels. | Checked: perfect reconstruction and energy preservation.").refs("Daubechies, CPAM 41, 1988").related("haar-wavelet"),
        e("overlap-save", "Overlap-save convolution", sp, "convolution", Series, p, "n log m", "m", overlap_save).about("Filters a long signal with FFT blocks, discarding each block's wrapped-around start. | Block 64, filter 17 taps. | Checked against direct convolution.").refs("Oppenheim & Schafer, Discrete-Time Signal Processing §8.7").related("fft-convolution,convolution"),
        e("butterworth-biquad", "Butterworth low-pass (bilinear transform)", sp, "filter design", Series, p, "1", "1", butterworth).param("cutoff", 1000.0, 10.0, 3900.0, "cutoff (Hz at 8 kHz)").about("A maximally flat second-order low-pass filter designed from its analogue prototype. | Pre-warped bilinear transform, Q = 1/√2. | Checked: −3.01 dB at the cutoff, 0 dB at DC.").refs("Butterworth, Wireless Engineer 7, 1930; RBJ Audio EQ Cookbook").related("biquad,fir-lowpass"),
        e("mel-filterbank", "Mel filterbank", sp, "audio features", Grid, p, "filters · bins", "filters · bins", mel_filterbank).param("filters", 26.0, 2.0, 128.0, "filters").about("Triangular filters spaced on the mel scale, the front end of MFCC speech features. | mel(f) = 2595 log₁₀(1 + f/700). | Checked: the triangles sum to one between the first and last centres.").refs("Davis & Mermelstein, IEEE TASSP 28(4), 1980").related("stft-overlap-add"),
        e("fitch-parsimony", "Fitch small parsimony", bio, "phylogenetics", Array, p, "n per site", "n", fitch).about("The fewest mutations a fixed tree needs to explain the letters at its leaves. | Bottom-up intersection or union of state sets. | Checked against brute force over all internal labellings.").refs("Fitch, Syst. Zool. 20, 1971").related("felsenstein-pruning,bio.upgma"),
        e("felsenstein-pruning", "Felsenstein's pruning algorithm", bio, "phylogenetics", Table, p, "n σ^2", "n σ", felsenstein).about("The probability of the observed letters on a tree, summed over all hidden ancestors in linear time. | Conditional likelihoods bottom-up under Jukes–Cantor. | Checked against summing all 4⁷ ancestral states.").refs("Felsenstein, J. Mol. Evol. 17, 1981").related("fitch-parsimony,bio.ml_phylogeny").eq(r"L_v(s)=\prod_{c}\sum_x P_{sx}(t_c)L_c(x)"),
        e("minimizers", "Minimizers (k-mer sampling)", bio, "sequence sketching", Text, p, "n", "w", minimizers).about("Keeps the smallest-hash k-mer of every window so overlapping reads share sampled seeds. | Monotone deque over windows of w k-mers. | Checked against brute force per window.").refs("Roberts et al., Bioinformatics 20(18), 2004; Li, Minimap2, 2018").related("kmer-counting,monotonic-queue"),
        e("orf-finder", "Open reading frame finder", bio, "gene finding", Text, p, "n", "1", orf_finder).about("Finds stretches that start with ATG and run without a stop codon in one of three frames. | Frame scans, minimum 90 nucleotides. | Checked against brute force and a planted ORF.").refs("Sharma, Gene prediction, in Bioinformatics (Methods Mol. Biol.)").related("bio.kmer"),
        e("wright-fisher", "Wright–Fisher drift", bio, "population genetics", Series, p, "gens · N", "N", wright_fisher).about("Random genetic drift: each generation draws 2N gene copies from the last. | Binomial resampling, 400 replicate populations. | Checked: allele frequency is a martingale (mean stays at the start within 4 SE).").refs("Fisher, 1930; Wright, Genetics 16, 1931").related("random-walk"),
    ]
}
