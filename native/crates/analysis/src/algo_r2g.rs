//! Round two (ROADMAP 6u): computer graphics (rasterisation, clipping, curves, noise,
//! dithering) and image processing (filters, edges, thresholds, morphology, labelling,
//! transforms). Each run checks itself against an independent reference and reports `verified`.

use super::{e, nums_json, Entry, Frame, Input, Kind, Res, Rng, Shape, Tracer};
use modeldive_core::obj;
use std::collections::{HashSet, VecDeque};

fn fin(t: &mut Tracer, note: impl Into<String>, f: Frame) {
    t.step(note, f);
}

fn grid(w: usize, h: usize, v: Vec<f64>) -> Frame {
    Frame::Grid { w, h, v, hi: vec![] }
}

fn mask_frame(w: usize, h: usize, px: &HashSet<(i64, i64)>) -> Frame {
    let mut v = vec![0.0; w * h];
    for &(x, y) in px {
        if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
            v[y as usize * w + x as usize] = 1.0;
        }
    }
    grid(w, h, v)
}

// ---------- lines, circles, ellipses ----------

fn dda(x0: f64, y0: f64, x1: f64, y1: f64, t: &mut Tracer) -> Vec<(i64, i64)> {
    let steps = (x1 - x0).abs().max((y1 - y0).abs()).ceil().max(1.0) as usize;
    let (dx, dy) = ((x1 - x0) / steps as f64, (y1 - y0) / steps as f64);
    (0..=steps)
        .map(|k| {
            t.op(1);
            ((x0 + dx * k as f64).round() as i64, (y0 + dy * k as f64).round() as i64)
        })
        .collect()
}

fn dda_e(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xdda);
    let mut ok = true;
    let mut all = HashSet::new();
    for _ in 0..12 {
        let (x0, y0, x1, y1) = (g.below(64) as f64, g.below(64) as f64, g.below(64) as f64, g.below(64) as f64);
        let px = dda(x0, y0, x1, y1, t);
        ok &= px.first() == Some(&(x0 as i64, y0 as i64)) && px.last() == Some(&(x1 as i64, y1 as i64));
        ok &= px.windows(2).all(|w| (w[0].0 - w[1].0).abs() <= 1 && (w[0].1 - w[1].1).abs() <= 1);
        // Each pixel lies within half a pixel (plus rounding) of the ideal line along the minor axis.
        let len = (x1 - x0).hypot(y1 - y0).max(1e-9);
        for &(x, y) in &px {
            let d = ((x1 - x0) * (y0 - y as f64) - (x0 - x as f64) * (y1 - y0)).abs() / len;
            ok &= d <= 0.71;
        }
        all.extend(px);
    }
    fin(t, "12 lines by the digital differential analyser", mask_frame(64, 64, &all));
    Ok(obj! { "pixels" => all.len(), "verified" => ok })
}

fn wu_line(x0: f64, y0: f64, x1: f64, y1: f64, t: &mut Tracer) -> Vec<(i64, i64, f64)> {
    let steep = (y1 - y0).abs() > (x1 - x0).abs();
    let (mut x0, mut y0, mut x1, mut y1) = if steep { (y0, x0, y1, x1) } else { (x0, y0, x1, y1) };
    if x0 > x1 {
        std::mem::swap(&mut x0, &mut x1);
        std::mem::swap(&mut y0, &mut y1);
    }
    let grad = if x1 == x0 { 1.0 } else { (y1 - y0) / (x1 - x0) };
    let mut out = Vec::new();
    let mut put = |x: i64, y: i64, c: f64| out.push(if steep { (y, x, c) } else { (x, y, c) });
    let (xs, xe) = (x0.round() as i64, x1.round() as i64);
    for x in xs..=xe {
        let y = y0 + grad * (x as f64 - x0);
        let fl = y.floor();
        put(x, fl as i64, 1.0 - (y - fl));
        put(x, fl as i64 + 1, y - fl);
        t.op(1);
    }
    out
}

fn wu_e(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x3a1);
    let mut ok = true;
    let mut img = vec![0.0; 64 * 64];
    for _ in 0..8 {
        let (x0, y0, x1, y1) = (g.below(64) as f64, g.below(64) as f64, g.below(64) as f64, g.below(64) as f64);
        let px = wu_line(x0, y0, x1, y1, t);
        // Coverage of each major-axis column sums to one (the line has unit thickness).
        let steep = (y1 - y0).abs() > (x1 - x0).abs();
        let mut col: std::collections::HashMap<i64, f64> = std::collections::HashMap::new();
        for &(x, y, c) in &px {
            *col.entry(if steep { y } else { x }).or_default() += c;
            if (0..64).contains(&x) && (0..64).contains(&y) {
                img[y as usize * 64 + x as usize] += c;
            }
        }
        ok &= col.values().all(|&s| (s - 1.0).abs() < 1e-9);
    }
    fin(t, "anti-aliased lines (Xiaolin Wu)", grid(64, 64, img));
    Ok(obj! { "verified" => ok })
}

fn midpoint_ellipse(a: i64, b: i64, t: &mut Tracer) -> HashSet<(i64, i64)> {
    let mut s = HashSet::new();
    let (a2, b2) = (a * a, b * b);
    let (mut x, mut y) = (0i64, b);
    let mut d1 = b2 - a2 * b + a2 / 4;
    let plot = |x: i64, y: i64, s: &mut HashSet<(i64, i64)>| {
        for (sx, sy) in [(1, 1), (-1, 1), (1, -1), (-1, -1)] {
            s.insert((sx * x, sy * y));
        }
    };
    while b2 * x <= a2 * y {
        plot(x, y, &mut s);
        t.op(1);
        if d1 < 0 {
            d1 += b2 * (2 * x + 3);
        } else {
            d1 += b2 * (2 * x + 3) + a2 * (-2 * y + 2);
            y -= 1;
        }
        x += 1;
    }
    let mut d2 = b2 * (2 * x + 1) * (2 * x + 1) / 4 + a2 * (y - 1) * (y - 1) - a2 * b2;
    while y >= 0 {
        plot(x, y, &mut s);
        t.op(1);
        if d2 > 0 {
            d2 += a2 * (-2 * y + 3);
        } else {
            d2 += b2 * (2 * x + 2) + a2 * (-2 * y + 3);
            x += 1;
        }
        y -= 1;
    }
    s
}

fn ellipse_e(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xe11);
    let (a, b) = (5 + g.below(25) as i64, 3 + g.below(25) as i64);
    let s = midpoint_ellipse(a, b, t);
    // Every pixel is within one pixel of the true ellipse (radial distance), and the curve is closed
    // and 8-connected.
    let near = s.iter().all(|&(x, y)| {
        let r = ((x * x) as f64 / (a * a) as f64 + (y * y) as f64 / (b * b) as f64).sqrt();
        let scale = ((x * x + y * y) as f64).sqrt().max(1.0);
        (r - 1.0).abs() * scale <= 1.0 + 1e-9 * scale || (r - 1.0).abs() < 1.2 / (a.min(b) as f64)
    });
    let conn = s.iter().all(|&(x, y)| s.iter().filter(|&&(p, q)| (p, q) != (x, y) && (p - x).abs() <= 1 && (q - y).abs() <= 1).count() >= 2);
    let shifted: HashSet<(i64, i64)> = s.iter().map(|&(x, y)| (x + 32, y + 32)).collect();
    fin(t, format!("ellipse a = {a}, b = {b}: {} pixels", s.len()), mask_frame(64, 64, &shifted));
    Ok(obj! { "a" => a, "b" => b, "pixels" => s.len(), "verified" => near && conn })
}

// ---------- polygon fill and clipping ----------

fn inside(poly: &[[f64; 2]], p: [f64; 2]) -> bool {
    let mut c = false;
    let n = poly.len();
    for k in 0..n {
        let (a, b) = (poly[k], poly[(k + 1) % n]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) {
            c = !c;
        }
    }
    c
}

fn star(g: &mut Rng, cx: f64, cy: f64, n: usize) -> Vec<[f64; 2]> {
    (0..n)
        .map(|k| {
            let a = k as f64 / n as f64 * std::f64::consts::TAU;
            let r = 8.0 + g.f() * 22.0;
            [cx + r * a.cos(), cy + r * a.sin()]
        })
        .collect()
}

fn scanline_fill(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x5ca);
    let poly = star(&mut g, 32.0, 32.0, 9);
    let (w, h) = (64usize, 64usize);
    let mut img = vec![0.0; w * h];
    for y in 0..h {
        let yc = y as f64 + 0.5;
        // Edge table: x of every crossing at this scanline, sorted, filled in pairs.
        let mut xs: Vec<f64> = Vec::new();
        for k in 0..poly.len() {
            let (a, b) = (poly[k], poly[(k + 1) % poly.len()]);
            if (a[1] > yc) != (b[1] > yc) {
                xs.push(a[0] + (yc - a[1]) * (b[0] - a[0]) / (b[1] - a[1]));
            }
        }
        xs.sort_by(f64::total_cmp);
        for pair in xs.chunks(2) {
            if pair.len() == 2 {
                for x in 0..w {
                    let xc = x as f64 + 0.5;
                    if xc > pair[0] && xc < pair[1] {
                        img[y * w + x] = 1.0;
                    }
                }
            }
        }
        t.op(xs.len() as u64 + 1);
        if y % 8 == 0 {
            let im = img.clone();
            t.lazy(|| format!("scanline {y}: {} crossings", xs.len()), || grid(w, h, im));
        }
    }
    let ok = (0..w * h).all(|k| (img[k] == 1.0) == inside(&poly, [(k % w) as f64 + 0.5, (k / w) as f64 + 0.5]));
    let filled = img.iter().filter(|&&v| v == 1.0).count();
    Ok(obj! { "filled" => filled, "verified" => ok })
}

const LEFT: u8 = 1;
const RIGHT: u8 = 2;
const BOTTOM: u8 = 4;
const TOP: u8 = 8;

fn outcode(x: f64, y: f64, r: [f64; 4]) -> u8 {
    let mut c = 0;
    if x < r[0] {
        c |= LEFT;
    } else if x > r[2] {
        c |= RIGHT;
    }
    if y < r[1] {
        c |= BOTTOM;
    } else if y > r[3] {
        c |= TOP;
    }
    c
}

pub fn cohen_sutherland(mut p: [f64; 4], r: [f64; 4], t: &mut Tracer) -> Option<[f64; 4]> {
    let (mut c0, mut c1) = (outcode(p[0], p[1], r), outcode(p[2], p[3], r));
    loop {
        t.op(1);
        if c0 | c1 == 0 {
            return Some(p);
        }
        if c0 & c1 != 0 {
            return None;
        }
        let c = if c0 != 0 { c0 } else { c1 };
        let (x0, y0, x1, y1) = (p[0], p[1], p[2], p[3]);
        let (x, y) = if c & TOP != 0 {
            (x0 + (x1 - x0) * (r[3] - y0) / (y1 - y0), r[3])
        } else if c & BOTTOM != 0 {
            (x0 + (x1 - x0) * (r[1] - y0) / (y1 - y0), r[1])
        } else if c & RIGHT != 0 {
            (r[2], y0 + (y1 - y0) * (r[2] - x0) / (x1 - x0))
        } else {
            (r[0], y0 + (y1 - y0) * (r[0] - x0) / (x1 - x0))
        };
        if c == c0 {
            p[0] = x;
            p[1] = y;
            c0 = outcode(x, y, r);
        } else {
            p[2] = x;
            p[3] = y;
            c1 = outcode(x, y, r);
        }
    }
}

pub fn liang_barsky(p: [f64; 4], r: [f64; 4], t: &mut Tracer) -> Option<[f64; 4]> {
    let (dx, dy) = (p[2] - p[0], p[3] - p[1]);
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for (pp, q) in [(-dx, p[0] - r[0]), (dx, r[2] - p[0]), (-dy, p[1] - r[1]), (dy, r[3] - p[1])] {
        t.op(1);
        if pp == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let u = q / pp;
            if pp < 0.0 {
                t0 = t0.max(u);
            } else {
                t1 = t1.min(u);
            }
        }
    }
    if t0 > t1 {
        return None;
    }
    Some([p[0] + t0 * dx, p[1] + t0 * dy, p[0] + t1 * dx, p[1] + t1 * dy])
}

/// Reference: the visible parameter range by dense sampling.
fn clip_sample(p: [f64; 4], r: [f64; 4]) -> Option<(f64, f64)> {
    let ins: Vec<f64> = (0..=20000).map(|k| k as f64 / 20000.0).filter(|&u| {
        let (x, y) = (p[0] + u * (p[2] - p[0]), p[1] + u * (p[3] - p[1]));
        x >= r[0] && x <= r[2] && y >= r[1] && y <= r[3]
    }).collect();
    Some((*ins.first()?, *ins.last()?))
}

fn clip_e(i: &Input, t: &mut Tracer, lb: bool) -> Res {
    let mut g = Rng(i.seed ^ 0xc11);
    let r = [20.0, 15.0, 70.0, 60.0];
    let mut ok = true;
    let mut segs = Vec::new();
    for k in 0..40 {
        let p = [g.f() * 100.0, g.f() * 80.0, g.f() * 100.0, g.f() * 80.0];
        let mut quiet = Tracer::quiet();
        let tr = if k == 0 { &mut *t } else { &mut quiet };
        let got = if lb { liang_barsky(p, r, tr) } else { cohen_sutherland(p, r, tr) };
        let want = clip_sample(p, r);
        let len = (p[2] - p[0]).hypot(p[3] - p[1]);
        ok &= match (got, want) {
            (None, None) => true,
            (Some(c), Some((u0, u1))) => {
                // Same visible piece (either endpoint order) within the sampling step.
                let at = |u: f64| [p[0] + u * (p[2] - p[0]), p[1] + u * (p[3] - p[1])];
                let (a, b) = (at(u0), at(u1));
                let tol = len / 20000.0 * 2.0 + 1e-9;
                let d = |x: [f64; 2], y: [f64; 2]| (x[0] - y[0]).hypot(x[1] - y[1]);
                (d([c[0], c[1]], a) <= tol && d([c[2], c[3]], b) <= tol) || (d([c[0], c[1]], b) <= tol && d([c[2], c[3]], a) <= tol)
            }
            (Some(c), None) => (c[2] - c[0]).hypot(c[3] - c[1]) < 1e-6,
            (None, Some((u0, u1))) => (u1 - u0) * len < 1e-2,
        };
        if let Some(c) = got {
            segs.push([c[0], c[1]]);
            segs.push([c[2], c[3]]);
        }
    }
    let n = segs.len();
    let mut pts = segs;
    pts.extend([[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]]);
    fin(t, format!("{} segments survive the clip", n / 2), Frame::Points { pts, path: vec![n, n + 1, n + 2, n + 3, n], segs: (0..n / 2).map(|k| (2 * k, 2 * k + 1)).collect(), hi: vec![], label: vec![] });
    Ok(obj! { "visible" => n / 2, "verified" => ok })
}

fn cohen_e(i: &Input, t: &mut Tracer) -> Res {
    clip_e(i, t, false)
}
fn liang_e(i: &Input, t: &mut Tracer) -> Res {
    clip_e(i, t, true)
}

fn cyrus_beck(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xcb);
    // Convex window: a hexagon (counter-clockwise).
    let win: Vec<[f64; 2]> = (0..6).map(|k| {
        let a = k as f64 * std::f64::consts::TAU / 6.0;
        [50.0 + 30.0 * a.cos(), 40.0 + 30.0 * a.sin()]
    }).collect();
    let mut ok = true;
    let mut segs = Vec::new();
    for _ in 0..30 {
        let p = [g.f() * 100.0, g.f() * 80.0, g.f() * 100.0, g.f() * 80.0];
        let d = [p[2] - p[0], p[3] - p[1]];
        let (mut t0, mut t1) = (0.0f64, 1.0f64);
        let mut empty = false;
        for k in 0..6 {
            let (a, b) = (win[k], win[(k + 1) % 6]);
            let nrm = [-(b[1] - a[1]), b[0] - a[0]]; // inward for CCW
            let num = nrm[0] * (p[0] - a[0]) + nrm[1] * (p[1] - a[1]);
            let den = nrm[0] * d[0] + nrm[1] * d[1];
            t.op(1);
            if den.abs() < 1e-12 {
                if num < 0.0 {
                    empty = true;
                }
            } else {
                let u = -num / den;
                if den > 0.0 { t0 = t0.max(u) } else { t1 = t1.min(u) }
            }
        }
        let got = (!empty && t0 <= t1).then_some((t0, t1));
        let ins: Vec<f64> = (0..=20000).map(|k| k as f64 / 20000.0).filter(|&u| inside(&win, [p[0] + u * d[0], p[1] + u * d[1]])).collect();
        let want = ins.first().map(|&a| (a, *ins.last().unwrap()));
        ok &= match (got, want) {
            (Some(a), Some(b)) => (a.0 - b.0).abs() < 2e-4 && (a.1 - b.1).abs() < 2e-4,
            (None, None) => true,
            (Some(a), None) => a.1 - a.0 < 1e-3,
            (None, Some(b)) => b.1 - b.0 < 1e-3,
        };
        if let Some((a, b)) = got {
            segs.push([p[0] + a * d[0], p[1] + a * d[1]]);
            segs.push([p[0] + b * d[0], p[1] + b * d[1]]);
        }
    }
    let n = segs.len();
    let mut pts = segs;
    pts.extend(win.iter().copied());
    fin(t, format!("{} segments clipped to a hexagon", n / 2), Frame::Points { pts, path: (n..n + 6).chain([n]).collect(), segs: (0..n / 2).map(|k| (2 * k, 2 * k + 1)).collect(), hi: vec![], label: vec![] });
    Ok(obj! { "visible" => n / 2, "verified" => ok })
}

// ---------- curves ----------

fn ctrl(i: &Input, n: usize) -> Vec<[f64; 2]> {
    let mut g = Rng(i.seed ^ 0xc0);
    (0..n).map(|k| [k as f64 * 100.0 / (n - 1) as f64, g.f() * 100.0]).collect()
}

pub fn de_casteljau(p: &[[f64; 2]], u: f64, t: &mut Tracer) -> [f64; 2] {
    let mut q = p.to_vec();
    for r in 1..p.len() {
        for k in 0..p.len() - r {
            q[k] = [(1.0 - u) * q[k][0] + u * q[k + 1][0], (1.0 - u) * q[k][1] + u * q[k + 1][1]];
            t.op(1);
        }
    }
    q[0]
}

fn binom(n: usize, k: usize) -> f64 {
    (0..k).fold(1.0, |a, j| a * (n - j) as f64 / (j + 1) as f64)
}

fn casteljau_e(i: &Input, t: &mut Tracer) -> Res {
    let p = ctrl(i, 6);
    let n = p.len() - 1;
    let mut err: f64 = 0.0;
    let mut curve = Vec::new();
    for k in 0..=100 {
        let u = k as f64 / 100.0;
        let a = de_casteljau(&p, u, t);
        let b = (0..=n).fold([0.0, 0.0], |s, j| {
            let w = binom(n, j) * u.powi(j as i32) * (1.0 - u).powi((n - j) as i32);
            [s[0] + w * p[j][0], s[1] + w * p[j][1]]
        });
        err = err.max((a[0] - b[0]).abs()).max((a[1] - b[1]).abs());
        curve.push(a);
    }
    let m = curve.len();
    let mut pts = curve;
    pts.extend(p.iter().copied());
    fin(t, "Bézier curve by repeated interpolation", Frame::Points { pts, path: (0..m).collect(), segs: (m..m + n).map(|k| (k, k + 1)).collect(), hi: (m..m + n + 1).collect(), label: vec![] });
    Ok(obj! { "degree" => n, "max_error_vs_bernstein" => err, "verified" => err < 1e-9 })
}

fn cox_de_boor(k: usize, d: usize, u: f64, kn: &[f64]) -> f64 {
    if d == 0 {
        return if (kn[k] <= u && u < kn[k + 1]) || (u == *kn.last().unwrap() && kn[k] < u && u <= kn[k + 1]) { 1.0 } else { 0.0 };
    }
    let a = if kn[k + d] > kn[k] { (u - kn[k]) / (kn[k + d] - kn[k]) * cox_de_boor(k, d - 1, u, kn) } else { 0.0 };
    let b = if kn[k + d + 1] > kn[k + 1] { (kn[k + d + 1] - u) / (kn[k + d + 1] - kn[k + 1]) * cox_de_boor(k + 1, d - 1, u, kn) } else { 0.0 };
    a + b
}

pub fn de_boor(p: &[[f64; 2]], deg: usize, kn: &[f64], u: f64, t: &mut Tracer) -> [f64; 2] {
    let n = p.len();
    let mut s = deg;
    while s + 1 < n && kn[s + 1] <= u {
        s += 1;
    }
    let mut d: Vec<[f64; 2]> = (0..=deg).map(|j| p[j + s - deg]).collect();
    for r in 1..=deg {
        for j in (r..=deg).rev() {
            let k = j + s - deg;
            let den = kn[k + deg + 1 - r] - kn[k];
            let a = if den == 0.0 { 0.0 } else { (u - kn[k]) / den };
            d[j] = [(1.0 - a) * d[j - 1][0] + a * d[j][0], (1.0 - a) * d[j - 1][1] + a * d[j][1]];
            t.op(1);
        }
    }
    d[deg]
}

fn de_boor_e(i: &Input, t: &mut Tracer) -> Res {
    let p = ctrl(i, 8);
    let deg = 3;
    let n = p.len();
    // Clamped uniform knots.
    let mut kn = vec![0.0; deg + 1];
    for k in 1..n - deg {
        kn.push(k as f64 / (n - deg) as f64);
    }
    kn.extend(vec![1.0; deg + 1]);
    let mut err: f64 = 0.0;
    let mut curve = Vec::new();
    for k in 0..=100 {
        let u = k as f64 / 100.0;
        let a = de_boor(&p, deg, &kn, u, t);
        let b = (0..n).fold([0.0, 0.0], |s, j| {
            let w = cox_de_boor(j, deg, u, &kn);
            [s[0] + w * p[j][0], s[1] + w * p[j][1]]
        });
        err = err.max((a[0] - b[0]).abs()).max((a[1] - b[1]).abs());
        curve.push(a);
    }
    let m = curve.len();
    let mut pts = curve;
    pts.extend(p.iter().copied());
    fin(t, "cubic B-spline by de Boor's algorithm", Frame::Points { pts, path: (0..m).collect(), segs: (m..m + n - 1).map(|k| (k, k + 1)).collect(), hi: (m..m + n).collect(), label: vec![] });
    Ok(obj! { "degree" => deg, "max_error_vs_cox_de_boor" => err, "verified" => err < 1e-9 })
}

fn catmull_rom(i: &Input, t: &mut Tracer) -> Res {
    let p = ctrl(i, 7);
    let mut curve = Vec::new();
    let mut ok = true;
    for s in 1..p.len() - 2 {
        let (p0, p1, p2, p3) = (p[s - 1], p[s], p[s + 1], p[s + 2]);
        for k in 0..=20 {
            let u = k as f64 / 20.0;
            let (u2, u3) = (u * u, u * u * u);
            // Uniform Catmull–Rom as a cubic Hermite with tangents (p_{i+1} − p_{i−1})/2.
            let c = |a: f64, b: f64, c: f64, d: f64| 0.5 * (2.0 * b + (-a + c) * u + (2.0 * a - 5.0 * b + 4.0 * c - d) * u2 + (-a + 3.0 * b - 3.0 * c + d) * u3);
            let q = [c(p0[0], p1[0], p2[0], p3[0]), c(p0[1], p1[1], p2[1], p3[1])];
            // Reference: Hermite basis.
            let (m1, m2) = ([(p2[0] - p0[0]) / 2.0, (p2[1] - p0[1]) / 2.0], [(p3[0] - p1[0]) / 2.0, (p3[1] - p1[1]) / 2.0]);
            let (h00, h10, h01, h11) = (2.0 * u3 - 3.0 * u2 + 1.0, u3 - 2.0 * u2 + u, -2.0 * u3 + 3.0 * u2, u3 - u2);
            let r = [h00 * p1[0] + h10 * m1[0] + h01 * p2[0] + h11 * m2[0], h00 * p1[1] + h10 * m1[1] + h01 * p2[1] + h11 * m2[1]];
            ok &= (q[0] - r[0]).abs() < 1e-9 && (q[1] - r[1]).abs() < 1e-9;
            if k == 0 {
                ok &= (q[0] - p1[0]).abs() < 1e-9 && (q[1] - p1[1]).abs() < 1e-9;
            }
            curve.push(q);
            t.op(1);
        }
    }
    let m = curve.len();
    let mut pts = curve;
    pts.extend(p.iter().copied());
    fin(t, "Catmull–Rom spline through the control points", Frame::Points { pts, path: (0..m).collect(), segs: vec![], hi: (m..m + p.len()).collect(), label: vec![] });
    Ok(obj! { "segments" => p.len() - 3, "verified" => ok })
}

// ---------- rasterisation, ray casting, contours, noise, dithering ----------

fn edge(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

fn zbuffer(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x2b);
    let (w, h) = (48usize, 48usize);
    let tris: Vec<([[f64; 2]; 3], [f64; 3])> = (0..4).map(|_| ([[g.f() * 48.0, g.f() * 48.0], [g.f() * 48.0, g.f() * 48.0], [g.f() * 48.0, g.f() * 48.0]], [g.f(), g.f(), g.f()])).collect();
    let mut depth = vec![f64::INFINITY; w * h];
    let mut id = vec![-1.0; w * h];
    for (k, (v, z)) in tris.iter().enumerate() {
        let area = edge(v[0], v[1], v[2]);
        if area.abs() < 1e-9 {
            continue;
        }
        let (x0, x1) = (v.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize, v.iter().map(|p| p[0]).fold(0.0, f64::max).ceil().min(w as f64) as usize);
        let (y0, y1) = (v.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize, v.iter().map(|p| p[1]).fold(0.0, f64::max).ceil().min(h as f64) as usize);
        for y in y0..y1 {
            for x in x0..x1 {
                let p = [x as f64 + 0.5, y as f64 + 0.5];
                let (w0, w1, w2) = (edge(v[1], v[2], p) / area, edge(v[2], v[0], p) / area, edge(v[0], v[1], p) / area);
                t.op(1);
                if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                    let d = w0 * z[0] + w1 * z[1] + w2 * z[2];
                    if d < depth[y * w + x] {
                        depth[y * w + x] = d;
                        id[y * w + x] = k as f64;
                    }
                }
            }
        }
        let im = id.clone();
        t.lazy(|| format!("triangle {k} rasterised"), || grid(w, h, im));
    }
    // Reference: for every pixel, the nearest triangle covering its centre (point-in-triangle by area sums).
    let mut ok = true;
    for y in 0..h {
        for x in 0..w {
            let p = [x as f64 + 0.5, y as f64 + 0.5];
            let mut best = (f64::INFINITY, -1.0);
            for (k, (v, z)) in tris.iter().enumerate() {
                let a = |p1: [f64; 2], p2: [f64; 2], p3: [f64; 2]| (edge(p1, p2, p3) / 2.0).abs();
                let tot = a(v[0], v[1], v[2]);
                if tot < 1e-9 {
                    continue;
                }
                let (a0, a1, a2) = (a(p, v[1], v[2]), a(v[0], p, v[2]), a(v[0], v[1], p));
                if (a0 + a1 + a2 - tot).abs() < 1e-9 * tot.max(1.0) {
                    let d = (a0 * z[0] + a1 * z[1] + a2 * z[2]) / tot;
                    if d < best.0 {
                        best = (d, k as f64);
                    }
                }
            }
            ok &= best.1 == id[y * w + x] || (best.0 - depth[y * w + x]).abs() < 1e-9;
        }
    }
    Ok(obj! { "triangles" => tris.len(), "verified" => ok })
}

fn ray_spheres(i: &Input, t: &mut Tracer, march: bool) -> (Vec<f64>, Vec<[f64; 4]>) {
    let mut g = Rng(i.seed ^ 0x5be);
    let sph: Vec<[f64; 4]> = (0..4).map(|_| [g.f() * 4.0 - 2.0, g.f() * 4.0 - 2.0, 6.0 + g.f() * 4.0, 0.5 + g.f()]).collect();
    let (w, h) = (48usize, 48usize);
    let mut img = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let d = [(x as f64 + 0.5) / w as f64 * 2.0 - 1.0, (y as f64 + 0.5) / h as f64 * 2.0 - 1.0, 1.0];
            let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let d = [d[0] / n, d[1] / n, d[2] / n];
            let mut tmin = f64::INFINITY;
            if march {
                let sdf = |p: [f64; 3]| sph.iter().map(|s| ((p[0] - s[0]).powi(2) + (p[1] - s[1]).powi(2) + (p[2] - s[2]).powi(2)).sqrt() - s[3]).fold(f64::INFINITY, f64::min);
                let mut tt = 0.0;
                for _ in 0..200 {
                    let dd = sdf([d[0] * tt, d[1] * tt, d[2] * tt]);
                    t.op(1);
                    if dd < 1e-7 {
                        tmin = tt;
                        break;
                    }
                    tt += dd;
                    if tt > 100.0 {
                        break;
                    }
                }
            } else {
                for s in &sph {
                    let (oc, b) = ([-s[0], -s[1], -s[2]], 0.0);
                    let bb = 2.0 * (d[0] * oc[0] + d[1] * oc[1] + d[2] * oc[2]) + b;
                    let c = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - s[3] * s[3];
                    let disc = bb * bb - 4.0 * c;
                    t.op(1);
                    if disc >= 0.0 {
                        let r = (-bb - disc.sqrt()) / 2.0;
                        if r > 0.0 && r < tmin {
                            tmin = r;
                        }
                    }
                }
            }
            img[y * w + x] = if tmin.is_finite() { tmin } else { 0.0 };
        }
        if y % 12 == 0 {
            let im = img.clone();
            t.lazy(|| format!("row {y}"), || grid(w, h, im));
        }
    }
    (img, sph)
}

fn ray_e(i: &Input, t: &mut Tracer, march: bool) -> Res {
    let (a, _) = ray_spheres(i, t, march);
    let (b, _) = ray_spheres(i, &mut Tracer::quiet(), !march);
    // Hit masks agree except possibly at grazing silhouette pixels; depths agree where both hit.
    let mut mismatched = 0;
    let mut derr: f64 = 0.0;
    for k in 0..a.len() {
        if (a[k] > 0.0) != (b[k] > 0.0) {
            mismatched += 1;
        } else if a[k] > 0.0 {
            derr = derr.max((a[k] - b[k]).abs());
        }
    }
    fin(t, format!("depth image; {mismatched} silhouette pixels differ from the other method"), grid(48, 48, a.clone()));
    Ok(obj! { "hits" => a.iter().filter(|&&x| x > 0.0).count(), "mask_mismatches" => mismatched, "max_depth_difference" => derr, "verified" => mismatched <= 4 && derr < 1e-5 })
}
fn ray_sphere(i: &Input, t: &mut Tracer) -> Res {
    ray_e(i, t, false)
}
fn sphere_tracing(i: &Input, t: &mut Tracer) -> Res {
    ray_e(i, t, true)
}

fn marching_squares(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x3a5);
    let (w, h) = (40usize, 40usize);
    let (cx, cy, r) = (19.0 + g.f() * 2.0, 19.0 + g.f() * 2.0, 6.0 + g.f() * 10.0);
    let f = |x: f64, y: f64| ((x - cx).powi(2) + (y - cy).powi(2)).sqrt() - r;
    let mut segs: Vec<([f64; 2], [f64; 2])> = Vec::new();
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let c = [(x as f64, y as f64), (x as f64 + 1.0, y as f64), (x as f64 + 1.0, y as f64 + 1.0), (x as f64, y as f64 + 1.0)];
            let v: Vec<f64> = c.iter().map(|p| f(p.0, p.1)).collect();
            let mut cross = Vec::new();
            for k in 0..4 {
                let (a, b) = (k, (k + 1) % 4);
                if (v[a] < 0.0) != (v[b] < 0.0) {
                    let s = v[a] / (v[a] - v[b]);
                    cross.push([c[a].0 + s * (c[b].0 - c[a].0), c[a].1 + s * (c[b].1 - c[a].1)]);
                }
            }
            t.op(1);
            if cross.len() == 2 {
                segs.push((cross[0], cross[1]));
            } else if cross.len() == 4 {
                segs.push((cross[0], cross[1]));
                segs.push((cross[2], cross[3]));
            }
        }
    }
    // Every crossing is on the circle up to the linear-interpolation error, and the contour is closed:
    // every endpoint is shared by exactly two segments.
    let on = segs.iter().all(|s| f(s.0[0], s.0[1]).abs() < 0.1 && f(s.1[0], s.1[1]).abs() < 0.1);
    let key = |p: [f64; 2]| ((p[0] * 1e6).round() as i64, (p[1] * 1e6).round() as i64);
    let mut deg: std::collections::HashMap<(i64, i64), usize> = std::collections::HashMap::new();
    for s in &segs {
        *deg.entry(key(s.0)).or_default() += 1;
        *deg.entry(key(s.1)).or_default() += 1;
    }
    let closed = deg.values().all(|&d| d == 2);
    let len: f64 = segs.iter().map(|s| (s.0[0] - s.1[0]).hypot(s.0[1] - s.1[1])).sum();
    let pts: Vec<[f64; 2]> = segs.iter().flat_map(|s| [s.0, s.1]).collect();
    fin(t, format!("{} contour segments, length {len:.2} (circle {:.2})", segs.len(), std::f64::consts::TAU * r), Frame::Points { pts, path: vec![], segs: (0..segs.len()).map(|k| (2 * k, 2 * k + 1)).collect(), hi: vec![], label: vec![] });
    Ok(obj! { "segments" => segs.len(), "length" => len, "circumference" => std::f64::consts::TAU * r, "verified" => on && closed && (len - std::f64::consts::TAU * r).abs() < 0.02 * std::f64::consts::TAU * r })
}

fn perlin_grad(h: u64, x: f64, y: f64) -> f64 {
    match h & 7 {
        0 => x + y,
        1 => -x + y,
        2 => x - y,
        3 => -x - y,
        4 => x,
        5 => -x,
        6 => y,
        _ => -y,
    }
}

pub fn perlin(x: f64, y: f64, perm: &[u64]) -> f64 {
    let (xi, yi) = (x.floor() as i64, y.floor() as i64);
    let (xf, yf) = (x - xi as f64, y - yi as f64);
    let fade = |t: f64| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let hsh = |a: i64, b: i64| perm[((perm[(a & 255) as usize] as i64 + b) & 255) as usize];
    let (u, v) = (fade(xf), fade(yf));
    let lerp = |a: f64, b: f64, t: f64| a + t * (b - a);
    let n00 = perlin_grad(hsh(xi, yi), xf, yf);
    let n10 = perlin_grad(hsh(xi + 1, yi), xf - 1.0, yf);
    let n01 = perlin_grad(hsh(xi, yi + 1), xf, yf - 1.0);
    let n11 = perlin_grad(hsh(xi + 1, yi + 1), xf - 1.0, yf - 1.0);
    lerp(lerp(n00, n10, u), lerp(n01, n11, u), v)
}

fn perlin_e(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x9e1);
    let mut perm: Vec<u64> = (0..256).collect();
    for k in (1..256).rev() {
        perm.swap(k, g.below(k + 1));
    }
    let (w, h) = (64usize, 64usize);
    let img: Vec<f64> = (0..w * h).map(|k| {
        t.op(1);
        perlin((k % w) as f64 / 8.0, (k / w) as f64 / 8.0, &perm)
    }).collect();
    // Gradient noise is zero on the lattice, bounded, and continuous.
    let zero = (0..20).all(|a| (0..20).all(|b| perlin(a as f64, b as f64, &perm).abs() < 1e-12));
    let bounded = img.iter().all(|v| v.abs() <= 2.0);
    let cont = (0..1000).all(|_| {
        let (x, y) = (g.f() * 20.0, g.f() * 20.0);
        (perlin(x, y, &perm) - perlin(x + 1e-6, y, &perm)).abs() < 1e-4
    });
    fin(t, "gradient noise, 8 pixels per lattice cell", grid(w, h, img));
    Ok(obj! { "verified" => zero && bounded && cont })
}

fn test_image(i: &Input, w: usize, h: usize) -> Vec<f64> {
    let mut g = Rng(i.seed ^ 0x1a6e);
    let (cx, cy, r) = (w as f64 * (0.3 + 0.4 * g.f()), h as f64 * (0.3 + 0.4 * g.f()), w as f64 * 0.2);
    (0..w * h)
        .map(|k| {
            let (x, y) = ((k % w) as f64, (k / w) as f64);
            let base = x / w as f64 * 0.4;
            let disc = if (x - cx).hypot(y - cy) < r { 0.5 } else { 0.0 };
            let rect = if x > w as f64 * 0.6 && y < h as f64 * 0.35 { 0.3 } else { 0.0 };
            (base + disc + rect + 0.03 * g.normal()).clamp(0.0, 1.0)
        })
        .collect()
}

fn dither_e(i: &Input, t: &mut Tracer, ordered: bool) -> Res {
    let (w, h) = (48usize, 48usize);
    let img = test_image(i, w, h);
    let mut a = img.clone();
    let mut out = vec![0.0; w * h];
    let bayer = [[0.0, 8.0, 2.0, 10.0], [12.0, 4.0, 14.0, 6.0], [3.0, 11.0, 1.0, 9.0], [15.0, 7.0, 13.0, 5.0]];
    for y in 0..h {
        for x in 0..w {
            let k = y * w + x;
            if ordered {
                out[k] = if img[k] > (bayer[y % 4][x % 4] + 0.5) / 16.0 { 1.0 } else { 0.0 };
            } else {
                out[k] = if a[k] >= 0.5 { 1.0 } else { 0.0 };
                let err = a[k] - out[k];
                for (dx, dy, wgt) in [(1i64, 0i64, 7.0), (-1, 1, 3.0), (0, 1, 5.0), (1, 1, 1.0)] {
                    let (xx, yy) = (x as i64 + dx, y as i64 + dy);
                    if xx >= 0 && (xx as usize) < w && (yy as usize) < h {
                        a[yy as usize * w + xx as usize] += err * wgt / 16.0;
                    }
                }
            }
            t.op(1);
        }
        if y % 12 == 0 {
            let o = out.clone();
            t.lazy(|| format!("row {y}"), || grid(w, h, o));
        }
    }
    // Local averages (8×8 blocks) of the binary image track the original grey levels.
    let mut worst: f64 = 0.0;
    for by in 0..h / 8 {
        for bx in 0..w / 8 {
            let (mut s0, mut s1) = (0.0, 0.0);
            for y in by * 8..by * 8 + 8 {
                for x in bx * 8..bx * 8 + 8 {
                    s0 += img[y * w + x];
                    s1 += out[y * w + x];
                }
            }
            worst = worst.max((s0 - s1).abs() / 64.0);
        }
    }
    let binary = out.iter().all(|&v| v == 0.0 || v == 1.0);
    Ok(obj! { "worst_block_error" => worst, "verified" => binary && worst < 0.2 })
}
fn floyd_steinberg(i: &Input, t: &mut Tracer) -> Res {
    dither_e(i, t, false)
}
fn bayer_dither(i: &Input, t: &mut Tracer) -> Res {
    dither_e(i, t, true)
}

// ---------- image processing ----------

const W: usize = 40;
const H: usize = 40;

fn box_blur(i: &Input, t: &mut Tracer) -> Res {
    let img = test_image(i, W, H);
    let r = 2i64;
    // Separable running sums with clamped borders.
    let at = |v: &[f64], x: i64, y: i64| v[(y.clamp(0, H as i64 - 1) as usize) * W + x.clamp(0, W as i64 - 1) as usize];
    let mut tmp = vec![0.0; W * H];
    for y in 0..H as i64 {
        let mut s: f64 = (-r..=r).map(|dx| at(&img, dx, y)).sum();
        for x in 0..W as i64 {
            tmp[y as usize * W + x as usize] = s / (2 * r + 1) as f64;
            s += at(&img, x + r + 1, y) - at(&img, x - r, y);
            t.op(2);
        }
    }
    let mut out = vec![0.0; W * H];
    for x in 0..W as i64 {
        let mut s: f64 = (-r..=r).map(|dy| at(&tmp, x, dy)).sum();
        for y in 0..H as i64 {
            out[y as usize * W + x as usize] = s / (2 * r + 1) as f64;
            s += at(&tmp, x, y + r + 1) - at(&tmp, x, y - r);
            t.op(2);
        }
    }
    let mut err: f64 = 0.0;
    for y in 0..H as i64 {
        for x in 0..W as i64 {
            let mut s = 0.0;
            for dy in -r..=r {
                for dx in -r..=r {
                    s += at(&img, x + dx, y + dy);
                }
            }
            err = err.max((s / ((2 * r + 1) * (2 * r + 1)) as f64 - out[y as usize * W + x as usize]).abs());
        }
    }
    fin(t, format!("5×5 box blur by running sums (max error vs direct {err:.1e})"), grid(W, H, out));
    Ok(obj! { "radius" => r, "max_error" => err, "verified" => err < 1e-9 })
}

fn gaussian_blur(i: &Input, t: &mut Tracer) -> Res {
    let img = test_image(i, W, H);
    let sigma = i.p("sigma", 1.5).clamp(0.3, 6.0);
    let r = (3.0 * sigma).ceil() as i64;
    let mut k: Vec<f64> = (-r..=r).map(|x| (-(x * x) as f64 / (2.0 * sigma * sigma)).exp()).collect();
    let s: f64 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= s);
    let at = |v: &[f64], x: i64, y: i64| v[(y.clamp(0, H as i64 - 1) as usize) * W + x.clamp(0, W as i64 - 1) as usize];
    let mut tmp = vec![0.0; W * H];
    for y in 0..H as i64 {
        for x in 0..W as i64 {
            tmp[y as usize * W + x as usize] = (-r..=r).map(|d| k[(d + r) as usize] * at(&img, x + d, y)).sum();
            t.op(k.len() as u64);
        }
    }
    let mut out = vec![0.0; W * H];
    for y in 0..H as i64 {
        for x in 0..W as i64 {
            out[y as usize * W + x as usize] = (-r..=r).map(|d| k[(d + r) as usize] * at(&tmp, x, y + d)).sum();
            t.op(k.len() as u64);
        }
    }
    let mut err: f64 = 0.0;
    for y in (0..H as i64).step_by(3) {
        for x in (0..W as i64).step_by(3) {
            let mut s = 0.0;
            for dy in -r..=r {
                for dx in -r..=r {
                    s += k[(dx + r) as usize] * k[(dy + r) as usize] * at(&img, x + dx, y + dy);
                }
            }
            err = err.max((s - out[y as usize * W + x as usize]).abs());
        }
    }
    fin(t, format!("Gaussian blur σ = {sigma} as two 1-D passes"), grid(W, H, out));
    Ok(obj! { "sigma" => sigma, "max_error_vs_2d" => err, "verified" => err < 1e-9 })
}

fn sobel_at(v: &[f64], w: usize, x: usize, y: usize) -> (f64, f64) {
    let p = |dx: i64, dy: i64| v[(y as i64 + dy) as usize * w + (x as i64 + dx) as usize];
    let gx = p(1, -1) + 2.0 * p(1, 0) + p(1, 1) - p(-1, -1) - 2.0 * p(-1, 0) - p(-1, 1);
    let gy = p(-1, 1) + 2.0 * p(0, 1) + p(1, 1) - p(-1, -1) - 2.0 * p(0, -1) - p(1, -1);
    (gx, gy)
}

fn sobel(i: &Input, t: &mut Tracer) -> Res {
    let img = test_image(i, W, H);
    let mut out = vec![0.0; W * H];
    for y in 1..H - 1 {
        for x in 1..W - 1 {
            let (gx, gy) = sobel_at(&img, W, x, y);
            out[y * W + x] = gx.hypot(gy);
            t.op(9);
        }
    }
    // Reference: on a linear ramp a·x + b·y the Sobel response is exactly (8a, 8b).
    let mut g = Rng(i.seed ^ 0x50b);
    let (a, b) = (g.f() - 0.5, g.f() - 0.5);
    let ramp: Vec<f64> = (0..W * H).map(|k| a * (k % W) as f64 + b * (k / W) as f64).collect();
    let ok = (1..H - 1).all(|y| (1..W - 1).all(|x| {
        let (gx, gy) = sobel_at(&ramp, W, x, y);
        (gx - 8.0 * a).abs() < 1e-9 && (gy - 8.0 * b).abs() < 1e-9
    }));
    fin(t, "Sobel gradient magnitude", grid(W, H, out));
    Ok(obj! { "verified" => ok })
}

fn canny(i: &Input, t: &mut Tracer) -> Res {
    // A bright rectangle on a dark background with mild noise; true edges are its border.
    let mut g = Rng(i.seed ^ 0xca);
    let (x0, y0, x1, y1) = (8 + g.below(6), 8 + g.below(6), 26 + g.below(6), 26 + g.below(6));
    let img: Vec<f64> = (0..W * H).map(|k| {
        let (x, y) = (k % W, k / W);
        (if x >= x0 && x < x1 && y >= y0 && y < y1 { 1.0 } else { 0.0 }) + 0.02 * g.normal()
    }).collect();
    // 1. Gaussian smoothing (3×3 binomial), 2. Sobel, 3. non-maximum suppression, 4. hysteresis.
    let mut sm = img.clone();
    for y in 1..H - 1 {
        for x in 1..W - 1 {
            let p = |dx: i64, dy: i64| img[(y as i64 + dy) as usize * W + (x as i64 + dx) as usize];
            sm[y * W + x] = (4.0 * p(0, 0) + 2.0 * (p(1, 0) + p(-1, 0) + p(0, 1) + p(0, -1)) + p(1, 1) + p(1, -1) + p(-1, 1) + p(-1, -1)) / 16.0;
        }
    }
    let mut mag = vec![0.0; W * H];
    let mut ang = vec![0.0; W * H];
    for y in 1..H - 1 {
        for x in 1..W - 1 {
            let (gx, gy) = sobel_at(&sm, W, x, y);
            mag[y * W + x] = gx.hypot(gy);
            ang[y * W + x] = gy.atan2(gx);
            t.op(9);
        }
    }
    let mut nms = vec![0.0; W * H];
    for y in 1..H - 1 {
        for x in 1..W - 1 {
            let a = (ang[y * W + x].to_degrees() + 180.0) % 180.0;
            let (dx, dy): (i64, i64) = if !(22.5..157.5).contains(&a) { (1, 0) } else if a < 67.5 { (1, 1) } else if a < 112.5 { (0, 1) } else { (-1, 1) };
            let m = mag[y * W + x];
            let n1 = mag[(y as i64 + dy) as usize * W + (x as i64 + dx) as usize];
            let n2 = mag[(y as i64 - dy) as usize * W + (x as i64 - dx) as usize];
            if m >= n1 && m >= n2 {
                nms[y * W + x] = m;
            }
        }
    }
    let mx = nms.iter().copied().fold(0.0, f64::max);
    let (hi, lo) = (0.3 * mx, 0.1 * mx);
    let mut edge = vec![false; W * H];
    let mut q: VecDeque<usize> = (0..W * H).filter(|&k| nms[k] >= hi).collect();
    for &k in &q {
        edge[k] = true;
    }
    while let Some(k) = q.pop_front() {
        let (x, y) = ((k % W) as i64, (k / W) as i64);
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (xx, yy) = (x + dx, y + dy);
                if xx >= 0 && yy >= 0 && (xx as usize) < W && (yy as usize) < H {
                    let j = yy as usize * W + xx as usize;
                    if !edge[j] && nms[j] >= lo {
                        edge[j] = true;
                        q.push_back(j);
                    }
                }
            }
        }
    }
    // Reference: border pixels of the rectangle (either side of the step).
    let is_border = |x: usize, y: usize| {
        let inr = |x: i64, y: i64| x >= x0 as i64 && x < x1 as i64 && y >= y0 as i64 && y < y1 as i64;
        let (xi, yi) = (x as i64, y as i64);
        let c = inr(xi, yi);
        [(1, 0), (-1, 0), (0, 1), (0, -1)].iter().any(|&(dx, dy)| inr(xi + dx, yi + dy) != c)
    };
    let found: Vec<usize> = (0..W * H).filter(|&k| edge[k]).collect();
    let precision = found.iter().filter(|&&k| {
        let (x, y) = (k % W, k / W);
        (x.saturating_sub(1)..=(x + 1).min(W - 1)).any(|a| (y.saturating_sub(1)..=(y + 1).min(H - 1)).any(|b| is_border(a, b)))
    }).count() as f64 / found.len().max(1) as f64;
    let sides: Vec<(usize, usize)> = (x0..x1).flat_map(|x| [(x, y0), (x, y1 - 1)]).chain((y0..y1).flat_map(|y| [(x0, y), (x1 - 1, y)])).collect();
    let recall = sides.iter().filter(|&&(x, y)| (x.saturating_sub(1)..=x + 1).any(|a| (y.saturating_sub(1)..=y + 1).any(|b| a < W && b < H && edge[b * W + a]))).count() as f64 / sides.len() as f64;
    fin(t, format!("edges: precision {precision:.2}, recall {recall:.2}"), grid(W, H, edge.iter().map(|&b| b as u8 as f64).collect()));
    Ok(obj! { "precision" => precision, "recall" => recall, "verified" => precision > 0.9 && recall > 0.9 })
}

fn otsu(i: &Input, t: &mut Tracer) -> Res {
    let img = test_image(i, W, H);
    let bins = 64;
    let mut hist = vec![0.0; bins];
    for &v in &img {
        hist[((v * bins as f64) as usize).min(bins - 1)] += 1.0;
    }
    let n = img.len() as f64;
    let total: f64 = (0..bins).map(|k| k as f64 * hist[k]).sum();
    let (mut w0, mut s0, mut best, mut th) = (0.0, 0.0, -1.0, 0);
    for k in 0..bins {
        w0 += hist[k];
        s0 += k as f64 * hist[k];
        let w1 = n - w0;
        if w0 == 0.0 || w1 == 0.0 {
            continue;
        }
        let (m0, m1) = (s0 / w0, (total - s0) / w1);
        let v = w0 * w1 * (m0 - m1).powi(2);
        t.op(1);
        if v > best {
            best = v;
            th = k;
        }
    }
    // Reference: directly minimise within-class variance over every threshold.
    let mut bt = 0;
    let mut bw = f64::INFINITY;
    for k in 0..bins - 1 {
        let (a, b): (Vec<usize>, Vec<usize>) = (0..bins).partition(|&j| j <= k);
        let var = |s: &[usize]| {
            let c: f64 = s.iter().map(|&j| hist[j]).sum();
            if c == 0.0 {
                return (0.0, 0.0);
            }
            let m = s.iter().map(|&j| j as f64 * hist[j]).sum::<f64>() / c;
            (c, s.iter().map(|&j| hist[j] * (j as f64 - m).powi(2)).sum::<f64>())
        };
        let ((ca, va), (cb, vb)) = (var(&a), var(&b));
        if ca == 0.0 || cb == 0.0 {
            continue;
        }
        if va + vb < bw - 1e-9 {
            bw = va + vb;
            bt = k;
        }
    }
    let out: Vec<f64> = img.iter().map(|&v| if ((v * bins as f64) as usize).min(bins - 1) > th { 1.0 } else { 0.0 }).collect();
    fin(t, format!("threshold bin {th} of {bins}"), grid(W, H, out));
    Ok(obj! { "threshold" => (th as f64 + 1.0) / bins as f64, "verified" => th == bt })
}

fn hist_eq(i: &Input, t: &mut Tracer) -> Res {
    let img: Vec<usize> = test_image(i, W, H).iter().map(|&v| ((v * 0.5 + 0.2) * 255.0) as usize).collect();
    let mut hist = [0usize; 256];
    for &v in &img {
        hist[v] += 1;
    }
    let mut cdf = [0usize; 256];
    let mut s = 0;
    for k in 0..256 {
        s += hist[k];
        cdf[k] = s;
        t.op(1);
    }
    let cmin = *cdf.iter().find(|&&c| c > 0).unwrap();
    let n = img.len();
    let map: Vec<usize> = (0..256).map(|k| if cdf[k] <= cmin { 0 } else { ((cdf[k] - cmin) as f64 / (n - cmin) as f64 * 255.0).round() as usize }).collect();
    let out: Vec<usize> = img.iter().map(|&v| map[v]).collect();
    let mono = map.windows(2).all(|w| w[0] <= w[1]);
    // Output CDF is close to uniform: |F(v) − v/255| ≤ the largest single bin's share.
    let mut oh = [0usize; 256];
    for &v in &out {
        oh[v] += 1;
    }
    let maxbin = *hist.iter().max().unwrap() as f64 / n as f64;
    let mut c = 0;
    let mut worst: f64 = 0.0;
    for v in 0..256 {
        c += oh[v];
        if oh[v] > 0 {
            worst = worst.max((c as f64 / n as f64 - v as f64 / 255.0).abs());
        }
    }
    fin(t, "equalised image", grid(W, H, out.iter().map(|&v| v as f64 / 255.0).collect()));
    Ok(obj! { "worst_cdf_gap" => worst, "verified" => mono && worst <= maxbin + 2.0 / 255.0 + 1e-9 })
}

fn binary(i: &Input) -> Vec<bool> {
    test_image(i, W, H).iter().map(|&v| v > 0.45).collect()
}

fn morph(a: &[bool], dilate: bool, t: &mut Tracer) -> Vec<bool> {
    (0..W * H)
        .map(|k| {
            let (x, y) = ((k % W) as i64, (k / W) as i64);
            let mut any = false;
            let mut all = true;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (xx, yy) = (x + dx, y + dy);
                    // Outside the image counts as background for dilation and foreground for erosion.
                    let v = if xx < 0 || yy < 0 || xx >= W as i64 || yy >= H as i64 { !dilate } else { a[yy as usize * W + xx as usize] };
                    any |= v;
                    all &= v;
                }
            }
            t.op(9);
            if dilate { any } else { all }
        })
        .collect()
}

fn erode_dilate(i: &Input, t: &mut Tracer) -> Res {
    let a = binary(i);
    let er = morph(&a, false, t);
    let di = morph(&a, true, t);
    let na: Vec<bool> = a.iter().map(|&x| !x).collect();
    let dual = morph(&na, true, &mut Tracer::quiet()).iter().zip(&er).all(|(x, y)| !*x == *y);
    let order = (0..W * H).all(|k| (!er[k] || a[k]) && (!a[k] || di[k]));
    fin(t, "erosion (3×3)", grid(W, H, er.iter().map(|&b| b as u8 as f64).collect()));
    fin(t, "dilation (3×3)", grid(W, H, di.iter().map(|&b| b as u8 as f64).collect()));
    Ok(obj! { "verified" => dual && order })
}

fn open_close(i: &Input, t: &mut Tracer) -> Res {
    let a = binary(i);
    let open = |x: &[bool], t: &mut Tracer| morph(&morph(x, false, t), true, t);
    let close = |x: &[bool], t: &mut Tracer| morph(&morph(x, true, t), false, t);
    let o = open(&a, t);
    let c = close(&a, t);
    let ok = open(&o, &mut Tracer::quiet()) == o && close(&c, &mut Tracer::quiet()) == c && (0..W * H).all(|k| (!o[k] || a[k]) && (!a[k] || c[k]));
    fin(t, "opening", grid(W, H, o.iter().map(|&b| b as u8 as f64).collect()));
    fin(t, "closing", grid(W, H, c.iter().map(|&b| b as u8 as f64).collect()));
    Ok(obj! { "verified" => ok })
}

fn ccl_two_pass(i: &Input, t: &mut Tracer) -> Res {
    let a = binary(i);
    let mut lab = vec![0usize; W * H];
    let mut parent = vec![0usize];
    fn find(p: &mut [usize], x: usize) -> usize {
        let mut r = x;
        while p[r] != r {
            r = p[r];
        }
        let mut y = x;
        while p[y] != r {
            let n = p[y];
            p[y] = r;
            y = n;
        }
        r
    }
    for y in 0..H {
        for x in 0..W {
            let k = y * W + x;
            if !a[k] {
                continue;
            }
            let up = if y > 0 && a[k - W] { lab[k - W] } else { 0 };
            let left = if x > 0 && a[k - 1] { lab[k - 1] } else { 0 };
            t.op(1);
            lab[k] = match (up, left) {
                (0, 0) => {
                    parent.push(parent.len());
                    parent.len() - 1
                }
                (u, 0) | (0, u) => u,
                (u, l) => {
                    let (ru, rl) = (find(&mut parent, u), find(&mut parent, l));
                    parent[ru.max(rl)] = ru.min(rl);
                    u.min(l)
                }
            };
        }
    }
    for k in 0..W * H {
        if lab[k] > 0 {
            lab[k] = find(&mut parent, lab[k]);
        }
    }
    // Reference: BFS flood labelling (4-connected); the partitions must match.
    let mut bfs = vec![0usize; W * H];
    let mut c = 0;
    for s in 0..W * H {
        if !a[s] || bfs[s] != 0 {
            continue;
        }
        c += 1;
        let mut q = VecDeque::from([s]);
        bfs[s] = c;
        while let Some(k) = q.pop_front() {
            let (x, y) = (k % W, k / W);
            for (nx, ny) in [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)] {
                if nx < W && ny < H && a[ny * W + nx] && bfs[ny * W + nx] == 0 {
                    bfs[ny * W + nx] = c;
                    q.push_back(ny * W + nx);
                }
            }
        }
    }
    let mut m1 = std::collections::HashMap::new();
    let mut m2 = std::collections::HashMap::new();
    let ok = (0..W * H).all(|k| *m1.entry(lab[k]).or_insert(bfs[k]) == bfs[k] && *m2.entry(bfs[k]).or_insert(lab[k]) == lab[k]);
    let comps: HashSet<usize> = lab.iter().copied().filter(|&l| l > 0).collect();
    fin(t, format!("{} components", comps.len()), grid(W, H, lab.iter().map(|&l| l as f64).collect()));
    Ok(obj! { "components" => comps.len(), "verified" => ok && comps.len() == c })
}

/// Felzenszwalb–Huttenlocher exact 1-D squared distance transform (lower envelope of parabolas).
fn edt_1d(f: &[f64], t: &mut Tracer) -> Vec<f64> {
    let n = f.len();
    let mut d = vec![0.0; n];
    let mut v = vec![0usize; n];
    let mut z = vec![0.0; n + 1];
    let mut k = 0usize;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    let big = 1e20;
    for q in 1..n {
        loop {
            let p = v[k];
            let s = ((f[q].min(big) + (q * q) as f64) - (f[p].min(big) + (p * p) as f64)) / (2.0 * (q as f64 - p as f64));
            t.op(1);
            if s <= z[k] && k > 0 {
                k -= 1;
                continue;
            }
            if s <= z[k] {
                v[0] = q;
                z[0] = f64::NEG_INFINITY;
                z[1] = f64::INFINITY;
                break;
            }
            k += 1;
            v[k] = q;
            z[k] = s;
            z[k + 1] = f64::INFINITY;
            break;
        }
    }
    k = 0;
    for q in 0..n {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let p = v[k];
        d[q] = ((q as f64 - p as f64).powi(2) + f[p].min(big)).min(big);
    }
    d
}

fn distance_transform(i: &Input, t: &mut Tracer) -> Res {
    let a = binary(i);
    let big = 1e20;
    let mut d: Vec<f64> = a.iter().map(|&x| if x { 0.0 } else { big }).collect();
    for y in 0..H {
        let row = edt_1d(&d[y * W..(y + 1) * W], t);
        d[y * W..(y + 1) * W].copy_from_slice(&row);
    }
    for x in 0..W {
        let col: Vec<f64> = (0..H).map(|y| d[y * W + x]).collect();
        let r = edt_1d(&col, t);
        for y in 0..H {
            d[y * W + x] = r[y];
        }
    }
    let feats: Vec<(usize, usize)> = (0..W * H).filter(|&k| a[k]).map(|k| (k % W, k / W)).collect();
    let ok = feats.is_empty() || (0..W * H).all(|k| {
        let (x, y) = (k % W, k / W);
        let b = feats.iter().map(|&(fx, fy)| (fx as f64 - x as f64).powi(2) + (fy as f64 - y as f64).powi(2)).fold(f64::INFINITY, f64::min);
        (b - d[k]).abs() < 1e-9
    });
    fin(t, "Euclidean distance to the nearest foreground pixel", grid(W, H, d.iter().map(|v| v.sqrt()).collect()));
    Ok(obj! { "verified" => ok })
}

fn hough(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x40c);
    let th0 = g.f() * std::f64::consts::PI;
    let r0 = 5.0 + g.f() * 20.0;
    // Points on x cos θ + y sin θ = r plus clutter.
    let mut pts: Vec<[f64; 2]> = (0..60).map(|k| {
        let s = k as f64 - 30.0;
        [r0 * th0.cos() - s * th0.sin(), r0 * th0.sin() + s * th0.cos()]
    }).collect();
    pts.extend((0..60).map(|_| [g.f() * 60.0 - 30.0, g.f() * 60.0 - 30.0]));
    let (nt, nr, rmax) = (180usize, 120usize, 60.0);
    let mut acc: Vec<f64> = vec![0.0; nt * nr];
    for p in &pts {
        for k in 0..nt {
            let th = k as f64 * std::f64::consts::PI / nt as f64;
            let r = p[0] * th.cos() + p[1] * th.sin();
            let b = ((r + rmax) / (2.0 * rmax) * nr as f64) as usize;
            if b < nr {
                acc[k * nr + b] += 1.0;
            }
            t.op(1);
        }
    }
    let best = (0..nt * nr).max_by(|&a, &b| acc[a].total_cmp(&acc[b])).unwrap();
    let (th, rb) = (best / nr, best % nr);
    let th_f = th as f64 * std::f64::consts::PI / nt as f64;
    let r_f = (rb as f64 + 0.5) / nr as f64 * 2.0 * rmax - rmax;
    // Same line up to the (θ, r) ↔ (θ + π, −r) symmetry and one bin.
    let dth = (th_f - th0).abs();
    let ok = (dth < 2.5 * std::f64::consts::PI / nt as f64 && (r_f - r0).abs() < 2.0 * rmax / nr as f64 * 1.5) || ((std::f64::consts::PI - dth).abs() < 2.5 * std::f64::consts::PI / nt as f64 && (r_f + r0).abs() < 2.0 * rmax / nr as f64 * 1.5);
    fin(t, format!("peak θ = {:.1}°, r = {r_f:.2} (true {:.1}°, {r0:.2})", th_f.to_degrees(), th0.to_degrees()), grid(nr, nt, acc));
    Ok(obj! { "theta" => th_f, "r" => r_f, "verified" => ok })
}

fn bilinear(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xb11);
    let (a, b, c) = (g.f(), g.f(), g.f());
    let (w, h) = (16usize, 12usize);
    let src: Vec<f64> = (0..w * h).map(|k| a * (k % w) as f64 + b * (k / w) as f64 + c).collect();
    let (nw, nh) = (37usize, 29usize);
    let mut ok = true;
    let mut out = vec![0.0; nw * nh];
    for y in 0..nh {
        for x in 0..nw {
            let (sx, sy) = (x as f64 * (w - 1) as f64 / (nw - 1) as f64, y as f64 * (h - 1) as f64 / (nh - 1) as f64);
            let (x0, y0) = ((sx.floor() as usize).min(w - 2), (sy.floor() as usize).min(h - 2));
            let (fx, fy) = (sx - x0 as f64, sy - y0 as f64);
            let p = |xx: usize, yy: usize| src[yy * w + xx];
            let v = (1.0 - fx) * (1.0 - fy) * p(x0, y0) + fx * (1.0 - fy) * p(x0 + 1, y0) + (1.0 - fx) * fy * p(x0, y0 + 1) + fx * fy * p(x0 + 1, y0 + 1);
            out[y * nw + x] = v;
            // Bilinear interpolation reproduces affine images exactly.
            ok &= (v - (a * sx + b * sy + c)).abs() < 1e-9;
            t.op(4);
        }
    }
    fin(t, format!("{w}×{h} → {nw}×{nh}"), grid(nw, nh, out));
    Ok(obj! { "verified" => ok })
}

fn integral_image(i: &Input, t: &mut Tracer) -> Res {
    let img = test_image(i, W, H);
    let mut s = vec![0.0; (W + 1) * (H + 1)];
    for y in 0..H {
        for x in 0..W {
            s[(y + 1) * (W + 1) + x + 1] = img[y * W + x] + s[y * (W + 1) + x + 1] + s[(y + 1) * (W + 1) + x] - s[y * (W + 1) + x];
            t.op(3);
        }
    }
    let mut g = Rng(i.seed ^ 0x1e);
    let mut ok = true;
    for _ in 0..200 {
        let (x0, y0) = (g.below(W), g.below(H));
        let (x1, y1) = (x0 + g.below(W - x0) + 1, y0 + g.below(H - y0) + 1);
        let q = s[y1 * (W + 1) + x1] - s[y0 * (W + 1) + x1] - s[y1 * (W + 1) + x0] + s[y0 * (W + 1) + x0];
        let b: f64 = (y0..y1).flat_map(|y| (x0..x1).map(move |x| (x, y))).map(|(x, y)| img[y * W + x]).sum();
        ok &= (q - b).abs() < 1e-9;
    }
    fin(t, "summed-area table", grid(W + 1, H + 1, s));
    Ok(obj! { "verified" => ok })
}

fn harris(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x4a);
    let (x0, y0, x1, y1) = (8 + g.below(5), 8 + g.below(5), 24 + g.below(8), 24 + g.below(8));
    let img: Vec<f64> = (0..W * H).map(|k| if (x0..x1).contains(&(k % W)) && (y0..y1).contains(&(k / W)) { 1.0 } else { 0.0 }).collect();
    let mut ix = vec![0.0; W * H];
    let mut iy = vec![0.0; W * H];
    for y in 1..H - 1 {
        for x in 1..W - 1 {
            let (gx, gy) = sobel_at(&img, W, x, y);
            ix[y * W + x] = gx;
            iy[y * W + x] = gy;
        }
    }
    let mut r = vec![0.0; W * H];
    for y in 2..H - 2 {
        for x in 2..W - 2 {
            let (mut a, mut b, mut c) = (0.0, 0.0, 0.0);
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let k = (y as i64 + dy) as usize * W + (x as i64 + dx) as usize;
                    a += ix[k] * ix[k];
                    b += ix[k] * iy[k];
                    c += iy[k] * iy[k];
                }
            }
            r[y * W + x] = a * c - b * b - 0.05 * (a + c).powi(2);
            t.op(9);
        }
    }
    // Local maxima above 10% of the strongest response.
    let mx = r.iter().copied().fold(0.0, f64::max);
    let mut corners = Vec::new();
    for y in 2..H - 2 {
        for x in 2..W - 2 {
            let v = r[y * W + x];
            if v > 0.1 * mx && (-2i64..=2).all(|dy| (-2i64..=2).all(|dx| r[(y as i64 + dy) as usize * W + (x as i64 + dx) as usize] <= v)) {
                corners.push((x, y));
            }
        }
    }
    let truth = [(x0, y0), (x1 - 1, y0), (x0, y1 - 1), (x1 - 1, y1 - 1)];
    let ok = corners.len() >= 4 && truth.iter().all(|&(tx, ty)| corners.iter().any(|&(x, y)| x.abs_diff(tx) <= 2 && y.abs_diff(ty) <= 2)) && corners.iter().all(|&(x, y)| truth.iter().any(|&(tx, ty)| x.abs_diff(tx) <= 2 && y.abs_diff(ty) <= 2));
    let mut v = img.clone();
    for &(x, y) in &corners {
        v[y * W + x] = 2.0;
    }
    fin(t, format!("{} corners", corners.len()), grid(W, H, v));
    Ok(obj! { "corners" => corners.len(), "verified" => ok })
}

fn template_match(i: &Input, t: &mut Tracer) -> Res {
    let img = test_image(i, W, H);
    let mut g = Rng(i.seed ^ 0x7e3);
    let (tw, th) = (7usize, 6usize);
    let (px, py) = (g.below(W - tw), g.below(H - th));
    let tpl: Vec<f64> = (0..th).flat_map(|y| (0..tw).map(move |x| (x, y))).map(|(x, y)| img[(py + y) * W + px + x]).collect();
    let mut best = (f64::INFINITY, 0, 0);
    let mut ssd = vec![0.0; (W - tw + 1) * (H - th + 1)];
    for y in 0..=H - th {
        for x in 0..=W - tw {
            let s: f64 = (0..th).flat_map(|b| (0..tw).map(move |a| (a, b))).map(|(a, b)| (img[(y + b) * W + x + a] - tpl[b * tw + a]).powi(2)).sum();
            ssd[y * (W - tw + 1) + x] = s;
            t.op((tw * th) as u64);
            if s < best.0 {
                best = (s, x, y);
            }
        }
    }
    fin(t, format!("best match at ({}, {})", best.1, best.2), grid(W - tw + 1, H - th + 1, ssd));
    Ok(obj! { "found" => nums_json(&[best.1 as f64, best.2 as f64]), "planted" => nums_json(&[px as f64, py as f64]), "verified" => best.0 < 1e-12 && (best.1, best.2) == (px, py) })
}

pub fn entries() -> Vec<Entry> {
    use Kind::*;
    let (gr, im) = ("computer graphics", "image processing");
    let p = Shape::Params;
    vec![
        e("dda-line", "DDA line", gr, "line rasterisation", Grid, p, "n", "1", dda_e).about("Draws a line by stepping one pixel along the longer axis and rounding the other coordinate. | Digital differential analyser: constant floating-point increments. | Θ(length); checked: endpoints, 8-connectivity, distance ≤ ½√2 from the ideal line.").refs("Foley, van Dam et al., Computer Graphics §3.2").related("bresenham-line,xiaolin-wu-line"),
        e("xiaolin-wu-line", "Xiaolin Wu's anti-aliased line", gr, "line rasterisation", Grid, p, "n", "1", wu_e).about("Draws smooth lines by splitting each step's ink between the two nearest pixels. | Coverage 1 − frac and frac along the minor axis. | Checked: each column's coverage sums to one.").refs("Wu, SIGGRAPH Computer Graphics 25(4), 1991").related("dda-line"),
        e("midpoint-ellipse", "Midpoint ellipse", gr, "curve rasterisation", Grid, p, "a + b", "1", ellipse_e).about("Rasterises an ellipse with integer arithmetic using a decision variable in two regions. | Region 1 (slope > −1) steps x, region 2 steps y; 4-way symmetry. | Checked: closed, connected, within a pixel of the curve.").refs("Van Aken, IEEE CG&A 4(9), 1984").related("midpoint-circle"),
        e("scanline-polygon-fill", "Scanline polygon fill", gr, "polygon filling", Grid, p, "h · edges", "edges", scanline_fill).about("Fills a polygon row by row between pairs of edge crossings. | Crossings sorted per scanline, even–odd rule at pixel centres. | Checked against the crossing-number test for every pixel.").refs("Foley, van Dam et al. §3.6").related("flood-fill,ray-casting"),
        e("cohen-sutherland", "Cohen–Sutherland clipping", gr, "line clipping", Points, p, "1", "1", cohen_e).about("Keeps the part of a segment inside a rectangle using 4-bit region codes. | Trivial accept/reject by codes, otherwise cut at one window edge and repeat. | Checked against dense sampling of the segment.").refs("Sproull & Sutherland, AFIPS 1968").related("liang-barsky,cyrus-beck"),
        e("liang-barsky", "Liang–Barsky clipping", gr, "line clipping", Points, p, "1", "1", liang_e).about("Clips a segment to a rectangle with four parametric inequalities. | t ranges entering/leaving each boundary. | Checked against dense sampling.").refs("Liang & Barsky, ACM TOG 3(1), 1984").related("cohen-sutherland"),
        e("cyrus-beck", "Cyrus–Beck clipping", gr, "line clipping", Points, p, "edges", "1", cyrus_beck).about("Clips a segment to any convex polygon with inward edge normals. | Each edge gives an entering or leaving parameter. | Checked against point-in-polygon sampling.").refs("Cyrus & Beck, Computers & Graphics 3, 1978").related("liang-barsky,sutherland-hodgman"),
        e("de-casteljau", "de Casteljau (Bézier curves)", gr, "curves", Points, p, "n^2", "n", casteljau_e).about("Evaluates a Bézier curve by repeatedly interpolating between neighbouring control points. | n rounds of lerps. | Numerically stable; checked against the Bernstein-polynomial form.").refs("de Casteljau, Citroën report, 1959; Farin, Curves and Surfaces for CAGD").related("de-boor").eq(r"B(u)=\sum_j\binom{n}{j}u^j(1-u)^{n-j}P_j"),
        e("de-boor", "de Boor (B-splines)", gr, "curves", Points, p, "p^2", "p", de_boor_e).about("Evaluates a B-spline by a triangle of knot-weighted interpolations. | Clamped uniform knots, cubic. | Checked against the Cox–de Boor basis recursion.").refs("de Boor, J. Approx. Theory 6, 1972").related("de-casteljau,cubic-spline"),
        e("catmull-rom", "Catmull–Rom spline", gr, "curves", Points, p, "n", "1", catmull_rom).about("A smooth curve that passes through every control point. | Cubic Hermite pieces with tangents (P_{i+1} − P_{i−1})/2. | Checked: interpolates the points and equals the Hermite form.").refs("Catmull & Rom, CAGD, 1974").related("de-boor"),
        e("z-buffer-raster", "Triangle rasterisation with a z-buffer", gr, "rasterisation", Grid, p, "pixels", "pixels", zbuffer).about("Draws overlapping triangles with correct visibility by keeping the nearest depth per pixel. | Edge functions (barycentric weights) at pixel centres, interpolated depth. | Checked against an independent area-sum point-in-triangle test.").refs("Catmull, PhD thesis, Utah, 1974; Pineda, SIGGRAPH 1988").related("scanline-polygon-fill"),
        e("ray-sphere", "Ray casting (analytic spheres)", gr, "ray tracing", Grid, p, "pixels · objects", "pixels", ray_sphere).about("Shoots a ray per pixel and solves the quadratic for the nearest sphere hit. | Pinhole camera, depth image. | Checked against sphere tracing of the same scene.").refs("Appel, AFIPS 1968; Whitted, CACM 23(6), 1980").related("sphere-tracing"),
        e("sphere-tracing", "Sphere tracing (ray marching)", gr, "ray tracing", Grid, p, "pixels · steps", "pixels", sphere_tracing).about("Marches along each ray by the distance to the nearest surface, which can never overshoot. | Signed distance function of the spheres. | Checked against analytic ray–sphere hits.").refs("Hart, The Visual Computer 12, 1996").related("ray-sphere"),
        e("marching-squares", "Marching squares", gr, "contouring", Points, p, "cells", "segments", marching_squares).about("Traces the outline where a field crosses a level, one grid cell at a time. | Corner signs pick the case; crossings by linear interpolation. | Checked: closed contour on the circle, length within 2%.").refs("Lorensen & Cline, SIGGRAPH 1987 (marching cubes)").related("flood-fill"),
        e("perlin-noise", "Perlin gradient noise", gr, "procedural noise", Grid, p, "pixels", "256", perlin_e).about("Smooth random-looking texture from gradients at lattice points. | Hashed gradients, quintic fade, bilinear blend. | Checked: zero on the lattice, bounded, continuous.").refs("Perlin, SIGGRAPH 1985; Perlin, SIGGRAPH 2002").related("diffusion-limited-aggregation"),
        e("floyd-steinberg", "Floyd–Steinberg dithering", gr, "halftoning", Grid, p, "pixels", "pixels", floyd_steinberg).about("Turns grey into black-and-white dots by pushing each pixel's rounding error to its neighbours. | Error weights 7, 3, 5, 1 (/16). | Checked: 8×8 block averages within 0.2 of the original.").refs("Floyd & Steinberg, Proc. SID 17, 1976").related("ordered-dithering"),
        e("ordered-dithering", "Ordered dithering (Bayer)", gr, "halftoning", Grid, p, "pixels", "16", bayer_dither).about("Black-and-white dots from a fixed 4×4 threshold pattern. | Bayer matrix thresholds. | Checked: block averages track the grey levels.").refs("Bayer, ICC 1973").related("floyd-steinberg"),
        e("box-blur", "Box blur (running sums)", im, "smoothing", Grid, p, "pixels", "pixels", box_blur).about("Averages each pixel with its neighbours in O(1) per pixel. | Separable sliding-window sums with clamped borders. | Checked against the direct 5×5 average.").refs("McDonnell, CGIP 17, 1981").related("gaussian-blur,integral-image"),
        e("gaussian-blur", "Gaussian blur (separable)", im, "smoothing", Grid, p, "pixels · r", "pixels", gaussian_blur).param("sigma", 1.5, 0.3, 6.0, "standard deviation").about("Smooths an image with a bell-shaped kernel, as two cheap 1-D passes. | Normalised kernel of radius 3σ. | Checked against the full 2-D convolution.").refs("Gonzalez & Woods, Digital Image Processing §3.5").related("box-blur").eq(r"G(x)=\frac{1}{\sqrt{2\pi}\sigma}e^{-x^2/2\sigma^2}"),
        e("sobel", "Sobel edge filter", im, "edge detection", Grid, p, "pixels", "pixels", sobel).about("Estimates brightness gradients with two 3×3 kernels. | Smoothing across, difference along. | Checked: exactly (8a, 8b) on a linear ramp.").refs("Sobel & Feldman, 1968").related("canny,harris-corners"),
        e("canny", "Canny edge detector", im, "edge detection", Grid, p, "pixels", "pixels", canny).about("Thin, connected edges: smooth, gradient, keep local maxima, link with two thresholds. | Binomial smoothing, Sobel, non-maximum suppression in 4 directions, hysteresis. | Checked on a noisy rectangle: precision and recall above 0.9.").refs("Canny, IEEE TPAMI 8(6), 1986").related("sobel"),
        e("otsu-threshold", "Otsu's threshold", im, "segmentation", Grid, p, "pixels + bins", "bins", otsu).about("Picks the grey level that best splits an image into two classes. | Maximise between-class variance from cumulative histogram sums. | Checked against brute-force within-class variance minimisation.").refs("Otsu, IEEE Trans. SMC 9(1), 1979").related("k-means").eq(r"\sigma_B^2=w_0w_1(\mu_0-\mu_1)^2"),
        e("histogram-equalisation", "Histogram equalisation", im, "contrast", Grid, p, "pixels", "256", hist_eq).about("Spreads grey levels so the histogram is roughly flat. | Map v → round(255 · (CDF(v) − CDF_min)/(n − CDF_min)). | Checked: monotone mapping, output CDF within one bin of uniform.").refs("Gonzalez & Woods §3.3").related("otsu-threshold"),
        e("erosion-dilation", "Binary erosion and dilation", im, "morphology", Grid, p, "pixels · 9", "pixels", erode_dilate).about("Shrinks or grows white shapes by a 3×3 square. | Min / max over the structuring element. | Checked: duality erode(A) = ¬dilate(¬A) and erode ⊆ A ⊆ dilate.").refs("Serra, Image Analysis and Mathematical Morphology, 1982").related("opening-closing"),
        e("opening-closing", "Morphological opening and closing", im, "morphology", Grid, p, "pixels · 18", "pixels", open_close).about("Opening removes specks; closing fills small holes. | Erode-then-dilate and dilate-then-erode. | Checked: both idempotent, opening ⊆ A ⊆ closing.").refs("Serra, 1982").related("erosion-dilation"),
        e("ccl-two-pass", "Connected-component labelling (two pass)", im, "labelling", Grid, p, "pixels α", "pixels", ccl_two_pass).about("Gives each white blob its own number in two raster scans. | First pass provisional labels with union–find of equivalences, second pass resolves them. | Checked: same partition as BFS flood labelling.").refs("Rosenfeld & Pfaltz, JACM 13(4), 1966").related("union-find,flood-fill"),
        e("distance-transform", "Exact Euclidean distance transform", im, "distance transform", Grid, p, "pixels", "pixels", distance_transform).about("For every pixel, the distance to the nearest white pixel. | Felzenszwalb–Huttenlocher lower envelope of parabolas, rows then columns. | Linear time, exact; checked by brute force.").refs("Felzenszwalb & Huttenlocher, Theory of Computing 8, 2012").related("ccl-two-pass"),
        e("hough-lines", "Hough transform (lines)", im, "line detection", Grid, p, "points · θ", "θ · r", hough).about("Finds lines by letting each point vote for every line through it. | Accumulator over (θ, r) with x cos θ + y sin θ = r. | Checked: the peak is the planted line within a bin.").refs("Hough, US patent 3,069,654, 1962; Duda & Hart, CACM 15(1), 1972").related("canny"),
        e("bilinear-resize", "Bilinear resampling", im, "resampling", Grid, p, "pixels", "pixels", bilinear).about("Resizes an image by blending the four nearest source pixels. | Weights (1−fx)(1−fy), fx(1−fy), …. | Exact for affine images (checked).").refs("Gonzalez & Woods §2.4").related("lagrange-interpolation"),
        e("integral-image", "Integral image (summed-area table)", im, "region sums", Grid, p, "pixels", "pixels", integral_image).about("Any rectangle's sum in four lookups. | S(x, y) = I + S(x−1, y) + S(x, y−1) − S(x−1, y−1). | Checked against direct sums of 200 rectangles.").refs("Crow, SIGGRAPH 1984; Viola & Jones, CVPR 2001").related("box-blur,fenwick-tree"),
        e("harris-corners", "Harris corner detector", im, "feature detection", Grid, p, "pixels", "pixels", harris).about("Finds corners where the image changes in every direction. | Structure tensor of Sobel gradients, R = det − k·trace², local maxima. | Checked: the four corners of a rectangle, nothing else.").refs("Harris & Stephens, Alvey Vision Conference 1988").related("sobel"),
        e("template-matching", "Template matching (SSD)", im, "matching", Grid, p, "pixels · template", "pixels", template_match).about("Slides a small patch over the image and finds where it fits best. | Sum of squared differences. | Checked: finds the planted patch exactly.").refs("Brunelli, Template Matching Techniques in Computer Vision, 2009").related("naive-search"),
    ]
}
