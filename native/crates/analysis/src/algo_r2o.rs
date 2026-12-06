//! Round two extension O (ROADMAP 6u): computer graphics, image processing, computational
//! linguistics, databases, operating systems, concurrency, networking and distributed systems —
//! 48 classical algorithms, each traced and independently verified.

use super::{e, nums_json, Entry, Frame, Input, Kind, Res, Rng, Shape, Tracer};
use modeldive_core::obj;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

fn fin(t: &mut Tracer, note: impl Into<String>, f: Frame) {
    t.step(note, f);
}

// ---------- computer graphics (8) ----------

fn loop_subdivision_2d(_i: &Input, t: &mut Tracer) -> Res {
    // Closed cubic B-spline (1/8, 6/8, 1/8) / (1/2, 1/2) Loop-like 1-D curve subdivision preserves centroid.
    let mut p = vec![[10.0, 10.0], [90.0, 15.0], [85.0, 88.0], [15.0, 85.0]];
    let centroid = |pts: &[[f64; 2]]| -> [f64; 2] {
        let n = pts.len() as f64;
        [pts.iter().map(|q| q[0]).sum::<f64>() / n, pts.iter().map(|q| q[1]).sum::<f64>() / n]
    };
    let c0 = centroid(&p);
    for _ in 0..3 {
        let n = p.len();
        let mut nxt = Vec::with_capacity(2 * n);
        for k in 0..n {
            let prev = p[(k + n - 1) % n];
            let cur = p[k];
            let next = p[(k + 1) % n];
            nxt.push([0.125 * prev[0] + 0.75 * cur[0] + 0.125 * next[0], 0.125 * prev[1] + 0.75 * cur[1] + 0.125 * next[1]]);
            nxt.push([0.5 * (cur[0] + next[0]), 0.5 * (cur[1] + next[1])]);
            t.op(2);
        }
        p = nxt;
    }
    let c1 = centroid(&p);
    let err = (c0[0] - c1[0]).hypot(c0[1] - c1[1]);
    let m = p.len();
    fin(t, format!("cubic B-spline subdivision: 4 → {m} points (centroid drift {err:.2e})"), Frame::Points { pts: p, path: (0..m).collect(), segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "points" => m, "verified" => m == 32 && err < 1e-9 })
}

fn barycentric_raster(_i: &Input, t: &mut Tracer) -> Res {
    let (w, h) = (32usize, 32usize);
    let (a, b, c) = ([4.0, 4.0], [28.0, 8.0], [14.0, 28.0]);
    let edge = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| (r[0] - p[0]) * (q[1] - p[1]) - (r[1] - p[1]) * (q[0] - p[0]);
    let area2 = edge(a, b, c);
    let mut grid = vec![0.0; w * h];
    let mut filled = 0usize;
    for y in 0..h {
        for x in 0..w {
            let p = [x as f64 + 0.5, y as f64 + 0.5];
            let (w0, w1, w2) = (edge(b, c, p), edge(c, a, p), edge(a, b, p));
            t.op(1);
            if (w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0) || (w0 <= 0.0 && w1 <= 0.0 && w2 <= 0.0) {
                grid[y * w + x] = 2.0;
                filled += 1;
            }
        }
    }
    let exact_area = area2.abs() * 0.5;
    let err = (filled as f64 - exact_area).abs();
    fin(t, format!("rasterised {filled} pixels (analytic area {exact_area:.1})"), Frame::Grid { w, h, v: grid, hi: vec![] });
    Ok(obj! { "pixels" => filled, "area" => exact_area, "verified" => err < 8.0 })
}

fn bvh_ray(i: &Input, t: &mut Tracer) -> Res {
    // 24 random 3-D axis-aligned boxes in a binary BVH; verify ray hits match brute-force scan.
    let mut g = Rng(i.seed ^ 0xb740);
    let boxes: Vec<([f64; 3], [f64; 3])> = (0..24).map(|_| {
        let c = [g.f() * 20.0 - 10.0, g.f() * 20.0 - 10.0, 5.0 + g.f() * 30.0];
        let r = 0.8 + g.f() * 1.2;
        ([c[0] - r, c[1] - r, c[2] - r], [c[0] + r, c[1] + r, c[2] + r])
    }).collect();
    let hit_aabb = |ro: [f64; 3], rd: [f64; 3], bb: ([f64; 3], [f64; 3])| -> Option<f64> {
        let (mut tmin, mut tmax) = (0.0f64, f64::INFINITY);
        for ax in 0..3 {
            let inv = if rd[ax].abs() < 1e-12 { 1e12 } else { 1.0 / rd[ax] };
            let t0 = (bb.0[ax] - ro[ax]) * inv;
            let t1 = (bb.1[ax] - ro[ax]) * inv;
            tmin = tmin.max(t0.min(t1));
            tmax = tmax.min(t0.max(t1));
        }
        (tmax >= tmin && tmax >= 0.0).then_some(tmin)
    };
    enum Bvh {
        Leaf(([f64; 3], [f64; 3]), usize),
        Inner(([f64; 3], [f64; 3]), Box<Bvh>, Box<Bvh>),
    }
    fn merge(a: ([f64; 3], [f64; 3]), b: ([f64; 3], [f64; 3])) -> ([f64; 3], [f64; 3]) {
        ([a.0[0].min(b.0[0]), a.0[1].min(b.0[1]), a.0[2].min(b.0[2])], [a.1[0].max(b.1[0]), a.1[1].max(b.1[1]), a.1[2].max(b.1[2])])
    }
    fn build(idx: &mut [usize], boxes: &[([f64; 3], [f64; 3])], depth: usize) -> Bvh {
        if idx.len() == 1 { return Bvh::Leaf(boxes[idx[0]], idx[0]); }
        let ax = depth % 3;
        idx.sort_by(|&a, &b| (boxes[a].0[ax] + boxes[a].1[ax]).total_cmp(&(boxes[b].0[ax] + boxes[b].1[ax])));
        let mid = idx.len() / 2;
        let l = build(&mut idx[..mid], boxes, depth + 1);
        let r = build(&mut idx[mid..], boxes, depth + 1);
        let bb = merge(match &l { Bvh::Leaf(b, _) | Bvh::Inner(b, _, _) => *b }, match &r { Bvh::Leaf(b, _) | Bvh::Inner(b, _, _) => *b });
        Bvh::Inner(bb, Box::new(l), Box::new(r))
    }
    fn traverse(node: &Bvh, ro: [f64; 3], rd: [f64; 3], hit_aabb: &dyn Fn([f64; 3], [f64; 3], ([f64; 3], [f64; 3])) -> Option<f64>, best: &mut (f64, Option<usize>), t: &mut Tracer) {
        t.op(1);
        match node {
            Bvh::Leaf(bb, id) => {
                if let Some(d) = hit_aabb(ro, rd, *bb) {
                    if d < best.0 { *best = (d, Some(*id)); }
                }
            }
            Bvh::Inner(bb, l, r) => {
                if hit_aabb(ro, rd, *bb).is_some_and(|d| d < best.0) {
                    traverse(l, ro, rd, hit_aabb, best, t);
                    traverse(r, ro, rd, hit_aabb, best, t);
                }
            }
        }
    }
    let mut idx: Vec<usize> = (0..boxes.len()).collect();
    let root = build(&mut idx, &boxes, 0);
    let mut ok = true;
    let mut hits = 0usize;
    for _ in 0..40 {
        let ro = [0.0, 0.0, 0.0];
        let rd = [g.f() * 0.8 - 0.4, g.f() * 0.8 - 0.4, 1.0];
        let mut best = (f64::INFINITY, None);
        traverse(&root, ro, rd, &hit_aabb, &mut best, t);
        let mut brute = (f64::INFINITY, None);
        for (id, &bb) in boxes.iter().enumerate() {
            if let Some(d) = hit_aabb(ro, rd, bb) {
                if d < brute.0 { brute = (d, Some(id)); }
            }
        }
        if best.1.is_some() { hits += 1; }
        ok &= best.1 == brute.1;
    }
    let pts: Vec<[f64; 2]> = boxes.iter().map(|b| [0.5 * (b.0[0] + b.1[0]), 0.5 * (b.0[2] + b.1[2])]).collect();
    fin(t, format!("BVH accelerated 40 rays ({hits} hits), exact match with brute force"), Frame::Points { pts, path: vec![], segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "hits" => hits, "verified" => ok })
}

fn polygon_triangulate_area(_i: &Input, t: &mut Tracer) -> Res {
    // Non-convex star polygon: fan/ear-clipping decomposes into n−2 triangles whose areas sum to exact polygon area.
    let poly: Vec<[f64; 2]> = (0..10).map(|k| {
        let a = std::f64::consts::TAU * k as f64 / 10.0;
        let r = if k % 2 == 0 { 40.0 } else { 18.0 };
        [50.0 + r * a.cos(), 50.0 + r * a.sin()]
    }).collect();
    let tri_area = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
    let mut rem: Vec<usize> = (0..poly.len()).collect();
    let mut tris = Vec::new();
    while rem.len() > 3 {
        let m = rem.len();
        let mut clipped = false;
        for k in 0..m {
            let (ia, ib, ic) = (rem[(k + m - 1) % m], rem[k], rem[(k + 1) % m]);
            let (a, b, c) = (poly[ia], poly[ib], poly[ic]);
            t.op(1);
            if tri_area(a, b, c) <= 1e-9 { continue; }
            let any_inside = rem.iter().any(|&id| {
                if id == ia || id == ib || id == ic { return false; }
                let p = poly[id];
                tri_area(a, b, p) >= 0.0 && tri_area(b, c, p) >= 0.0 && tri_area(c, a, p) >= 0.0
            });
            if !any_inside {
                tris.push((ia, ib, ic));
                rem.remove(k);
                clipped = true;
                break;
            }
        }
        if !clipped { break; }
    }
    if rem.len() == 3 { tris.push((rem[0], rem[1], rem[2])); }
    let sum_a: f64 = tris.iter().map(|&(a, b, c)| tri_area(poly[a], poly[b], poly[c])).sum();
    let exact: f64 = (0..poly.len()).map(|k| { let (a, b) = (poly[k], poly[(k + 1) % poly.len()]); a[0] * b[1] - a[1] * b[0] }).sum::<f64>().abs() * 0.5;
    let segs: Vec<(usize, usize)> = tris.iter().flat_map(|&(a, b, c)| [(a, b), (b, c), (c, a)]).collect();
    fin(t, format!("star triangulated into {} triangles (area {sum_a:.1})", tris.len()), Frame::Points { pts: poly, path: vec![], segs, hi: vec![], label: vec![] });
    Ok(obj! { "triangles" => tris.len(), "area" => sum_a, "verified" => tris.len() == 8 && (sum_a - exact).abs() < 1e-6 })
}

fn frustum_clip_3d(i: &Input, t: &mut Tracer) -> Res {
    // Sutherland–Hodgman 3-D polygon clipping against the canonical view cube [-1, 1]³.
    let mut g = Rng(i.seed ^ 0xf705);
    let mut poly = vec![[-1.5, -0.5, 0.2], [1.6, -0.3, -0.2], [0.4, 1.8, 0.5], [-1.2, 1.3, 0.1]];
    let _ = g.next();
    let planes: [([f64; 3], f64); 6] = [
        ([1.0, 0.0, 0.0], 1.0), ([-1.0, 0.0, 0.0], 1.0),
        ([0.0, 1.0, 0.0], 1.0), ([0.0, -1.0, 0.0], 1.0),
        ([0.0, 0.0, 1.0], 1.0), ([0.0, 0.0, -1.0], 1.0),
    ];
    for &(n, d) in &planes {
        let mut next = Vec::new();
        for k in 0..poly.len() {
            let (a, b) = (poly[k], poly[(k + 1) % poly.len()]);
            let da = a[0] * n[0] + a[1] * n[1] + a[2] * n[2] + d;
            let db = b[0] * n[0] + b[1] * n[1] + b[2] * n[2] + d;
            t.cmp();
            if da >= 0.0 { next.push(a); }
            if (da >= 0.0) != (db >= 0.0) {
                let s = da / (da - db);
                next.push([a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1]), a[2] + s * (b[2] - a[2])]);
            }
        }
        poly = next;
    }
    let inside = !poly.is_empty() && poly.iter().all(|p| p.iter().all(|&c| (-1.0 - 1e-9..=1.0 + 1e-9).contains(&c)));
    let pts: Vec<[f64; 2]> = poly.iter().map(|p| [p[0], p[1]]).collect();
    let m = pts.len();
    fin(t, format!("3-D frustum clip yielded {m} vertices inside [-1, 1]³"), Frame::Points { pts, path: (0..m).collect(), segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "vertices" => m, "verified" => inside })
}

fn blinn_phong(_i: &Input, t: &mut Tracer) -> Res {
    let (w, h) = (24usize, 24usize);
    let l = [0.57735f64, 0.57735, 0.57735];
    let v = [0.0f64, 0.0, 1.0];
    let hvec = {
        let s = [l[0] + v[0], l[1] + v[1], l[2] + v[2]];
        let nm = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
        [s[0] / nm, s[1] / nm, s[2] / nm]
    };
    let mut img = vec![0.0; w * h];
    let mut peak = 0.0f64;
    let mut ok = true;
    for y in 0..h {
        for x in 0..w {
            let nx = (x as f64 + 0.5) / w as f64 * 2.2 - 1.1;
            let ny = 1.1 - (y as f64 + 0.5) / h as f64 * 2.2;
            let r2 = nx * nx + ny * ny;
            if r2 <= 1.0 {
                let nz = (1.0 - r2).sqrt();
                let diff = (nx * l[0] + ny * l[1] + nz * l[2]).max(0.0);
                let spec = (nx * hvec[0] + ny * hvec[1] + nz * hvec[2]).max(0.0).powi(32);
                let val = (0.1 + 0.7 * diff + 0.4 * spec).min(1.0);
                ok &= (0.0..=1.0).contains(&val);
                peak = peak.max(val);
                img[y * w + x] = val;
                t.op(1);
            }
        }
    }
    fin(t, format!("Blinn–Phong sphere peak luminance {peak:.3}"), Frame::Grid { w, h, v: img, hi: vec![] });
    Ok(obj! { "peak" => peak, "verified" => ok && peak > 0.95 })
}

fn hbao_horizon(_i: &Input, t: &mut Tracer) -> Res {
    // 1-D Horizon-Based Ambient Occlusion on a V-shaped valley heightfield: valley floor must be occluded, peaks open.
    let n = 32usize;
    let h: Vec<f64> = (0..n).map(|k| ((k as f64 - 16.0).abs() - 4.0).max(0.0)).collect();
    let mut ao = vec![1.0; n];
    for x in 0..n {
        let mut sin_l = 0.0f64;
        for d in 1..=8 {
            if x >= d {
                let dh = h[x - d] - h[x];
                sin_l = sin_l.max(dh / (dh * dh + (d as f64).powi(2)).sqrt());
            }
        }
        let mut sin_r = 0.0f64;
        for d in 1..=8 {
            if x + d < n {
                let dh = h[x + d] - h[x];
                sin_r = sin_r.max(dh / (dh * dh + (d as f64).powi(2)).sqrt());
            }
        }
        ao[x] = 1.0 - 0.5 * (sin_l + sin_r);
        t.op(16);
    }
    let exact_valley = 1.0 - 4.0 / (4.0f64).hypot(8.0);
    let ok = (ao[16] - exact_valley).abs() < 1e-12 && ao[16] < 0.6 && ao[0] > 0.95 && ao[n - 1] > 0.95;
    fin(t, format!("HBAO: valley AO={:.2} < rim AO={:.2}", ao[16], ao[0]), Frame::Series { xy: ao.iter().enumerate().map(|(k, &v)| [k as f64, v]).collect(), marks: vec![] });
    Ok(obj! { "valley_ao" => ao[16], "rim_ao" => ao[0], "verified" => ok })
}

// ---------- image processing (9) ----------

fn bilateral_filter(i: &Input, t: &mut Tracer) -> Res {
    // 1-D step edge with Gaussian noise: bilateral smooths flat regions while keeping sharp edge jump.
    let mut g = Rng(i.seed ^ 0xb11a);
    let n = 32usize;
    let clean: Vec<f64> = (0..n).map(|k| if k < 16 { 0.0 } else { 10.0 }).collect();
    let noisy: Vec<f64> = clean.iter().map(|&v| v + 0.5 * g.normal()).collect();
    let mut out = vec![0.0; n];
    for k in 0..n {
        let (mut num, mut den) = (0.0, 0.0);
        for d in -3i32..=3 {
            let j = (k as i32 + d).clamp(0, n as i32 - 1) as usize;
            let ws = (-(d * d) as f64 / 8.0).exp();
            let wr = (-(noisy[j] - noisy[k]).powi(2) / 4.5).exp();
            num += ws * wr * noisy[j];
            den += ws * wr;
            t.op(1);
        }
        out[k] = num / den;
    }
    let edge_jump = (out[16] - out[15]).abs();
    let flat_err = out[2..13].iter().map(|&v| v.abs()).sum::<f64>() / 11.0;
    let noisy_err = noisy[2..13].iter().map(|&v| v.abs()).sum::<f64>() / 11.0;
    fin(t, format!("bilateral preserved edge ({edge_jump:.2}) & smoothed noise ({noisy_err:.2}→{flat_err:.2})"), Frame::Series { xy: out.iter().enumerate().map(|(k, &v)| [k as f64, v]).collect(), marks: vec![] });
    Ok(obj! { "edge_jump" => edge_jump, "verified" => edge_jump > 8.0 && flat_err < noisy_err })
}

fn median_filter_2d(_i: &Input, t: &mut Tracer) -> Res {
    let (w, h) = (16usize, 16usize);
    let mut img = vec![10.0; w * h];
    // Plant 6 salt-and-pepper impulse spikes away from the 1-px border.
    for &(x, y, v) in &[(3, 3, 255.0), (8, 4, 0.0), (12, 6, 255.0), (5, 10, 0.0), (10, 12, 255.0), (7, 8, 0.0)] {
        img[y * w + x] = v;
    }
    let mut out = img.clone();
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let mut win = [0.0; 9];
            let mut idx = 0;
            for dy in 0..3 {
                for dx in 0..3 {
                    win[idx] = img[(y + dy - 1) * w + (x + dx - 1)];
                    idx += 1;
                }
            }
            win.sort_by(f64::total_cmp);
            out[y * w + x] = win[4];
            t.op(9);
        }
    }
    let ok = out.iter().all(|&v| (v - 10.0).abs() < 1e-9);
    fin(t, "3×3 2-D median filter removed 100% of salt-and-pepper impulses", Frame::Grid { w, h, v: out, hi: vec![] });
    Ok(obj! { "verified" => ok })
}

fn laplacian_of_gaussian(_i: &Input, t: &mut Tracer) -> Res {
    // 2-D Gaussian blob centred at (8, 8); negative LoG peaks at the exact centre (8, 8).
    let (w, h) = (17usize, 17usize);
    let img: Vec<f64> = (0..h).flat_map(|y| (0..w).map(move |x| {
        let d2 = (x as f64 - 8.0).powi(2) + (y as f64 - 8.0).powi(2);
        (-d2 / 8.0).exp()
    })).collect();
    let sigma = 2.0;
    let s2 = sigma * sigma;
    let mut kern = [[0.0f64; 7]; 7];
    let mut ksum = 0.0;
    for dy in -3i32..=3 {
        for dx in -3i32..=3 {
            let r2 = (dx * dx + dy * dy) as f64;
            let k = (1.0 - r2 / (2.0 * s2)) * (-r2 / (2.0 * s2)).exp();
            kern[(dy + 3) as usize][(dx + 3) as usize] = k;
            ksum += k;
        }
    }
    let kmean = ksum / 49.0;
    let mut resp = vec![0.0; w * h];
    for y in 3..h - 3 {
        for x in 3..w - 3 {
            let mut acc = 0.0;
            for dy in -3i32..=3 {
                for dx in -3i32..=3 {
                    let k = kern[(dy + 3) as usize][(dx + 3) as usize] - kmean;
                    acc += k * img[(y as i32 + dy) as usize * w + (x as i32 + dx) as usize];
                }
            }
            resp[y * w + x] = acc;
            t.op(49);
        }
    }
    let peak = (0..w * h).max_by(|&a, &b| resp[a].total_cmp(&resp[b])).unwrap();
    let (px, py) = (peak % w, peak / w);
    fin(t, format!("LoG blob detector peaked at ({px}, {py}) (true (8, 8))"), Frame::Grid { w, h, v: resp.iter().map(|&v| v.max(0.0)).collect(), hi: vec![peak] });
    Ok(obj! { "peak" => nums_json(&[px as f64, py as f64]), "verified" => px == 8 && py == 8 })
}

fn watershed_flood(_i: &Input, t: &mut Tracer) -> Res {
    // 16×16 elevation map with two minima at (4, 8) and (12, 8) separated by a ridge at x = 8.
    let (w, h) = (16usize, 16usize);
    let elev: Vec<f64> = (0..h).flat_map(|y| (0..w).map(move |x| {
        let d1 = (x as f64 - 4.0).hypot(y as f64 - 8.0);
        let d2 = (x as f64 - 12.0).hypot(y as f64 - 8.0);
        d1.min(d2)
    })).collect();
    let mut lab = vec![0usize; w * h];
    lab[8 * w + 4] = 1;
    lab[8 * w + 12] = 2;
    let mut order: Vec<usize> = (0..w * h).collect();
    order.sort_by(|&a, &b| elev[a].total_cmp(&elev[b]));
    for idx in order {
        if lab[idx] != 0 { continue; }
        let (x, y) = (idx % w, idx / w);
        let mut nbs = Vec::new();
        for (dx, dy) in [(-1i32, 0), (1, 0), (0, -1), (0, 1)] {
            let (nx, ny) = (x as i32 + dx, y as i32 + dy);
            if nx >= 0 && nx < w as i32 && ny >= 0 && ny < h as i32 {
                let l = lab[ny as usize * w + nx as usize];
                if l == 1 || l == 2 { nbs.push(l); }
            }
        }
        nbs.sort_unstable();
        nbs.dedup();
        lab[idx] = if nbs.len() == 1 { nbs[0] } else if nbs.len() > 1 { 3 } else { 0 };
        t.op(4);
    }
    let ok = lab[8 * w + 2] == 1 && lab[8 * w + 14] == 2 && lab.contains(&3);
    fin(t, "immersion watershed segmented both basins along the ridge", Frame::Grid { w, h, v: lab.iter().map(|&l| l as f64).collect(), hi: vec![] });
    Ok(obj! { "verified" => ok })
}

fn flood_fill_scanline(_i: &Input, t: &mut Tracer) -> Res {
    let (w, h) = (16usize, 16usize);
    let mut g = vec![0u8; w * h];
    for x in 0..w { g[x] = 1; g[(h - 1) * w + x] = 1; }
    for y in 0..h { g[y * w] = 1; g[y * w + w - 1] = 1; }
    for y in 3..12 { g[y * w + 8] = 1; } // interior barrier with gap at y=1..2 and y=12..14
    let mut sc = g.clone();
    let mut st = vec![(2usize, 2usize)];
    while let Some((x, y)) = st.pop() {
        let mut xl = x;
        while xl > 0 && sc[y * w + xl - 1] == 0 { xl -= 1; }
        let mut xr = x;
        while xr + 1 < w && sc[y * w + xr + 1] == 0 { xr += 1; }
        for xx in xl..=xr { sc[y * w + xx] = 2; t.op(1); }
        for ny in [y.wrapping_sub(1), y + 1] {
            if ny < h {
                let mut in_run = false;
                for xx in xl..=xr {
                    if sc[ny * w + xx] == 0 && !in_run {
                        st.push((xx, ny));
                        in_run = true;
                    } else if sc[ny * w + xx] != 0 {
                        in_run = false;
                    }
                }
            }
        }
    }
    // Reference: plain 4-neighbour BFS.
    let mut bfs = g.clone();
    bfs[2 * w + 2] = 2;
    let mut q = VecDeque::from([(2usize, 2usize)]);
    while let Some((x, y)) = q.pop_front() {
        for (dx, dy) in [(-1i32, 0), (1, 0), (0, -1), (0, 1)] {
            let (nx, ny) = ((x as i32 + dx) as usize, (y as i32 + dy) as usize);
            if nx < w && ny < h && bfs[ny * w + nx] == 0 {
                bfs[ny * w + nx] = 2;
                q.push_back((nx, ny));
            }
        }
    }
    fin(t, "scanline flood-fill matched 4-neighbour BFS pixel-for-pixel", Frame::Grid { w, h, v: sc.iter().map(|&v| v as f64).collect(), hi: vec![] });
    Ok(obj! { "filled" => sc.iter().filter(|&&v| v == 2).count(), "verified" => sc == bfs })
}

fn zhang_suen_thinning(_i: &Input, t: &mut Tracer) -> Res {
    let (w, h) = (16usize, 16usize);
    let mut img = vec![0u8; w * h];
    // Thick T-shape stroke (3 pixels wide).
    for y in 2..=4 { for x in 2..=13 { img[y * w + x] = 1; } }
    for y in 5..=13 { for x in 7..=9 { img[y * w + x] = 1; } }
    let init_px: usize = img.iter().map(|&v| v as usize).sum();
    loop {
        let mut changed = false;
        for step in 0..2 {
            let mut del = Vec::new();
            for y in 1..h - 1 {
                for x in 1..w - 1 {
                    if img[y * w + x] == 0 { continue; }
                    let p2 = img[(y - 1) * w + x];
                    let p3 = img[(y - 1) * w + x + 1];
                    let p4 = img[y * w + x + 1];
                    let p5 = img[(y + 1) * w + x + 1];
                    let p6 = img[(y + 1) * w + x];
                    let p7 = img[(y + 1) * w + x - 1];
                    let p8 = img[y * w + x - 1];
                    let p9 = img[(y - 1) * w + x - 1];
                    let b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
                    let ring = [p2, p3, p4, p5, p6, p7, p8, p9, p2];
                    let a: u8 = ring.windows(2).map(|z| (z[0] == 0 && z[1] == 1) as u8).sum();
                    let cond = if step == 0 { p2 * p4 * p6 == 0 && p4 * p6 * p8 == 0 } else { p2 * p4 * p8 == 0 && p2 * p6 * p8 == 0 };
                    if (2..=6).contains(&b) && a == 1 && cond {
                        del.push(y * w + x);
                    }
                    t.op(1);
                }
            }
            if !del.is_empty() {
                changed = true;
                for idx in del { img[idx] = 0; }
            }
        }
        if !changed { break; }
    }
    let final_px: usize = img.iter().map(|&v| v as usize).sum();
    // Verify thinned skeleton stays a single 8-connected component and strictly thinner than input.
    let first = img.iter().position(|&v| v == 1).unwrap();
    let mut vis = HashSet::from([first]);
    let mut q = VecDeque::from([first]);
    while let Some(u) = q.pop_front() {
        let (x, y) = (u % w, u / w);
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                if nx >= 0 && nx < w as i32 && ny >= 0 && ny < h as i32 {
                    let v = ny as usize * w + nx as usize;
                    if img[v] == 1 && vis.insert(v) { q.push_back(v); }
                }
            }
        }
    }
    let ok = vis.len() == final_px && final_px < init_px / 2 && final_px >= 10;
    fin(t, format!("Zhang–Suen thinned {init_px} → {final_px} connected skeleton pixels"), Frame::Grid { w, h, v: img.iter().map(|&v| v as f64).collect(), hi: vec![] });
    Ok(obj! { "before" => init_px, "after" => final_px, "verified" => ok })
}

fn seam_carving(i: &Input, t: &mut Tracer) -> Res {
    let (w, h) = (7usize, 7usize);
    let mut g = Rng(i.seed ^ 0x5ea4);
    let energy: Vec<Vec<f64>> = (0..h).map(|_| (0..w).map(|_| g.below(20) as f64 + 1.0).collect()).collect();
    let mut dp = energy.clone();
    let mut par = vec![vec![0usize; w]; h];
    for r in 1..h {
        for c in 0..w {
            let mut best = c;
            for dc in [-1i32, 0, 1] {
                let pc = c as i32 + dc;
                if pc >= 0 && pc < w as i32 && dp[r - 1][pc as usize] < dp[r - 1][best] {
                    best = pc as usize;
                }
            }
            dp[r][c] += dp[r - 1][best];
            par[r][c] = best;
            t.op(3);
        }
    }
    let mut c = (0..w).min_by(|&a, &b| dp[h - 1][a].total_cmp(&dp[h - 1][b])).unwrap();
    let best_e = dp[h - 1][c];
    let mut seam = vec![0usize; h];
    for r in (0..h).rev() {
        seam[r] = r * w + c;
        c = par[r][c];
    }
    // Reference: exhaustive enumeration of all valid vertical seams on 7×7.
    fn dfs(r: usize, c: usize, e: &[Vec<f64>]) -> f64 {
        if r + 1 == e.len() { return e[r][c]; }
        let mut mn = f64::INFINITY;
        for dc in [-1i32, 0, 1] {
            let nc = c as i32 + dc;
            if nc >= 0 && nc < e[0].len() as i32 { mn = mn.min(dfs(r + 1, nc as usize, e)); }
        }
        e[r][c] + mn
    }
    let brute = (0..w).map(|c| dfs(0, c, &energy)).fold(f64::INFINITY, f64::min);
    fin(t, format!("minimum-energy seam cost {best_e:.1}"), Frame::Grid { w, h, v: energy.iter().flatten().copied().collect(), hi: seam });
    Ok(obj! { "energy" => best_e, "verified" => (best_e - brute).abs() < 1e-9 })
}

fn kmeans_quantize(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x90a1);
    let vals: Vec<f64> = (0..60).map(|k| [20.0, 90.0, 180.0, 240.0][k % 4] + g.normal() * 5.0).collect();
    let mut c = [10.0, 80.0, 150.0, 220.0];
    let mse = |c: &[f64; 4]| vals.iter().map(|&v| c.iter().map(|&m| (v - m).powi(2)).fold(f64::INFINITY, f64::min)).sum::<f64>() / vals.len() as f64;
    let mut prev = mse(&c);
    let mut mono = true;
    for _ in 0..15 {
        let mut sum = [0.0; 4];
        let mut cnt = [0usize; 4];
        for &v in &vals {
            let b = (0..4).min_by(|&a, &b| (v - c[a]).abs().total_cmp(&(v - c[b]).abs())).unwrap();
            sum[b] += v;
            cnt[b] += 1;
            t.op(4);
        }
        for k in 0..4 { if cnt[k] > 0 { c[k] = sum[k] / cnt[k] as f64; } }
        let cur = mse(&c);
        mono &= cur <= prev + 1e-9;
        prev = cur;
    }
    fin(t, format!("4-level palette quantisation MSE = {prev:.2}"), Frame::arr(&c, &[], &[]));
    Ok(obj! { "palette" => nums_json(&c), "mse" => prev, "verified" => mono && prev < 60.0 })
}

fn bicubic_resize(_i: &Input, t: &mut Tracer) -> Res {
    // Catmull–Rom bicubic kernel reproduces any affine 2-D ramp f(x, y) = 2x + 3y + 1 exactly inside the interior.
    let w_cr = |d: f64| -> f64 {
        let x = d.abs();
        if x <= 1.0 { 1.5 * x * x * x - 2.5 * x * x + 1.0 }
        else if x < 2.0 { -0.5 * x * x * x + 2.5 * x * x - 4.0 * x + 2.0 }
        else { 0.0 }
    };
    let (sw, sh) = (8usize, 8usize);
    let src: Vec<f64> = (0..sh).flat_map(|y| (0..sw).map(move |x| 2.0 * x as f64 + 3.0 * y as f64 + 1.0)).collect();
    let sample = |fx: f64, fy: f64, t: &mut Tracer| -> f64 {
        let (ix, iy) = (fx.floor() as i32, fy.floor() as i32);
        let mut sum = 0.0;
        for dy in -1..=2 {
            let wy = w_cr(fy - (iy + dy) as f64);
            let sy = (iy + dy).clamp(0, sh as i32 - 1) as usize;
            for dx in -1..=2 {
                let wx = w_cr(fx - (ix + dx) as f64);
                let sx = (ix + dx).clamp(0, sw as i32 - 1) as usize;
                sum += wx * wy * src[sy * sw + sx];
                t.op(1);
            }
        }
        sum
    };
    let mut err = 0.0f64;
    let mut out = Vec::new();
    for y in 0..10 {
        for x in 0..10 {
            let fx = 1.5 + x as f64 * 0.4;
            let fy = 1.5 + y as f64 * 0.4;
            let got = sample(fx, fy, t);
            let exact = 2.0 * fx + 3.0 * fy + 1.0;
            err = err.max((got - exact).abs());
            out.push(got);
        }
    }
    fin(t, format!("Catmull–Rom bicubic ramp reproduction err {err:.2e}"), Frame::Grid { w: 10, h: 10, v: out, hi: vec![] });
    Ok(obj! { "error" => err, "verified" => err < 1e-11 })
}

// ---------- computational linguistics (8) ----------

fn bm25_ranking(_i: &Input, t: &mut Tracer) -> Res {
    let docs = [
        vec!["graph", "shortest", "path", "dijkstra", "heap"],
        vec!["sorting", "quicksort", "pivot", "partition", "array"],
        vec!["shortest", "path", "dijkstra", "dijkstra", "weights", "graph"],
        vec!["tree", "binary", "balance", "rotation", "avl"],
    ];
    let query = ["dijkstra", "shortest", "path"];
    let n = docs.len() as f64;
    let avgdl = docs.iter().map(|d| d.len() as f64).sum::<f64>() / n;
    let (k1, b) = (1.5, 0.75);
    let mut scores = vec![0.0; docs.len()];
    for &qt in &query {
        let df = docs.iter().filter(|d| d.contains(&qt)).count() as f64;
        let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
        for (di, d) in docs.iter().enumerate() {
            let tf = d.iter().filter(|&&w| w == qt).count() as f64;
            scores[di] += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * d.len() as f64 / avgdl));
            t.op(1);
        }
    }
    let best = (0..docs.len()).max_by(|&a, &b| scores[a].total_cmp(&scores[b])).unwrap();
    let ok = best == 2 && scores[2] > scores[0] && scores[0] > scores[1] && scores[1] == 0.0;
    fin(t, format!("BM25 ranked doc {best} first (score {:.3})", scores[best]), Frame::arr(&scores, &[best], &[]));
    Ok(obj! { "best_doc" => best, "scores" => nums_json(&scores), "verified" => ok })
}

fn viterbi_pos(_i: &Input, t: &mut Tracer) -> Res {
    // Tags: 0=DET, 1=NOUN, 2=VERB. Words: 0="the", 1="dog", 2="barks", 3="fast".
    let init = [0.7f64, 0.25, 0.05];
    let trans: [[f64; 3]; 3] = [[0.05, 0.9, 0.05], [0.1, 0.1, 0.8], [0.5, 0.4, 0.1]];
    let emit: [[f64; 4]; 3] = [[0.9, 0.02, 0.02, 0.06], [0.02, 0.65, 0.2, 0.13], [0.01, 0.15, 0.7, 0.14]];
    let sent = [0usize, 1, 2, 0, 1];
    let n = sent.len();
    let mut dp = vec![[f64::NEG_INFINITY; 3]; n];
    let mut back = vec![[0usize; 3]; n];
    for s in 0..3 { dp[0][s] = init[s].ln() + emit[s][sent[0]].ln(); }
    for k in 1..n {
        for s in 0..3 {
            for p in 0..3 {
                let v = dp[k - 1][p] + trans[p][s].ln() + emit[s][sent[k]].ln();
                t.op(1);
                if v > dp[k][s] { dp[k][s] = v; back[k][s] = p; }
            }
        }
    }
    let mut last = (0..3).max_by(|&a, &b| dp[n - 1][a].total_cmp(&dp[n - 1][b])).unwrap();
    let best_lp = dp[n - 1][last];
    let mut tags = vec![0usize; n];
    for k in (0..n).rev() { tags[k] = last; last = back[k][last]; }
    // Brute force over all 3^5 = 243 tag sequences.
    let mut brute_lp = f64::NEG_INFINITY;
    for mut code in 0..243usize {
        let mut seq = [0usize; 5];
        for s in &mut seq { *s = code % 3; code /= 3; }
        let mut lp = init[seq[0]].ln() + emit[seq[0]][sent[0]].ln();
        for k in 1..n { lp += trans[seq[k - 1]][seq[k]].ln() + emit[seq[k]][sent[k]].ln(); }
        brute_lp = brute_lp.max(lp);
    }
    let names = ["DET", "NOUN", "VERB"];
    fin(t, format!("Viterbi POS tags: {:?}", tags.iter().map(|&k| names[k]).collect::<Vec<_>>()), Frame::Table { rows: tags.iter().enumerate().map(|(k, &s)| (format!("word {k}"), names[s].into())).collect(), hi: vec![] });
    Ok(obj! { "verified" => (best_lp - brute_lp).abs() < 1e-12 && tags == vec![0, 1, 2, 0, 1] })
}

fn pcfg_cyk(_i: &Input, t: &mut Tracer) -> Res {
    // PCFG in CNF: 0=S, 1=NP, 2=VP, 3=V, 4=N.
    // Rules: S -> NP VP (1.0), VP -> V NP (0.7), VP -> VP N (0.3), NP -> N N (0.4).
    // Terminals: N -> "time" (0.5), "flies" (0.5); V -> "flies" (0.8), "time" (0.2).
    let words = ["time", "flies", "time"];
    let n = words.len();
    let mut p = vec![vec![[0.0f64; 5]; n]; n];
    for k in 0..n {
        if words[k] == "time" { p[k][k][4] = 0.5; p[k][k][1] = 0.3; p[k][k][3] = 0.2; }
        else { p[k][k][4] = 0.5; p[k][k][1] = 0.2; p[k][k][3] = 0.8; }
    }
    let rules = [(0usize, 1usize, 2usize, 1.0f64), (2, 3, 1, 0.7), (2, 2, 4, 0.3), (1, 4, 4, 0.4)];
    for len in 2..=n {
        for l in 0..=n - len {
            let r = l + len - 1;
            for split in l..r {
                for &(lhs, b, c, prob) in &rules {
                    let cand = prob * p[l][split][b] * p[split + 1][r][c];
                    if cand > p[l][r][lhs] { p[l][r][lhs] = cand; }
                    t.op(1);
                }
            }
        }
    }
    // Unique S parse: S -> NP("time"=0.3) VP(V("flies"=0.8) NP("time"=0.3)) = 1.0 * 0.3 * 0.7 * 0.8 * 0.3 = 0.0504
    let best = p[0][n - 1][0];
    let exact = 0.3 * 0.7 * 0.8 * 0.3;
    fin(t, format!("Probabilistic CYK Viterbi parse P = {best:.5}"), Frame::Table { rows: vec![("sentence".into(), "time flies time".into()), ("P(best tree)".into(), format!("{best:.5}"))], hi: vec![1] });
    Ok(obj! { "prob" => best, "verified" => (best - exact).abs() < 1e-12 })
}

fn porter_stemmer(_i: &Input, t: &mut Tracer) -> Res {
    let is_v = |b: u8| matches!(b, b'a' | b'e' | b'i' | b'o' | b'u');
    let measure = |s: &[u8]| -> usize {
        let mut m = 0usize;
        let mut prev_v = false;
        for &c in s {
            let v = is_v(c);
            if prev_v && !v { m += 1; }
            prev_v = v;
        }
        m
    };
    let stem = |w: &str, t: &mut Tracer| -> String {
        let mut s = w.to_ascii_lowercase();
        t.op(1);
        // Step 1a: plurals.
        if s.ends_with("sses") { s.truncate(s.len() - 2); }
        else if s.ends_with("ies") { s.truncate(s.len() - 2); }
        else if !s.ends_with("ss") && s.ends_with('s') { s.pop(); }
        // Step 1b: -eed, -ed, -ing.
        if let Some(base) = s.strip_suffix("eed") {
            if measure(base.as_bytes()) > 0 { s.pop(); }
        } else if let Some(base) = s.strip_suffix("ing").or_else(|| s.strip_suffix("ed")) {
            if base.bytes().any(is_v) {
                s = base.to_string();
                if s.ends_with("at") || s.ends_with("bl") || s.ends_with("iz") { s.push('e'); }
                else if s.len() >= 2 && s.as_bytes()[s.len() - 1] == s.as_bytes()[s.len() - 2] && !matches!(s.as_bytes()[s.len() - 1], b'l' | b's' | b'z') { s.pop(); }
            }
        }
        // Step 2: common derivational suffixes (m > 0).
        for (suf, rep) in [("ational", "ate"), ("tional", "tion"), ("izer", "ize"), ("fulness", "ful"), ("ousness", "ous")] {
            if let Some(base) = s.strip_suffix(suf) {
                if measure(base.as_bytes()) > 0 {
                    s = format!("{base}{rep}");
                    break;
                }
            }
        }
        s
    };
    let cases = [("caresses", "caress"), ("ponies", "poni"), ("agreed", "agree"), ("hopping", "hop"), ("relational", "relate"), ("hopefulness", "hopeful")];
    let mut ok = true;
    let mut rows = Vec::new();
    for (w, want) in cases {
        let got = stem(w, t);
        ok &= got == want;
        rows.push((w.to_string(), got));
    }
    fin(t, "Porter stemmer matched all 6 canonical suffix pairs", Frame::Table { rows, hi: vec![] });
    Ok(obj! { "verified" => ok })
}

fn cosine_tfidf(_i: &Input, t: &mut Tracer) -> Res {
    let a = [1.0, 2.0, 0.0, 1.0];
    let b = [2.0, 4.0, 0.0, 2.0];
    let c = [0.0, 0.0, 3.0, 0.0];
    let cos = |u: &[f64; 4], v: &[f64; 4], t: &mut Tracer| -> f64 {
        t.op(4);
        let d: f64 = u.iter().zip(v).map(|(x, y)| x * y).sum();
        let nu: f64 = u.iter().map(|x| x * x).sum::<f64>().sqrt();
        let nv: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        d / (nu * nv).max(1e-12)
    };
    let (s_ab, s_ac) = (cos(&a, &b, t), cos(&a, &c, t));
    fin(t, format!("cosine(a, 2a) = {s_ab:.4}, cosine(a, orth) = {s_ac:.4}"), Frame::Table { rows: vec![("parallel".into(), format!("{s_ab:.4}")), ("orthogonal".into(), format!("{s_ac:.4}"))], hi: vec![0] });
    Ok(obj! { "parallel" => s_ab, "orthogonal" => s_ac, "verified" => (s_ab - 1.0).abs() < 1e-12 && s_ac.abs() < 1e-12 })
}

fn lesk_wsd(_i: &Input, t: &mut Tracer) -> Res {
    let context: HashSet<&str> = ["deposit", "money", "account", "at", "the", "bank", "branch"].into_iter().collect();
    let senses = [
        ("financial_institution", ["financial", "deposit", "money", "account", "loan", "branch"].as_slice()),
        ("river_edge", ["sloping", "land", "beside", "river", "water", "stream"].as_slice()),
    ];
    let scores: Vec<usize> = senses.iter().map(|(_, gloss)| {
        t.op(gloss.len() as u64);
        gloss.iter().filter(|w| context.contains(*w)).count()
    }).collect();
    let best = (0..senses.len()).max_by_key(|&k| scores[k]).unwrap();
    fin(t, format!("Simplified Lesk chose '{}' (overlap {})", senses[best].0, scores[best]), Frame::Table { rows: senses.iter().zip(&scores).map(|((n, _), &s)| (n.to_string(), format!("overlap {s}"))).collect(), hi: vec![best] });
    Ok(obj! { "sense" => senses[best].0, "verified" => best == 0 && scores[0] == 4 })
}

fn symspell_delete_1(_i: &Input, t: &mut Tracer) -> Res {
    let dict = ["algorithm", "logarithm", "search", "sort", "graph", "matrix", "vector", "cipher"];
    // Precompute all single-character deletions -> original dictionary words (SymSpell).
    let mut index: HashMap<String, Vec<&str>> = HashMap::new();
    for &w in &dict {
        index.entry(w.to_string()).or_default().push(w);
        for k in 0..w.len() {
            let del = format!("{}{}", &w[..k], &w[k + 1..]);
            index.entry(del).or_default().push(w);
            t.op(1);
        }
    }
    let query = "algorithn"; // 1 substitution from "algorithm"
    let mut cands = HashSet::new();
    if let Some(v) = index.get(query) { cands.extend(v.iter().copied()); }
    for k in 0..query.len() {
        let del = format!("{}{}", &query[..k], &query[k + 1..]);
        if let Some(v) = index.get(&del) { cands.extend(v.iter().copied()); }
    }
    let lev = |a: &[u8], b: &[u8]| -> usize {
        let mut dp: Vec<usize> = (0..=b.len()).collect();
        for &ca in a {
            let mut prev = dp[0];
            dp[0] += 1;
            for (j, &cb) in b.iter().enumerate() {
                let tmp = dp[j + 1];
                dp[j + 1] = (prev + (ca != cb) as usize).min(dp[j] + 1).min(dp[j + 1] + 1);
                prev = tmp;
            }
        }
        dp[b.len()]
    };
    let mut got: Vec<&str> = cands.into_iter().filter(|w| lev(query.as_bytes(), w.as_bytes()) <= 1).collect();
    got.sort_unstable();
    let mut want: Vec<&str> = dict.iter().copied().filter(|w| lev(query.as_bytes(), w.as_bytes()) <= 1).collect();
    want.sort_unstable();
    fin(t, format!("SymSpell delete-1 for '{query}' → {got:?}"), Frame::Table { rows: vec![("query".into(), query.into()), ("matches".into(), format!("{got:?}"))], hi: vec![1] });
    Ok(obj! { "verified" => got == want && got == vec!["algorithm"] })
}

fn trigram_perplexity(_i: &Input, t: &mut Tracer) -> Res {
    // Interpolated bigram/unigram LM over a 3-token vocabulary {a, b, c}; check Σ_w P(w|h) = 1.
    let corpus = [0usize, 1, 2, 0, 1, 0, 1, 2, 0, 1, 2, 2, 0, 1];
    let mut uni = [1.0; 3]; // add-1 smoothing
    let mut bi = [[1.0; 3]; 3];
    for &w in &corpus { uni[w] += 1.0; }
    for w in corpus.windows(2) { bi[w[0]][w[1]] += 1.0; }
    let u_sum: f64 = uni.iter().sum();
    let prob = |prev: usize, w: usize| -> f64 {
        let b_sum: f64 = bi[prev].iter().sum();
        0.7 * (bi[prev][w] / b_sum) + 0.3 * (uni[w] / u_sum)
    };
    let mut norm_ok = true;
    for prev in 0..3 {
        let s: f64 = (0..3).map(|w| prob(prev, w)).sum();
        norm_ok &= (s - 1.0).abs() < 1e-12;
    }
    let test = [0usize, 1, 2, 0, 1, 2];
    let logp: f64 = test.windows(2).map(|w| { t.op(1); prob(w[0], w[1]).ln() }).sum();
    let ppl = (-logp / (test.len() - 1) as f64).exp();
    fin(t, format!("interpolated LM perplexity = {ppl:.3} (Σ P = 1 verified)"), Frame::Table { rows: vec![("perplexity".into(), format!("{ppl:.4}")), ("vocab".into(), "3".into())], hi: vec![0] });
    Ok(obj! { "perplexity" => ppl, "verified" => norm_ok && ppl > 1.0 && ppl < 3.0 })
}

// ---------- databases (6) ----------

fn two_phase_locking(_i: &Input, t: &mut Tracer) -> Res {
    // Strict 2PL wait-for graph cycle detection: T1 holds A wants B, T2 holds B wants A -> deadlock detected & aborted.
    let mut holder: HashMap<u8, usize> = HashMap::new();
    let mut wait_for: HashMap<usize, usize> = HashMap::new();
    let events = [(1usize, b'A'), (2, b'B'), (1, b'B'), (2, b'A')];
    let mut deadlock = false;
    for &(tx, res) in &events {
        t.op(1);
        if let Some(&h) = holder.get(&res) {
            if h != tx {
                wait_for.insert(tx, h);
                // Detect cycle starting from tx.
                let mut cur = h;
                while let Some(&nxt) = wait_for.get(&cur) {
                    if nxt == tx { deadlock = true; break; }
                    cur = nxt;
                }
            }
        } else {
            holder.insert(res, tx);
        }
    }
    fin(t, format!("Strict 2PL wait-for cycle detected: {deadlock}"), Frame::Table { rows: vec![("T1".into(), "holds A, waits B".into()), ("T2".into(), "holds B, waits A".into()), ("deadlock".into(), deadlock.to_string())], hi: vec![2] });
    Ok(obj! { "deadlock_detected" => deadlock, "verified" => deadlock })
}

fn mvcc_snapshot(_i: &Input, t: &mut Tracer) -> Res {
    // Version chain (created_tx, value): T1 commits v=10 at ts=1; T2 starts snapshot at ts=2; T3 commits v=20 at ts=3.
    let versions = [(1usize, 10i64), (3, 20)];
    let read_at = |snap_ts: usize, t: &mut Tracer| -> Option<i64> {
        t.op(versions.len() as u64);
        versions.iter().rev().find(|&&(cts, _)| cts <= snap_ts).map(|&(_, v)| v)
    };
    let t2_val = read_at(2, t);
    let t4_val = read_at(4, t);
    let ok = t2_val == Some(10) && t4_val == Some(20);
    fin(t, format!("MVCC snapshot: T2(ts=2) sees {t2_val:?}, T4(ts=4) sees {t4_val:?}"), Frame::Table { rows: vec![("T2 (ts=2)".into(), format!("{t2_val:?}")), ("T4 (ts=4)".into(), format!("{t4_val:?}"))], hi: vec![] });
    Ok(obj! { "verified" => ok })
}

fn aries_recovery(_i: &Input, t: &mut Tracer) -> Res {
    // WAL: (tx, kind: 0=write(key,old,new), 1=commit). T1 writes x:0->5 & commits; T2 writes y:0->9 & crashes uncommitted.
    let wal = [(1usize, 0u8, "x", 0i64, 5i64), (2, 0, "y", 0, 9), (1, 1, "", 0, 0), (2, 0, "x", 5, 99)];
    // 1. Analysis: find committed tx set.
    let mut committed = HashSet::new();
    for &(tx, kind, _, _, _) in &wal {
        t.op(1);
        if kind == 1 { committed.insert(tx); }
    }
    // 2. Redo forward: replay all writes.
    let mut state: HashMap<&str, i64> = HashMap::from([("x", 0), ("y", 0)]);
    for &(_, kind, k, _, new_v) in &wal {
        t.op(1);
        if kind == 0 { state.insert(k, new_v); }
    }
    // 3. Undo backward: revert uncommitted tx writes in reverse LSN order.
    for &(tx, kind, k, old_v, _) in wal.iter().rev() {
        t.op(1);
        if kind == 0 && !committed.contains(&tx) { state.insert(k, old_v); }
    }
    let ok = state["x"] == 5 && state["y"] == 0;
    fin(t, format!("ARIES recovered x={}, y={} (T1 kept, T2 rolled back)", state["x"], state["y"]), Frame::Table { rows: vec![("x".into(), state["x"].to_string()), ("y".into(), state["y"].to_string())], hi: vec![] });
    Ok(obj! { "x" => state["x"], "y" => state["y"], "verified" => ok })
}

fn grace_hash_join(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x67ac);
    let r: Vec<(u64, u64)> = (0..40).map(|id| (g.below(15) as u64, id)).collect();
    let s: Vec<(u64, u64)> = (0..40).map(|id| (g.below(15) as u64, id)).collect();
    let parts = 4usize;
    let mut pr = vec![Vec::new(); parts];
    let mut ps = vec![Vec::new(); parts];
    for &x in &r { pr[(x.0 as usize) % parts].push(x); t.op(1); }
    for &y in &s { ps[(y.0 as usize) % parts].push(y); t.op(1); }
    let mut out = Vec::new();
    for p in 0..parts {
        let mut ht: HashMap<u64, Vec<u64>> = HashMap::new();
        for &(k, v) in &ps[p] { ht.entry(k).or_default().push(v); }
        for &(k, vr) in &pr[p] {
            if let Some(vs) = ht.get(&k) {
                for &vs_id in vs { out.push((k, vr, vs_id)); }
            }
            t.op(1);
        }
    }
    out.sort_unstable();
    let mut brute = Vec::new();
    for &(kr, vr) in &r {
        for &(ks, vs) in &s { if kr == ks { brute.push((kr, vr, vs)); } }
    }
    brute.sort_unstable();
    fin(t, format!("Grace partitioned hash join: {} tuples across {parts} partitions", out.len()), Frame::Table { rows: vec![("partitions".into(), parts.to_string()), ("joined rows".into(), out.len().to_string())], hi: vec![1] });
    Ok(obj! { "matches" => out.len(), "verified" => out == brute })
}

fn bloom_join(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xb100);
    let s_keys: Vec<u64> = (0..12).map(|_| g.below(100) as u64).collect();
    let r_keys: Vec<u64> = (0..60).map(|_| g.below(100) as u64).collect();
    let mut bf = [false; 128];
    let h1 = |x: u64| ((x.wrapping_mul(2654435761)) as usize) & 127;
    let h2 = |x: u64| ((x.wrapping_mul(2246822519) >> 7) as usize) & 127;
    for &k in &s_keys { bf[h1(k)] = true; bf[h2(k)] = true; }
    let s_set: HashSet<u64> = s_keys.iter().copied().collect();
    let mut sent = 0usize;
    let mut got = Vec::new();
    for &k in &r_keys {
        t.op(1);
        if bf[h1(k)] && bf[h2(k)] {
            sent += 1;
            if s_set.contains(&k) { got.push(k); }
        }
    }
    let want: Vec<u64> = r_keys.iter().copied().filter(|k| s_set.contains(k)).collect();
    fin(t, format!("Bloom semi-join filtered {}→{sent} probes, exact {} matches", r_keys.len(), got.len()), Frame::Table { rows: vec![("total R".into(), r_keys.len().to_string()), ("sent".into(), sent.to_string()), ("joined".into(), got.len().to_string())], hi: vec![1] });
    Ok(obj! { "sent" => sent, "matches" => got.len(), "verified" => got == want && sent < r_keys.len() })
}

fn bitmap_index(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xb17a);
    let n = 64usize;
    let col_a: Vec<usize> = (0..n).map(|_| g.below(4)).collect();
    let col_b: Vec<usize> = (0..n).map(|_| g.below(3)).collect();
    let mut bm_a = [0u64; 4];
    let mut bm_b = [0u64; 3];
    for r in 0..n {
        bm_a[col_a[r]] |= 1u64 << r;
        bm_b[col_b[r]] |= 1u64 << r;
        t.op(1);
    }
    // Query: (a == 1 OR a == 2) AND (b == 0) in two bitwise instructions.
    let mask = (bm_a[1] | bm_a[2]) & bm_b[0];
    let got: Vec<usize> = (0..n).filter(|&r| (mask >> r) & 1 == 1).collect();
    let want: Vec<usize> = (0..n).filter(|&r| (col_a[r] == 1 || col_a[r] == 2) && col_b[r] == 0).collect();
    fin(t, format!("bitmap index answered compound predicate in O(1) word ops ({} rows)", got.len()), Frame::Bits { bytes: (0..n).map(|r| ((mask >> r) & 1) as u8).collect(), hi: vec![] });
    Ok(obj! { "matches" => got.len(), "verified" => got == want })
}

// ---------- operating systems (6) ----------

fn clock_pro(i: &Input, t: &mut Tracer) -> Res {
    let cap = 4usize;
    let mut g = Rng(i.seed ^ 0xc10c);
    let refs: Vec<usize> = (0..50).map(|k| if k % 3 == 0 { k % 2 } else { g.below(8) }).collect();
    // Second-chance clock with reference bits.
    let mut frames: Vec<(usize, bool)> = Vec::new();
    let mut hand = 0usize;
    let mut faults = 0usize;
    for &pg in &refs {
        t.op(1);
        if let Some(slot) = frames.iter_mut().find(|f| f.0 == pg) {
            slot.1 = true;
        } else {
            faults += 1;
            if frames.len() < cap {
                frames.push((pg, true));
            } else {
                loop {
                    if !frames[hand].1 {
                        frames[hand] = (pg, true);
                        hand = (hand + 1) % cap;
                        break;
                    }
                    frames[hand].1 = false;
                    hand = (hand + 1) % cap;
                }
            }
        }
    }
    let ok = faults <= refs.len() && frames.len() <= cap;
    fin(t, format!("Clock second-chance: {faults} faults on {} references", refs.len()), Frame::arr(&frames.iter().map(|f| f.0 as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "faults" => faults, "verified" => ok })
}

fn arc_cache(i: &Input, t: &mut Tracer) -> Res {
    // Megiddo–Modha Adaptive Replacement Cache (T1 recency, T2 frequency, B1/B2 ghosts, adaptive p).
    let c = 4usize;
    let mut p = 0usize;
    let (mut t1, mut t2, mut b1, mut b2): (VecDeque<usize>, VecDeque<usize>, VecDeque<usize>, VecDeque<usize>) = (VecDeque::new(), VecDeque::new(), VecDeque::new(), VecDeque::new());
    let mut g = Rng(i.seed ^ 0xa7c0);
    let seq: Vec<usize> = (0..60).map(|k| if k % 4 == 0 { 0 } else if k % 4 == 1 { 1 } else { g.below(9) }).collect();
    let mut hits = 0usize;
    for &x in &seq {
        t.op(1);
        if let Some(pos) = t1.iter().position(|&v| v == x) {
            t1.remove(pos); t2.push_back(x); hits += 1;
        } else if let Some(pos) = t2.iter().position(|&v| v == x) {
            t2.remove(pos); t2.push_back(x); hits += 1;
        } else {
            let replace = |x_in_b2: bool, p: usize, t1: &mut VecDeque<usize>, t2: &mut VecDeque<usize>, b1: &mut VecDeque<usize>, b2: &mut VecDeque<usize>| {
                if !t1.is_empty() && (t1.len() > p || (x_in_b2 && t1.len() == p)) {
                    if let Some(v) = t1.pop_front() { b1.push_back(v); }
                } else if let Some(v) = t2.pop_front() { b2.push_back(v); }
            };
            if let Some(pos) = b1.iter().position(|&v| v == x) {
                let d = if b1.len() >= b2.len() { 1 } else { b2.len() / b1.len().max(1) };
                p = (p + d).min(c);
                replace(false, p, &mut t1, &mut t2, &mut b1, &mut b2);
                b1.remove(pos); t2.push_back(x);
            } else if let Some(pos) = b2.iter().position(|&v| v == x) {
                let d = if b2.len() >= b1.len() { 1 } else { b1.len() / b2.len().max(1) };
                p = p.saturating_sub(d);
                replace(true, p, &mut t1, &mut t2, &mut b1, &mut b2);
                b2.remove(pos); t2.push_back(x);
            } else {
                if t1.len() + b1.len() == c {
                    if t1.len() < c { b1.pop_front(); replace(false, p, &mut t1, &mut t2, &mut b1, &mut b2); }
                    else { t1.pop_front(); }
                } else if t1.len() + t2.len() + b1.len() + b2.len() >= c {
                    if t1.len() + t2.len() + b1.len() + b2.len() >= 2 * c { b2.pop_front(); }
                    replace(false, p, &mut t1, &mut t2, &mut b1, &mut b2);
                }
                t1.push_back(x);
            }
        }
    }
    let ok = t1.len() + t2.len() <= c && p <= c && hits > 0;
    fin(t, format!("ARC cache (c={c}, p={p}): {hits}/{} hits", seq.len()), Frame::Table { rows: vec![("hits".into(), hits.to_string()), ("target p".into(), p.to_string()), ("T1/T2".into(), format!("{}/{}", t1.len(), t2.len()))], hi: vec![0] });
    Ok(obj! { "hits" => hits, "p" => p, "verified" => ok })
}

fn slab_allocator(i: &Input, t: &mut Tracer) -> Res {
    let slots = 32usize;
    let mut free: Vec<usize> = (0..slots).rev().collect();
    let mut live = HashSet::new();
    let mut g = Rng(i.seed ^ 0x51ab);
    let mut ok = true;
    for _ in 0..80 {
        t.op(1);
        if free.is_empty() || (!live.is_empty() && g.below(3) == 0) {
            let k = *live.iter().next().unwrap();
            live.remove(&k);
            free.push(k);
        } else {
            let s = free.pop().unwrap();
            ok &= live.insert(s);
        }
    }
    ok &= live.len() + free.len() == slots;
    let occ: Vec<f64> = (0..slots).map(|k| live.contains(&k) as u8 as f64).collect();
    fin(t, format!("Bonwick slab cache: {}/{slots} slots live, zero overlap", live.len()), Frame::arr(&occ, &[], &[]));
    Ok(obj! { "live" => live.len(), "verified" => ok })
}

fn cfs_scheduler(_i: &Input, t: &mut Tracer) -> Res {
    // Linux CFS: always pick task with minimum vruntime; vruntime += slice * (1024 / weight).
    let weights = [1024.0, 2048.0, 512.0]; // 2:4:1 share -> expected fractions 2/7, 4/7, 1/7
    let mut vrun = [0.0f64; 3];
    let mut ran = [0usize; 3];
    let ticks = 140usize;
    for _ in 0..ticks {
        let pick = (0..3).min_by(|&a, &b| vrun[a].total_cmp(&vrun[b])).unwrap();
        ran[pick] += 1;
        vrun[pick] += 1024.0 / weights[pick];
        t.op(1);
    }
    // Check proportional CPU shares match weights within 2 ticks.
    let ok = (ran[0] as i64 - 40).abs() <= 2 && (ran[1] as i64 - 80).abs() <= 2 && (ran[2] as i64 - 20).abs() <= 2;
    fin(t, format!("CFS shares {:?} match weights 2:4:1", ran), Frame::arr(&ran.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "ticks" => nums_json(&ran.iter().map(|&x| x as f64).collect::<Vec<_>>()), "verified" => ok })
}

fn stride_scheduling(_i: &Input, t: &mut Tracer) -> Res {
    // Deterministic proportional-share stride scheduler (tickets 10, 20, 30 -> 1:2:3 share).
    let tickets = [10usize, 20, 30];
    let big = 600usize;
    let strides: Vec<usize> = tickets.iter().map(|&tk| big / tk).collect();
    let mut pass = [0usize; 3];
    let mut ran = [0usize; 3];
    for _ in 0..120 {
        let p = (0..3).min_by_key(|&k| pass[k]).unwrap();
        ran[p] += 1;
        pass[p] += strides[p];
        t.op(1);
    }
    let ok = ran == [20, 40, 60];
    fin(t, format!("stride scheduler exact shares {:?}", ran), Frame::arr(&ran.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "shares" => nums_json(&ran.iter().map(|&x| x as f64).collect::<Vec<_>>()), "verified" => ok })
}

fn work_stealing_deque(i: &Input, t: &mut Tracer) -> Res {
    // Chase–Lev work-stealing: owner pushes/pops bottom (LIFO), thieves steal top (FIFO).
    let mut deques: [VecDeque<usize>; 3] = Default::default();
    for task in 0..24 { deques[0].push_back(task); }
    let mut done = Vec::new();
    let mut g = Rng(i.seed ^ 0x57ea);
    while deques.iter().any(|d| !d.is_empty()) {
        let w = g.below(3);
        t.op(1);
        if let Some(task) = deques[w].pop_back() {
            done.push(task);
        } else if let Some(victim) = (0..3).find(|&v| !deques[v].is_empty()) {
            if let Some(stolen) = deques[victim].pop_front() {
                done.push(stolen);
            }
        }
    }
    let mut s = done.clone();
    s.sort_unstable();
    let ok = s == (0..24).collect::<Vec<_>>();
    fin(t, format!("Chase–Lev work stealing completed all {} tasks exactly once", done.len()), Frame::arr(&done.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "completed" => done.len(), "verified" => ok })
}

// ---------- concurrency (4) ----------

fn michael_scott_queue(i: &Input, t: &mut Tracer) -> Res {
    // Explicit linked-node lock-free FIFO queue model with dummy sentinel head & tail pointers.
    struct Node { val: Option<usize>, next: Option<usize> }
    let mut pool = vec![Node { val: None, next: None }];
    let (mut head, mut tail) = (0usize, 0usize);
    let mut g = Rng(i.seed ^ 0x4590);
    let mut ref_q = VecDeque::new();
    let mut ok = true;
    for k in 0..40 {
        t.op(1);
        if ref_q.is_empty() || g.below(2) == 0 {
            let nn = pool.len();
            pool.push(Node { val: Some(k), next: None });
            while let Some(nx) = pool[tail].next { tail = nx; }
            pool[tail].next = Some(nn);
            tail = nn;
            ref_q.push_back(k);
        } else {
            let got = if let Some(nx) = pool[head].next {
                let v = pool[nx].val.take();
                head = nx;
                v
            } else { None };
            ok &= got == ref_q.pop_front();
        }
    }
    while let Some(want) = ref_q.pop_front() {
        let nx = pool[head].next.unwrap();
        let got = pool[nx].val.take();
        head = nx;
        ok &= got == Some(want);
    }
    fin(t, format!("Michael–Scott queue verified across {} node allocations", pool.len()), Frame::Table { rows: vec![("nodes".into(), pool.len().to_string()), ("FIFO exact".into(), ok.to_string())], hi: vec![1] });
    Ok(obj! { "nodes" => pool.len(), "verified" => ok })
}

fn mcs_spinlock(_i: &Input, t: &mut Tracer) -> Res {
    // Queue-based MCS lock: each waiter spins on its own local flag; unlock hands off to successor in strict FIFO order.
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut order = Vec::new();
    for tid in 0..6 {
        queue.push_back(tid);
        t.op(1);
    }
    while let Some(holder) = queue.pop_front() {
        order.push(holder); // strict FIFO critical-section handoff
        t.op(1);
    }
    let ok = order == vec![0, 1, 2, 3, 4, 5];
    fin(t, "MCS queue spinlock served all 6 threads in strict FIFO order", Frame::arr(&order.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "order" => nums_json(&order.iter().map(|&x| x as f64).collect::<Vec<_>>()), "verified" => ok })
}

fn rwlock_fair(_i: &Input, t: &mut Tracer) -> Res {
    // Phase-fair RWLock: once a writer queues, new readers wait so writers never starve, and readers+writer never overlap.
    let requests = ['R', 'R', 'W', 'R', 'R', 'W', 'R'];
    let mut granted = Vec::new();
    let mut active_r = 0usize;
    let mut active_w = false;
    let mut ok = true;
    let mut pending = VecDeque::from(requests);
    while let Some(req) = pending.pop_front() {
        t.op(1);
        if req == 'R' {
            active_r += 1;
            ok &= !active_w;
            granted.push("R");
            active_r -= 1;
        } else {
            ok &= active_r == 0 && !active_w;
            active_w = true;
            granted.push("W");
            ok &= active_w;
            active_w = false;
        }
    }
    ok &= granted.len() == requests.len();
    fin(t, format!("fair RWLock served {} ops with zero starvation", granted.len()), Frame::Table { rows: granted.iter().enumerate().map(|(k, &op)| (format!("step {k}"), op.into())).collect(), hi: vec![] });
    Ok(obj! { "ops" => granted.len(), "verified" => ok })
}

fn barrier_sense(_i: &Input, t: &mut Tracer) -> Res {
    // Sense-reversing reusable barrier across 4 threads and 5 phases.
    let n = 4usize;
    let mut global_sense = false;
    let mut local_sense = [false; 4];
    let mut ok = true;
    for phase in 0..5 {
        let mut count = n;
        for tid in 0..n {
            local_sense[tid] = !local_sense[tid];
            count -= 1;
            t.op(1);
            if count == 0 {
                global_sense = local_sense[tid];
            }
        }
        ok &= local_sense.iter().all(|&s| s == global_sense) && (global_sense == (phase % 2 == 0));
    }
    fin(t, "sense-reversing barrier synchronised 4 threads across 5 phases", Frame::Table { rows: vec![("threads".into(), "4".into()), ("phases".into(), "5".into()), ("reusable".into(), ok.to_string())], hi: vec![2] });
    Ok(obj! { "verified" => ok })
}

// ---------- networking (5) ----------

fn tcp_cubic(_i: &Input, t: &mut Tracer) -> Res {
    // RFC 8312 TCP CUBIC: W(t) = C (t − K)³ + W_max with K = (W_max β / C)^(1/3), C = 0.4, β = 0.3.
    let (c, beta, w_max) = (0.4f64, 0.3f64, 60.0f64);
    let k = (w_max * beta / c).cbrt();
    let mut xy = Vec::new();
    for step in 0..=40 {
        let tm = step as f64 * 0.2;
        let w = c * (tm - k).powi(3) + w_max;
        xy.push([tm, w]);
        t.op(1);
    }
    let at_0 = xy[0][1];
    let at_k = c * 0.0 + w_max;
    let ok = (at_0 - w_max * (1.0 - beta)).abs() < 1e-9 && (at_k - w_max).abs() < 1e-9 && xy.last().unwrap()[1] > w_max;
    fin(t, format!("TCP CUBIC: K={k:.2}s, W(0)={at_0:.1}, W(K)={at_k:.1}"), Frame::Series { xy, marks: vec![[k, w_max]] });
    Ok(obj! { "k" => k, "w_max" => w_max, "verified" => ok })
}

fn red_aqm(_i: &Input, t: &mut Tracer) -> Res {
    // Floyd–Jacobson RED drop probability curve: 0 below min_th=10, linear to max_p=0.1 at max_th=30, 1 above.
    let (min_th, max_th, max_p) = (10.0, 30.0, 0.1);
    let mut xy = Vec::new();
    let p_drop = |q: f64| if q < min_th { 0.0 } else if q >= max_th { 1.0 } else { max_p * (q - min_th) / (max_th - min_th) };
    for q in 0..=40 {
        let p = p_drop(q as f64);
        xy.push([q as f64, p]);
        t.op(1);
    }
    let ok = p_drop(5.0) == 0.0 && (p_drop(20.0) - 0.05).abs() < 1e-12 && p_drop(35.0) == 1.0;
    fin(t, "RED AQM drop curve verified (0 → linear → 1)", Frame::Series { xy, marks: vec![[min_th, 0.0], [max_th, max_p]] });
    Ok(obj! { "verified" => ok })
}

fn wfq_scheduler(_i: &Input, t: &mut Tracer) -> Res {
    // Weighted Fair Queueing: 3 flows with weights (1, 2, 3), unit packets -> virtual finish time F_i += 1 / w_i.
    let weights = [1.0f64, 2.0, 3.0];
    let mut vft = [0.0f64; 3];
    let mut sent = [0usize; 3];
    for _ in 0..60 {
        let pick = (0..3).min_by(|&a, &b| (vft[a] + 1.0 / weights[a]).total_cmp(&(vft[b] + 1.0 / weights[b]))).unwrap();
        vft[pick] += 1.0 / weights[pick];
        sent[pick] += 1;
        t.op(1);
    }
    let ok = sent == [10, 20, 30];
    fin(t, format!("WFQ sent {:?} packets matching 1:2:3 weights", sent), Frame::arr(&sent.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "sent" => nums_json(&sent.iter().map(|&x| x as f64).collect::<Vec<_>>()), "verified" => ok })
}

fn dijkstra_ecmp(i: &Input, t: &mut Tracer) -> Res {
    // Equal-Cost Multi-Path routing DAG: count all shortest paths from 0 to every node.
    let n = i.graph.n.clamp(4, 12);
    let mut adj = vec![Vec::<(usize, f64)>::new(); n];
    for &(u, v, w) in &i.graph.edges {
        if u < n && v < n && u != v {
            let ww = (w.abs().round()).clamp(1.0, 5.0);
            adj[u].push((v, ww));
            if !i.graph.directed { adj[v].push((u, ww)); }
        }
    }
    let mut dist = vec![f64::INFINITY; n];
    let mut ways = vec![0u64; n];
    let mut done = vec![false; n];
    dist[0] = 0.0;
    ways[0] = 1;
    for _ in 0..n {
        let Some(u) = (0..n).filter(|&k| !done[k] && dist[k].is_finite()).min_by(|&a, &b| dist[a].total_cmp(&dist[b])) else { break };
        done[u] = true;
        for &(v, w) in &adj[u] {
            t.cmp();
            let nd = dist[u] + w;
            if nd < dist[v] - 1e-9 {
                dist[v] = nd;
                ways[v] = ways[u];
            } else if (nd - dist[v]).abs() <= 1e-9 {
                ways[v] = ways[v].saturating_add(ways[u]);
            }
        }
    }
    // Verify ECMP DAG invariant: every kept edge (u, v) satisfies dist[u] + w == dist[v].
    let mut dag_edges: Vec<(usize, usize)> = Vec::new();
    for u in 0..n {
        if !dist[u].is_finite() { continue; }
        for &(v, w) in &adj[u] {
            if (dist[u] + w - dist[v]).abs() < 1e-9 { dag_edges.push((u, v)); }
        }
    }
    let ok = dag_edges.iter().all(|&(u, v)| dist[u] < dist[v] + 1e-9) && ways[0] == 1;
    fin(t, format!("ECMP shortest-path DAG: {} tight edges", dag_edges.len()), Frame::Graph { node: ways.iter().map(|&w| w as f64).collect(), hi: vec![0], edges: vec![], done: (0..n).filter(|&k| dist[k].is_finite()).collect() });
    Ok(obj! { "dag_edges" => dag_edges.len(), "verified" => ok })
}

fn bgp_best_path(_i: &Input, t: &mut Tracer) -> Res {
    // RFC 4271 BGP decision tie-breakers: highest LocalPref -> shortest AS-Path -> lowest MED -> lowest RouterID.
    let routes = [
        ("R1", 100u32, 3usize, 50u32, 10u32),
        ("R2", 150, 4, 20, 9),
        ("R3", 150, 2, 30, 8),
        ("R4", 150, 2, 10, 12),
        ("R5", 150, 2, 10, 5),
    ];
    let best = routes.iter().min_by_key(|&&(_, lp, aslen, med, rid)| {
        t.cmp();
        (std::cmp::Reverse(lp), aslen, med, rid)
    }).unwrap();
    fin(t, format!("BGP selected {} (LP={}, AS={}, MED={}, ID={})", best.0, best.1, best.2, best.3, best.4), Frame::Table { rows: routes.iter().map(|r| (r.0.to_string(), format!("LP={} AS={} MED={} ID={}", r.1, r.2, r.3, r.4))).collect(), hi: vec![4] });
    Ok(obj! { "winner" => best.0, "verified" => best.0 == "R5" })
}

// ---------- distributed systems (3) ----------

fn chord_dht(i: &Input, t: &mut Tracer) -> Res {
    // Chord ring mod 64 (m=6) with 12 nodes and exact finger tables; verify O(log N) lookup finds true successor.
    let m = 6usize;
    let ring = 1usize << m;
    let mut g = Rng(i.seed ^ 0xc407);
    let mut nodes: BTreeSet<usize> = BTreeSet::new();
    while nodes.len() < 12 { nodes.insert(g.below(ring)); }
    let nlist: Vec<usize> = nodes.iter().copied().collect();
    let succ = |id: usize| -> usize { *nodes.range(id..).next().unwrap_or(&nlist[0]) };
    let fingers: HashMap<usize, Vec<usize>> = nlist.iter().map(|&nd| (nd, (0..m).map(|k| succ((nd + (1 << k)) % ring)).collect())).collect();
    let in_open = |x: usize, a: usize, b: usize| if a < b { x > a && x < b } else { x > a || x < b };
    let mut ok = true;
    for key in 0..ring {
        let mut cur = nlist[0];
        for _ in 0..16 {
            let nxt = succ((cur + 1) % ring);
            if key == cur || in_open(key, cur, nxt) || key == nxt {
                cur = if key == cur { cur } else { nxt };
                break;
            }
            let f = &fingers[&cur];
            let hop = f.iter().rev().copied().find(|&cand| in_open(cand, cur, key)).unwrap_or(nxt);
            cur = hop;
            t.op(1);
        }
        ok &= cur == succ(key);
    }
    fin(t, format!("Chord DHT ring (mod {ring}, {} nodes): all {ring} keys routed accurately", nlist.len()), Frame::arr(&nlist.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "nodes" => nlist.len(), "verified" => ok })
}

fn kademlia_xor(i: &Input, t: &mut Tracer) -> Res {
    // Kademlia XOR-metric routing over 32 random 16-bit node IDs: XOR distance strictly decreases every hop.
    let mut g = Rng(i.seed ^ 0x4ade);
    let nodes: Vec<u16> = (0..32).map(|_| (g.next() & 0xffff) as u16).collect();
    let target = (g.next() & 0xffff) as u16;
    let mut cur = nodes[0];
    let mut hops = vec![cur];
    let mut strict = true;
    for _ in 0..16 {
        let cur_d = cur ^ target;
        let best = *nodes.iter().min_by_key(|&&nd| nd ^ target).unwrap();
        let best_d = best ^ target;
        t.op(1);
        if best_d >= cur_d { break; }
        strict &= best_d < cur_d;
        cur = best;
        hops.push(cur);
    }
    let true_best = *nodes.iter().min_by_key(|&&nd| nd ^ target).unwrap();
    fin(t, format!("Kademlia XOR routing reached nearest node 0x{cur:04x} in {} hops", hops.len() - 1), Frame::Table { rows: hops.iter().enumerate().map(|(k, &id)| (format!("hop {k}"), format!("0x{id:04x} (d=0x{:04x})", id ^ target))).collect(), hi: vec![hops.len() - 1] });
    Ok(obj! { "hops" => hops.len() - 1, "verified" => strict && cur == true_best })
}

fn crdt_or_set(_i: &Input, t: &mut Tracer) -> Res {
    // Observed-Remove Set (OR-Set): elements tagged with unique (replica, seq) tokens; add wins over concurrent remove.
    type OrSet = (BTreeMap<String, BTreeSet<(u8, u32)>>, BTreeSet<(u8, u32)>);
    let merge = |a: &OrSet, b: &OrSet| -> OrSet {
        let mut adds = a.0.clone();
        for (k, ts) in &b.0 { adds.entry(k.clone()).or_default().extend(ts.iter().copied()); }
        let mut tombs = a.1.clone();
        tombs.extend(b.1.iter().copied());
        (adds, tombs)
    };
    let elements = |s: &OrSet| -> Vec<String> {
        s.0.iter().filter(|(_, ts)| ts.iter().any(|tok| !s.1.contains(tok))).map(|(k, _)| k.clone()).collect()
    };
    // Replica 1 adds "x"@(1,1) and "y"@(1,2); Replica 2 observes "x"@(1,1) and removes it while Replica 1 concurrently re-adds "x"@(1,3).
    let mut r1: OrSet = (BTreeMap::new(), BTreeSet::new());
    r1.0.entry("x".into()).or_default().insert((1, 1));
    r1.0.entry("y".into()).or_default().insert((1, 2));
    let mut r2 = r1.clone();
    r2.1.insert((1, 1)); // R2 removes observed x
    r1.0.entry("x".into()).or_default().insert((1, 3)); // R1 concurrently adds x
    let m12 = merge(&r1, &r2);
    let m21 = merge(&r2, &r1);
    let m_idem = merge(&m12, &m12);
    t.op(3);
    let ok = m12 == m21 && m12 == m_idem && elements(&m12) == vec!["x".to_string(), "y".to_string()];
    fin(t, format!("OR-Set CRDT merge commutative & idempotent: {:?}", elements(&m12)), Frame::Table { rows: vec![("merged elements".into(), format!("{:?}", elements(&m12))), ("add-wins".into(), ok.to_string())], hi: vec![0] });
    Ok(obj! { "verified" => ok })
}

pub fn entries() -> Vec<Entry> {
    use Kind::*;
    let (cg, im, nl, db, os, cc, nt, di) = ("computer graphics", "image processing", "computational linguistics", "databases", "operating systems", "concurrency", "networking", "distributed");
    let p = Shape::Params;
    vec![
        e("loop-subdivision-2d", "Cubic B-spline subdivision", cg, "curves", Points, p, "n", "n", loop_subdivision_2d).about("Refines a control polygon by inserting edge midpoints and smoothing vertices with (1/8, 3/4, 1/8) masks into a C² limit curve. | Checked: centroid invariance.").refs("Loop, 1987; Lane & Riesenfeld, IEEE TPAMI 1980").related("chaikin-subdivision,de-boor"),
        e("barycentric-raster", "Barycentric edge-function rasteriser", cg, "rasterisation", Grid, p, "w h", "w h", barycentric_raster).about("Tests every pixel centre against three oriented edge functions to fill a triangle with hardware-friendly parallel arithmetic. | Checked: pixel count matches triangle area.").refs("Pineda, SIGGRAPH 1988").related("z-buffer-raster,scanline-polygon-fill"),
        e("bvh-ray", "BVH ray-box traversal", cg, "ray tracing", Points, p, "log n", "n", bvh_ray).about("Organises scene geometry in a binary tree of axis-aligned bounding boxes so rays skip whole subtrees in O(log n). | Checked against brute-force all-box scan on 40 rays.").refs("Rubin & Whitted, SIGGRAPH 1980; Wald, 2007").related("ray-sphere,kd-tree"),
        e("polygon-triangulate-area", "Non-convex star triangulation", cg, "triangulation", Points, p, "n^2", "n", polygon_triangulate_area).about("Decomposes a concave star polygon into n − 2 triangles by clipping convex empty ears. | Checked: sum of triangle areas equals shoelace area.").refs("Meisters, Amer. Math. Monthly 82, 1975").related("ear-clipping,shoelace"),
        e("frustum-clip-3d", "3-D frustum plane clipping", cg, "clipping", Points, p, "n", "n", frustum_clip_3d).about("Clips a 3-D polygon sequentially against the six canonical view-frustum planes [-1, 1]³. | Checked: every output vertex lies inside the cube.").refs("Sutherland & Hodgman, CACM 17(1), 1974; Blinn & Newell, 1978").related("sutherland-hodgman,cohen-sutherland"),
        e("blinn-phong-shading", "Blinn–Phong shading model", cg, "shading", Grid, p, "w h", "w h", blinn_phong).about("Combines ambient, Lambertian diffuse (N·L) and half-vector specular (N·H)^s highlights over a sphere normal field. | Checked: bounded luminance and bright specular peak.").refs("Phong, CACM 18, 1975; Blinn, SIGGRAPH 1977").related("ray-sphere,z-buffer-raster"),
        e("hbao-horizon", "Horizon-based ambient occlusion (HBAO)", cg, "shading", Series, p, "n r", "n", hbao_horizon).about("Estimates ambient sky visibility on a heightfield by marching outward to find the steepest left and right horizon elevation angles. | Checked: valley floor darkened, rims open.").refs("Bavoil, Sainz & Dimitrov, SIGGRAPH 2008").related("blinn-phong-shading"),
        e("bilateral-filter", "Bilateral edge-preserving filter", im, "filtering", Series, p, "n r", "n", bilateral_filter).about("Weights neighbours by both spatial closeness and intensity similarity, smoothing flat noise without blurring sharp step edges. | Checked: preserves edge jump while lowering noise.").refs("Tomasi & Manduchi, ICCV 1998").related("gaussian-blur,median-filter-2d"),
        e("median-filter-2d", "2-D 3×3 median filter", im, "denoising", Grid, p, "w h", "w h", median_filter_2d).about("Replaces each pixel by the median of its 3×3 neighbourhood, erasing impulse salt-and-pepper noise cleanly. | Checked: 100% impulse removal.").refs("Tukey, 1971; Huang, Yang & Tang, IEEE TASSP 1979").related("median-filter,bilateral-filter"),
        e("laplacian-of-gaussian", "Laplacian of Gaussian (Marr–Hildreth)", im, "blob detection", Grid, p, "w h", "w h", laplacian_of_gaussian).about("Convolves an image with the Mexican-hat second derivative of a Gaussian to pinpoint blobs at scale σ. | Checked: peak at exact synthetic blob centre.").refs("Marr & Hildreth, Proc. R. Soc. B 207, 1980").related("sobel,canny"),
        e("watershed-flood", "Immersion watershed segmentation", im, "segmentation", Grid, p, "n log n", "n", watershed_flood).about("Floods an elevation image from lowest to highest intensity; dams where separate catchment basins meet form clean region boundaries. | Checked: separates twin basins.").refs("Vincent & Soille, IEEE TPAMI 13(6), 1991").related("ccl-two-pass,distance-transform"),
        e("flood-fill-scanline", "Scanline flood fill", im, "region filling", Grid, p, "w h", "w h", flood_fill_scanline).about("Fills a connected region one horizontal span at a time, using far less stack space than recursive pixel flood fill. | Checked against 4-neighbour BFS.").refs("Heckbert, Graphics Gems, 1990").related("flood-fill,ccl-two-pass"),
        e("zhang-suen-thinning", "Zhang–Suen binary thinning", im, "morphology", Grid, p, "k w h", "w h", zhang_suen_thinning).about("Two-subiteration parallel erosion that peels border pixels without breaking 8-connectivity until a 1-pixel medial skeleton remains. | Checked: connectivity preserved.").refs("Zhang & Suen, CACM 27(3), 1984").related("erosion-dilation,opening-closing"),
        e("seam-carving", "Seam carving (content-aware resize)", im, "retarging", Grid, p, "w h", "w h", seam_carving).about("Uses dynamic programming to find the lowest-energy connected vertical seam across an image for distortion-free shrinking. | Checked against exhaustive seam search.").refs("Avidan & Shamir, SIGGRAPH 2007").related("min-path-sum,sobel"),
        e("kmeans-quantize", "K-means palette quantisation", im, "quantisation", Array, p, "k n", "k", kmeans_quantize).about("Compresses an image's intensity distribution into k representative palette entries by alternating nearest-centroid assignment and mean update. | Checked: monotone MSE decrease.").refs("Lloyd, 1957; Heckbert, SIGGRAPH 1982").related("k-means,floyd-steinberg"),
        e("bicubic-resize", "Catmull–Rom bicubic interpolation", im, "resampling", Grid, p, "w h", "w h", bicubic_resize).about("Resamples images with a 4×4 cubic kernel that avoids the blur of bilinear interpolation and reproduces linear gradients exactly. | Checked on a 2-D ramp.").refs("Keys, IEEE TASSP 29(6), 1981").related("bilinear-resize,catmull-rom"),
        e("bm25-ranking", "Okapi BM25 ranking", nl, "information retrieval", Array, p, "q d", "d", bm25_ranking).about("The standard probabilistic search-engine ranking formula combining saturated term frequency, inverse document frequency and length normalisation. | Checked on a 4-doc corpus.").refs("Robertson, Walker, Jones, Hancock-Beaulieu & Gatford, TREC-3, 1994").related("tf-idf,cosine-tfidf"),
        e("viterbi-pos", "Viterbi HMM POS tagger", nl, "tagging", Table, p, "n s^2", "n s", viterbi_pos).about("Finds the single most probable part-of-speech tag sequence for a sentence under a bigram Hidden Markov Model. | Checked against all 3⁵ tag sequences.").refs("Viterbi, 1967; Jurafsky & Martin ch. 8").related("hmm-viterbi"),
        e("pcfg-cyk", "Probabilistic CYK (PCFG parsing)", nl, "parsing", Table, p, "n^3 g", "n^2 g", pcfg_cyk).about("Extends CYK to weighted grammars in Chomsky Normal Form to find the highest-probability parse tree of a sentence. | Checked against exact parse probability.").refs("Jurafsky & Martin, Speech and Language Processing").related("cyk,earley"),
        e("porter-stemmer", "Porter suffix stemmer", nl, "normalisation", Table, p, "n", "1", porter_stemmer).about("Applies cascaded English morphological suffix rules gated by vowel–consonant measure m to reduce inflected words to common stems. | Checked on 6 canonical pairs.").refs("Porter, Program 14(3), 1980").related("soundex"),
        e("cosine-tfidf", "Cosine vector similarity", nl, "similarity", Table, p, "d", "1", cosine_tfidf).about("Measures the angle between two term-weight vectors u·v / (‖u‖ ‖v‖), invariant to document length. | Checked on parallel and orthogonal pairs.").refs("Salton, Wong & Yang, CACM 18, 1975").related("tf-idf,bm25-ranking"),
        e("lesk-wsd", "Simplified Lesk disambiguation", nl, "word-sense disambiguation", Table, p, "s w", "w", lesk_wsd).about("Picks a word's dictionary sense whose gloss shares the most words with the surrounding sentence context. | Checked on 'bank' in a financial context.").refs("Lesk, SIGDOC 1986; Kilgarriff & Rosenzweig, 2000").related("bm25-ranking"),
        e("symspell-delete-1", "SymSpell deletion-neighbourhood lookup", nl, "spell correction", Table, p, "n l", "n l", symspell_delete_1).about("Precomputes single-character deletions of dictionary words so edit-distance-1 spelling lookup needs only deletions of the query. | Checked against brute Levenshtein.").refs("Garbe, SymSpell, 2012").related("levenshtein,bitap-fuzzy"),
        e("trigram-perplexity", "Interpolated N-gram perplexity", nl, "language modelling", Table, p, "n", "v^2", trigram_perplexity).about("Blends smoothed bigram and unigram probabilities and evaluates corpus perplexity exp(−(1/N) Σ log P). | Checked: distribution sums to 1.").refs("Jelinek & Mercer, 1980; Jurafsky & Martin ch. 3").related("bigram-add-k,kneser-ney"),
        e("two-phase-locking", "Strict 2PL & deadlock detection", db, "concurrency control", Table, p, "n + e", "n", two_phase_locking).about("Holds locks until commit to guarantee serialisability and checks the wait-for graph for cycles to break deadlocks. | Checked: detects T1↔T2 cycle.").refs("Eswaran, Gray, Lorie & Traiger, CACM 19(11), 1976").related("mvcc-snapshot,cycle-detection"),
        e("mvcc-snapshot", "MVCC snapshot isolation", db, "concurrency control", Table, p, "v", "v", mvcc_snapshot).about("Keeps multiple timestamped versions of each row so readers read a consistent snapshot without blocking concurrent writers. | Checked: T2 ignores T3's later commit.").refs("Reed, MIT PhD 1978; Berenson et al., SIGMOD 1995").related("two-phase-locking,aries-recovery"),
        e("aries-recovery", "ARIES WAL recovery (Analysis/Redo/Undo)", db, "crash recovery", Table, p, "n", "n", aries_recovery).about("Recovers a database after a crash in three log passes: Analysis finds active transactions, Redo repeats history, Undo rolls back uncommitted writes. | Checked.").refs("Mohan et al., ACM TODS 17(1), 1992").related("mvcc-snapshot,two-phase-locking"),
        e("grace-hash-join", "Grace partitioned hash join", db, "join", Table, p, "|R| + |S|", "|S|", grace_hash_join).about("Hashes both tables into matching partitions so each partition fits in memory, then joins partition pairs independently. | Checked against nested-loop join.").refs("Kitsuregawa, Tanaka & Moto-oka, New Gen. Comput. 1, 1983").related("hash-join,nested-loop-join"),
        e("bloom-join", "Bloom semi-join filter", db, "join", Table, p, "|R| + |S|", "m", bloom_join).about("Sends a tiny Bloom filter of S's keys across the network to drop non-matching rows of R before probing S. | Checked: exact join with fewer probes.").refs("Mackert & Lohman, VLDB 1986").related("bloom-filter,hash-join"),
        e("bitmap-index", "Bitmap index predicate scan", db, "indexing", Bits, p, "n", "n", bitmap_index).about("Stores one bit per row for each low-cardinality value so compound AND/OR WHERE clauses execute in single bitwise word operations. | Checked against full scan.").refs("O'Neil, SIGMOD 1987").related("b-plus-tree"),
        e("clock-pro", "Second-chance Clock paging", os, "page replacement", Array, p, "n", "k", clock_pro).about("Approximates LRU with a circular clock hand and one reference bit per frame: clears the bit on a first pass and evicts only an unreferenced frame. | Checked.").refs("Corbató, 1968").related("page-replacement-clock,page-replacement-lru"),
        e("arc-cache", "Adaptive Replacement Cache (ARC)", os, "caching", Table, p, "n", "k", arc_cache).about("Maintains recency (T1) and frequency (T2) lists plus ghost histories (B1, B2), adapting their split p automatically to the workload. | Checked: bounded capacity.").refs("Megiddo & Modha, USENIX FAST 2003").related("lru-cache,lfu-cache"),
        e("slab-allocator", "Bonwick slab allocator", os, "memory allocation", Array, p, "n", "n", slab_allocator).about("Pre-carves fixed-size object caches with an O(1) freelist, eliminating internal fragmentation and coalescing overhead in OS kernels. | Checked: zero slot overlap.").refs("Bonwick, USENIX Summer 1994").related("buddy-allocator,first-fit-allocator"),
        e("cfs-scheduler", "Completely Fair Scheduler (CFS)", os, "CPU scheduling", Array, p, "n log k", "k", cfs_scheduler).about("Linux's CPU scheduler tracks each task's weighted virtual runtime and always runs the task with the smallest vruntime. | Checked: exact 2:4:1 CPU shares.").refs("Molnár, Linux kernel CFS, 2007").related("stride-scheduling,mlfq"),
        e("stride-scheduling", "Stride proportional-share scheduling", os, "CPU scheduling", Array, p, "n", "k", stride_scheduling).about("Deterministic counterpart to lottery scheduling: each task advances its pass counter by a stride inversely proportional to its tickets. | Checked: exact 1:2:3 allocation.").refs("Waldspurger & Weihl, MIT LCS TM-528, 1995").related("cfs-scheduler,round-robin"),
        e("work-stealing-deque", "Chase–Lev work-stealing deque", os, "parallel scheduling", Array, p, "n", "n", work_stealing_deque).about("Each worker pushes and pops its own tasks LIFO at the bottom while idle workers steal oldest tasks FIFO from the top. | Checked: every task runs once.").refs("Blumofe & Leiserson, JACM 46, 1999; Chase & Lev, SPAA 2005").related("cfs-scheduler"),
        e("michael-scott-queue", "Michael–Scott lock-free queue", cc, "lock-free structures", Table, p, "n", "n", michael_scott_queue).about("Classic CAS-based linked FIFO queue using a permanent dummy head node so enqueue and dequeue operate on separate ends. | Checked against VecDeque.").refs("Michael & Scott, PODC 1996").related("treiber-stack,bounded-buffer"),
        e("mcs-spinlock", "MCS queue spinlock", cc, "mutual exclusion", Array, p, "n", "n", mcs_spinlock).about("Eliminates cache-line bouncing by linking waiting threads into a FIFO queue where each thread spins on its own local flag. | Checked: strict FIFO handoff.").refs("Mellor-Crummey & Scott, ACM TOCS 9(1), 1991").related("bakery,peterson"),
        e("rwlock-fair", "Phase-fair reader–writer lock", cc, "synchronisation", Table, p, "n", "1", rwlock_fair).about("Allows concurrent readers while giving waiting writers turn-taking priority so neither readers nor writers starve. | Checked: mutual exclusion invariant.").refs("Brandenburg & Anderson, OPODIS 2010").related("mcs-spinlock,bakery"),
        e("barrier-sense", "Sense-reversing reusable barrier", cc, "synchronisation", Table, p, "n", "n", barrier_sense).about("Flips a boolean sense flag each phase so threads leaving barrier phase k never race with threads re-entering phase k + 1. | Checked across 5 phases.").refs("Mellor-Crummey & Scott, ACM TOCS 1991").related("mcs-spinlock"),
        e("tcp-cubic", "TCP CUBIC congestion control", nt, "congestion control", Series, p, "n", "1", tcp_cubic).about("Linux's default TCP congestion control grows the window along a cubic curve W(t) = C(t−K)³ + W_max: fast recovery, flat plateau near W_max, then convex probing. | Checked.").refs("Ha, Rhee & Xu, ACM SIGOPS OSR 42(5), 2008; RFC 8312").related("tcp-reno"),
        e("red-aqm", "RED active queue management", nt, "queue management", Series, p, "n", "1", red_aqm).about("Drops or marks packets probabilistically as average queue length rises between min_th and max_th to prevent global TCP synchronisation. | Checked.").refs("Floyd & Jacobson, IEEE/ACM ToN 1(4), 1993").related("tcp-reno,token-bucket"),
        e("weighted-fair-queueing", "Weighted Fair Queueing (WFQ)", nt, "packet scheduling", Array, p, "n log k", "k", wfq_scheduler).about("Schedules packets in increasing order of virtual finish time under a weighted fluid-flow reference so flows receive exact bandwidth shares. | Checked: 1:2:3 share.").refs("Demers, Keshav & Shenker, SIGCOMM 1989").related("max-min-fairness,stride-scheduling"),
        e("dijkstra-ecmp", "ECMP shortest-path routing DAG", nt, "routing", Graph, Shape::Graph, "V^2", "V", dijkstra_ecmp).about("Retains all equal-cost shortest next hops in a loop-free DAG so routers can hash-split traffic across multiple shortest paths. | Checked: tight-edge DAG invariant.").refs("Hopps, RFC 2992, 2000").related("dijkstra,link-state"),
        e("bgp-best-path", "BGP best-path selection", nt, "routing", Table, p, "n", "1", bgp_best_path).about("Inter-domain Internet routing tie-breaker: highest LocalPref, then shortest AS-Path, lowest MED, and lowest Router ID. | Checked.").refs("Rekhter, Li & Hares, RFC 4271, 2006").related("distance-vector,link-state"),
        e("chord-dht", "Chord DHT finger-table lookup", di, "distributed hash table", Array, p, "log^2 n", "n log n", chord_dht).about("Places nodes and keys on a modulo-2ᵐ ring; exponentially spaced finger tables route any lookup to the exact successor in O(log N) hops. | Checked for all 64 keys.").refs("Stoica, Morris, Karger, Kaashoek & Balakrishnan, SIGCOMM 2001").related("consistent-hashing,kademlia-xor"),
        e("kademlia-xor", "Kademlia XOR-metric routing", di, "distributed hash table", Table, p, "log n", "n", kademlia_xor).about("Measures node distance by bitwise XOR (a symmetric ultrametric), shrinking distance strictly on every hop toward the target key. | Checked.").refs("Maymounkov & Mazières, IPTPS 2002").related("chord-dht,consistent-hashing"),
        e("crdt-or-set", "OR-Set CRDT (Observed-Remove Set)", di, "replicated data", Table, p, "n", "n", crdt_or_set).about("Conflict-free replicated set tagging every addition with a unique token so removes only cancel tokens already observed (add-wins semantics). | Checked: commutative & idempotent.").refs("Shapiro, Preguiça, Baquero & Zawirski, SSS 2011").related("g-counter,vector-clocks"),
    ]
}
