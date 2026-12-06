//! Computational geometry in the plane.

use super::{e, idx_json, Entry, Frame, Input, Kind, Res, Shape, Tracer};
use modeldive_core::{obj, Json};

type P = [f64; 2];

fn cross(o: P, a: P, b: P) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

fn d2(a: P, b: P) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
}

fn pf(t: &mut Tracer, note: impl FnOnce() -> String, pts: &[P], path: &[usize], segs: &[(usize, usize)], hi: &[usize]) {
    t.lazy(note, || Frame::Points { pts: pts.to_vec(), path: path.to_vec(), segs: segs.to_vec(), hi: hi.to_vec(), label: vec![] });
}

fn pts(i: &Input) -> Vec<P> {
    i.pts.clone()
}

fn hull_out(p: &[P], h: Vec<usize>) -> Res {
    let area = shoelace(&h.iter().map(|&k| p[k]).collect::<Vec<_>>()).abs();
    Ok(obj! { "hull" => idx_json(&h), "size" => h.len(), "area" => area })
}

fn graham(i: &Input, t: &mut Tracer) -> Res {
    let p = pts(i);
    if p.len() < 3 {
        return hull_out(&p, (0..p.len()).collect());
    }
    let s = (0..p.len()).min_by(|&a, &b| (p[a][1], p[a][0]).partial_cmp(&(p[b][1], p[b][0])).unwrap_or(std::cmp::Ordering::Equal)).unwrap();
    let mut o: Vec<usize> = (0..p.len()).filter(|&k| k != s).collect();
    o.sort_by(|&a, &b| {
        t.cmp();
        let c = cross(p[s], p[a], p[b]);
        if c.abs() < 1e-12 {
            d2(p[s], p[a]).partial_cmp(&d2(p[s], p[b])).unwrap_or(std::cmp::Ordering::Equal)
        } else if c > 0.0 {
            std::cmp::Ordering::Less
        } else {
            std::cmp::Ordering::Greater
        }
    });
    let mut h = vec![s];
    for &k in &o {
        while h.len() >= 2 && {
            t.cmp();
            cross(p[h[h.len() - 2]], p[h[h.len() - 1]], p[k]) <= 1e-12
        } {
            h.pop();
        }
        h.push(k);
        pf(t, || format!("add point {k}"), &p, &h, &[], &[k]);
    }
    hull_out(&p, h)
}

fn monotone(i: &Input, t: &mut Tracer) -> Res {
    let p = pts(i);
    let mut o: Vec<usize> = (0..p.len()).collect();
    o.sort_by(|&a, &b| {
        t.cmp();
        p[a].partial_cmp(&p[b]).unwrap_or(std::cmp::Ordering::Equal)
    });
    o.dedup_by(|a, b| p[*a] == p[*b]);
    if o.len() < 3 {
        return hull_out(&p, o);
    }
    let mut h: Vec<usize> = Vec::new();
    for pass in 0..2 {
        let start = h.len();
        let seq: Vec<usize> = if pass == 0 { o.clone() } else { o.iter().rev().copied().collect() };
        for &k in &seq {
            while h.len() >= start + 2 && {
                t.cmp();
                cross(p[h[h.len() - 2]], p[h[h.len() - 1]], p[k]) <= 1e-12
            } {
                h.pop();
            }
            h.push(k);
            pf(t, || format!("{} chain: add {k}", if pass == 0 { "lower" } else { "upper" }), &p, &h, &[], &[k]);
        }
        h.pop();
    }
    hull_out(&p, h)
}

fn jarvis(i: &Input, t: &mut Tracer) -> Res {
    let p = pts(i);
    let n = p.len();
    if n < 3 {
        return hull_out(&p, (0..n).collect());
    }
    let start = (0..n).min_by(|&a, &b| p[a].partial_cmp(&p[b]).unwrap_or(std::cmp::Ordering::Equal)).unwrap();
    let mut h = Vec::new();
    let mut cur = start;
    loop {
        h.push(cur);
        let mut nx = (cur + 1) % n;
        for k in 0..n {
            t.cmp();
            let c = cross(p[cur], p[nx], p[k]);
            if c < -1e-12 || (c.abs() <= 1e-12 && d2(p[cur], p[k]) > d2(p[cur], p[nx])) {
                nx = k;
            }
        }
        pf(t, || format!("wrap to {nx}"), &p, &h, &[(cur, nx)], &[nx]);
        cur = nx;
        if cur == start || h.len() > n {
            break;
        }
    }
    hull_out(&p, h)
}

fn quickhull(i: &Input, t: &mut Tracer) -> Res {
    let p = pts(i);
    let n = p.len();
    if n < 3 {
        return hull_out(&p, (0..n).collect());
    }
    let a = (0..n).min_by(|&x, &y| p[x].partial_cmp(&p[y]).unwrap_or(std::cmp::Ordering::Equal)).unwrap();
    let b = (0..n).max_by(|&x, &y| p[x].partial_cmp(&p[y]).unwrap_or(std::cmp::Ordering::Equal)).unwrap();
    fn rec(p: &[P], a: usize, b: usize, set: &[usize], out: &mut Vec<usize>, t: &mut Tracer) {
        // Points strictly left of a→b.
        let left: Vec<usize> = set.iter().copied().filter(|&k| {
            t.cmp();
            cross(p[a], p[b], p[k]) > 1e-12
        }).collect();
        if left.is_empty() {
            out.push(b);
            return;
        }
        let far = *left.iter().max_by(|&&x, &&y| cross(p[a], p[b], p[x]).partial_cmp(&cross(p[a], p[b], p[y])).unwrap_or(std::cmp::Ordering::Equal)).unwrap();
        pf(t, || format!("farthest from {a}–{b} is {far}"), p, out, &[(a, b), (a, far), (far, b)], &[far]);
        rec(p, a, far, &left, out, t);
        rec(p, far, b, &left, out, t);
    }
    let all: Vec<usize> = (0..n).collect();
    let mut h = vec![a];
    rec(&p, a, b, &all, &mut h, t);
    rec(&p, b, a, &all, &mut h, t);
    h.pop();
    // The recursion goes clockwise from a over the upper side; make it counter-clockwise.
    h.reverse();
    let last = h.pop().unwrap();
    h.insert(0, last);
    hull_out(&p, h)
}

fn shoelace(poly: &[P]) -> f64 {
    let n = poly.len();
    (0..n).map(|k| poly[k][0] * poly[(k + 1) % n][1] - poly[(k + 1) % n][0] * poly[k][1]).sum::<f64>() / 2.0
}

/// A simple (star-shaped) polygon from the points: sorted by angle around their centroid.
fn star(i: &Input) -> Vec<P> {
    let p = pts(i);
    let n = p.len().max(1) as f64;
    let c = [p.iter().map(|q| q[0]).sum::<f64>() / n, p.iter().map(|q| q[1]).sum::<f64>() / n];
    let mut s = p.clone();
    s.sort_by(|a, b| (a[1] - c[1]).atan2(a[0] - c[0]).partial_cmp(&(b[1] - c[1]).atan2(b[0] - c[0])).unwrap_or(std::cmp::Ordering::Equal));
    s.dedup();
    s
}

fn area(i: &Input, t: &mut Tracer) -> Res {
    let s = star(i);
    t.op(s.len() as u64);
    pf(t, || "polygon".into(), &s, &(0..s.len()).collect::<Vec<_>>(), &[], &[]);
    Ok(obj! { "area" => shoelace(&s).abs() })
}

fn query(i: &Input) -> P {
    [i.p("x", 50.0), i.p("y", 50.0)]
}

fn ray_cast(i: &Input, t: &mut Tracer) -> Res {
    let s = star(i);
    let q = query(i);
    let mut inside = false;
    let n = s.len();
    for k in 0..n {
        let (a, b) = (s[k], s[(k + 1) % n]);
        t.cmp();
        if (a[1] > q[1]) != (b[1] > q[1]) && q[0] < (b[0] - a[0]) * (q[1] - a[1]) / (b[1] - a[1]) + a[0] {
            inside = !inside;
            let mut all = s.clone();
            all.push(q);
            pf(t, || format!("ray crosses edge {k}"), &all, &(0..n).collect::<Vec<_>>(), &[(k, (k + 1) % n)], &[n]);
        }
    }
    Ok(obj! { "inside" => inside })
}

fn winding(i: &Input, t: &mut Tracer) -> Res {
    let s = star(i);
    let q = query(i);
    let n = s.len();
    let mut w = 0;
    for k in 0..n {
        let (a, b) = (s[k], s[(k + 1) % n]);
        t.cmp();
        if a[1] <= q[1] {
            if b[1] > q[1] && cross(a, b, q) > 0.0 {
                w += 1;
            }
        } else if b[1] <= q[1] && cross(a, b, q) < 0.0 {
            w -= 1;
        }
    }
    let mut all = s.clone();
    all.push(q);
    pf(t, || format!("winding number {w}"), &all, &(0..n).collect::<Vec<_>>(), &[], &[n]);
    Ok(obj! { "inside" => w != 0, "winding" => w })
}

fn ear_clipping(i: &Input, t: &mut Tracer) -> Res {
    let mut s = star(i);
    if shoelace(&s) < 0.0 {
        s.reverse();
    }
    let n = s.len();
    if n < 3 {
        return Err("needs three points".into());
    }
    let mut idx: Vec<usize> = (0..n).collect();
    let mut tris = Vec::new();
    let mut guard = 0;
    while idx.len() > 3 && guard < 10 * n * n {
        guard += 1;
        let m = idx.len();
        let mut cut = None;
        for k in 0..m {
            let (a, b, c) = (idx[(k + m - 1) % m], idx[k], idx[(k + 1) % m]);
            t.cmp();
            if cross(s[a], s[b], s[c]) <= 1e-12 {
                continue;
            }
            let empty = idx.iter().all(|&o| {
                o == a || o == b || o == c || !(cross(s[a], s[b], s[o]) >= 0.0 && cross(s[b], s[c], s[o]) >= 0.0 && cross(s[c], s[a], s[o]) >= 0.0)
            });
            t.op(m as u64);
            if empty {
                cut = Some(k);
                tris.push([a, b, c]);
                break;
            }
        }
        match cut {
            Some(k) => {
                idx.remove(k);
                let segs: Vec<(usize, usize)> = tris.iter().flat_map(|tr| [(tr[0], tr[1]), (tr[1], tr[2]), (tr[2], tr[0])]).collect();
                pf(t, || format!("clip an ear ({} triangles)", tris.len()), &s, &idx, &segs, &[]);
            }
            None => break,
        }
    }
    if idx.len() == 3 {
        tris.push([idx[0], idx[1], idx[2]]);
    }
    let total: f64 = tris.iter().map(|tr| cross(s[tr[0]], s[tr[1]], s[tr[2]]).abs() / 2.0).sum();
    Ok(obj! { "triangles" => tris.len(), "area" => total, "polygon_area" => shoelace(&s).abs() })
}

fn circum(a: P, b: P, c: P) -> Option<(P, f64)> {
    let d = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]));
    if d.abs() < 1e-12 {
        return None;
    }
    let (a2, b2, c2) = (a[0] * a[0] + a[1] * a[1], b[0] * b[0] + b[1] * b[1], c[0] * c[0] + c[1] * c[1]);
    let x = (a2 * (b[1] - c[1]) + b2 * (c[1] - a[1]) + c2 * (a[1] - b[1])) / d;
    let y = (a2 * (c[0] - b[0]) + b2 * (a[0] - c[0]) + c2 * (b[0] - a[0])) / d;
    Some(([x, y], d2([x, y], a)))
}

pub fn bowyer_watson(p: &[P], t: &mut Tracer) -> Vec<[usize; 3]> {
    let n = p.len();
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for q in p {
        for k in 0..2 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    let span = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(1.0) * 2000.0;
    let mid = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0];
    let mut all: Vec<P> = p.to_vec();
    all.push([mid[0] - span, mid[1] - span]);
    all.push([mid[0] + span, mid[1] - span]);
    all.push([mid[0], mid[1] + span]);
    let mut tris: Vec<[usize; 3]> = vec![[n, n + 1, n + 2]];
    for k in 0..n {
        let mut bad = Vec::new();
        for (ti, tr) in tris.iter().enumerate() {
            t.cmp();
            if let Some((c, r2)) = circum(all[tr[0]], all[tr[1]], all[tr[2]]) {
                if d2(c, all[k]) < r2 - 1e-9 {
                    bad.push(ti);
                }
            }
        }
        let mut edges: Vec<(usize, usize)> = Vec::new();
        for &b in &bad {
            let tr = tris[b];
            for (u, v) in [(tr[0], tr[1]), (tr[1], tr[2]), (tr[2], tr[0])] {
                let shared = bad.iter().any(|&o| o != b && { let s = tris[o]; s.contains(&u) && s.contains(&v) });
                if !shared {
                    edges.push((u, v));
                }
            }
        }
        let mut keep: Vec<[usize; 3]> = tris.iter().enumerate().filter(|(ti, _)| !bad.contains(ti)).map(|(_, tr)| *tr).collect();
        for (u, v) in edges {
            keep.push([u, v, k]);
        }
        tris = keep;
        let segs: Vec<(usize, usize)> = tris.iter().filter(|tr| tr.iter().all(|&v| v < n)).flat_map(|tr| [(tr[0], tr[1]), (tr[1], tr[2]), (tr[2], tr[0])]).collect();
        pf(t, || format!("insert point {k}"), p, &[], &segs, &[k]);
    }
    tris.retain(|tr| tr.iter().all(|&v| v < n));
    tris
}

fn delaunay(i: &Input, t: &mut Tracer) -> Res {
    let p = pts(i);
    let tris = bowyer_watson(&p, t);
    Ok(obj! { "triangles" => tris.len(), "list" => Json::Array(tris.iter().map(|tr| idx_json(tr)).collect()) })
}

fn closest_brute(i: &Input, t: &mut Tracer) -> Res {
    let p = pts(i);
    if p.len() < 2 {
        return Err("needs two points".into());
    }
    let mut best = (f64::INFINITY, 0, 0);
    for a in 0..p.len() {
        for b in a + 1..p.len() {
            t.cmp();
            let d = d2(p[a], p[b]);
            if d < best.0 {
                best = (d, a, b);
                pf(t, || format!("best so far {:.3}", d.sqrt()), &p, &[], &[(a, b)], &[a, b]);
            }
        }
    }
    Ok(obj! { "distance" => best.0.sqrt() })
}

fn closest_dc(i: &Input, t: &mut Tracer) -> Res {
    let p = pts(i);
    if p.len() < 2 {
        return Err("needs two points".into());
    }
    let mut o: Vec<usize> = (0..p.len()).collect();
    o.sort_by(|&a, &b| p[a][0].partial_cmp(&p[b][0]).unwrap_or(std::cmp::Ordering::Equal));
    fn rec(p: &[P], o: &[usize], t: &mut Tracer) -> (f64, usize, usize) {
        if o.len() <= 3 {
            let mut best = (f64::INFINITY, o[0], o[0]);
            for a in 0..o.len() {
                for b in a + 1..o.len() {
                    t.cmp();
                    let d = d2(p[o[a]], p[o[b]]);
                    if d < best.0 {
                        best = (d, o[a], o[b]);
                    }
                }
            }
            return best;
        }
        let mid = o.len() / 2;
        let mx = p[o[mid]][0];
        let l = rec(p, &o[..mid], t);
        let r = rec(p, &o[mid..], t);
        let mut best = if l.0 < r.0 { l } else { r };
        let mut strip: Vec<usize> = o.iter().copied().filter(|&k| (p[k][0] - mx).powi(2) < best.0).collect();
        strip.sort_by(|&a, &b| p[a][1].partial_cmp(&p[b][1]).unwrap_or(std::cmp::Ordering::Equal));
        for a in 0..strip.len() {
            for b in a + 1..strip.len() {
                if (p[strip[b]][1] - p[strip[a]][1]).powi(2) >= best.0 {
                    break;
                }
                t.cmp();
                let d = d2(p[strip[a]], p[strip[b]]);
                if d < best.0 {
                    best = (d, strip[a], strip[b]);
                }
            }
        }
        pf(t, || format!("strip at x = {mx:.2}: best {:.3}", best.0.sqrt()), p, &[], &[(best.1, best.2)], &strip);
        best
    }
    let best = rec(&p, &o, t);
    Ok(obj! { "distance" => best.0.sqrt() })
}

fn segments(i: &Input) -> Vec<(P, P)> {
    i.pts.chunks(2).filter(|c| c.len() == 2).map(|c| (c[0], c[1])).collect()
}

fn seg_x(a: (P, P), b: (P, P)) -> bool {
    let d1 = cross(b.0, b.1, a.0);
    let d2 = cross(b.0, b.1, a.1);
    let d3 = cross(a.0, a.1, b.0);
    let d4 = cross(a.0, a.1, b.1);
    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0)) && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0)) {
        return true;
    }
    let on = |p: P, q: P, r: P| r[0] >= p[0].min(q[0]) && r[0] <= p[0].max(q[0]) && r[1] >= p[1].min(q[1]) && r[1] <= p[1].max(q[1]);
    (d1 == 0.0 && on(b.0, b.1, a.0)) || (d2 == 0.0 && on(b.0, b.1, a.1)) || (d3 == 0.0 && on(a.0, a.1, b.0)) || (d4 == 0.0 && on(a.0, a.1, b.1))
}

fn intersections_brute(i: &Input, t: &mut Tracer) -> Res {
    let s = segments(i);
    let mut c = 0;
    let p: Vec<P> = s.iter().flat_map(|x| [x.0, x.1]).collect();
    for a in 0..s.len() {
        for b in a + 1..s.len() {
            t.cmp();
            if seg_x(s[a], s[b]) {
                c += 1;
                pf(t, || format!("segments {a} and {b} cross"), &p, &[], &[(2 * a, 2 * a + 1), (2 * b, 2 * b + 1)], &[]);
            }
        }
    }
    Ok(obj! { "intersections" => c, "any" => c > 0 })
}

fn shamos_hoey(i: &Input, t: &mut Tracer) -> Res {
    // Sweep: is there any intersection? Events by x; the status is kept as a list ordered by y at
    // the sweep line (O(n) insertion here, O(n log n) with a balanced tree).
    let s: Vec<(P, P)> = segments(i).into_iter().map(|(a, b)| if a <= b { (a, b) } else { (b, a) }).collect();
    let p: Vec<P> = s.iter().flat_map(|x| [x.0, x.1]).collect();
    let mut ev: Vec<(f64, u8, usize)> = s.iter().enumerate().flat_map(|(k, x)| [(x.0[0], 0u8, k), (x.1[0], 1u8, k)]).collect();
    ev.sort_by(|a, b| (a.0, a.1).partial_cmp(&(b.0, b.1)).unwrap_or(std::cmp::Ordering::Equal));
    let y_at = |k: usize, x: f64| {
        let (a, b) = s[k];
        if (b[0] - a[0]).abs() < 1e-12 {
            a[1]
        } else {
            a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0])
        }
    };
    let mut st: Vec<usize> = Vec::new();
    for (x, kind, k) in ev {
        t.op(1);
        if kind == 0 {
            let y = y_at(k, x);
            let pos = st.iter().position(|&o| {
                t.cmp();
                y_at(o, x) > y
            }).unwrap_or(st.len());
            st.insert(pos, k);
            for nb in [pos.wrapping_sub(1), pos + 1] {
                if nb < st.len() && seg_x(s[k], s[st[nb]]) {
                    pf(t, || "found a crossing".into(), &p, &[], &[(2 * k, 2 * k + 1), (2 * st[nb], 2 * st[nb] + 1)], &[]);
                    return Ok(obj! { "any" => true });
                }
            }
        } else {
            let pos = st.iter().position(|&o| o == k).unwrap();
            if pos > 0 && pos + 1 < st.len() && seg_x(s[st[pos - 1]], s[st[pos + 1]]) {
                return Ok(obj! { "any" => true });
            }
            st.remove(pos);
        }
        let segs: Vec<(usize, usize)> = st.iter().map(|&o| (2 * o, 2 * o + 1)).collect();
        pf(t, || format!("sweep at x = {x:.2}"), &p, &[], &segs, &[]);
    }
    Ok(obj! { "any" => false })
}

fn calipers(i: &Input, t: &mut Tracer) -> Res {
    let p = pts(i);
    let h: Vec<usize> = monotone(i, &mut Tracer::quiet())?.get("hull").and_then(Json::as_array).unwrap().iter().map(|x| x.as_i64().unwrap() as usize).collect();
    let m = h.len();
    if m < 2 {
        return Ok(obj! { "diameter" => 0.0 });
    }
    if m == 2 {
        return Ok(obj! { "diameter" => d2(p[h[0]], p[h[1]]).sqrt() });
    }
    let mut j = 1;
    let mut best = 0.0f64;
    for k in 0..m {
        let (a, b) = (p[h[k]], p[h[(k + 1) % m]]);
        while {
            t.cmp();
            cross(a, b, p[h[(j + 1) % m]]).abs() > cross(a, b, p[h[j]]).abs()
        } {
            j = (j + 1) % m;
        }
        best = best.max(d2(a, p[h[j]])).max(d2(b, p[h[j]]));
        pf(t, || format!("edge {k}, antipodal {j}"), &p, &h, &[(h[k], h[j])], &[h[j]]);
    }
    Ok(obj! { "diameter" => best.sqrt() })
}

fn welzl(i: &Input, t: &mut Tracer) -> Res {
    let mut p = pts(i);
    if p.is_empty() {
        return Err("needs points".into());
    }
    let mut r = super::Rng(i.seed ^ 0x3e1);
    for k in (1..p.len()).rev() {
        p.swap(k, r.below(k + 1));
    }
    let circle2 = |a: P, b: P| ([(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0], d2(a, b) / 4.0);
    let inside = |c: (P, f64), q: P| d2(c.0, q) <= c.1 * (1.0 + 1e-9) + 1e-9;
    // Iterative form of Welzl (move-to-front).
    let mut c = (p[0], 0.0);
    for a in 1..p.len() {
        t.cmp();
        if inside(c, p[a]) {
            continue;
        }
        c = (p[a], 0.0);
        for b in 0..a {
            t.cmp();
            if inside(c, p[b]) {
                continue;
            }
            c = circle2(p[a], p[b]);
            for k in 0..b {
                t.cmp();
                if inside(c, p[k]) {
                    continue;
                }
                c = circum(p[a], p[b], p[k]).unwrap_or(c);
            }
        }
        let mut shown = p.clone();
        shown.push(c.0);
        pf(t, || format!("radius {:.3}", c.1.sqrt()), &shown, &[], &[], &[p.len()]);
    }
    Ok(obj! { "center" => Json::Array(vec![c.0[0].into(), c.0[1].into()]), "radius" => c.1.sqrt() })
}

fn sutherland_hodgman(i: &Input, t: &mut Tracer) -> Res {
    let mut poly = star(i);
    let (lo, hi) = (i.p("lo", 25.0), i.p("hi", 75.0));
    let inside = |p: P, e: usize| match e {
        0 => p[0] >= lo,
        1 => p[0] <= hi,
        2 => p[1] >= lo,
        _ => p[1] <= hi,
    };
    let cut = |a: P, b: P, e: usize| {
        let f = match e {
            0 => (lo - a[0]) / (b[0] - a[0]),
            1 => (hi - a[0]) / (b[0] - a[0]),
            2 => (lo - a[1]) / (b[1] - a[1]),
            _ => (hi - a[1]) / (b[1] - a[1]),
        };
        [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])]
    };
    for edge in 0..4 {
        let inp = poly.clone();
        poly.clear();
        for k in 0..inp.len() {
            let (cur, prev) = (inp[k], inp[(k + inp.len() - 1) % inp.len()]);
            t.op(1);
            if inside(cur, edge) {
                if !inside(prev, edge) {
                    poly.push(cut(prev, cur, edge));
                }
                poly.push(cur);
            } else if inside(prev, edge) {
                poly.push(cut(prev, cur, edge));
            }
        }
        pf(t, || format!("clip against edge {edge}"), &poly, &(0..poly.len()).collect::<Vec<_>>(), &[], &[]);
        if poly.is_empty() {
            break;
        }
    }
    Ok(obj! { "vertices" => poly.len(), "area" => shoelace(&poly).abs(), "inside_box" => poly.iter().all(|q| q[0] >= lo - 1e-9 && q[0] <= hi + 1e-9 && q[1] >= lo - 1e-9 && q[1] <= hi + 1e-9) })
}

fn bresenham(i: &Input, t: &mut Tracer) -> Res {
    let (x0, y0, x1, y1) = (i.p("x0", 1.0) as i64, i.p("y0", 1.0) as i64, i.p("x1", 18.0) as i64, i.p("y1", 11.0) as i64);
    let w = (x0.max(x1) + 2).max(2) as usize;
    let h = (y0.max(y1) + 2).max(2) as usize;
    if w * h > 4_000_000 || x0 < 0 || y0 < 0 || x1 < 0 || y1 < 0 {
        return Err("coordinates 0..2000".into());
    }
    let mut g = vec![0.0; w * h];
    let (dx, dy) = ((x1 - x0).abs(), -(y1 - y0).abs());
    let (sx, sy) = (if x0 < x1 { 1 } else { -1 }, if y0 < y1 { 1 } else { -1 });
    let (mut x, mut y, mut err) = (x0, y0, dx + dy);
    let mut n = 0;
    loop {
        g[y as usize * w + x as usize] = 1.0;
        n += 1;
        t.op(1);
        t.lazy(|| format!("pixel ({x}, {y})"), || Frame::Grid { w, h, v: g.clone(), hi: vec![y as usize * w + x as usize] });
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
    Ok(obj! { "pixels" => n })
}

fn midpoint_circle(i: &Input, t: &mut Tracer) -> Res {
    let r = (i.p("r", 10.0) as i64).clamp(0, 1000);
    let s = (2 * r + 3) as usize;
    let c = r + 1;
    let mut g = vec![0.0; s * s];
    let (mut x, mut y, mut d) = (r, 0i64, 1 - r);
    let mut set = std::collections::HashSet::new();
    while x >= y {
        for (a, b) in [(x, y), (y, x), (-y, x), (-x, y), (-x, -y), (-y, -x), (y, -x), (x, -y)] {
            g[((c + b) as usize) * s + (c + a) as usize] = 1.0;
            set.insert((a, b));
        }
        t.op(1);
        t.lazy(|| format!("octant point ({x}, {y})"), || Frame::Grid { w: s, h: s, v: g.clone(), hi: vec![] });
        y += 1;
        if d < 0 {
            d += 2 * y + 1;
        } else {
            x -= 1;
            d += 2 * (y - x) + 1;
        }
    }
    let worst = set.iter().map(|&(a, b)| (((a * a + b * b) as f64).sqrt() - r as f64).abs()).fold(0.0, f64::max);
    Ok(obj! { "pixels" => set.len(), "max_radius_error" => worst })
}

fn douglas_peucker(i: &Input, t: &mut Tracer) -> Res {
    let mut p = pts(i);
    p.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
    let eps = i.p("epsilon", 10.0);
    let n = p.len();
    if n < 3 {
        return Ok(obj! { "kept" => n });
    }
    let dist = |q: P, a: P, b: P| {
        let l = d2(a, b);
        if l == 0.0 {
            return d2(q, a).sqrt();
        }
        cross(a, b, q).abs() / l.sqrt()
    };
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut st = vec![(0, n - 1)];
    while let Some((a, b)) = st.pop() {
        let mut best = (0.0, 0);
        for k in a + 1..b {
            t.op(1);
            let d = dist(p[k], p[a], p[b]);
            if d > best.0 {
                best = (d, k);
            }
        }
        if best.0 > eps {
            keep[best.1] = true;
            st.push((a, best.1));
            st.push((best.1, b));
        }
        let path: Vec<usize> = (0..n).filter(|&k| keep[k]).collect();
        pf(t, || format!("split at {} ({:.2})", best.1, best.0), &p, &path, &[], &[best.1]);
    }
    let path: Vec<usize> = (0..n).filter(|&k| keep[k]).collect();
    // Every dropped point is within ε of its segment.
    let ok = (0..n).all(|k| {
        if keep[k] {
            return true;
        }
        let a = *path.iter().filter(|&&j| j < k).max().unwrap();
        let b = *path.iter().filter(|&&j| j > k).min().unwrap();
        dist(p[k], p[a], p[b]) <= eps + 1e-9
    });
    Ok(obj! { "kept" => path.len(), "within_epsilon" => ok })
}

fn kd_tree(i: &Input, t: &mut Tracer) -> Res {
    let p = pts(i);
    if p.is_empty() {
        return Err("needs points".into());
    }
    // Build by median splits (nodes in an array, left/right children).
    let mut idx: Vec<usize> = (0..p.len()).collect();
    let mut nodes: Vec<(usize, usize, usize, usize)> = Vec::new(); // (point, axis, left, right)
    fn build(p: &[P], idx: &mut [usize], depth: usize, nodes: &mut Vec<(usize, usize, usize, usize)>, t: &mut Tracer) -> usize {
        if idx.is_empty() {
            return usize::MAX;
        }
        let ax = depth % 2;
        idx.sort_by(|&a, &b| p[a][ax].partial_cmp(&p[b][ax]).unwrap_or(std::cmp::Ordering::Equal));
        t.op(idx.len() as u64);
        let m = idx.len() / 2;
        let me = nodes.len();
        nodes.push((idx[m], ax, usize::MAX, usize::MAX));
        let (l, r) = idx.split_at_mut(m);
        let lc = build(p, l, depth + 1, nodes, t);
        let rc = build(p, &mut r[1..], depth + 1, nodes, t);
        nodes[me].2 = lc;
        nodes[me].3 = rc;
        me
    }
    let root = build(&p, &mut idx, 0, &mut nodes, t);
    let segs: Vec<(usize, usize)> = nodes.iter().flat_map(|n| [n.2, n.3].into_iter().filter(|&c| c != usize::MAX).map(|c| (n.0, nodes[c].0)).collect::<Vec<_>>()).collect();
    pf(t, || "k-d tree (parent → child)".into(), &p, &[], &segs, &[]);
    let q = query(i);
    let mut best = (f64::INFINITY, 0usize);
    fn nn(p: &[P], nodes: &[(usize, usize, usize, usize)], u: usize, q: P, best: &mut (f64, usize), t: &mut Tracer) {
        if u == usize::MAX {
            return;
        }
        let (pi, ax, l, r) = nodes[u];
        t.cmp();
        let d = d2(p[pi], q);
        if d < best.0 {
            *best = (d, pi);
        }
        let diff = q[ax] - p[pi][ax];
        let (near, far) = if diff < 0.0 { (l, r) } else { (r, l) };
        nn(p, nodes, near, q, best, t);
        if diff * diff < best.0 {
            nn(p, nodes, far, q, best, t);
        }
    }
    nn(&p, &nodes, root, q, &mut best, t);
    let mut shown = p.clone();
    shown.push(q);
    pf(t, || format!("nearest is {}", best.1), &shown, &[], &[(p.len(), best.1)], &[best.1]);
    Ok(obj! { "nearest" => best.1, "distance" => best.0.sqrt() })
}

pub fn entries() -> Vec<Entry> {
    let f = "geometry";
    let g = |id: &str, name: &str, problem: &str, time: &str, fun| e(id, name, f, problem, Kind::Points, Shape::Points, time, "n", fun);
    vec![
        g("graham-scan", "Graham scan", "convex hull", "n log n", graham).about("The rubber band around a set of nails: sort by angle, keep only left turns. | Polar sort around the lowest point, a stack of hull points. | O(n log n).").refs("Graham, IPL 1(4), 1972").related("monotone-chain,jarvis-march,quickhull").eq(r"\operatorname{cross}(o,a,b)=(a-o)\times(b-o)>0"),
        g("monotone-chain", "Andrew's monotone chain", "convex hull", "n log n", monotone).about("Convex hull from points sorted by x: build the lower and the upper chain. | Same left-turn test as Graham. | O(n log n), robust and simple.").refs("Andrew, IPL 9(5), 1979").related("graham-scan"),
        g("jarvis-march", "Jarvis march (gift wrapping)", "convex hull", "n h", jarvis).about("Wraps a string around the points, one hull point at a time. | Pick the most clockwise next point. | O(nh) for h hull points.").refs("Jarvis, IPL 2(1), 1973").related("graham-scan"),
        g("quickhull", "Quickhull", "convex hull", "n log n", quickhull).worst("n^2").about("Like quicksort for hulls: the farthest point from a line splits the problem. | Recursive on points left of each new edge. | O(n log n) expected, O(n²) worst.").refs("Eddy, ACM TOMS 3, 1977; Barber, Dobkin & Huhdanpaa, 1996").related("graham-scan"),
        g("shoelace", "Shoelace formula (polygon area)", "polygon area", "n", area).about("The area of a polygon from its corner coordinates. | Σ (xᵢ yᵢ₊₁ − xᵢ₊₁ yᵢ) / 2 over the points sorted by angle around their centre. | Θ(n).").refs("Meister, 1769; Gauss, 1795").related("ear-clipping").eq(r"A=\tfrac12\left|\sum_i x_iy_{i+1}-x_{i+1}y_i\right|"),
        g("ray-casting", "Point in polygon (ray casting)", "point in polygon", "n", ray_cast).param("x", 50.0, -1e6, 1e6, "query x").param("y", 50.0, -1e6, 1e6, "query y").about("Shoot a ray from the point: an odd number of crossings means inside. | Even–odd rule on the star polygon of the points. | Θ(n).").refs("Shimrat, CACM 5(8), 1962").related("winding-number"),
        g("winding-number", "Point in polygon (winding number)", "point in polygon", "n", winding).param("x", 50.0, -1e6, 1e6, "query x").param("y", 50.0, -1e6, 1e6, "query y").about("Counts how many times the polygon winds around the point. | Signed upward/downward crossings. | Θ(n); handles self-overlap.").refs("Sunday, 2001; Hormann & Agathos, 2001").related("ray-casting"),
        g("ear-clipping", "Ear clipping triangulation", "polygon triangulation", "n^3", ear_clipping).about("Cuts triangles ('ears') off a polygon until one is left. | An ear is a convex corner with no other vertex inside. | O(n³) naive here, O(n²) with care; always n − 2 triangles.").refs("Meisters, AMM 82, 1975 (two ears theorem)").related("shoelace,delaunay").eq(""),
        g("delaunay", "Delaunay triangulation (Bowyer–Watson)", "triangulation", "n^2", delaunay).about("Connects points into triangles so no point lies inside any triangle's circle. | Insert points one by one, remove triangles whose circumcircle contains them, refill the hole. | O(n²) worst here; O(n log n) expected with point location.").refs("Bowyer, Computer J. 24, 1981; Watson, 1981; Delaunay, 1934").related("ear-clipping,fortune-voronoi"),
        g("closest-pair-brute", "Closest pair (brute force)", "closest pair", "n^2", closest_brute).about("Checks every pair of points. | n(n−1)/2 distances. | Θ(n²).").refs("folklore").related("closest-pair-dc"),
        g("closest-pair-dc", "Closest pair (divide and conquer)", "closest pair", "n log^2 n", closest_dc).about("Split by x, solve both halves, then check a thin strip around the cut. | In the strip only a few neighbours by y need checking. | O(n log² n) here (strip sorted each level); O(n log n) with merging.").refs("Shamos & Hoey, FOCS 1975").related("closest-pair-brute").eq(r"T(n)=2T(n/2)+O(n\log n)"),
        g("segment-intersections-brute", "Segment intersections (brute force)", "segment intersections", "n^2", intersections_brute).about("Counts crossing pairs among segments (points taken in pairs). | Orientation tests plus collinear cases. | Θ(n²).").refs("CLRS §33.1").related("shamos-hoey,bentley-ottmann"),
        g("shamos-hoey", "Shamos–Hoey sweep (any intersection)", "segment intersection test", "n^2", shamos_hoey).about("Sweeps a vertical line and checks only neighbouring segments. | Events by x; status ordered by y (a list here). | O(n log n) with a balanced tree, O(n²) with this list.").refs("Shamos & Hoey, FOCS 1976").related("segment-intersections-brute"),
        g("rotating-calipers", "Rotating calipers (diameter)", "diameter", "n log n", calipers).about("The farthest two points, by rotating parallel lines around the hull. | Antipodal pairs on the convex hull. | O(n) after the hull.").refs("Shamos, 1978; Toussaint, 1983").related("monotone-chain"),
        g("welzl", "Welzl's minimum enclosing circle", "smallest enclosing circle", "n", welzl).about("The smallest circle around all points. | Randomised incremental (iterative move-to-front form). | Expected O(n).").refs("Welzl, 1991").related("rotating-calipers"),
        g("sutherland-hodgman", "Sutherland–Hodgman clipping", "polygon clipping", "n", sutherland_hodgman).param("lo", 25.0, -1e6, 1e6, "box low").param("hi", 75.0, -1e6, 1e6, "box high").about("Cuts a polygon to a window, one window edge at a time. | Keep inside points, add crossings. | O(n) per edge.").refs("Sutherland & Hodgman, CACM 17(1), 1974").related("shoelace"),
        e("bresenham-line", "Bresenham's line", f, "rasterisation", Kind::Grid, Shape::Params, "n", "1", bresenham).param("x0", 1.0, 0.0, 2000.0, "x0").param("y0", 1.0, 0.0, 2000.0, "y0").param("x1", 18.0, 0.0, 2000.0, "x1").param("y1", 11.0, 0.0, 2000.0, "y1").about("Draws a straight line on a pixel grid with only integer additions. | Error term decides the next step. | max(|dx|, |dy|) + 1 pixels.").refs("Bresenham, IBM Systems J. 4(1), 1965").related("midpoint-circle"),
        e("midpoint-circle", "Midpoint circle", f, "rasterisation", Kind::Grid, Shape::Params, "n", "1", midpoint_circle).param("r", 10.0, 0.0, 1000.0, "radius").about("Draws a circle on pixels using eight-way symmetry and integer steps. | Decision variable at the midpoint. | O(r).").refs("Pitteway, 1967; Bresenham, 1977").related("bresenham-line"),
        g("douglas-peucker", "Ramer–Douglas–Peucker", "polyline simplification", "n^2", douglas_peucker).worst("n^2").param("epsilon", 10.0, 0.0, 1e6, "tolerance").about("Simplifies a wiggly line by keeping only points farther than ε from the shortcut. | Recursive split at the farthest point. | O(n log n) typical, O(n²) worst.").refs("Ramer, 1972; Douglas & Peucker, 1973").related("rotating-calipers"),
        g("kd-tree", "k-d tree nearest neighbour", "nearest neighbour", "n log^2 n", kd_tree).param("x", 50.0, -1e6, 1e6, "query x").param("y", 50.0, -1e6, 1e6, "query y").about("Splits space alternately by x and y so nearest-point questions skip most points. | Median splits; branch-and-bound search. | O(log n) expected per query.").refs("Bentley, CACM 18(9), 1975; Friedman, Bentley & Finkel, 1977").related("knn,closest-pair-dc"),
    ]
}

#[cfg(test)]
mod tests {
    use super::super::{generate, run, Input, Registry, Rng};
    use modeldive_core::Json;

    #[test]
    fn hulls_agree_and_geometry_checks() {
        let r = Registry::load(None);
        let x = r.get("graham-scan").unwrap();
        for seed in 0..30u64 {
            let n = [3usize, 4, 10, 50, 200][seed as usize % 5];
            let gen = if seed % 4 == 3 { "adversarial" } else { "random" };
            let i = generate(x, gen, n, seed);
            let sets: Vec<(String, Vec<i64>, f64)> = ["graham-scan", "monotone-chain", "jarvis-march", "quickhull"].iter().map(|id| {
                let o = run(r.get(id).unwrap(), &i, 0).out.unwrap();
                let mut h: Vec<i64> = o.get("hull").and_then(Json::as_array).unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
                h.sort();
                (id.to_string(), h, o.get("area").and_then(Json::as_f64).unwrap())
            }).collect();
            for s in &sets[1..] {
                assert_eq!(s.1, sets[0].1, "{} vs graham, seed {seed}", s.0);
                assert!((s.2 - sets[0].2).abs() < 1e-6);
            }
            // Every point is inside or on the hull.
            let p = &i.pts;
            let o = run(r.get("monotone-chain").unwrap(), &i, 0).out.unwrap();
            let h: Vec<usize> = o.get("hull").and_then(Json::as_array).unwrap().iter().map(|v| v.as_i64().unwrap() as usize).collect();
            for q in p {
                for k in 0..h.len() {
                    assert!(super::cross(p[h[k]], p[h[(k + 1) % h.len()]], *q) >= -1e-9);
                }
            }
            let cp = run(r.get("closest-pair-brute").unwrap(), &i, 0).out.unwrap().get("distance").and_then(Json::as_f64).unwrap();
            let dc = run(r.get("closest-pair-dc").unwrap(), &i, 0).out.unwrap().get("distance").and_then(Json::as_f64).unwrap();
            assert!((cp - dc).abs() < 1e-9);
            let diam = run(r.get("rotating-calipers").unwrap(), &i, 0).out.unwrap().get("diameter").and_then(Json::as_f64).unwrap();
            let brute = (0..p.len()).flat_map(|a| (0..p.len()).map(move |b| (a, b))).map(|(a, b)| super::d2(p[a], p[b]).sqrt()).fold(0.0, f64::max);
            assert!((diam - brute).abs() < 1e-9, "calipers {diam} vs {brute}");
            let w = run(r.get("welzl").unwrap(), &i, 0).out.unwrap();
            let rad = w.get("radius").and_then(Json::as_f64).unwrap();
            let c: Vec<f64> = w.get("center").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_f64).collect();
            assert!(p.iter().all(|q| super::d2(*q, [c[0], c[1]]).sqrt() <= rad + 1e-6));
            assert!(rad >= diam / 2.0 - 1e-9 && rad <= diam / 3f64.sqrt() + 1e-6, "circle radius bounds");
            // Delaunay: empty circumcircles; triangle count 2n − 2 − h for points in general position.
            let tris: Vec<Vec<usize>> = run(r.get("delaunay").unwrap(), &i, 0).out.unwrap().get("list").and_then(Json::as_array).unwrap().iter().map(|tr| tr.as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as usize).collect()).collect();
            if gen == "random" {
                assert_eq!(tris.len(), 2 * n - 2 - h.len(), "seed {seed}");
                for tr in &tris {
                    let (cc, r2) = super::circum(p[tr[0]], p[tr[1]], p[tr[2]]).unwrap();
                    assert!(p.iter().all(|q| super::d2(cc, *q) >= r2 - 1e-6));
                }
            }
            let e = run(r.get("ear-clipping").unwrap(), &i, 0).out.unwrap();
            assert!((e.get("area").and_then(Json::as_f64).unwrap() - e.get("polygon_area").and_then(Json::as_f64).unwrap()).abs() < 1e-6);
            // Ray casting = winding number for simple polygons.
            let mut g = Rng(seed);
            for _ in 0..20 {
                let q = i.clone().with("x", g.f() * 100.0).with("y", g.f() * 100.0);
                assert_eq!(run(r.get("ray-casting").unwrap(), &q, 0).out.unwrap().get("inside"), run(r.get("winding-number").unwrap(), &q, 0).out.unwrap().get("inside"));
                let kd = run(r.get("kd-tree").unwrap(), &q, 0).out.unwrap().get("distance").and_then(Json::as_f64).unwrap();
                let bf = p.iter().map(|pp| super::d2(*pp, [q.p("x", 0.0), q.p("y", 0.0)]).sqrt()).fold(f64::INFINITY, f64::min);
                assert!((kd - bf).abs() < 1e-9);
            }
            // Segments: the sweep answers "any" like brute force.
            let a = run(r.get("segment-intersections-brute").unwrap(), &i, 0).out.unwrap().get("any").cloned();
            assert_eq!(run(r.get("shamos-hoey").unwrap(), &i, 0).out.unwrap().get("any").cloned(), a, "seed {seed}");
            let dp = run(r.get("douglas-peucker").unwrap(), &i, 0).out.unwrap();
            assert_ne!(dp.get("within_epsilon").and_then(Json::as_bool), Some(false));
            let sh = run(r.get("sutherland-hodgman").unwrap(), &i, 0).out.unwrap();
            assert_eq!(sh.get("inside_box").and_then(Json::as_bool), Some(true));
        }
        // Sutherland–Hodgman: a 100×100 square clipped to [25, 75]² has area 2500.
        let sq = Input::pts(&[[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]]);
        assert!((run(r.get("sutherland-hodgman").unwrap(), &sq, 0).out.unwrap().get("area").and_then(Json::as_f64).unwrap() - 2500.0).abs() < 1e-9);
        assert_eq!(run(r.get("shoelace").unwrap(), &sq, 0).out.unwrap().get("area").and_then(Json::as_f64), Some(10000.0));
        // Crossing segments: (0,0)-(10,10) and (0,10)-(10,0).
        let x = Input::pts(&[[0.0, 0.0], [10.0, 10.0], [0.0, 10.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]]);
        assert_eq!(run(r.get("segment-intersections-brute").unwrap(), &x, 0).out.unwrap().get("intersections").and_then(Json::as_i64), Some(1));
        assert_eq!(run(r.get("shamos-hoey").unwrap(), &x, 0).out.unwrap().get("any").and_then(Json::as_bool), Some(true));
        assert_eq!(run(r.get("bresenham-line").unwrap(), &Input::default(), 0).out.unwrap().get("pixels").and_then(Json::as_i64), Some(18));
        assert!(run(r.get("midpoint-circle").unwrap(), &Input::default(), 0).out.unwrap().get("max_radius_error").and_then(Json::as_f64).unwrap() < 0.75);
    }
}
