//! Classical machine learning, probability and statistics, and optimisation.

use super::{e, idx_json, nums_json, Entry, Frame, Input, Kind, Mat, Res, Rng, Shape, Tracer};
use modeldive_core::{obj, Json};

type P = [f64; 2];

fn d2(a: P, b: P) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
}

fn pl(t: &mut Tracer, note: impl FnOnce() -> String, pts: &[P], label: &[f64], hi: &[usize], segs: &[(usize, usize)]) {
    t.lazy(note, || Frame::Points { pts: pts.to_vec(), path: vec![], segs: segs.to_vec(), hi: hi.to_vec(), label: label.to_vec() });
}

fn labels(i: &Input) -> Vec<f64> {
    if i.labels.len() == i.pts.len() {
        i.labels.clone()
    } else {
        i.pts.iter().map(|p| if p[0] + p[1] > 100.0 { 1.0 } else { 0.0 }).collect()
    }
}

fn accuracy(pred: &[f64], y: &[f64]) -> f64 {
    pred.iter().zip(y).filter(|(a, b)| a == b).count() as f64 / y.len().max(1) as f64
}

// ---------- clustering ----------

fn lloyd(p: &[P], mut c: Vec<P>, t: &mut Tracer) -> (Vec<P>, Vec<usize>, f64) {
    let k = c.len();
    let mut asg = vec![0usize; p.len()];
    for it in 0..300 {
        let mut changed = false;
        for (j, q) in p.iter().enumerate() {
            let b = (0..k).min_by(|&a, &b| {
                t.cmp();
                d2(*q, c[a]).partial_cmp(&d2(*q, c[b])).unwrap_or(std::cmp::Ordering::Equal)
            }).unwrap();
            if b != asg[j] || it == 0 {
                changed |= b != asg[j];
                asg[j] = b;
            }
        }
        let mut sum = vec![[0.0, 0.0]; k];
        let mut cnt = vec![0.0; k];
        for (j, q) in p.iter().enumerate() {
            sum[asg[j]][0] += q[0];
            sum[asg[j]][1] += q[1];
            cnt[asg[j]] += 1.0;
            t.op(1);
        }
        for a in 0..k {
            if cnt[a] > 0.0 {
                c[a] = [sum[a][0] / cnt[a], sum[a][1] / cnt[a]];
            }
        }
        let mut shown = p.to_vec();
        shown.extend_from_slice(&c);
        let mut lab: Vec<f64> = asg.iter().map(|&a| a as f64).collect();
        lab.extend((0..k).map(|a| a as f64));
        pl(t, || format!("iteration {}", it + 1), &shown, &lab, &(p.len()..p.len() + k).collect::<Vec<_>>(), &[]);
        if !changed && it > 0 {
            break;
        }
    }
    let sse = p.iter().enumerate().map(|(j, q)| d2(*q, c[asg[j]])).sum();
    (c, asg, sse)
}

fn kk(i: &Input) -> usize {
    (if i.k > 0 { i.k } else { i.p("k", 3.0) as usize }).max(1).min(i.pts.len().max(1))
}

fn cluster_out(c: &[P], asg: &[usize], sse: f64) -> Res {
    Ok(obj! { "sse" => sse, "assignment" => idx_json(asg), "centroids" => Json::Array(c.iter().map(|q| Json::Array(vec![q[0].into(), q[1].into()])).collect()) })
}

fn kmeans(i: &Input, t: &mut Tracer) -> Res {
    let p = &i.pts;
    if p.is_empty() {
        return Err("needs points".into());
    }
    let k = kk(i);
    let c: Vec<P> = (0..k).map(|a| p[a * p.len() / k]).collect();
    let (c, asg, sse) = lloyd(p, c, t);
    cluster_out(&c, &asg, sse)
}

fn kmeanspp(i: &Input, t: &mut Tracer) -> Res {
    let p = &i.pts;
    if p.is_empty() {
        return Err("needs points".into());
    }
    let k = kk(i);
    let mut r = Rng(i.seed ^ 0x6b6d);
    let mut c = vec![p[r.below(p.len())]];
    while c.len() < k {
        let w: Vec<f64> = p.iter().map(|q| c.iter().map(|cc| d2(*q, *cc)).fold(f64::INFINITY, f64::min)).collect();
        t.op((p.len() * c.len()) as u64);
        let tot: f64 = w.iter().sum();
        let mut x = r.f() * tot;
        let mut pick = 0;
        for (j, &wj) in w.iter().enumerate() {
            x -= wj;
            if x <= 0.0 {
                pick = j;
                break;
            }
        }
        c.push(p[pick]);
    }
    let (c, asg, sse) = lloyd(p, c, t);
    cluster_out(&c, &asg, sse)
}

fn kmedoids(i: &Input, t: &mut Tracer) -> Res {
    // PAM-style swaps until no swap lowers the total distance.
    let p = &i.pts;
    if p.is_empty() {
        return Err("needs points".into());
    }
    let k = kk(i);
    let n = p.len();
    let cost = |m: &[usize], t: &mut Tracer| -> f64 {
        t.op((n * m.len()) as u64);
        p.iter().map(|q| m.iter().map(|&j| d2(*q, p[j]).sqrt()).fold(f64::INFINITY, f64::min)).sum()
    };
    let mut med: Vec<usize> = (0..k).map(|a| a * n / k).collect();
    let mut best = cost(&med, t);
    loop {
        let mut improved = false;
        for a in 0..k {
            for j in 0..n {
                if med.contains(&j) {
                    continue;
                }
                let mut m2 = med.clone();
                m2[a] = j;
                let c = cost(&m2, t);
                if c < best - 1e-12 {
                    best = c;
                    med = m2;
                    improved = true;
                }
            }
        }
        let asg: Vec<f64> = p.iter().map(|q| (0..k).min_by(|&a, &b| d2(*q, p[med[a]]).partial_cmp(&d2(*q, p[med[b]])).unwrap_or(std::cmp::Ordering::Equal)).unwrap() as f64).collect();
        pl(t, || format!("total distance {best:.2}"), p, &asg, &med, &[]);
        if !improved || t.over() {
            break;
        }
    }
    Ok(obj! { "cost" => best, "medoids" => idx_json(&med) })
}

fn dbscan(i: &Input, t: &mut Tracer) -> Res {
    let p = &i.pts;
    let eps = i.p("eps", 12.0);
    let minp = i.p("min_points", 4.0) as usize;
    let n = p.len();
    let mut lab = vec![-2.0f64; n]; // −2 unvisited, −1 noise
    let mut c = 0.0;
    let nb = |j: usize, t: &mut Tracer| -> Vec<usize> {
        t.op(n as u64);
        (0..n).filter(|&k| d2(p[j], p[k]) <= eps * eps).collect()
    };
    for j in 0..n {
        if lab[j] != -2.0 {
            continue;
        }
        let ns = nb(j, t);
        if ns.len() < minp {
            lab[j] = -1.0;
            continue;
        }
        lab[j] = c;
        let mut q = ns;
        let mut qi = 0;
        while qi < q.len() {
            let k = q[qi];
            qi += 1;
            if lab[k] == -1.0 {
                lab[k] = c;
            }
            if lab[k] != -2.0 {
                continue;
            }
            lab[k] = c;
            let nk = nb(k, t);
            if nk.len() >= minp {
                q.extend(nk);
            }
        }
        pl(t, || format!("cluster {c}"), p, &lab, &[j], &[]);
        c += 1.0;
    }
    Ok(obj! { "clusters" => c, "noise" => lab.iter().filter(|&&l| l < 0.0).count(), "labels" => nums_json(&lab) })
}

fn agglomerative(i: &Input, t: &mut Tracer) -> Res {
    // Single linkage until k clusters (Kruskal on the complete graph).
    let p = &i.pts;
    let n = p.len();
    let k = kk(i);
    let mut e: Vec<(f64, usize, usize)> = (0..n).flat_map(|a| (a + 1..n).map(move |b| (a, b))).map(|(a, b)| (d2(p[a], p[b]), a, b)).collect();
    e.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    t.op(e.len() as u64);
    let mut d = super::graph::Dsu::new(n);
    let mut groups = n;
    let mut segs = Vec::new();
    for &(_, a, b) in &e {
        if groups <= k {
            break;
        }
        t.op(1);
        if d.union(a, b) {
            groups -= 1;
            segs.push((a, b));
            let lab: Vec<f64> = (0..n).map(|j| d.find(j) as f64).collect();
            pl(t, || format!("{groups} clusters"), p, &lab, &[a, b], &segs);
        }
    }
    let mut roots: Vec<usize> = (0..n).map(|j| d.find(j)).collect();
    let mut ids = roots.clone();
    ids.sort();
    ids.dedup();
    for r in roots.iter_mut() {
        *r = ids.binary_search(r).unwrap();
    }
    Ok(obj! { "clusters" => ids.len(), "assignment" => idx_json(&roots) })
}

// ---------- classifiers ----------

fn knn(i: &Input, t: &mut Tracer) -> Res {
    // Leave-one-out accuracy with k neighbours (majority vote).
    let p = &i.pts;
    let y = labels(i);
    let k = (i.p("neighbours", 5.0) as usize).max(1);
    let mut pred = Vec::new();
    for j in 0..p.len() {
        let mut ds: Vec<(f64, usize)> = (0..p.len()).filter(|&o| o != j).map(|o| (d2(p[j], p[o]), o)).collect();
        t.op(ds.len() as u64);
        ds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let votes: f64 = ds.iter().take(k).map(|&(_, o)| y[o]).sum();
        let kk = k.min(ds.len()) as f64;
        pred.push(if votes * 2.0 > kk { 1.0 } else { 0.0 });
        pl(t, || format!("point {j}: vote {votes} of {kk}"), p, &y, &ds.iter().take(k).map(|x| x.1).collect::<Vec<_>>(), &ds.iter().take(k).map(|x| (j, x.1)).collect::<Vec<_>>());
    }
    Ok(obj! { "accuracy" => accuracy(&pred, &y), "predictions" => nums_json(&pred) })
}

fn gini(y: &[f64]) -> f64 {
    let n = y.len() as f64;
    if n == 0.0 {
        return 0.0;
    }
    let p = y.iter().sum::<f64>() / n;
    2.0 * p * (1.0 - p)
}

/// CART with Gini impurity on two features; nodes: (feature, threshold, left, right, value).
#[derive(Clone, Debug)]
pub struct Node {
    f: usize,
    th: f64,
    l: usize,
    r: usize,
    val: f64,
}

fn grow(p: &[P], y: &[f64], idx: &[usize], depth: usize, maxd: usize, nodes: &mut Vec<Node>, t: &mut Tracer) -> usize {
    let ys: Vec<f64> = idx.iter().map(|&k| y[k]).collect();
    let val = if ys.iter().sum::<f64>() * 2.0 >= ys.len() as f64 { 1.0 } else { 0.0 };
    let me = nodes.len();
    nodes.push(Node { f: 0, th: 0.0, l: usize::MAX, r: usize::MAX, val });
    if depth >= maxd || gini(&ys) == 0.0 || idx.len() < 2 {
        return me;
    }
    let mut best = (gini(&ys) * idx.len() as f64, usize::MAX, 0.0);
    for f in 0..2 {
        let mut o = idx.to_vec();
        o.sort_by(|&a, &b| p[a][f].partial_cmp(&p[b][f]).unwrap_or(std::cmp::Ordering::Equal));
        for s in 1..o.len() {
            t.op(1);
            if p[o[s]][f] == p[o[s - 1]][f] {
                continue;
            }
            let (l, r): (Vec<f64>, Vec<f64>) = (o[..s].iter().map(|&k| y[k]).collect(), o[s..].iter().map(|&k| y[k]).collect());
            let g = gini(&l) * l.len() as f64 + gini(&r) * r.len() as f64;
            if g < best.0 - 1e-12 {
                best = (g, f, (p[o[s]][f] + p[o[s - 1]][f]) / 2.0);
            }
        }
    }
    if best.1 == usize::MAX {
        return me;
    }
    let (f, th) = (best.1, best.2);
    let li: Vec<usize> = idx.iter().copied().filter(|&k| p[k][f] < th).collect();
    let ri: Vec<usize> = idx.iter().copied().filter(|&k| p[k][f] >= th).collect();
    nodes[me].f = f;
    nodes[me].th = th;
    let l = grow(p, y, &li, depth + 1, maxd, nodes, t);
    let r = grow(p, y, &ri, depth + 1, maxd, nodes, t);
    nodes[me].l = l;
    nodes[me].r = r;
    let tree: Vec<(String, Option<usize>)> = nodes.iter().enumerate().map(|(k, n)| (if n.l == usize::MAX { format!("class {}", n.val) } else { format!("{} < {:.1}", if n.f == 0 { "x" } else { "y" }, n.th) }, nodes.iter().position(|m| m.l == k || m.r == k))).collect();
    t.lazy(|| format!("split on {} at {th:.2}", if f == 0 { "x" } else { "y" }), || Frame::Tree { nodes: tree, hi: vec![me] });
    me
}

fn predict(nodes: &[Node], q: P) -> f64 {
    let mut u = 0;
    while nodes[u].l != usize::MAX {
        u = if q[nodes[u].f] < nodes[u].th { nodes[u].l } else { nodes[u].r };
    }
    nodes[u].val
}

fn decision_tree(i: &Input, t: &mut Tracer) -> Res {
    let p = &i.pts;
    let y = labels(i);
    if p.is_empty() {
        return Err("needs points".into());
    }
    let mut nodes = Vec::new();
    let idx: Vec<usize> = (0..p.len()).collect();
    grow(p, &y, &idx, 0, i.p("depth", 4.0) as usize, &mut nodes, t);
    let pred: Vec<f64> = p.iter().map(|q| predict(&nodes, *q)).collect();
    Ok(obj! { "accuracy" => accuracy(&pred, &y), "nodes" => nodes.len() })
}

fn naive_bayes(i: &Input, t: &mut Tracer) -> Res {
    let p = &i.pts;
    let y = labels(i);
    let mut st = [[0.0f64; 5]; 2]; // count, mean x, mean y, var x, var y
    for c in 0..2 {
        let xs: Vec<&P> = p.iter().zip(&y).filter(|(_, &l)| l == c as f64).map(|(q, _)| q).collect();
        let n = xs.len() as f64;
        if n == 0.0 {
            continue;
        }
        let mx = xs.iter().map(|q| q[0]).sum::<f64>() / n;
        let my = xs.iter().map(|q| q[1]).sum::<f64>() / n;
        let vx = xs.iter().map(|q| (q[0] - mx).powi(2)).sum::<f64>() / n + 1e-9;
        let vy = xs.iter().map(|q| (q[1] - my).powi(2)).sum::<f64>() / n + 1e-9;
        st[c] = [n, mx, my, vx, vy];
        t.op(4 * xs.len() as u64);
    }
    let tot = st[0][0] + st[1][0];
    let ll = |c: usize, q: &P| -> f64 {
        let s = st[c];
        if s[0] == 0.0 {
            return f64::NEG_INFINITY;
        }
        (s[0] / tot).ln() - 0.5 * ((q[0] - s[1]).powi(2) / s[3] + (q[1] - s[2]).powi(2) / s[4] + (s[3] * s[4]).ln())
    };
    let pred: Vec<f64> = p.iter().map(|q| if ll(1, q) > ll(0, q) { 1.0 } else { 0.0 }).collect();
    pl(t, || "Gaussian class models fitted".into(), p, &pred, &[], &[]);
    Ok(obj! { "accuracy" => accuracy(&pred, &y) })
}

fn standardise(p: &[P]) -> (Vec<P>, [f64; 4]) {
    let n = p.len().max(1) as f64;
    let mx = p.iter().map(|q| q[0]).sum::<f64>() / n;
    let my = p.iter().map(|q| q[1]).sum::<f64>() / n;
    let sx = (p.iter().map(|q| (q[0] - mx).powi(2)).sum::<f64>() / n).sqrt().max(1e-12);
    let sy = (p.iter().map(|q| (q[1] - my).powi(2)).sum::<f64>() / n).sqrt().max(1e-12);
    (p.iter().map(|q| [(q[0] - mx) / sx, (q[1] - my) / sy]).collect(), [mx, my, sx, sy])
}

fn boundary_frame(p: &[P], y: &[f64], w: [f64; 3], sc: [f64; 4]) -> Frame {
    // w0 + w1 x' + w2 y' = 0 in standardised units, drawn across the data range.
    let mut pts = p.to_vec();
    let (lo, hi) = (p.iter().map(|q| q[0]).fold(f64::INFINITY, f64::min), p.iter().map(|q| q[0]).fold(f64::NEG_INFINITY, f64::max));
    let yat = |x: f64| {
        let xs = (x - sc[0]) / sc[2];
        if w[2].abs() < 1e-12 {
            sc[1]
        } else {
            (-(w[0] + w[1] * xs) / w[2]) * sc[3] + sc[1]
        }
    };
    pts.push([lo, yat(lo)]);
    pts.push([hi, yat(hi)]);
    let n = p.len();
    let mut label = y.to_vec();
    label.extend([2.0, 2.0]);
    Frame::Points { pts, path: vec![], segs: vec![(n, n + 1)], hi: vec![], label }
}

fn logistic(i: &Input, t: &mut Tracer) -> Res {
    let (p, sc) = standardise(&i.pts);
    let y = labels(i);
    let lr = i.p("lr", 0.5);
    let mut w = [0.0f64; 3];
    for it in 0..i.p("epochs", 300.0) as usize {
        let mut g = [0.0; 3];
        for (q, &l) in p.iter().zip(&y) {
            let z = w[0] + w[1] * q[0] + w[2] * q[1];
            let e = 1.0 / (1.0 + (-z).exp()) - l;
            g[0] += e;
            g[1] += e * q[0];
            g[2] += e * q[1];
            t.op(1);
        }
        for k in 0..3 {
            w[k] -= lr * g[k] / p.len().max(1) as f64;
        }
        if it % 10 == 0 {
            t.lazy(|| format!("epoch {it}"), || boundary_frame(&i.pts, &y, w, sc));
        }
    }
    let pred: Vec<f64> = p.iter().map(|q| if w[0] + w[1] * q[0] + w[2] * q[1] > 0.0 { 1.0 } else { 0.0 }).collect();
    Ok(obj! { "accuracy" => accuracy(&pred, &y), "weights" => nums_json(&w) })
}

fn perceptron(i: &Input, t: &mut Tracer) -> Res {
    let (p, sc) = standardise(&i.pts);
    let y = labels(i);
    let mut w = [0.0f64; 3];
    let mut epochs = 0;
    for ep in 0..1000 {
        let mut errs = 0;
        for (q, &l) in p.iter().zip(&y) {
            let s = if l > 0.5 { 1.0 } else { -1.0 };
            t.cmp();
            if s * (w[0] + w[1] * q[0] + w[2] * q[1]) <= 0.0 {
                w[0] += s;
                w[1] += s * q[0];
                w[2] += s * q[1];
                errs += 1;
            }
        }
        epochs = ep + 1;
        t.lazy(|| format!("epoch {}: {errs} mistakes", ep + 1), || boundary_frame(&i.pts, &y, w, sc));
        if errs == 0 {
            break;
        }
    }
    let pred: Vec<f64> = p.iter().map(|q| if w[0] + w[1] * q[0] + w[2] * q[1] > 0.0 { 1.0 } else { 0.0 }).collect();
    Ok(obj! { "accuracy" => accuracy(&pred, &y), "epochs" => epochs })
}

fn smo(i: &Input, t: &mut Tracer) -> Res {
    // Simplified SMO (Platt) for a linear soft-margin SVM.
    let (p, sc) = standardise(&i.pts);
    let y: Vec<f64> = labels(i).iter().map(|&l| if l > 0.5 { 1.0 } else { -1.0 }).collect();
    let n = p.len();
    let c = i.p("C", 1.0);
    let tol = 1e-3;
    let mut a = vec![0.0f64; n];
    let mut b = 0.0f64;
    let kf = |x: P, z: P| x[0] * z[0] + x[1] * z[1];
    let f = |a: &[f64], b: f64, x: P| (0..n).map(|k| a[k] * y[k] * kf(p[k], x)).sum::<f64>() + b;
    let mut r = Rng(i.seed ^ 0x5a0);
    let mut passes = 0;
    let mut iters = 0;
    while passes < 5 && iters < 200 {
        iters += 1;
        let mut changed = 0;
        for j in 0..n {
            let ej = f(&a, b, p[j]) - y[j];
            t.op(n as u64);
            if (y[j] * ej < -tol && a[j] < c) || (y[j] * ej > tol && a[j] > 0.0) {
                let mut k = r.below(n);
                if k == j {
                    k = (k + 1) % n;
                }
                let ek = f(&a, b, p[k]) - y[k];
                let (aj, ak) = (a[j], a[k]);
                let (lo, hi) = if y[j] != y[k] { ((ak - aj).max(0.0), c.min(c + ak - aj)) } else { ((aj + ak - c).max(0.0), c.min(aj + ak)) };
                if hi - lo < 1e-12 {
                    continue;
                }
                let eta = 2.0 * kf(p[j], p[k]) - kf(p[j], p[j]) - kf(p[k], p[k]);
                if eta >= 0.0 {
                    continue;
                }
                a[k] = (ak - y[k] * (ej - ek) / eta).clamp(lo, hi);
                if (a[k] - ak).abs() < 1e-5 {
                    continue;
                }
                a[j] = aj + y[j] * y[k] * (ak - a[k]);
                let b1 = b - ej - y[j] * (a[j] - aj) * kf(p[j], p[j]) - y[k] * (a[k] - ak) * kf(p[j], p[k]);
                let b2 = b - ek - y[j] * (a[j] - aj) * kf(p[j], p[k]) - y[k] * (a[k] - ak) * kf(p[k], p[k]);
                b = if a[j] > 0.0 && a[j] < c { b1 } else if a[k] > 0.0 && a[k] < c { b2 } else { (b1 + b2) / 2.0 };
                changed += 1;
            }
        }
        passes = if changed == 0 { passes + 1 } else { 0 };
        let w1: f64 = (0..n).map(|k| a[k] * y[k] * p[k][0]).sum();
        let w2: f64 = (0..n).map(|k| a[k] * y[k] * p[k][1]).sum();
        let yl = labels(i);
        t.lazy(|| format!("pass {iters}: {changed} pairs changed"), || boundary_frame(&i.pts, &yl, [b, w1, w2], sc));
    }
    let pred: Vec<f64> = p.iter().map(|q| if f(&a, b, *q) > 0.0 { 1.0 } else { 0.0 }).collect();
    let sv = a.iter().filter(|&&x| x > 1e-6).count();
    Ok(obj! { "accuracy" => accuracy(&pred, &labels(i)), "support_vectors" => sv })
}

fn lda(i: &Input, t: &mut Tracer) -> Res {
    // Fisher's linear discriminant: w = S_w⁻¹ (μ₁ − μ₀), threshold at the projected midpoint.
    let p = &i.pts;
    let y = labels(i);
    let mean = |c: f64| {
        let v: Vec<&P> = p.iter().zip(&y).filter(|(_, &l)| l == c).map(|(q, _)| q).collect();
        let n = v.len().max(1) as f64;
        [v.iter().map(|q| q[0]).sum::<f64>() / n, v.iter().map(|q| q[1]).sum::<f64>() / n]
    };
    let (m0, m1) = (mean(0.0), mean(1.0));
    let mut s = [0.0f64; 4];
    for (q, &l) in p.iter().zip(&y) {
        let m = if l == 1.0 { m1 } else { m0 };
        let d = [q[0] - m[0], q[1] - m[1]];
        s[0] += d[0] * d[0];
        s[1] += d[0] * d[1];
        s[3] += d[1] * d[1];
        t.op(1);
    }
    s[2] = s[1];
    let det = s[0] * s[3] - s[1] * s[2];
    if det.abs() < 1e-12 {
        return Err("singular scatter matrix".into());
    }
    let dm = [m1[0] - m0[0], m1[1] - m0[1]];
    let w = [(s[3] * dm[0] - s[1] * dm[1]) / det, (-s[2] * dm[0] + s[0] * dm[1]) / det];
    let th = (w[0] * (m0[0] + m1[0]) + w[1] * (m0[1] + m1[1])) / 2.0;
    let pred: Vec<f64> = p.iter().map(|q| if w[0] * q[0] + w[1] * q[1] > th { 1.0 } else { 0.0 }).collect();
    pl(t, || "projection direction".into(), p, &pred, &[], &[]);
    Ok(obj! { "accuracy" => accuracy(&pred, &y), "direction" => nums_json(&w) })
}

fn stump_fit(p: &[P], y: &[f64], w: &[f64], t: &mut Tracer) -> (usize, f64, f64, f64) {
    // Best (feature, threshold, polarity) by weighted error; y in {−1, 1}.
    let mut best = (0usize, 0.0, 1.0, f64::INFINITY);
    for f in 0..2 {
        let mut o: Vec<usize> = (0..p.len()).collect();
        o.sort_by(|&a, &b| p[a][f].partial_cmp(&p[b][f]).unwrap_or(std::cmp::Ordering::Equal));
        for s in 0..=o.len() {
            let th = if s == 0 { p[o[0]][f] - 1.0 } else if s == o.len() { p[o[s - 1]][f] + 1.0 } else { (p[o[s - 1]][f] + p[o[s]][f]) / 2.0 };
            for pol in [1.0, -1.0] {
                let err: f64 = (0..p.len()).filter(|&k| (if p[k][f] < th { -pol } else { pol }) != y[k]).map(|k| w[k]).sum();
                t.op(p.len() as u64);
                if err < best.3 {
                    best = (f, th, pol, err);
                }
            }
        }
    }
    best
}

fn adaboost(i: &Input, t: &mut Tracer) -> Res {
    let p = &i.pts;
    if p.len() > 400 {
        return Err("limited to 400 points (O(n²) stump search)".into());
    }
    let y: Vec<f64> = labels(i).iter().map(|&l| if l > 0.5 { 1.0 } else { -1.0 }).collect();
    let n = p.len();
    let mut w = vec![1.0 / n.max(1) as f64; n];
    let mut model = Vec::new();
    for round in 0..i.p("rounds", 20.0) as usize {
        let (f, th, pol, err) = stump_fit(p, &y, &w, t);
        let err = err.clamp(1e-10, 1.0 - 1e-10);
        let alpha = 0.5 * ((1.0 - err) / err).ln();
        model.push((f, th, pol, alpha));
        for k in 0..n {
            let h = if p[k][f] < th { -pol } else { pol };
            w[k] *= (-alpha * y[k] * h).exp();
        }
        let z: f64 = w.iter().sum();
        w.iter_mut().for_each(|x| *x /= z);
        let wl = w.clone();
        pl(t, || format!("round {}: stump on {} at {th:.1}, α = {alpha:.3}", round + 1, if f == 0 { "x" } else { "y" }), p, &wl.iter().map(|x| x * n as f64).collect::<Vec<_>>(), &[], &[]);
    }
    let pred: Vec<f64> = p.iter().map(|q| if model.iter().map(|&(f, th, pol, a)| a * if q[f] < th { -pol } else { pol }).sum::<f64>() > 0.0 { 1.0 } else { 0.0 }).collect();
    Ok(obj! { "accuracy" => accuracy(&pred, &labels(i)), "stumps" => model.len() })
}

// ---------- regression ----------

fn ols(i: &Input, t: &mut Tracer) -> Res {
    let p = &i.pts;
    let n = p.len() as f64;
    if n < 2.0 {
        return Err("needs two points".into());
    }
    let mx = p.iter().map(|q| q[0]).sum::<f64>() / n;
    let my = p.iter().map(|q| q[1]).sum::<f64>() / n;
    let sxy: f64 = p.iter().map(|q| (q[0] - mx) * (q[1] - my)).sum();
    let sxx: f64 = p.iter().map(|q| (q[0] - mx).powi(2)).sum();
    t.op(3 * p.len() as u64);
    let lam = i.p("ridge", 0.0);
    let b = sxy / (sxx + lam);
    let a = my - b * mx;
    let ss: f64 = p.iter().map(|q| (q[1] - my).powi(2)).sum();
    let res: f64 = p.iter().map(|q| (q[1] - a - b * q[0]).powi(2)).sum();
    let (lo, hi) = (p.iter().map(|q| q[0]).fold(f64::INFINITY, f64::min), p.iter().map(|q| q[0]).fold(f64::NEG_INFINITY, f64::max));
    t.lazy(|| format!("y = {a:.3} + {b:.3}x"), || Frame::Series { xy: vec![[lo, a + b * lo], [hi, a + b * hi]], marks: p.clone() });
    Ok(obj! { "intercept" => a, "slope" => b, "r2" => if ss > 0.0 { 1.0 - res / ss } else { 1.0 } })
}

fn ridge(i: &Input, t: &mut Tracer) -> Res {
    let lam = i.p("lambda", 100.0);
    ols(&i.clone().with("ridge", lam), t)
}

fn gd_regression(i: &Input, t: &mut Tracer) -> Res {
    // Batch gradient descent on standardised x for y = a + b x.
    let p = &i.pts;
    let n = p.len() as f64;
    if n < 2.0 {
        return Err("needs two points".into());
    }
    let mx = p.iter().map(|q| q[0]).sum::<f64>() / n;
    let sx = (p.iter().map(|q| (q[0] - mx).powi(2)).sum::<f64>() / n).sqrt().max(1e-12);
    let (mut a, mut b) = (0.0, 0.0);
    let lr = i.p("lr", 0.1);
    let mut curve = Vec::new();
    for it in 0..i.p("epochs", 500.0) as usize {
        let (mut ga, mut gb, mut loss) = (0.0, 0.0, 0.0);
        for q in p {
            let x = (q[0] - mx) / sx;
            let e = a + b * x - q[1];
            ga += e;
            gb += e * x;
            loss += e * e;
            t.op(1);
        }
        a -= lr * ga / n;
        b -= lr * gb / n;
        curve.push([it as f64, loss / n]);
        if it % 10 == 0 {
            t.lazy(|| format!("epoch {it}: mse {:.3}", loss / n), || Frame::Series { xy: curve.clone(), marks: vec![] });
        }
    }
    Ok(obj! { "intercept" => a - b * mx / sx, "slope" => b / sx })
}

fn pca(i: &Input, t: &mut Tracer) -> Res {
    let p = &i.pts;
    let n = p.len() as f64;
    if n < 2.0 {
        return Err("needs two points".into());
    }
    let mx = p.iter().map(|q| q[0]).sum::<f64>() / n;
    let my = p.iter().map(|q| q[1]).sum::<f64>() / n;
    let (mut a, mut b, mut c) = (0.0, 0.0, 0.0);
    for q in p {
        a += (q[0] - mx).powi(2);
        b += (q[0] - mx) * (q[1] - my);
        c += (q[1] - my).powi(2);
        t.op(3);
    }
    let cov = Mat { r: 2, c: 2, v: vec![a / (n - 1.0), b / (n - 1.0), b / (n - 1.0), c / (n - 1.0)] };
    let ev = super::num::jacobi_eigen(&cov, t);
    let l1 = ev[0];
    // Eigenvector of the largest eigenvalue.
    let v = if cov.at(0, 1).abs() > 1e-12 { [l1 - cov.at(1, 1), cov.at(0, 1)] } else if cov.at(0, 0) >= cov.at(1, 1) { [1.0, 0.0] } else { [0.0, 1.0] };
    let nv = (v[0] * v[0] + v[1] * v[1]).sqrt();
    let v = [v[0] / nv, v[1] / nv];
    let s = l1.sqrt() * 2.0;
    let mut shown = p.clone();
    shown.push([mx - v[0] * s, my - v[1] * s]);
    shown.push([mx + v[0] * s, my + v[1] * s]);
    let m = p.len();
    pl(t, || "first principal axis".into(), &shown, &[], &[], &[(m, m + 1)]);
    Ok(obj! { "variances" => nums_json(&ev), "explained" => ev[0] / (ev[0] + ev[1]).max(1e-300), "axis" => nums_json(&v) })
}

fn gboost(i: &Input, t: &mut Tracer) -> Res {
    // Least-squares gradient boosting with depth-1 regression stumps on x → y.
    let p = &i.pts;
    let n = p.len();
    if n < 2 {
        return Err("needs two points".into());
    }
    let lr = i.p("lr", 0.3);
    let mean = p.iter().map(|q| q[1]).sum::<f64>() / n as f64;
    let mut f = vec![mean; n];
    let mut o: Vec<usize> = (0..n).collect();
    o.sort_by(|&a, &b| p[a][0].partial_cmp(&p[b][0]).unwrap_or(std::cmp::Ordering::Equal));
    let mut mse0 = 0.0;
    for round in 0..i.p("rounds", 50.0) as usize {
        let r: Vec<f64> = (0..n).map(|k| p[k][1] - f[k]).collect();
        let mut best = (f64::INFINITY, 0.0, 0.0, 0.0);
        let tot: f64 = r.iter().sum();
        let mut left = 0.0;
        for s in 1..n {
            left += r[o[s - 1]];
            t.op(1);
            let (nl, nr) = (s as f64, (n - s) as f64);
            let (ml, mr) = (left / nl, (tot - left) / nr);
            let sse = -(nl * ml * ml + nr * mr * mr);
            if sse < best.0 {
                best = (sse, (p[o[s - 1]][0] + p[o[s]][0]) / 2.0, ml, mr);
            }
        }
        for k in 0..n {
            f[k] += lr * if p[k][0] < best.1 { best.2 } else { best.3 };
        }
        let mse: f64 = (0..n).map(|k| (p[k][1] - f[k]).powi(2)).sum::<f64>() / n as f64;
        if round == 0 {
            mse0 = r.iter().map(|x| x * x).sum::<f64>() / n as f64;
        }
        let curve: Vec<[f64; 2]> = o.iter().map(|&k| [p[k][0], f[k]]).collect();
        t.lazy(|| format!("round {}: mse {mse:.3}", round + 1), || Frame::Series { xy: curve, marks: p.clone() });
    }
    let mse: f64 = (0..n).map(|k| (p[k][1] - f[k]).powi(2)).sum::<f64>() / n as f64;
    Ok(obj! { "mse" => mse, "baseline_mse" => mse0 })
}

fn apriori(i: &Input, t: &mut Tracer) -> Res {
    // Transactions: windows of 4 numbers mod 6; frequent itemsets by level-wise search.
    let tx: Vec<u32> = i.nums.chunks(4).map(|c| c.iter().fold(0u32, |a, &x| a | 1 << ((x.abs() as u32) % 6))).collect();
    let minsup = (i.p("support", 0.3) * tx.len() as f64).ceil().max(1.0) as usize;
    let sup = |s: u32, t: &mut Tracer| {
        t.op(tx.len() as u64);
        tx.iter().filter(|&&x| x & s == s).count()
    };
    let mut level: Vec<u32> = (0..6).map(|k| 1u32 << k).filter(|&s| sup(s, t) >= minsup).collect();
    let mut all = level.clone();
    while !level.is_empty() {
        let mut next = Vec::new();
        for a in 0..level.len() {
            for b in a + 1..level.len() {
                let u = level[a] | level[b];
                if u.count_ones() == level[a].count_ones() + 1 && !next.contains(&u) {
                    // Every subset one smaller must be frequent.
                    let ok = (0..6).filter(|k| u >> k & 1 == 1).all(|k| level.contains(&(u & !(1 << k))));
                    if ok && sup(u, t) >= minsup {
                        next.push(u);
                    }
                }
            }
        }
        t.lazy(|| format!("{} frequent sets of size {}", next.len(), next.first().map(|s| s.count_ones()).unwrap_or(0)), || Frame::Table { rows: next.iter().map(|s| (format!("{{{}}}", (0..6).filter(|k| s >> k & 1 == 1).map(|k| k.to_string()).collect::<Vec<_>>().join(",")), sup(*s, &mut Tracer::quiet()).to_string())).collect(), hi: vec![] });
        all.extend(next.iter().copied());
        level = next;
    }
    // Check against brute force over all 63 itemsets.
    let brute = (1u32..64).filter(|&s| sup(s, &mut Tracer::quiet()) >= minsup).count();
    Ok(obj! { "frequent" => all.len(), "brute_force" => brute })
}

// ---------- probability and statistics ----------

fn shuffle(i: &Input, t: &mut Tracer) -> Res {
    let mut v = i.nums.clone();
    let mut r = Rng(i.seed ^ 0xf1);
    for k in (1..v.len()).rev() {
        let j = r.below(k + 1);
        v.swap(k, j);
        t.swap();
        t.lazy(|| format!("swap {k} with {j}"), || Frame::arr(&v, &[k, j], &[]));
    }
    Ok(obj! { "shuffled" => nums_json(&v) })
}

fn reservoir(i: &Input, t: &mut Tracer) -> Res {
    let k = (i.p("k", 5.0) as usize).max(1);
    let mut r = Rng(i.seed ^ 0x7e5);
    let mut res: Vec<f64> = Vec::new();
    for (j, &x) in i.nums.iter().enumerate() {
        if j < k {
            res.push(x);
        } else {
            let s = r.below(j + 1);
            if s < k {
                res[s] = x;
            }
        }
        t.op(1);
        t.lazy(|| format!("seen {}", j + 1), || Frame::arr(&res, &[], &[]));
    }
    Ok(obj! { "sample" => nums_json(&res) })
}

fn moments(v: &[f64]) -> (f64, f64) {
    let n = v.len().max(1) as f64;
    let m = v.iter().sum::<f64>() / n;
    (m, v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n)
}

fn hist_frame(v: &[f64], lo: f64, hi: f64, bins: usize) -> Frame {
    let mut h = vec![0.0; bins];
    for &x in v {
        if x >= lo && x < hi {
            h[((x - lo) / (hi - lo) * bins as f64) as usize] += 1.0;
        }
    }
    Frame::arr(&h, &[], &[])
}

fn box_muller(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.p("n", 20000.0) as usize).max(2);
    let mut r = Rng(i.seed ^ 0xb0);
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        let (u1, u2) = (r.f().max(1e-300), r.f());
        let rad = (-2.0 * u1.ln()).sqrt();
        v.push(rad * (std::f64::consts::TAU * u2).cos());
        v.push(rad * (std::f64::consts::TAU * u2).sin());
        t.op(2);
        if v.len() % 1000 == 0 {
            t.lazy(|| format!("{} samples", v.len()), || hist_frame(&v, -4.0, 4.0, 40));
        }
    }
    let (m, var) = moments(&v);
    Ok(obj! { "mean" => m, "variance" => var })
}

fn inverse_transform(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.p("n", 20000.0) as usize).max(1);
    let lam = i.p("rate", 2.0);
    let mut r = Rng(i.seed ^ 0x17);
    let v: Vec<f64> = (0..n).map(|_| {
        t.op(1);
        -(1.0 - r.f()).ln() / lam
    }).collect();
    t.lazy(|| "exponential samples".into(), || hist_frame(&v, 0.0, 4.0 / lam, 40));
    let (m, var) = moments(&v);
    Ok(obj! { "mean" => m, "variance" => var, "expected_mean" => 1.0 / lam })
}

fn rejection(i: &Input, t: &mut Tracer) -> Res {
    // Beta(2, 2) density 6x(1−x) ≤ 1.5 from uniform proposals.
    let n = (i.p("n", 20000.0) as usize).max(1);
    let mut r = Rng(i.seed ^ 0x2e);
    let (mut v, mut tries) = (Vec::with_capacity(n), 0);
    while v.len() < n {
        let (x, u) = (r.f(), r.f() * 1.5);
        tries += 1;
        t.cmp();
        if u <= 6.0 * x * (1.0 - x) {
            v.push(x);
        }
        if tries % 2000 == 0 {
            t.lazy(|| format!("{} accepted of {tries}", v.len()), || hist_frame(&v, 0.0, 1.0, 30));
        }
    }
    let (m, var) = moments(&v);
    Ok(obj! { "mean" => m, "variance" => var, "acceptance" => n as f64 / tries as f64 })
}

fn metropolis(i: &Input, t: &mut Tracer) -> Res {
    // Random-walk Metropolis–Hastings on a standard normal target.
    let n = (i.p("n", 50000.0) as usize).max(1);
    let step = i.p("step", 1.0);
    let mut r = Rng(i.seed ^ 0x3e7);
    let mut x = 3.0f64;
    let mut v = Vec::with_capacity(n);
    let mut acc = 0;
    for k in 0..n {
        let y = x + step * (r.f() * 2.0 - 1.0);
        t.cmp();
        if r.f().ln() < -0.5 * (y * y - x * x) {
            x = y;
            acc += 1;
        }
        v.push(x);
        if k % 1000 == 0 {
            let trail: Vec<[f64; 2]> = v.iter().enumerate().rev().take(200).map(|(j, &s)| [j as f64, s]).collect();
            t.lazy(|| format!("{k} steps"), || Frame::Series { xy: trail, marks: vec![[k as f64, x]] });
        }
    }
    let burn = n / 10;
    let (m, var) = moments(&v[burn..]);
    Ok(obj! { "mean" => m, "variance" => var, "acceptance" => acc as f64 / n as f64 })
}

fn gibbs(i: &Input, t: &mut Tracer) -> Res {
    // Bivariate normal with correlation ρ: alternate exact conditionals.
    let n = (i.p("n", 20000.0) as usize).max(1);
    let rho = i.p("rho", 0.8).clamp(-0.99, 0.99);
    let mut r = Rng(i.seed ^ 0x61b);
    let mut y = 0.0;
    let mut pts = Vec::new();
    let s = (1.0 - rho * rho).sqrt();
    for k in 0..n {
        let x = rho * y + s * r.normal();
        y = rho * x + s * r.normal();
        t.op(2);
        pts.push([x, y]);
        if k % 500 == 0 {
            let shown: Vec<P> = pts.iter().rev().take(300).copied().collect();
            pl(t, || format!("{k} sweeps"), &shown, &[], &[], &[]);
        }
    }
    let mx = pts.iter().map(|p| p[0]).sum::<f64>() / n as f64;
    let my = pts.iter().map(|p| p[1]).sum::<f64>() / n as f64;
    let cov = pts.iter().map(|p| (p[0] - mx) * (p[1] - my)).sum::<f64>() / n as f64;
    let vx = pts.iter().map(|p| (p[0] - mx).powi(2)).sum::<f64>() / n as f64;
    let vy = pts.iter().map(|p| (p[1] - my).powi(2)).sum::<f64>() / n as f64;
    Ok(obj! { "correlation" => cov / (vx * vy).sqrt() })
}

fn em_gmm(i: &Input, t: &mut Tracer) -> Res {
    // Two-component 1-D Gaussian mixture fitted to the numbers (or to a generated mix).
    let v: Vec<f64> = if i.nums.len() >= 10 && i.p("generated", 0.0) == 0.0 {
        i.nums.clone()
    } else {
        let mut r = Rng(i.seed ^ 0xe3);
        (0..2000).map(|k| if k % 3 == 0 { 2.0 + 0.5 * r.normal() } else { 6.0 + 1.0 * r.normal() }).collect()
    };
    let n = v.len() as f64;
    let (lo, hi) = (v.iter().copied().fold(f64::INFINITY, f64::min), v.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let (mut mu, mut sd, mut pi) = ([lo + (hi - lo) * 0.25, lo + (hi - lo) * 0.75], [(hi - lo) / 4.0 + 1e-6; 2], [0.5, 0.5]);
    let pdf = |x: f64, m: f64, s: f64| (-(x - m).powi(2) / (2.0 * s * s)).exp() / (s * (std::f64::consts::TAU).sqrt());
    let mut ll_old = f64::NEG_INFINITY;
    let mut it = 0;
    for _ in 0..500 {
        it += 1;
        let mut rsum = [0.0; 2];
        let mut msum = [0.0; 2];
        let mut ll = 0.0;
        let resp: Vec<f64> = v.iter().map(|&x| {
            let a = pi[0] * pdf(x, mu[0], sd[0]);
            let b = pi[1] * pdf(x, mu[1], sd[1]);
            ll += (a + b).max(1e-300).ln();
            a / (a + b).max(1e-300)
        }).collect();
        t.op(v.len() as u64 * 4);
        for (k, &x) in v.iter().enumerate() {
            rsum[0] += resp[k];
            rsum[1] += 1.0 - resp[k];
            msum[0] += resp[k] * x;
            msum[1] += (1.0 - resp[k]) * x;
        }
        for c in 0..2 {
            mu[c] = msum[c] / rsum[c].max(1e-300);
            let w: f64 = v.iter().enumerate().map(|(k, &x)| if c == 0 { resp[k] } else { 1.0 - resp[k] } * (x - mu[c]).powi(2)).sum();
            sd[c] = (w / rsum[c].max(1e-300)).sqrt().max(1e-3);
            pi[c] = rsum[c] / n;
        }
        let curve: Vec<[f64; 2]> = (0..=100).map(|j| {
            let x = lo + (hi - lo) * j as f64 / 100.0;
            [x, pi[0] * pdf(x, mu[0], sd[0]) + pi[1] * pdf(x, mu[1], sd[1])]
        }).collect();
        t.lazy(|| format!("log-likelihood {ll:.3}"), || Frame::Series { xy: curve, marks: vec![[mu[0], 0.0], [mu[1], 0.0]] });
        if (ll - ll_old).abs() < 1e-9 * ll.abs() {
            break;
        }
        ll_old = ll;
    }
    let (a, b) = if mu[0] <= mu[1] { (0, 1) } else { (1, 0) };
    Ok(obj! { "means" => nums_json(&[mu[a], mu[b]]), "sds" => nums_json(&[sd[a], sd[b]]), "weights" => nums_json(&[pi[a], pi[b]]), "iterations" => it })
}

fn bootstrap(i: &Input, t: &mut Tracer) -> Res {
    let v = &i.nums;
    if v.is_empty() {
        return Err("empty".into());
    }
    let b = (i.p("resamples", 2000.0) as usize).max(10);
    let mut r = Rng(i.seed ^ 0xb5);
    let mut means: Vec<f64> = (0..b).map(|_| {
        t.op(v.len() as u64);
        (0..v.len()).map(|_| v[r.below(v.len())]).sum::<f64>() / v.len() as f64
    }).collect();
    means.sort_by(f64::total_cmp);
    let (lo, hi) = (means[b * 25 / 1000], means[(b * 975 / 1000).min(b - 1)]);
    t.lazy(|| "bootstrap distribution of the mean".into(), || hist_frame(&means, means[0], means[b - 1] + 1e-9, 30));
    Ok(obj! { "mean" => v.iter().sum::<f64>() / v.len() as f64, "ci95" => nums_json(&[lo, hi]) })
}

fn permutation_test(i: &Input, t: &mut Tracer) -> Res {
    // Two groups: first half vs second half of the numbers; difference in means.
    let v = &i.nums;
    let h = v.len() / 2;
    if h == 0 {
        return Err("needs at least two numbers".into());
    }
    let diff = |a: &[f64], b: &[f64]| (a.iter().sum::<f64>() / a.len() as f64 - b.iter().sum::<f64>() / b.len() as f64).abs();
    let obs = diff(&v[..h], &v[h..]);
    let mut r = Rng(i.seed ^ 0x9e7);
    let m = (i.p("permutations", 2000.0) as usize).max(10);
    let mut w = v.clone();
    let mut ge = 0;
    let mut ds = Vec::new();
    for _ in 0..m {
        for k in (1..w.len()).rev() {
            w.swap(k, r.below(k + 1));
        }
        let d = diff(&w[..h], &w[h..]);
        t.op(w.len() as u64);
        ds.push(d);
        if d >= obs - 1e-12 {
            ge += 1;
        }
    }
    t.lazy(|| format!("observed {obs:.3}"), || hist_frame(&ds, 0.0, ds.iter().copied().fold(obs, f64::max) + 1e-9, 30));
    Ok(obj! { "observed" => obs, "p_value" => (ge + 1) as f64 / (m + 1) as f64 })
}

fn welford(i: &Input, t: &mut Tracer) -> Res {
    let (mut n, mut mean, mut m2) = (0.0, 0.0, 0.0);
    let mut trail = Vec::new();
    for &x in &i.nums {
        n += 1.0;
        let d = x - mean;
        mean += d / n;
        m2 += d * (x - mean);
        t.op(3);
        trail.push([n, mean]);
        t.lazy(|| format!("mean {mean:.4}, variance {:.4}", if n > 1.0 { m2 / (n - 1.0) } else { 0.0 }), || Frame::Series { xy: trail.clone(), marks: vec![] });
    }
    Ok(obj! { "mean" => mean, "variance" => if n > 1.0 { m2 / (n - 1.0) } else { 0.0 } })
}

fn kahan(i: &Input, t: &mut Tracer) -> Res {
    // Sum 0.1 n times (or the numbers): naive vs compensated.
    let v: Vec<f64> = if i.nums.is_empty() || i.p("tenths", 1.0) > 0.0 { vec![0.1; (i.p("n", 1e6) as usize).max(1)] } else { i.nums.clone() };
    let (mut s, mut c) = (0.0f64, 0.0f64);
    let mut naive = 0.0f64;
    for (k, &x) in v.iter().enumerate() {
        let y = x - c;
        let tt = s + y;
        c = (tt - s) - y;
        s = tt;
        naive += x;
        t.op(4);
        if k % (v.len() / 50).max(1) == 0 {
            t.lazy(|| format!("after {k}: naive {naive}, compensated {s}"), || Frame::Table { rows: vec![("naive".into(), format!("{naive:.17}")), ("Kahan".into(), format!("{s:.17}")), ("compensation".into(), format!("{c:e}"))], hi: vec![] });
        }
    }
    Ok(obj! { "kahan" => s, "naive" => naive, "count" => v.len() })
}

fn alias(i: &Input, t: &mut Tracer) -> Res {
    // Vose's alias method for weights = the numbers + 1; checks empirical frequencies.
    let w: Vec<f64> = if i.nums.is_empty() { vec![1.0, 2.0, 3.0, 4.0] } else { i.nums.iter().map(|x| x.abs() + 1.0).collect() };
    let n = w.len();
    let tot: f64 = w.iter().sum();
    let mut prob: Vec<f64> = w.iter().map(|x| x * n as f64 / tot).collect();
    let mut al = vec![0usize; n];
    let (mut small, mut large): (Vec<usize>, Vec<usize>) = (0..n).partition(|&k| prob[k] < 1.0);
    while let (Some(s), Some(&l)) = (small.pop(), large.last()) {
        al[s] = l;
        prob[l] -= 1.0 - prob[s];
        t.op(1);
        if prob[l] < 1.0 {
            large.pop();
            small.push(l);
        }
    }
    for k in large.into_iter().chain(small) {
        prob[k] = 1.0;
    }
    t.lazy(|| "alias table".into(), || Frame::arr(&prob, &[], &[]));
    let mut r = Rng(i.seed ^ 0xa1);
    let draws = (i.p("draws", 100000.0) as usize).max(1);
    let mut cnt = vec![0.0; n];
    for _ in 0..draws {
        let k = r.below(n);
        cnt[if r.f() < prob[k] { k } else { al[k] }] += 1.0;
        t.op(1);
    }
    let err = (0..n).map(|k| (cnt[k] / draws as f64 - w[k] / tot).abs()).fold(0.0, f64::max);
    Ok(obj! { "max_frequency_error" => err })
}

fn lcg(i: &Input, t: &mut Tracer) -> Res {
    // Numerical Recipes LCG: x ← 1664525 x + 1013904223 (mod 2³²).
    let mut x = i.p("seed", 0.0) as u32;
    let mut out = Vec::new();
    for _ in 0..(i.p("n", 10.0) as usize).min(100_000) {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        out.push(x as f64);
        t.op(1);
        t.lazy(|| format!("x = {x}"), || Frame::arr(&out, &[out.len() - 1], &[]));
    }
    Ok(obj! { "values" => Json::Array(out.iter().take(20).map(|&x| Json::from(x as u64)).collect()) })
}

fn xorshift(i: &Input, t: &mut Tracer) -> Res {
    let mut x = (i.p("seed", 88172645463325252.0) as u64).max(1);
    let mut out = Vec::new();
    for _ in 0..(i.p("n", 10.0) as usize).min(100_000) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        out.push(x);
        t.op(3);
        t.lazy(|| format!("x = {x}"), || Frame::arr(&out.iter().map(|&v| (v >> 11) as f64 / (1u64 << 53) as f64).collect::<Vec<_>>(), &[out.len() - 1], &[]));
    }
    Ok(obj! { "values" => Json::Array(out.iter().take(20).map(|&x| Json::from(x.to_string())).collect()) })
}

pub fn mt19937(seed: u32, n: usize, t: &mut Tracer) -> Vec<u32> {
    let mut mt = [0u32; 624];
    mt[0] = seed;
    for k in 1..624 {
        mt[k] = 1_812_433_253u32.wrapping_mul(mt[k - 1] ^ (mt[k - 1] >> 30)).wrapping_add(k as u32);
    }
    let mut idx = 624;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        if idx >= 624 {
            for k in 0..624 {
                let y = (mt[k] & 0x8000_0000) | (mt[(k + 1) % 624] & 0x7fff_ffff);
                mt[k] = mt[(k + 397) % 624] ^ (y >> 1) ^ if y & 1 == 1 { 0x9908_b0df } else { 0 };
            }
            idx = 0;
            t.op(624);
        }
        let mut y = mt[idx];
        idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        out.push(y);
    }
    out
}

fn mt_e(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.p("n", 10.0) as usize).min(100_000);
    let v = mt19937(i.p("seed", 5489.0) as u32, n, t);
    t.lazy(|| "outputs".into(), || Frame::arr(&v.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "values" => Json::Array(v.iter().take(20).map(|&x| Json::from(x as u64)).collect()) })
}

fn kde(i: &Input, t: &mut Tracer) -> Res {
    let v = &i.nums;
    let n = v.len();
    if n < 2 {
        return Err("needs two numbers".into());
    }
    let (m, var) = moments(v);
    let _ = m;
    // Silverman's rule of thumb.
    let h = i.p("bandwidth", 1.06 * var.sqrt() * (n as f64).powf(-0.2)).max(1e-9);
    let (lo, hi) = (v.iter().copied().fold(f64::INFINITY, f64::min) - 3.0 * h, v.iter().copied().fold(f64::NEG_INFINITY, f64::max) + 3.0 * h);
    let curve: Vec<[f64; 2]> = (0..=200).map(|j| {
        let x = lo + (hi - lo) * j as f64 / 200.0;
        t.op(n as u64);
        [x, v.iter().map(|&s| (-(x - s).powi(2) / (2.0 * h * h)).exp()).sum::<f64>() / (n as f64 * h * std::f64::consts::TAU.sqrt())]
    }).collect();
    let area: f64 = curve.windows(2).map(|w| (w[1][0] - w[0][0]) * (w[0][1] + w[1][1]) / 2.0).sum();
    t.step("density estimate", Frame::Series { xy: curve, marks: v.iter().map(|&x| [x, 0.0]).collect() });
    Ok(obj! { "bandwidth" => h, "area" => area })
}

fn running_median(i: &Input, t: &mut Tracer) -> Res {
    use super::sort::OrdF;
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let mut lo: BinaryHeap<OrdF> = BinaryHeap::new();
    let mut hi: BinaryHeap<Reverse<OrdF>> = BinaryHeap::new();
    let mut out = Vec::new();
    for &x in &i.nums {
        t.cmp();
        if lo.peek().is_none_or(|m| x <= m.0) {
            lo.push(OrdF(x));
        } else {
            hi.push(Reverse(OrdF(x)));
        }
        if lo.len() > hi.len() + 1 {
            hi.push(Reverse(lo.pop().unwrap()));
        } else if hi.len() > lo.len() {
            lo.push(hi.pop().unwrap().0);
        }
        t.op(2);
        let m = if lo.len() > hi.len() { lo.peek().unwrap().0 } else { (lo.peek().unwrap().0 + hi.peek().unwrap().0 .0) / 2.0 };
        out.push(m);
        t.lazy(|| format!("median {m}"), || Frame::arr(&out, &[out.len() - 1], &[]));
    }
    Ok(obj! { "medians" => nums_json(&out) })
}

// ---------- optimisation ----------

/// Test functions (parameter `f`): 0 bowl (x−3)² + 10(y+1)², 1 Rosenbrock, 2 Rastrigin (2-D).
pub fn obj_f(k: usize, x: P) -> (f64, P) {
    match k {
        1 => {
            let (a, b) = (1.0 - x[0], x[1] - x[0] * x[0]);
            (a * a + 100.0 * b * b, [-2.0 * a - 400.0 * x[0] * b, 200.0 * b])
        }
        2 => {
            let pi2 = std::f64::consts::TAU;
            (20.0 + x[0] * x[0] - 10.0 * (pi2 * x[0]).cos() + x[1] * x[1] - 10.0 * (pi2 * x[1]).cos(), [2.0 * x[0] + 10.0 * pi2 * (pi2 * x[0]).sin(), 2.0 * x[1] + 10.0 * pi2 * (pi2 * x[1]).sin()])
        }
        _ => ((x[0] - 3.0).powi(2) + 10.0 * (x[1] + 1.0).powi(2), [2.0 * (x[0] - 3.0), 20.0 * (x[1] + 1.0)]),
    }
}

fn opt_out(k: usize, x: P, it: usize) -> Res {
    Ok(obj! { "x" => nums_json(&x), "value" => obj_f(k, x).0, "iterations" => it })
}

fn path_frame(path: &[P]) -> Frame {
    Frame::Points { pts: path.to_vec(), path: (0..path.len()).collect(), segs: vec![], hi: vec![path.len().saturating_sub(1)], label: vec![] }
}

fn fopt(i: &Input) -> (usize, P) {
    ((i.p("f", 0.0) as usize).min(2), [i.p("x0", -2.0), i.p("y0", 2.0)])
}

fn first_order(i: &Input, t: &mut Tracer, kind: &str) -> Res {
    let (k, mut x) = fopt(i);
    let lr = i.p("lr", match kind { "adagrad" => 0.5, "rmsprop" | "adam" => 0.05, _ => if k == 1 { 0.001 } else { 0.04 } });
    let (b1, b2, eps) = (0.9, 0.999, 1e-8);
    let (mut v, mut m, mut s) = ([0.0; 2], [0.0; 2], [0.0; 2]);
    let mut path = vec![x];
    let iters = i.p("iterations", 2000.0) as usize;
    for it in 1..=iters {
        let look = if kind == "nesterov" { [x[0] - 0.9 * v[0], x[1] - 0.9 * v[1]] } else { x };
        let (_, g) = obj_f(k, look);
        t.op(1);
        for d in 0..2 {
            match kind {
                "momentum" | "nesterov" => {
                    v[d] = 0.9 * v[d] + lr * g[d];
                    x[d] -= v[d];
                }
                "adagrad" => {
                    s[d] += g[d] * g[d];
                    x[d] -= lr * g[d] / (s[d].sqrt() + eps);
                }
                "rmsprop" => {
                    s[d] = 0.9 * s[d] + 0.1 * g[d] * g[d];
                    x[d] -= lr * g[d] / (s[d].sqrt() + eps);
                }
                "adam" => {
                    m[d] = b1 * m[d] + (1.0 - b1) * g[d];
                    s[d] = b2 * s[d] + (1.0 - b2) * g[d] * g[d];
                    let mh = m[d] / (1.0 - b1.powi(it as i32));
                    let sh = s[d] / (1.0 - b2.powi(it as i32));
                    x[d] -= lr * mh / (sh.sqrt() + eps);
                }
                _ => x[d] -= lr * g[d],
            }
        }
        if !x[0].is_finite() || !x[1].is_finite() {
            return Err("diverged: lower the learning rate".into());
        }
        if it % 5 == 0 {
            path.push(x);
            t.lazy(|| format!("step {it}: f = {:.6}", obj_f(k, x).0), || path_frame(&path));
        }
        if obj_f(k, x).1.iter().all(|g| g.abs() < 1e-10) {
            return opt_out(k, x, it);
        }
    }
    opt_out(k, x, iters)
}

fn gd(i: &Input, t: &mut Tracer) -> Res {
    first_order(i, t, "gd")
}
fn momentum(i: &Input, t: &mut Tracer) -> Res {
    first_order(i, t, "momentum")
}
fn nesterov(i: &Input, t: &mut Tracer) -> Res {
    first_order(i, t, "nesterov")
}
fn adagrad(i: &Input, t: &mut Tracer) -> Res {
    first_order(i, t, "adagrad")
}
fn rmsprop(i: &Input, t: &mut Tracer) -> Res {
    first_order(i, t, "rmsprop")
}
fn adam(i: &Input, t: &mut Tracer) -> Res {
    first_order(i, t, "adam")
}

fn hessian(k: usize, x: P) -> [f64; 4] {
    match k {
        1 => [2.0 - 400.0 * (x[1] - x[0] * x[0]) + 800.0 * x[0] * x[0], -400.0 * x[0], -400.0 * x[0], 200.0],
        2 => {
            let pi2 = std::f64::consts::TAU;
            [2.0 + 10.0 * pi2 * pi2 * (pi2 * x[0]).cos(), 0.0, 0.0, 2.0 + 10.0 * pi2 * pi2 * (pi2 * x[1]).cos()]
        }
        _ => [2.0, 0.0, 0.0, 20.0],
    }
}

fn newton_opt(i: &Input, t: &mut Tracer) -> Res {
    let (k, mut x) = fopt(i);
    let mut path = vec![x];
    for it in 1..=100 {
        let (_, g) = obj_f(k, x);
        let h = hessian(k, x);
        let det = h[0] * h[3] - h[1] * h[2];
        if det.abs() < 1e-14 {
            return Err("singular Hessian".into());
        }
        let d = [(h[3] * g[0] - h[1] * g[1]) / det, (-h[2] * g[0] + h[0] * g[1]) / det];
        x = [x[0] - d[0], x[1] - d[1]];
        t.op(1);
        path.push(x);
        t.lazy(|| format!("Newton step {it}"), || path_frame(&path));
        if d[0].abs() + d[1].abs() < 1e-14 {
            return opt_out(k, x, it);
        }
    }
    opt_out(k, x, 100)
}

fn line_search(k: usize, x: P, d: P, g: P) -> f64 {
    // Backtracking (Armijo).
    let f0 = obj_f(k, x).0;
    let slope = g[0] * d[0] + g[1] * d[1];
    let mut a = 1.0;
    for _ in 0..60 {
        if obj_f(k, [x[0] + a * d[0], x[1] + a * d[1]]).0 <= f0 + 1e-4 * a * slope {
            break;
        }
        a *= 0.5;
    }
    a
}

fn bfgs(i: &Input, t: &mut Tracer) -> Res {
    let (k, mut x) = fopt(i);
    let mut h = [1.0, 0.0, 0.0, 1.0];
    let mut path = vec![x];
    let mut g = obj_f(k, x).1;
    for it in 1..=500 {
        let d = [-(h[0] * g[0] + h[1] * g[1]), -(h[2] * g[0] + h[3] * g[1])];
        let a = line_search(k, x, d, g);
        let s = [a * d[0], a * d[1]];
        let nx = [x[0] + s[0], x[1] + s[1]];
        let ng = obj_f(k, nx).1;
        let y = [ng[0] - g[0], ng[1] - g[1]];
        let sy = s[0] * y[0] + s[1] * y[1];
        t.op(10);
        if sy > 1e-14 {
            let rho = 1.0 / sy;
            // H ← (I − ρ s yᵀ) H (I − ρ y sᵀ) + ρ s sᵀ
            let a1 = [1.0 - rho * s[0] * y[0], -rho * s[0] * y[1], -rho * s[1] * y[0], 1.0 - rho * s[1] * y[1]];
            let mm = |p: [f64; 4], q: [f64; 4]| [p[0] * q[0] + p[1] * q[2], p[0] * q[1] + p[1] * q[3], p[2] * q[0] + p[3] * q[2], p[2] * q[1] + p[3] * q[3]];
            let a2 = [a1[0], a1[2], a1[1], a1[3]];
            let hh = mm(mm(a1, h), a2);
            h = [hh[0] + rho * s[0] * s[0], hh[1] + rho * s[0] * s[1], hh[2] + rho * s[1] * s[0], hh[3] + rho * s[1] * s[1]];
        }
        x = nx;
        g = ng;
        path.push(x);
        t.lazy(|| format!("iteration {it}: f = {:.3e}", obj_f(k, x).0), || path_frame(&path));
        if g[0].abs() + g[1].abs() < 1e-10 {
            return opt_out(k, x, it);
        }
    }
    opt_out(k, x, 500)
}

fn nelder_mead(i: &Input, t: &mut Tracer) -> Res {
    let (k, x0) = fopt(i);
    let f = |x: P| obj_f(k, x).0;
    let mut s = [x0, [x0[0] + 1.0, x0[1]], [x0[0], x0[1] + 1.0]];
    let mut it = 0;
    while it < 2000 {
        it += 1;
        s.sort_by(|a, b| f(*a).partial_cmp(&f(*b)).unwrap_or(std::cmp::Ordering::Equal));
        t.op(3);
        if (f(s[2]) - f(s[0])).abs() < 1e-14 {
            break;
        }
        let c = [(s[0][0] + s[1][0]) / 2.0, (s[0][1] + s[1][1]) / 2.0];
        let at = |a: f64| [c[0] + a * (s[2][0] - c[0]), c[1] + a * (s[2][1] - c[1])];
        let r = at(-1.0);
        if f(r) < f(s[0]) {
            let e = at(-2.0);
            s[2] = if f(e) < f(r) { e } else { r };
        } else if f(r) < f(s[1]) {
            s[2] = r;
        } else {
            let ct = if f(r) < f(s[2]) { at(-0.5) } else { at(0.5) };
            if f(ct) < f(s[2]).min(f(r)) {
                s[2] = ct;
            } else {
                for j in 1..3 {
                    s[j] = [(s[0][0] + s[j][0]) / 2.0, (s[0][1] + s[j][1]) / 2.0];
                }
            }
        }
        let tri = s.to_vec();
        t.lazy(|| format!("simplex, best {:.3e}", f(s[0])), || Frame::Points { pts: tri, path: vec![0, 1, 2], segs: vec![], hi: vec![0], label: vec![] });
    }
    s.sort_by(|a, b| f(*a).partial_cmp(&f(*b)).unwrap_or(std::cmp::Ordering::Equal));
    opt_out(k, s[0], it)
}

fn coordinate_descent(i: &Input, t: &mut Tracer) -> Res {
    // Exact line minimisation along each axis by golden-section search.
    let (k, mut x) = fopt(i);
    let mut path = vec![x];
    for it in 1..=200 {
        let old = x;
        for d in 0..2 {
            let g = |v: f64| {
                let mut y = x;
                y[d] = v;
                obj_f(k, y).0
            };
            let (mut a, mut b) = (x[d] - 10.0, x[d] + 10.0);
            let r = (5f64.sqrt() - 1.0) / 2.0;
            for _ in 0..80 {
                let (c, e) = (b - r * (b - a), a + r * (b - a));
                t.op(2);
                if g(c) < g(e) {
                    b = e;
                } else {
                    a = c;
                }
            }
            x[d] = (a + b) / 2.0;
            path.push(x);
        }
        t.lazy(|| format!("sweep {it}"), || path_frame(&path));
        if (x[0] - old[0]).abs() + (x[1] - old[1]).abs() < 1e-12 {
            return opt_out(k, x, it);
        }
    }
    opt_out(k, x, 200)
}

fn golden(i: &Input, t: &mut Tracer) -> Res {
    // Minimum of f(x) = (x − 2)² + 1 + 0.5 sin(3x) on [a, b] (unimodal on the default range).
    let f = |x: f64| (x - 2.0).powi(2) + 1.0 + 0.5 * (3.0 * x).sin();
    let (mut a, mut b) = (i.p("a", 0.0), i.p("b", 4.0));
    let r = (5f64.sqrt() - 1.0) / 2.0;
    let curve: Vec<[f64; 2]> = (0..=100).map(|j| {
        let x = a + (b - a) * j as f64 / 100.0;
        [x, f(x)]
    }).collect();
    let mut it = 0;
    while b - a > 1e-10 && it < 200 {
        let (c, d) = (b - r * (b - a), a + r * (b - a));
        t.op(2);
        it += 1;
        t.lazy(|| format!("[{a:.6}, {b:.6}]"), || Frame::Series { xy: curve.clone(), marks: vec![[c, f(c)], [d, f(d)]] });
        if f(c) < f(d) {
            b = d;
        } else {
            a = c;
        }
    }
    let x = (a + b) / 2.0;
    Ok(obj! { "x" => x, "value" => f(x), "iterations" => it })
}

fn annealing(i: &Input, t: &mut Tracer) -> Res {
    let k = (i.p("f", 2.0) as usize).min(2);
    let mut r = Rng(i.seed ^ 0x5a);
    let mut x = [i.p("x0", 4.0), i.p("y0", 4.0)];
    let mut fx = obj_f(k, x).0;
    let mut best = (fx, x);
    let mut temp = i.p("t0", 10.0);
    let steps = i.p("steps", 20000.0) as usize;
    let mut path = vec![x];
    for it in 0..steps {
        let y = [x[0] + r.normal() * 0.5, x[1] + r.normal() * 0.5];
        let fy = obj_f(k, y).0;
        t.cmp();
        if fy < fx || r.f() < ((fx - fy) / temp).exp() {
            x = y;
            fx = fy;
            if fx < best.0 {
                best = (fx, x);
            }
        }
        temp *= 0.9995;
        if it % 200 == 0 {
            path.push(x);
            t.lazy(|| format!("temperature {temp:.4}, best {:.4}", best.0), || path_frame(&path));
        }
    }
    opt_out(k, best.1, steps)
}

fn hill_climb(i: &Input, t: &mut Tracer) -> Res {
    let k = (i.p("f", 0.0) as usize).min(2);
    let mut x = [i.p("x0", -2.0), i.p("y0", 2.0)];
    let mut step = 1.0;
    let mut path = vec![x];
    let mut it = 0;
    while step > 1e-9 && it < 100_000 {
        it += 1;
        let f0 = obj_f(k, x).0;
        let mut moved = false;
        for d in [[step, 0.0], [-step, 0.0], [0.0, step], [0.0, -step]] {
            let y = [x[0] + d[0], x[1] + d[1]];
            t.cmp();
            if obj_f(k, y).0 < f0 {
                x = y;
                moved = true;
                break;
            }
        }
        if !moved {
            step /= 2.0;
        }
        path.push(x);
        if it % 10 == 0 {
            t.lazy(|| format!("step size {step}"), || path_frame(&path));
        }
    }
    opt_out(k, x, it)
}

fn pso(i: &Input, t: &mut Tracer) -> Res {
    let k = (i.p("f", 2.0) as usize).min(2);
    let mut r = Rng(i.seed ^ 0x950);
    let n = (i.p("particles", 30.0) as usize).max(2);
    let mut x: Vec<P> = (0..n).map(|_| [r.f() * 10.0 - 5.0, r.f() * 10.0 - 5.0]).collect();
    let mut v: Vec<P> = vec![[0.0, 0.0]; n];
    let mut pb = x.clone();
    let mut gb = *x.iter().min_by(|a, b| obj_f(k, **a).0.partial_cmp(&obj_f(k, **b).0).unwrap_or(std::cmp::Ordering::Equal)).unwrap();
    for it in 0..i.p("iterations", 200.0) as usize {
        for j in 0..n {
            for d in 0..2 {
                v[j][d] = 0.72 * v[j][d] + 1.49 * r.f() * (pb[j][d] - x[j][d]) + 1.49 * r.f() * (gb[d] - x[j][d]);
                x[j][d] += v[j][d];
            }
            t.op(1);
            if obj_f(k, x[j]).0 < obj_f(k, pb[j]).0 {
                pb[j] = x[j];
                if obj_f(k, x[j]).0 < obj_f(k, gb).0 {
                    gb = x[j];
                }
            }
        }
        let shown = x.clone();
        pl(t, || format!("iteration {it}: best {:.4}", obj_f(k, gb).0), &shown, &[], &[], &[]);
    }
    opt_out(k, gb, i.p("iterations", 200.0) as usize)
}

fn differential_evolution(i: &Input, t: &mut Tracer) -> Res {
    let k = (i.p("f", 2.0) as usize).min(2);
    let mut r = Rng(i.seed ^ 0xde);
    let n = (i.p("population", 30.0) as usize).max(4);
    let mut pop: Vec<P> = (0..n).map(|_| [r.f() * 10.0 - 5.0, r.f() * 10.0 - 5.0]).collect();
    let gens = i.p("generations", 200.0) as usize;
    for g in 0..gens {
        for j in 0..n {
            let (mut a, mut b, mut c) = (r.below(n), r.below(n), r.below(n));
            while a == j {
                a = r.below(n);
            }
            while b == j || b == a {
                b = r.below(n);
            }
            while c == j || c == a || c == b {
                c = r.below(n);
            }
            let jr = r.below(2);
            let mut y = pop[j];
            for d in 0..2 {
                if r.f() < 0.9 || d == jr {
                    y[d] = pop[a][d] + 0.8 * (pop[b][d] - pop[c][d]);
                }
            }
            t.cmp();
            if obj_f(k, y).0 <= obj_f(k, pop[j]).0 {
                pop[j] = y;
            }
        }
        let shown = pop.clone();
        pl(t, || format!("generation {g}"), &shown, &[], &[], &[]);
    }
    let best = *pop.iter().min_by(|a, b| obj_f(k, **a).0.partial_cmp(&obj_f(k, **b).0).unwrap_or(std::cmp::Ordering::Equal)).unwrap();
    opt_out(k, best, gens)
}

fn genetic(i: &Input, t: &mut Tracer) -> Res {
    // OneMax: maximise the number of 1 bits; tournament selection, one-point crossover, mutation.
    let len = (i.p("bits", 40.0) as usize).clamp(1, 512);
    let n = (i.p("population", 40.0) as usize).max(2);
    let mut r = Rng(i.seed ^ 0x9a);
    let mut pop: Vec<Vec<u8>> = (0..n).map(|_| (0..len).map(|_| (r.next() & 1) as u8).collect()).collect();
    let fit = |g: &[u8]| g.iter().map(|&b| b as usize).sum::<usize>();
    let mut gen = 0;
    while gen < i.p("generations", 300.0) as usize {
        let best = pop.iter().map(|g| fit(g)).max().unwrap();
        if best == len {
            break;
        }
        let mut next = Vec::with_capacity(n);
        // Elitism: keep the best.
        next.push(pop.iter().max_by_key(|g| fit(g)).unwrap().clone());
        while next.len() < n {
            let pick = |r: &mut Rng, t: &mut Tracer| {
                let (a, b) = (r.below(n), r.below(n));
                t.cmp();
                if fit(&pop[a]) >= fit(&pop[b]) { a } else { b }
            };
            let (a, b) = (pick(&mut r, t), pick(&mut r, t));
            let cut = r.below(len);
            let mut child: Vec<u8> = pop[a][..cut].iter().chain(&pop[b][cut..]).copied().collect();
            for bit in child.iter_mut() {
                if r.f() < 1.0 / len as f64 {
                    *bit ^= 1;
                }
            }
            t.op(len as u64);
            next.push(child);
        }
        pop = next;
        gen += 1;
        let fits: Vec<f64> = pop.iter().map(|g| fit(g) as f64).collect();
        t.lazy(|| format!("generation {gen}: best {best}"), || Frame::arr(&fits, &[], &[]));
    }
    let best = pop.iter().map(|g| fit(g)).max().unwrap();
    Ok(obj! { "best" => best, "bits" => len, "generations" => gen })
}

fn simplex(i: &Input, t: &mut Tracer) -> Res {
    // maximise cᵀx subject to A x ≤ b, x ≥ 0 (b ≥ 0), dense tableau with Bland's rule.
    // Default: max 3x + 5y with x ≤ 4, 2y ≤ 12, 3x + 2y ≤ 18 (optimum 36 at (2, 6)).
    let (a, b, c): (Vec<Vec<f64>>, Vec<f64>, Vec<f64>) = if i.mat.r > 0 && i.mat.c > 1 {
        let n = i.mat.c - 1;
        (i.mat.rows().iter().map(|r| r[..n].to_vec()).collect(), i.mat.rows().iter().map(|r| r[n]).collect(), if i.rhs.len() == n { i.rhs.clone() } else { vec![1.0; n] })
    } else {
        (vec![vec![1.0, 0.0], vec![0.0, 2.0], vec![3.0, 2.0]], vec![4.0, 12.0, 18.0], vec![3.0, 5.0])
    };
    if b.iter().any(|&x| x < 0.0) {
        return Err("needs b ≥ 0 (no phase one here)".into());
    }
    let (m, n) = (a.len(), c.len());
    let w = n + m + 1;
    let mut tb = vec![0.0; (m + 1) * w];
    for r in 0..m {
        for k in 0..n {
            tb[r * w + k] = a[r][k];
        }
        tb[r * w + n + r] = 1.0;
        tb[r * w + w - 1] = b[r];
    }
    for k in 0..n {
        tb[m * w + k] = -c[k];
    }
    let mut basis: Vec<usize> = (n..n + m).collect();
    for it in 0..1000 {
        let Some(e) = (0..w - 1).find(|&k| tb[m * w + k] < -1e-12) else {
            let mut x = vec![0.0; n];
            for (r, &bv) in basis.iter().enumerate() {
                if bv < n {
                    x[bv] = tb[r * w + w - 1];
                }
            }
            return Ok(obj! { "optimum" => tb[m * w + w - 1], "x" => nums_json(&x), "pivots" => it });
        };
        let mut lv = None;
        for r in 0..m {
            t.cmp();
            if tb[r * w + e] > 1e-12 {
                let ratio = tb[r * w + w - 1] / tb[r * w + e];
                if lv.is_none_or(|(_, best, bi): (usize, f64, usize)| ratio < best - 1e-12 || ((ratio - best).abs() <= 1e-12 && basis[r] < bi)) {
                    lv = Some((r, ratio, basis[r]));
                }
            }
        }
        let Some((l, _, _)) = lv else { return Ok(obj! { "optimum" => Json::Null, "note" => "unbounded" }) };
        let pv = tb[l * w + e];
        for k in 0..w {
            tb[l * w + k] /= pv;
        }
        for r in 0..=m {
            if r != l {
                let f = tb[r * w + e];
                for k in 0..w {
                    tb[r * w + k] -= f * tb[l * w + k];
                    t.op(1);
                }
            }
        }
        basis[l] = e;
        t.lazy(|| format!("pivot on row {l}, column {e}"), || Frame::Matrix { m: Mat { r: m + 1, c: w, v: tb.clone() }, hi: vec![(l, e)] });
    }
    Err("too many pivots".into())
}

pub fn entries() -> Vec<Entry> {
    let ml = "machine learning";
    let st = "probability and statistics";
    let op = "optimisation";
    let p = |id: &str, name: &str, problem: &str, time: &str, fun| e(id, name, ml, problem, Kind::Points, Shape::Points, time, "n", fun);
    let s = |id: &str, name: &str, problem: &str, kind, shape, time: &str, fun| e(id, name, st, problem, kind, shape, time, "n", fun);
    let o = |id: &str, name: &str, time: &str, fun| e(id, name, op, "unconstrained minimisation", Kind::Points, Shape::Params, time, "1", fun).param("f", 0.0, 0.0, 2.0, "0 bowl, 1 Rosenbrock, 2 Rastrigin").param("x0", -2.0, -10.0, 10.0, "start x").param("y0", 2.0, -10.0, 10.0, "start y");
    let g = |id: &str, name: &str, time: &str, fun| e(id, name, op, "global minimisation", Kind::Points, Shape::Params, time, "n", fun).param("f", 2.0, 0.0, 2.0, "0 bowl, 1 Rosenbrock, 2 Rastrigin");
    vec![
        p("k-means", "k-means (Lloyd)", "clustering", "n k i", kmeans).about("Groups points around k centres: assign each point to the nearest centre, move centres to the mean, repeat. | Deterministic initial centres from the data. | Each step lowers the within-cluster sum of squares; converges to a local optimum.").refs("Lloyd, IEEE TIT 28, 1982 (1957 report)").related("k-means-plus-plus,k-medoids,em-gmm").eq(r"\min\sum_i\|x_i-\mu_{c(i)}\|^2"),
        p("k-means-plus-plus", "k-means++", "clustering", "n k i", kmeanspp).about("k-means with smarter starting centres, picked far apart at random. | D² sampling. | O(log k)-competitive in expectation before Lloyd steps.").refs("Arthur & Vassilvitskii, SODA 2007").related("k-means"),
        p("k-medoids", "k-medoids (PAM swaps)", "clustering", "k n^2 i", kmedoids).about("Like k-means but centres must be actual data points; robust to outliers. | Swap a medoid with a point while the total distance falls. | O(k n²) per sweep.").refs("Kaufman & Rousseeuw, 1987").related("k-means"),
        p("dbscan", "DBSCAN", "density clustering", "n^2", dbscan).param("eps", 12.0, 0.0, 1e6, "radius ε").param("min_points", 4.0, 1.0, 1000.0, "minimum neighbours").about("Finds clusters of any shape as dense regions; lonely points are noise. | Expand from core points with at least minPts neighbours within ε. | O(n²) without an index.").refs("Ester, Kriegel, Sander & Xu, KDD 1996").related("agglomerative-single-linkage"),
        p("agglomerative-single-linkage", "Agglomerative clustering (single linkage)", "hierarchical clustering", "n^2 log n", agglomerative).about("Starts with every point alone and keeps joining the two closest groups. | Single linkage = Kruskal on all pairs, stopped at k clusters. | O(n² log n).").refs("Sibson, Computer J. 16, 1973").related("kruskal,dbscan"),
        p("knn", "k-nearest neighbours", "classification", "n^2 log n", knn).param("neighbours", 5.0, 1.0, 100.0, "k").about("Labels a point by asking its k closest neighbours to vote. | Leave-one-out accuracy on the labelled points. | O(n) per query without an index.").refs("Fix & Hodges, 1951; Cover & Hart, IEEE TIT 13, 1967").related("kd-tree").eq(""),
        p("decision-tree", "Decision tree (CART, Gini)", "classification", "n^2 log n", decision_tree).param("depth", 4.0, 1.0, 20.0, "maximum depth").about("A flowchart of yes/no questions on the features, learned from data. | Best Gini split per node on x or y. | Training accuracy reported.").refs("Breiman, Friedman, Olshen & Stone, CART, 1984").related("adaboost,random-forest").eq(r"G=1-\sum_kp_k^2"),
        p("naive-bayes", "Gaussian naive Bayes", "classification", "n", naive_bayes).about("Classifies with Bayes' rule assuming features are independent bell curves per class. | Per-class means and variances. | Fast; good despite the strong assumption.").refs("Duda & Hart, 1973").related("lda").eq(r"\hat y=\arg\max_cP(c)\prod_jP(x_j\mid c)"),
        p("logistic-regression", "Logistic regression (gradient descent)", "classification", "n e", logistic).param("lr", 0.5, 0.0, 10.0, "learning rate").param("epochs", 300.0, 1.0, 100000.0, "epochs").about("Fits an S-curve probability of class 1 from a weighted sum of features. | Batch gradient descent on cross-entropy, standardised features. | Convex: converges to the global optimum.").refs("Cox, JRSS B 20, 1958").related("perceptron,svm-smo,gradient-descent").eq(r"p=\sigma(w^\top x+b),\quad\nabla=\sum_i(p_i-y_i)x_i"),
        p("perceptron", "Perceptron", "classification", "n e", perceptron).about("Nudges a line toward every misclassified point until none are left. | Rosenblatt's update w ← w + y x. | Converges when the data are linearly separable (Novikoff bound).").refs("Rosenblatt, Psychological Review 65, 1958; Novikoff, 1962").related("logistic-regression,svm-smo"),
        p("svm-smo", "Linear SVM (simplified SMO)", "classification", "n^2 i", smo).param("C", 1.0, 0.001, 1000.0, "soft-margin C").about("The separating line with the widest margin. | Platt's SMO optimises two Lagrange multipliers at a time (simplified pair choice). | The solution depends only on the support vectors.").refs("Platt, MSR-TR-98-14, 1998; Cortes & Vapnik, 1995").related("perceptron,logistic-regression").eq(r"\max_\alpha\sum\alpha_i-\tfrac12\sum\alpha_i\alpha_jy_iy_jx_i^\top x_j"),
        p("lda", "Fisher's linear discriminant", "classification", "n", lda).about("Finds the direction that best separates the two class means relative to their spread. | w = S_w⁻¹(μ₁ − μ₀), midpoint threshold. | Optimal for Gaussian classes with equal covariance.").refs("Fisher, Annals of Eugenics 7, 1936").related("naive-bayes,pca"),
        p("adaboost", "AdaBoost (decision stumps)", "classification", "r n^2", adaboost).param("rounds", 20.0, 1.0, 500.0, "rounds").about("Combines many weak one-question classifiers, each focusing on the previous mistakes. | Reweight points by e^{−α y h}. | Training error falls exponentially while each stump beats chance.").refs("Freund & Schapire, JCSS 55, 1997").related("decision-tree,gradient-boosting").eq(r"\alpha_t=\tfrac12\ln\frac{1-\varepsilon_t}{\varepsilon_t}"),
        p("linear-regression", "Linear regression (least squares)", "regression", "n", ols).about("The straight line through a cloud of points with the smallest squared errors. | Closed form from means and covariances. | Θ(n).").refs("Legendre, 1805; Gauss, 1809").related("ridge-regression,gradient-descent-regression,least-squares-polyfit").eq(r"\hat\beta=\frac{\sum(x_i-\bar x)(y_i-\bar y)}{\sum(x_i-\bar x)^2}"),
        p("ridge-regression", "Ridge regression", "regression", "n", ridge).param("lambda", 100.0, 0.0, 1e9, "penalty λ").about("Linear regression that shrinks the slope to avoid overfitting. | β = Sxy / (Sxx + λ). | Bias for lower variance.").refs("Hoerl & Kennard, Technometrics 12, 1970").related("linear-regression"),
        p("gradient-descent-regression", "Linear regression by gradient descent", "regression", "n e", gd_regression).param("lr", 0.1, 0.0, 2.0, "learning rate").param("epochs", 500.0, 1.0, 1e5, "epochs").about("The least-squares line found by walking downhill on the error. | Batch gradient on standardised x. | Converges to the closed-form answer.").refs("Cauchy, 1847").related("linear-regression,gradient-descent"),
        p("pca", "Principal component analysis (2-D)", "dimension reduction", "n", pca).about("Finds the direction along which the points spread the most. | Eigenvectors of the covariance matrix (Jacobi). | Variance explained by the first axis reported.").refs("Pearson, 1901; Hotelling, 1933").related("jacobi-eigenvalue,lda").eq(r"\Sigma v=\lambda v"),
        p("gradient-boosting", "Gradient boosting (regression stumps)", "regression", "r n", gboost).param("lr", 0.3, 0.0, 1.0, "shrinkage").param("rounds", 50.0, 1.0, 1000.0, "rounds").about("Adds small trees one at a time, each fitted to what the model still gets wrong. | Least-squares residuals, depth-1 stumps on x. | Training error decreases each round.").refs("Friedman, Annals of Statistics 29, 2001").related("adaboost"),
        e("apriori", "Apriori", ml, "frequent itemsets", Kind::Table, Shape::Nums, "2^k n", "2^k", apriori).param("support", 0.3, 0.0, 1.0, "minimum support").about("Finds item combinations that often appear together (market baskets). | Level-wise candidates whose subsets are all frequent; baskets are groups of 4 numbers mod 6. | Checked against all 63 itemsets.").refs("Agrawal & Srikant, VLDB 1994").related("hash-chaining"),
        s("fisher-yates", "Fisher–Yates shuffle", "random permutation", Kind::Array, Shape::Nums, "n", shuffle).about("Shuffles a list so every order is equally likely. | Swap each position with a random earlier (or same) one. | Θ(n), unbiased.").refs("Fisher & Yates, 1938; Durstenfeld, CACM 7, 1964").related("reservoir-sampling"),
        s("reservoir-sampling", "Reservoir sampling", "sampling", Kind::Array, Shape::Nums, "n", reservoir).param("k", 5.0, 1.0, 1e6, "sample size").about("Picks k items uniformly from a stream of unknown length in one pass. | Item j replaces a random slot with probability k/j. | Algorithm R.").refs("Vitter, ACM TOMS 11, 1985").related("fisher-yates"),
        s("box-muller", "Box–Muller transform", "normal sampling", Kind::Array, Shape::Params, "n", box_muller).param("n", 20000.0, 2.0, 1e7, "samples").about("Turns two uniform random numbers into two bell-curve numbers. | r = √(−2 ln u₁), θ = 2πu₂. | Exact transform.").refs("Box & Muller, AMS 29, 1958").related("inverse-transform,rejection-sampling").eq(r"z=\sqrt{-2\ln u_1}\cos(2\pi u_2)"),
        s("inverse-transform", "Inverse transform sampling", "sampling", Kind::Array, Shape::Params, "n", inverse_transform).param("n", 20000.0, 1.0, 1e7, "samples").param("rate", 2.0, 0.001, 1000.0, "rate λ").about("Samples any distribution by feeding a uniform number into the inverse of its CDF. | Exponential: −ln(1−u)/λ. | Exact.").refs("Devroye, Non-Uniform Random Variate Generation, 1986").related("box-muller"),
        s("rejection-sampling", "Rejection sampling", "sampling", Kind::Array, Shape::Params, "n", rejection).param("n", 20000.0, 1.0, 1e7, "samples").about("Throws darts under an envelope and keeps those under the target curve. | Beta(2, 2) under a uniform envelope of height 1.5. | Acceptance rate 1/M = 2/3.").refs("von Neumann, 1951").related("metropolis-hastings"),
        s("metropolis-hastings", "Metropolis–Hastings", "MCMC", Kind::Series, Shape::Params, "n", metropolis).param("n", 50000.0, 1.0, 1e7, "steps").param("step", 1.0, 0.01, 100.0, "proposal width").about("A random walk that spends time in each place in proportion to the target probability. | Accept a move with probability min(1, π(y)/π(x)); standard normal target. | Converges in distribution; samples are correlated.").refs("Metropolis et al., J. Chem. Phys. 21, 1953; Hastings, Biometrika 57, 1970").related("gibbs-sampling,hmc,simulated-annealing").eq(r"\alpha=\min\left(1,\frac{\pi(y)q(x\mid y)}{\pi(x)q(y\mid x)}\right)"),
        s("gibbs-sampling", "Gibbs sampling", "MCMC", Kind::Points, Shape::Params, "n", gibbs).param("n", 20000.0, 1.0, 1e7, "sweeps").param("rho", 0.8, -0.99, 0.99, "correlation ρ").about("Samples a joint distribution by drawing each variable given the others. | Bivariate normal conditionals x | y ~ N(ρy, 1−ρ²). | The sample correlation approaches ρ.").refs("Geman & Geman, IEEE PAMI 6, 1984").related("metropolis-hastings"),
        s("em-gmm", "EM for a Gaussian mixture (1-D)", "mixture fitting", Kind::Series, Shape::Nums, "n i", em_gmm).param("generated", 1.0, 0.0, 1.0, "1: fit a generated mixture, 0: the numbers").about("Finds two overlapping bell curves in data by alternating soft assignments and refits. | E-step responsibilities, M-step weighted means/variances. | The likelihood never decreases.").refs("Dempster, Laird & Rubin, JRSS B 39, 1977").related("k-means").eq(r"\gamma_{ik}=\frac{\pi_k\mathcal N(x_i\mid\mu_k,\sigma_k)}{\sum_j\pi_j\mathcal N(x_i\mid\mu_j,\sigma_j)}"),
        s("bootstrap", "Bootstrap confidence interval", "resampling", Kind::Array, Shape::Nums, "b n", bootstrap).param("resamples", 2000.0, 10.0, 1e6, "resamples").about("Estimates uncertainty by re-drawing the data with replacement many times. | Percentile interval of the mean. | Approximate; good for smooth statistics.").refs("Efron, Annals of Statistics 7, 1979").related("permutation-test"),
        s("permutation-test", "Permutation test", "hypothesis testing", Kind::Array, Shape::Nums, "m n", permutation_test).param("permutations", 2000.0, 10.0, 1e6, "permutations").about("Is a difference between two groups real? Shuffle the labels and see how often chance does as well. | First half vs second half, difference of means. | Exact up to Monte Carlo error.").refs("Fisher, The Design of Experiments, 1935").related("bootstrap"),
        s("welford", "Welford's running variance", "online statistics", Kind::Series, Shape::Nums, "n", welford).about("Mean and variance in one pass without cancellation trouble. | Update with the deviation from the running mean. | Numerically stable.").refs("Welford, Technometrics 4, 1962").related("kahan-summation"),
        s("kahan-summation", "Kahan summation", "summation", Kind::Table, Shape::Params, "n", kahan).param("n", 1e6, 1.0, 1e8, "terms (0.1 each)").about("Adds many numbers while tracking the rounding error lost at each step. | Compensation term c. | Error O(ε) instead of O(nε).").refs("Kahan, CACM 8(1), 1965").related("welford"),
        s("alias-method", "Vose's alias method", "discrete sampling", Kind::Array, Shape::Nums, "n", alias).param("draws", 100000.0, 1.0, 1e8, "draws").about("Samples from any discrete distribution in constant time after a linear set-up. | Small/large worklists build prob and alias tables. | O(1) per draw.").refs("Walker, 1974; Vose, IEEE TSE 17, 1991").related("inverse-transform"),
        s("lcg", "Linear congruential generator", "pseudo-random numbers", Kind::Array, Shape::Params, "n", lcg).param("seed", 0.0, 0.0, 4e9, "seed").param("n", 10.0, 1.0, 1e5, "outputs").about("The classic random number recipe: multiply, add, wrap around. | Numerical Recipes constants 1664525, 1013904223 mod 2³². | Full period 2³² (Hull–Dobell); weak low bits.").refs("Lehmer, 1949; Press et al., Numerical Recipes").related("xorshift,mersenne-twister").eq(r"x_{k+1}=(ax_k+c)\bmod m"),
        s("xorshift", "Xorshift64", "pseudo-random numbers", Kind::Array, Shape::Params, "n", xorshift).param("n", 10.0, 1.0, 1e5, "outputs").about("A fast generator made of three shifts and xors. | 13, 7, 17. | Period 2⁶⁴ − 1.").refs("Marsaglia, J. Stat. Software 8(14), 2003").related("lcg,mersenne-twister"),
        s("mersenne-twister", "Mersenne Twister MT19937", "pseudo-random numbers", Kind::Array, Shape::Params, "n", mt_e).param("seed", 5489.0, 0.0, 4e9, "seed").param("n", 10.0, 1.0, 1e5, "outputs").about("The long-period generator used by Python and many others. | 624-word state, twist, tempering. | Period 2¹⁹⁹³⁷ − 1; not cryptographic.").refs("Matsumoto & Nishimura, ACM TOMACS 8, 1998").related("lcg,xorshift"),
        s("kernel-density", "Kernel density estimate", "density estimation", Kind::Series, Shape::Nums, "n m", kde).about("A smooth histogram: a little bell curve on every data point, added up. | Gaussian kernel, Silverman's bandwidth. | Integrates to 1.").refs("Rosenblatt, 1956; Parzen, 1962; Silverman, 1986").related("em-gmm"),
        s("running-median", "Running median (two heaps)", "online statistics", Kind::Array, Shape::Nums, "n log n", running_median).about("The median of a stream after every new number. | Max-heap of the low half, min-heap of the high half. | O(log n) per number.").refs("folklore").related("binary-heap,quickselect"),
        o("gradient-descent", "Gradient descent", "k", gd).param("lr", 0.04, 0.0, 1.0, "learning rate").about("Walks downhill in the steepest direction with a fixed step. | x ← x − η ∇f. | Linear convergence on strongly convex f; slow in narrow valleys.").refs("Cauchy, 1847").related("momentum,adam,bfgs,newton-optimisation").eq(r"x_{k+1}=x_k-\eta\nabla f(x_k)"),
        o("momentum", "Gradient descent with momentum", "k", momentum).param("lr", 0.04, 0.0, 1.0, "learning rate").about("A heavy ball rolling downhill: velocity smooths the zig-zags. | v ← 0.9v + η∇f, x ← x − v. | Faster in ravines.").refs("Polyak, 1964").related("nesterov,gradient-descent"),
        o("nesterov", "Nesterov accelerated gradient", "k", nesterov).param("lr", 0.04, 0.0, 1.0, "learning rate").about("Momentum that looks ahead before taking the gradient. | Gradient at x − 0.9v. | Optimal O(1/k²) rate for smooth convex f.").refs("Nesterov, 1983").related("momentum"),
        o("adagrad", "AdaGrad", "k", adagrad).param("lr", 0.5, 0.0, 10.0, "learning rate").about("Gives each coordinate its own step that shrinks with its past gradients. | Divide by √(Σ g²). | Good for sparse features.").refs("Duchi, Hazan & Singer, JMLR 12, 2011").related("rmsprop,adam"),
        o("rmsprop", "RMSprop", "k", rmsprop).param("lr", 0.05, 0.0, 10.0, "learning rate").about("AdaGrad with a moving average so steps do not vanish. | s ← 0.9s + 0.1g². | Hinton's lecture 6e.").refs("Tieleman & Hinton, 2012").related("adam,adagrad"),
        o("adam", "Adam", "k", adam).param("lr", 0.05, 0.0, 10.0, "learning rate").about("Momentum plus per-coordinate scaling, with bias corrections: the default deep-learning optimiser. | β₁ = 0.9, β₂ = 0.999. | Robust to scaling.").refs("Kingma & Ba, ICLR 2015").related("rmsprop,momentum").eq(r"x\leftarrow x-\eta\frac{\hat m}{\sqrt{\hat v}+\epsilon}"),
        o("newton-optimisation", "Newton's method (minimisation)", "k", newton_opt).about("Jumps to the bottom of the local quadratic approximation. | x ← x − H⁻¹∇f. | Quadratic convergence near the optimum; one step on a quadratic.").refs("Newton; Nocedal & Wright, Numerical Optimization").related("bfgs,newton").eq(r"x_{k+1}=x_k-H^{-1}\nabla f"),
        o("bfgs", "BFGS", "k", bfgs).about("Newton-like steps without second derivatives: builds a curvature estimate from gradient changes. | Inverse-Hessian update + Armijo line search. | Superlinear convergence.").refs("Broyden, Fletcher, Goldfarb & Shanno, 1970").related("newton-optimisation,gradient-descent").eq(r"H_{k+1}=(I-\rho sy^\top)H_k(I-\rho ys^\top)+\rho ss^\top"),
        o("nelder-mead", "Nelder–Mead simplex", "k", nelder_mead).about("A triangle that flips, stretches and shrinks its way to a minimum, using only function values. | Reflection, expansion, contraction, shrink. | No derivatives; no convergence guarantee in general.").refs("Nelder & Mead, Computer J. 7, 1965").related("bfgs"),
        o("coordinate-descent", "Coordinate descent", "k", coordinate_descent).about("Minimises along one axis at a time. | Golden-section line search per coordinate. | Converges for smooth convex f.").refs("Wright, Math. Programming 151, 2015").related("golden-section"),
        e("golden-section", "Golden-section search", op, "1-D minimisation", Kind::Series, Shape::Params, "log n", "1", golden).param("a", 0.0, -100.0, 100.0, "left").param("b", 4.0, -100.0, 100.0, "right").about("Finds the low point of a one-hump curve by shrinking an interval by the golden ratio. | Two interior probes, one reused per step. | Interval × 0.618 per step.").refs("Kiefer, PAMS 4, 1953").related("fibonacci-search,ternary-search-sorted").eq(r"\frac{\sqrt5-1}{2}\approx0.618"),
        g("simulated-annealing", "Simulated annealing", "n", annealing).param("t0", 10.0, 0.0, 1e6, "start temperature").param("steps", 20000.0, 1.0, 1e7, "steps").about("Explores like cooling metal: early on it accepts uphill moves, later only downhill. | Metropolis acceptance, geometric cooling, Rastrigin by default. | Global optimum with slow enough cooling (in theory).").refs("Kirkpatrick, Gelatt & Vecchi, Science 220, 1983").related("metropolis-hastings,hill-climbing").eq(r"P=e^{-\Delta f/T}"),
        o("hill-climbing", "Hill climbing (pattern search)", "k", hill_climb).about("Tries a step in each direction and keeps any that helps; halves the step when stuck. | Compass search. | Finds a local minimum.").refs("Hooke & Jeeves, JACM 8, 1961").related("simulated-annealing"),
        g("particle-swarm", "Particle swarm optimisation", "n", pso).param("particles", 30.0, 2.0, 1000.0, "particles").param("iterations", 200.0, 1.0, 1e5, "iterations").about("A flock of guesses, each pulled toward its own best and the flock's best. | Clerc constriction 0.72, 1.49, 1.49. | Heuristic, derivative-free.").refs("Kennedy & Eberhart, ICNN 1995").related("differential-evolution"),
        g("differential-evolution", "Differential evolution", "n", differential_evolution).param("population", 30.0, 4.0, 1000.0, "population").param("generations", 200.0, 1.0, 1e5, "generations").about("Evolves guesses by adding scaled differences of other guesses. | DE/rand/1/bin, F = 0.8, CR = 0.9. | Robust on rough landscapes.").refs("Storn & Price, J. Global Optimization 11, 1997").related("particle-swarm,genetic-algorithm"),
        e("genetic-algorithm", "Genetic algorithm (OneMax)", op, "combinatorial search", Kind::Array, Shape::Params, "g n", "n", genetic).param("bits", 40.0, 1.0, 512.0, "genome length").param("population", 40.0, 2.0, 2000.0, "population").param("generations", 300.0, 1.0, 1e5, "generations").about("Breeds bit strings: the fitter ones mate and mutate. | Tournament selection, one-point crossover, 1/L mutation, elitism; fitness = number of ones. | Heuristic.").refs("Holland, Adaptation in Natural and Artificial Systems, 1975").related("differential-evolution"),
        e("simplex", "Simplex method (LP)", op, "linear programming", Kind::Matrix, Shape::Params, "2^n", "n m", simplex).about("Walks along the corners of the feasible region to the best one. | Dense tableau, Bland's rule; default max 3x + 5y s.t. x ≤ 4, 2y ≤ 12, 3x + 2y ≤ 18 (matrix: [A | b], rhs: c). | Exponential worst case (Klee–Minty), fast in practice.").refs("Dantzig, 1947; Bland, Math. Oper. Res. 2, 1977").related("interior-point").eq(r"\max c^\top x\;\text{s.t.}\;Ax\le b,\;x\ge0"),
    ]
}

#[cfg(test)]
mod tests {
    use super::super::{generate, run, Input, Registry, Rng, Tracer};
    use modeldive_core::Json;

    fn f(r: &Registry, id: &str, i: &Input, k: &str) -> f64 {
        let o = run(r.get(id).unwrap(), i, 0).out.unwrap_or_else(|e| panic!("{id}: {e}"));
        o.get(k).and_then(Json::as_f64).unwrap_or_else(|| panic!("{id}.{k}: {}", o.to_compact()))
    }
    fn v(r: &Registry, id: &str, i: &Input, k: &str) -> Vec<f64> {
        run(r.get(id).unwrap(), i, 0).out.unwrap().get(k).and_then(Json::as_array).unwrap().iter().filter_map(Json::as_f64).collect()
    }

    #[test]
    fn learners() {
        let r = Registry::load(None);
        let x = r.get("knn").unwrap();
        for seed in 0..5u64 {
            let i = generate(x, "random", 120, seed);
            for id in ["knn", "decision-tree", "naive-bayes", "logistic-regression", "perceptron", "svm-smo", "lda", "adaboost"] {
                let acc = f(&r, id, &i, "accuracy");
                // Naive Bayes assumes axis-aligned classes; the boundary here is diagonal.
                let need = if id == "naive-bayes" { 0.8 } else { 0.9 };
                assert!(acc >= need, "{id} accuracy {acc} (seed {seed})");
            }
            // k-means fixed point: every point at its nearest centroid, centroids = means.
            let o = run(r.get("k-means").unwrap(), &i, 0).out.unwrap();
            let c: Vec<Vec<f64>> = o.get("centroids").and_then(Json::as_array).unwrap().iter().map(|p| p.as_array().unwrap().iter().filter_map(Json::as_f64).collect()).collect();
            let a: Vec<usize> = o.get("assignment").and_then(Json::as_array).unwrap().iter().map(|x| x.as_i64().unwrap() as usize).collect();
            for (k, p) in i.pts.iter().enumerate() {
                let dd = |j: usize| (p[0] - c[j][0]).powi(2) + (p[1] - c[j][1]).powi(2);
                assert!((0..c.len()).all(|j| dd(a[k]) <= dd(j) + 1e-9));
            }
            for j in 0..c.len() {
                let mem: Vec<_> = i.pts.iter().zip(&a).filter(|(_, &aa)| aa == j).map(|(p, _)| p).collect();
                if !mem.is_empty() {
                    let mx = mem.iter().map(|p| p[0]).sum::<f64>() / mem.len() as f64;
                    assert!((mx - c[j][0]).abs() < 1e-9);
                }
            }
            assert!(f(&r, "k-means-plus-plus", &i, "sse") > 0.0);
            assert_eq!(f(&r, "agglomerative-single-linkage", &i, "clusters"), 3.0);
            let _ = f(&r, "k-medoids", &i, "cost");
        }
        // DBSCAN on two tight blobs and one outlier.
        let mut pts: Vec<[f64; 2]> = Vec::new();
        let mut g = Rng(3);
        for _ in 0..30 {
            pts.push([10.0 + g.f() * 5.0, 10.0 + g.f() * 5.0]);
            pts.push([80.0 + g.f() * 5.0, 80.0 + g.f() * 5.0]);
        }
        pts.push([50.0, 50.0]);
        let o = run(r.get("dbscan").unwrap(), &Input::pts(&pts).with("eps", 5.0), 0).out.unwrap();
        assert_eq!((o.get("clusters").and_then(Json::as_f64), o.get("noise").and_then(Json::as_i64)), (Some(2.0), Some(1)));
        // Regression against exact lines.
        let line: Vec<[f64; 2]> = (0..20).map(|k| [k as f64, 3.0 + 2.0 * k as f64]).collect();
        let i = Input::pts(&line);
        assert!((f(&r, "linear-regression", &i, "slope") - 2.0).abs() < 1e-12);
        assert!((f(&r, "linear-regression", &i, "intercept") - 3.0).abs() < 1e-12);
        assert!((f(&r, "gradient-descent-regression", &i, "slope") - 2.0).abs() < 1e-6);
        assert!(f(&r, "ridge-regression", &i, "slope") < 2.0);
        let pca = v(&r, "pca", &i, "axis");
        assert!((pca[1] / pca[0] - 2.0).abs() < 1e-9);
        assert!((f(&r, "pca", &i, "explained") - 1.0).abs() < 1e-9);
        let noisy: Vec<[f64; 2]> = (0..100).map(|k| [k as f64, if k < 50 { 1.0 } else { 5.0 }]).collect();
        assert!(f(&r, "gradient-boosting", &Input::pts(&noisy), "mse") < 1e-3);
        let ap = run(r.get("apriori").unwrap(), &generate(r.get("apriori").unwrap(), "random", 200, 1), 0).out.unwrap();
        assert_eq!(ap.get("frequent"), ap.get("brute_force"));
    }

    #[test]
    fn samplers_and_statistics() {
        let r = Registry::load(None);
        let d = Input::default();
        let bm = (f(&r, "box-muller", &d, "mean"), f(&r, "box-muller", &d, "variance"));
        assert!(bm.0.abs() < 0.03 && (bm.1 - 1.0).abs() < 0.04, "{bm:?}");
        assert!((f(&r, "inverse-transform", &d, "mean") - 0.5).abs() < 0.02);
        let rj = (f(&r, "rejection-sampling", &d, "mean"), f(&r, "rejection-sampling", &d, "variance"), f(&r, "rejection-sampling", &d, "acceptance"));
        assert!((rj.0 - 0.5).abs() < 0.01 && (rj.1 - 0.05).abs() < 0.005 && (rj.2 - 2.0 / 3.0).abs() < 0.02, "{rj:?}");
        let mh = (f(&r, "metropolis-hastings", &d, "mean"), f(&r, "metropolis-hastings", &d, "variance"));
        assert!(mh.0.abs() < 0.1 && (mh.1 - 1.0).abs() < 0.1, "{mh:?}");
        assert!((f(&r, "gibbs-sampling", &d, "correlation") - 0.8).abs() < 0.03);
        let em = v(&r, "em-gmm", &d, "means");
        assert!((em[0] - 2.0).abs() < 0.15 && (em[1] - 6.0).abs() < 0.15, "{em:?}");
        let w = v(&r, "em-gmm", &d, "weights");
        assert!((w[0] - 1.0 / 3.0).abs() < 0.05);
        // Welford = two-pass.
        let mut g = Rng(8);
        let nums: Vec<f64> = (0..1000).map(|_| 1e9 + g.f()).collect();
        let n = nums.len() as f64;
        let m = nums.iter().sum::<f64>() / n;
        let var = nums.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0);
        let i = Input::nums(&nums);
        assert!((f(&r, "welford", &i, "variance") - var).abs() / var < 1e-6);
        // Kahan: exact to the last bit for a million 0.1s; naive is off.
        let k = run(r.get("kahan-summation").unwrap(), &d, 0).out.unwrap();
        let (ks, ns) = (k.get("kahan").and_then(Json::as_f64).unwrap(), k.get("naive").and_then(Json::as_f64).unwrap());
        assert!((ks - 100000.0).abs() < 1e-9 && (ns - 100000.0).abs() > 1e-7, "{ks} {ns}");
        assert!(f(&r, "alias-method", &Input::nums(&[0.0, 1.0, 5.0, 2.0]), "max_frequency_error") < 0.01);
        // Bootstrap CI contains the sample mean; permutation test: same distribution → large p.
        let ci = v(&r, "bootstrap", &Input::nums(&(0..100).map(|k| k as f64).collect::<Vec<_>>()), "ci95");
        assert!(ci[0] < 49.5 && 49.5 < ci[1]);
        let same: Vec<f64> = (0..60).map(|_| g.f()).collect();
        assert!(f(&r, "permutation-test", &Input::nums(&same), "p_value") > 0.01);
        let shifted: Vec<f64> = (0..60).map(|k| g.f() + if k < 30 { 0.0 } else { 3.0 }).collect();
        assert!(f(&r, "permutation-test", &Input::nums(&shifted), "p_value") < 0.01);
        // Shuffle and reservoir keep the multiset / draw from the stream.
        let base: Vec<f64> = (0..50).map(|k| k as f64).collect();
        let mut s = v(&r, "fisher-yates", &Input::nums(&base), "shuffled");
        s.sort_by(f64::total_cmp);
        assert_eq!(s, base);
        // Reservoir: each item lands in the sample about k/n of the time.
        let mut cnt = vec![0usize; 20];
        for seed in 0..4000u64 {
            let mut i = Input::nums(&(0..20).map(|k| k as f64).collect::<Vec<_>>()).with("k", 5.0);
            i.seed = seed;
            for x in v(&r, "reservoir-sampling", &i, "sample") {
                cnt[x as usize] += 1;
            }
        }
        assert!(cnt.iter().all(|&c| (c as f64 - 1000.0).abs() < 120.0), "{cnt:?}");
        // Mersenne Twister reference output (seed 5489: 3499211612, 581869302, 3890346734).
        let mt = super::mt19937(5489, 3, &mut Tracer::quiet());
        assert_eq!(mt, vec![3499211612, 581869302, 3890346734]);
        let lcg = run(r.get("lcg").unwrap(), &d, 0).out.unwrap();
        assert_eq!(lcg.get("values").and_then(Json::as_array).unwrap()[0].as_f64(), Some(1013904223.0));
        let xs = run(r.get("xorshift").unwrap(), &Input::default().with("seed", 1.0).with("n", 1.0), 0).out.unwrap();
        assert_eq!(xs.get("values").and_then(Json::as_array).unwrap()[0].as_str(), Some("1082269761"));
        assert!((f(&r, "kernel-density", &Input::nums(&same), "area") - 1.0).abs() < 0.01);
        let med = v(&r, "running-median", &Input::nums(&[5.0, 15.0, 1.0, 3.0]), "medians");
        assert_eq!(med, vec![5.0, 10.0, 5.0, 4.0]);
    }

    #[test]
    fn optimisers_reach_the_minimum() {
        let r = Registry::load(None);
        let bowl = Input::default();
        for id in ["gradient-descent", "momentum", "nesterov", "adagrad", "rmsprop", "adam", "newton-optimisation", "bfgs", "nelder-mead", "coordinate-descent", "hill-climbing"] {
            let x = v(&r, id, &bowl, "x");
            assert!((x[0] - 3.0).abs() < 1e-3 && (x[1] + 1.0).abs() < 1e-3, "{id}: {x:?}");
        }
        let ros = Input::default().with("f", 1.0);
        for id in ["newton-optimisation", "bfgs", "nelder-mead"] {
            let x = v(&r, id, &ros, "x");
            assert!((x[0] - 1.0).abs() < 1e-4 && (x[1] - 1.0).abs() < 1e-4, "{id} on Rosenbrock: {x:?}");
        }
        assert_eq!(f(&r, "newton-optimisation", &bowl, "iterations"), 2.0);
        // Global methods on Rastrigin get near the global minimum 0.
        for id in ["simulated-annealing", "particle-swarm", "differential-evolution"] {
            let val = f(&r, id, &Input::default().with("f", 2.0), "value");
            assert!(val < 1.0, "{id}: {val}");
        }
        let gs = f(&r, "golden-section", &Input::default(), "x");
        let fx = |x: f64| (x - 2.0).powi(2) + 1.0 + 0.5 * (3.0 * x).sin();
        assert!((0..4000).map(|k| k as f64 / 1000.0).all(|x| fx(x) >= fx(gs) - 1e-9));
        assert_eq!(f(&r, "genetic-algorithm", &Input::default(), "best"), 40.0);
        let lp = run(r.get("simplex").unwrap(), &Input::default(), 0).out.unwrap();
        assert!((lp.get("optimum").and_then(Json::as_f64).unwrap() - 36.0).abs() < 1e-9);
    }
}
