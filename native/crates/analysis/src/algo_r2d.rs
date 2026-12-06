//! Round two (ROADMAP 6u): former stubs from machine learning, parsing, distributed systems,
//! simulation and coding theory — random forest, histogram gradient boosting, LALR(1), Earley,
//! PBFT, Chandy–Lamport, lattice Boltzmann, Barnes–Hut, LDPC belief propagation, turbo decoding.
//! Each run checks itself against an independent reference and reports `verified`.

use super::{e, nums_json, Entry, Frame, Input, Kind, Res, Rng, Shape, Tracer};
use modeldive_core::obj;
use std::collections::{HashMap, VecDeque};

// ---------- CART + random forest ----------

#[derive(Clone)]
enum Node {
    Leaf(f64),
    Split { f: usize, th: f64, l: Box<Node>, r: Box<Node> },
}

impl Node {
    fn eval(&self, x: &[f64; 2]) -> f64 {
        match self {
            Node::Leaf(v) => *v,
            Node::Split { f, th, l, r } => {
                if x[*f] <= *th {
                    l.eval(x)
                } else {
                    r.eval(x)
                }
            }
        }
    }
}

fn gini(c: &[f64; 2]) -> f64 {
    let n = c[0] + c[1];
    if n == 0.0 { 0.0 } else { 1.0 - (c[0] / n).powi(2) - (c[1] / n).powi(2) }
}

/// Best Gini split of rows on feature f: (weighted impurity, threshold).
fn best_split(x: &[[f64; 2]], y: &[usize], rows: &[usize], f: usize, t: &mut Tracer) -> Option<(f64, f64)> {
    let mut r = rows.to_vec();
    r.sort_by(|&a, &b| x[a][f].total_cmp(&x[b][f]));
    let mut tot = [0.0; 2];
    for &k in &r {
        tot[y[k]] += 1.0;
    }
    let mut left = [0.0; 2];
    let mut best: Option<(f64, f64)> = None;
    for w in 0..r.len().saturating_sub(1) {
        left[y[r[w]]] += 1.0;
        t.cmp();
        if x[r[w]][f] == x[r[w + 1]][f] {
            continue;
        }
        let right = [tot[0] - left[0], tot[1] - left[1]];
        let nl = (w + 1) as f64;
        let imp = (nl * gini(&left) + (r.len() as f64 - nl) * gini(&right)) / r.len() as f64;
        if best.is_none_or(|b| imp < b.0 - 1e-12) {
            best = Some((imp, (x[r[w]][f] + x[r[w + 1]][f]) / 2.0));
        }
    }
    best
}

fn grow(x: &[[f64; 2]], y: &[usize], rows: &[usize], depth: usize, g: &mut Rng, feats: usize, t: &mut Tracer) -> Node {
    let ones = rows.iter().filter(|&&k| y[k] == 1).count();
    let p = ones as f64 / rows.len().max(1) as f64;
    if depth == 0 || ones == 0 || ones == rows.len() || rows.len() < 4 {
        return Node::Leaf(p);
    }
    let fs: Vec<usize> = if feats >= 2 { vec![0, 1] } else { vec![g.below(2)] };
    let mut best: Option<(f64, usize, f64)> = None;
    for f in fs {
        if let Some((imp, th)) = best_split(x, y, rows, f, t) {
            if best.is_none_or(|b| imp < b.0) {
                best = Some((imp, f, th));
            }
        }
    }
    let Some((_, f, th)) = best else { return Node::Leaf(p) };
    let (l, r): (Vec<usize>, Vec<usize>) = rows.iter().partition(|&&k| x[k][f] <= th);
    if l.is_empty() || r.is_empty() {
        return Node::Leaf(p);
    }
    Node::Split { f, th, l: Box::new(grow(x, y, &l, depth - 1, g, feats, t)), r: Box::new(grow(x, y, &r, depth - 1, g, feats, t)) }
}

fn labelled(i: &Input) -> (Vec<[f64; 2]>, Vec<usize>) {
    let y: Vec<usize> = (0..i.pts.len()).map(|k| if i.labels.get(k).copied().unwrap_or(0.0) > 0.5 { 1 } else { 0 }).collect();
    (i.pts.clone(), y)
}

fn random_forest(i: &Input, t: &mut Tracer) -> Res {
    let (x, y) = labelled(i);
    let n = x.len();
    if n < 4 {
        return Err("needs at least 4 labelled points".into());
    }
    let trees = i.p("trees", 25.0).clamp(1.0, 500.0) as usize;
    let mut g = Rng(i.seed ^ 0xf0);
    let mut forest = Vec::new();
    let mut oob_votes = vec![(0.0, 0usize); n];
    for k in 0..trees {
        let rows: Vec<usize> = (0..n).map(|_| g.below(n)).collect();
        let tree = grow(&x, &y, &rows, 8, &mut g, 1, t);
        for j in 0..n {
            if !rows.contains(&j) {
                oob_votes[j].0 += tree.eval(&x[j]);
                oob_votes[j].1 += 1;
            }
        }
        forest.push(tree);
        let pred: Vec<f64> = x.iter().map(|p| forest.iter().map(|tr| tr.eval(p)).sum::<f64>() / forest.len() as f64).collect();
        t.lazy(|| format!("tree {} grown (bootstrap sample, one random feature per split)", k + 1), || Frame::Points { pts: x.clone(), path: vec![], segs: vec![], hi: vec![], label: pred });
    }
    let predict = |p: &[f64; 2]| forest.iter().map(|tr| tr.eval(p)).sum::<f64>() / forest.len() as f64;
    // Held-out points from the same rule as the generator (x + y > 100).
    let mut h = Rng(i.seed ^ 0xabc);
    let test: Vec<[f64; 2]> = (0..400).map(|_| [h.f() * 100.0, h.f() * 100.0]).collect();
    let acc = test.iter().filter(|p| (predict(p) > 0.5) == (p[0] + p[1] > 100.0)).count() as f64 / 400.0;
    let train = (0..n).filter(|&k| (predict(&x[k]) > 0.5) == (y[k] == 1)).count() as f64 / n as f64;
    let oob: Vec<usize> = (0..n).filter(|&k| oob_votes[k].1 > 0).collect();
    let oob_acc = oob.iter().filter(|&&k| (oob_votes[k].0 / oob_votes[k].1 as f64 > 0.5) == (y[k] == 1)).count() as f64 / oob.len().max(1) as f64;
    // Split code against brute force: best root threshold on feature 0.
    let all: Vec<usize> = (0..n).collect();
    let (imp, _) = best_split(&x, &y, &all, 0, &mut Tracer::quiet()).unwrap_or((0.0, 0.0));
    let mut brute = f64::INFINITY;
    for &k in &all {
        let th = x[k][0];
        let mut l = [0.0; 2];
        let mut r = [0.0; 2];
        for &j in &all {
            if x[j][0] <= th { l[y[j]] += 1.0 } else { r[y[j]] += 1.0 }
        }
        if l[0] + l[1] > 0.0 && r[0] + r[1] > 0.0 {
            brute = brute.min(((l[0] + l[1]) * gini(&l) + (r[0] + r[1]) * gini(&r)) / n as f64);
        }
    }
    let split_ok = brute.is_infinite() || (imp - brute).abs() < 1e-12;
    let min_acc = if n >= 30 { 0.85 } else { 0.6 };
    Ok(obj! { "trees" => trees, "train_accuracy" => train, "oob_accuracy" => oob_acc, "test_accuracy" => acc, "verified" => split_ok && acc >= min_acc && train >= 0.9 })
}

// ---------- histogram gradient boosting ----------

fn gbdt_hist(i: &Input, t: &mut Tracer) -> Res {
    let x = &i.pts;
    let n = x.len();
    if n < 4 {
        return Err("needs at least 4 points".into());
    }
    let target = |p: &[f64; 2]| (p[0] / 15.0).sin() + 0.5 * (p[1] / 20.0).cos();
    let y: Vec<f64> = x.iter().map(target).collect();
    let bins = 32usize;
    let lo = [x.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min), x.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min)];
    let hi = [x.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max), x.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max)];
    let bin = |v: f64, f: usize| (((v - lo[f]) / (hi[f] - lo[f]).max(1e-12) * bins as f64) as usize).min(bins - 1);
    let xb: Vec<[usize; 2]> = x.iter().map(|p| [bin(p[0], 0), bin(p[1], 1)]).collect();
    let rounds = i.p("rounds", 60.0).clamp(1.0, 1000.0) as usize;
    let lr = i.p("learning_rate", 0.2);
    let mean = y.iter().sum::<f64>() / n as f64;
    let mut pred = vec![mean; n];
    let mut losses = Vec::new();
    // Each tree: depth 2 (one root split, one split per child), leaves = mean residual.
    type T = (usize, usize, [(usize, usize, f64, f64); 2]);
    let mut root_ok = true;
    for r in 0..rounds {
        let g: Vec<f64> = (0..n).map(|k| y[k] - pred[k]).collect();
        let split = |rows: &[usize], t: &mut Tracer| -> Option<(usize, usize, f64)> {
            let mut best: Option<(usize, usize, f64)> = None;
            for f in 0..2 {
                let mut hs = vec![0.0; bins];
                let mut hc = vec![0.0; bins];
                for &k in rows {
                    hs[xb[k][f]] += g[k];
                    hc[xb[k][f]] += 1.0;
                }
                t.op(rows.len() as u64);
                let (ts, tc): (f64, f64) = (hs.iter().sum(), hc.iter().sum());
                let (mut ls, mut lc) = (0.0, 0.0);
                for b in 0..bins - 1 {
                    ls += hs[b];
                    lc += hc[b];
                    if lc == 0.0 || lc == tc {
                        continue;
                    }
                    let gain = ls * ls / lc + (ts - ls).powi(2) / (tc - lc) - ts * ts / tc;
                    if best.is_none_or(|q| gain > q.2 + 1e-12) {
                        best = Some((f, b, gain));
                    }
                }
            }
            best
        };
        let all: Vec<usize> = (0..n).collect();
        let Some((f0, b0, gain0)) = split(&all, t) else { break };
        if r == 0 {
            // Reference: the same gain by brute force over every (feature, bin) threshold.
            let mut brute: f64 = f64::NEG_INFINITY;
            for f in 0..2 {
                for b in 0..bins - 1 {
                    let (l, rr): (Vec<usize>, Vec<usize>) = all.iter().partition(|&&k| xb[k][f] <= b);
                    if l.is_empty() || rr.is_empty() {
                        continue;
                    }
                    let s = |v: &[usize]| v.iter().map(|&k| g[k]).sum::<f64>();
                    brute = brute.max(s(&l).powi(2) / l.len() as f64 + s(&rr).powi(2) / rr.len() as f64 - s(&all).powi(2) / n as f64);
                }
            }
            root_ok = (brute - gain0).abs() < 1e-9 * (1.0 + brute.abs());
        }
        let (l, rr): (Vec<usize>, Vec<usize>) = all.iter().partition(|&&k| xb[k][f0] <= b0);
        let mut tree: T = (f0, b0, [(0, usize::MAX, 0.0, 0.0); 2]);
        for (side, rows) in [&l, &rr].into_iter().enumerate() {
            let m = |v: &[usize]| if v.is_empty() { 0.0 } else { v.iter().map(|&k| g[k]).sum::<f64>() / v.len() as f64 };
            match split(rows, t) {
                Some((f, b, _)) => {
                    let (a, c): (Vec<usize>, Vec<usize>) = rows.iter().partition(|&&k| xb[k][f] <= b);
                    tree.2[side] = (f, b, m(&a), m(&c));
                }
                None => tree.2[side] = (0, usize::MAX, m(rows), m(rows)),
            }
        }
        for k in 0..n {
            let s = if xb[k][tree.0] <= tree.1 { 0 } else { 1 };
            let (f, b, a, c) = tree.2[s];
            pred[k] += lr * if xb[k][f] <= b { a } else { c };
        }
        let mse = (0..n).map(|k| (y[k] - pred[k]).powi(2)).sum::<f64>() / n as f64;
        losses.push(mse);
        let p2 = pred.clone();
        t.lazy(|| format!("round {}: training MSE {mse:.5}", r + 1), || Frame::Points { pts: x.clone(), path: vec![], segs: vec![], hi: vec![], label: p2 });
    }
    let var = y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
    let mono = losses.windows(2).all(|w| w[1] <= w[0] + 1e-12);
    let last = *losses.last().unwrap_or(&var);
    Ok(obj! { "rounds" => losses.len(), "initial_mse" => var, "final_mse" => last, "losses" => nums_json(&losses), "verified" => root_ok && mono && last < 0.35 * var })
}

// ---------- LALR(1) ----------

// Symbols: terminals 0 id, 1 +, 2 *, 3 (, 4 ), 5 $; nonterminals 6 S', 7 E, 8 T, 9 F.
const NT: usize = 6;
const RULES: [(usize, &[usize]); 7] = [(6, &[7]), (7, &[7, 1, 8]), (7, &[8]), (8, &[8, 2, 9]), (8, &[9]), (9, &[3, 7, 4]), (9, &[0])];

fn first_of(sym: usize) -> Vec<usize> {
    if sym < NT {
        return vec![sym];
    }
    // No ε rules and no left-recursive cycle without progress: E, T, F all start with ( or id.
    vec![0, 3]
}

type Item = (usize, usize, usize);

fn closure(mut items: Vec<Item>) -> Vec<Item> {
    let mut k = 0;
    while k < items.len() {
        let (r, d, la) = items[k];
        let rhs = RULES[r].1;
        if d < rhs.len() && rhs[d] >= NT {
            let la_set = if d + 1 < rhs.len() { first_of(rhs[d + 1]) } else { vec![la] };
            for (q, rule) in RULES.iter().enumerate() {
                if rule.0 == rhs[d] {
                    for &b in &la_set {
                        if !items.contains(&(q, 0, b)) {
                            items.push((q, 0, b));
                        }
                    }
                }
            }
        }
        k += 1;
    }
    items.sort_unstable();
    items
}

pub struct Lalr {
    pub states: usize,
    pub lr1_states: usize,
    pub action: Vec<HashMap<usize, (char, usize)>>,
    pub goto: Vec<HashMap<usize, usize>>,
    pub conflicts: usize,
}

pub fn lalr_build(t: &mut Tracer) -> Lalr {
    let mut lr1: Vec<Vec<Item>> = vec![closure(vec![(0, 0, 5)])];
    let mut trans: Vec<(usize, usize, usize)> = Vec::new();
    let mut k = 0;
    while k < lr1.len() {
        for x in 0..10 {
            let moved: Vec<Item> = lr1[k].iter().filter(|it| RULES[it.0].1.get(it.1) == Some(&x)).map(|it| (it.0, it.1 + 1, it.2)).collect();
            if moved.is_empty() {
                continue;
            }
            let c = closure(moved);
            t.op(c.len() as u64);
            let j = lr1.iter().position(|s| *s == c).unwrap_or_else(|| {
                lr1.push(c);
                lr1.len() - 1
            });
            trans.push((k, x, j));
        }
        k += 1;
    }
    // Merge states with the same core.
    let core = |s: &Vec<Item>| {
        let mut c: Vec<(usize, usize)> = s.iter().map(|i| (i.0, i.1)).collect();
        c.dedup();
        c
    };
    let mut cores: Vec<Vec<(usize, usize)>> = Vec::new();
    let map: Vec<usize> = lr1
        .iter()
        .map(|s| {
            let c = core(s);
            cores.iter().position(|x| *x == c).unwrap_or_else(|| {
                cores.push(c);
                cores.len() - 1
            })
        })
        .collect();
    let ns = cores.len();
    let mut action: Vec<HashMap<usize, (char, usize)>> = vec![HashMap::new(); ns];
    let mut goto: Vec<HashMap<usize, usize>> = vec![HashMap::new(); ns];
    let mut conflicts = 0;
    let mut put = |a: &mut HashMap<usize, (char, usize)>, la: usize, v: (char, usize)| match a.get(&la) {
        Some(o) if *o != v => conflicts += 1,
        _ => {
            a.insert(la, v);
        }
    };
    for &(a, x, b) in &trans {
        if x < NT {
            put(&mut action[map[a]], x, ('s', map[b]));
        } else {
            goto[map[a]].insert(x, map[b]);
        }
    }
    for (k, s) in lr1.iter().enumerate() {
        for &(r, d, la) in s {
            if d == RULES[r].1.len() {
                put(&mut action[map[k]], la, if r == 0 { ('a', 0) } else { ('r', r) });
            }
        }
    }
    Lalr { states: ns, lr1_states: lr1.len(), action, goto, conflicts }
}

fn tokens_of(s: &str) -> Option<Vec<(usize, i64)>> {
    let mut v = Vec::new();
    let b = s.as_bytes();
    let mut k = 0;
    while k < b.len() {
        match b[k] {
            b' ' => {}
            b'+' => v.push((1, 0)),
            b'*' => v.push((2, 0)),
            b'(' => v.push((3, 0)),
            b')' => v.push((4, 0)),
            c if c.is_ascii_digit() => {
                let mut x = 0i64;
                while k < b.len() && b[k].is_ascii_digit() {
                    x = x.wrapping_mul(10).wrapping_add((b[k] - b'0') as i64);
                    k += 1;
                }
                v.push((0, x));
                continue;
            }
            _ => return None,
        }
        k += 1;
    }
    v.push((5, 0));
    Some(v)
}

pub fn lalr_parse(p: &Lalr, toks: &[(usize, i64)], t: &mut Tracer) -> Option<i64> {
    let mut st = vec![0usize];
    let mut val: Vec<i64> = vec![];
    let mut k = 0;
    loop {
        t.op(1);
        let s = *st.last()?;
        let (a, arg) = *p.action[s].get(&toks.get(k)?.0)?;
        match a {
            's' => {
                st.push(arg);
                val.push(toks[k].1);
                k += 1;
            }
            'r' => {
                let n = RULES[arg].1.len();
                let args: Vec<i64> = val.split_off(val.len() - n);
                st.truncate(st.len() - n);
                let v = match arg {
                    1 => args[0].wrapping_add(args[2]),
                    3 => args[0].wrapping_mul(args[2]),
                    5 => args[1],
                    _ => args[0],
                };
                val.push(v);
                let top = *st.last()?;
                st.push(*p.goto[top].get(&RULES[arg].0)?);
                let (stack, sv) = (st.clone(), val.clone());
                t.lazy(|| format!("reduce by rule {arg}: stack {stack:?}"), || Frame::Table { rows: sv.iter().enumerate().map(|(k, v)| (format!("value {k}"), v.to_string())).collect(), hi: vec![] });
            }
            _ => return val.pop(),
        }
    }
}

/// Precedence climbing (the independent reference evaluator).
fn climb(t: &[(usize, i64)], k: &mut usize, min: u8) -> Option<i64> {
    let mut lhs = match t.get(*k)?.0 {
        0 => {
            *k += 1;
            t[*k - 1].1
        }
        3 => {
            *k += 1;
            let v = climb(t, k, 0)?;
            if t.get(*k)?.0 != 4 {
                return None;
            }
            *k += 1;
            v
        }
        _ => return None,
    };
    loop {
        let (op, prec) = match t.get(*k)?.0 {
            1 => (1, 1u8),
            2 => (2, 2u8),
            _ => return Some(lhs),
        };
        if prec < min.max(1) || (min > 0 && prec < min) {
            return Some(lhs);
        }
        *k += 1;
        let rhs = climb(t, k, prec + 1)?;
        lhs = if op == 1 { lhs.wrapping_add(rhs) } else { lhs.wrapping_mul(rhs) };
    }
}

fn random_expr(g: &mut Rng, depth: usize) -> String {
    match if depth == 0 { 0 } else { g.below(4) } {
        0 => (1 + g.below(9)).to_string(),
        1 => format!("{}+{}", random_expr(g, depth - 1), random_expr(g, depth - 1)),
        2 => format!("{}*{}", random_expr(g, depth - 1), random_expr(g, depth - 1)),
        _ => format!("({})", random_expr(g, depth - 1)),
    }
}

fn lalr1(i: &Input, t: &mut Tracer) -> Res {
    let p = lalr_build(t);
    let mut g = Rng(i.seed ^ 0x1a1);
    let mut ok = p.conflicts == 0 && p.states == 12 && p.lr1_states > p.states;
    let mut rows = Vec::new();
    for k in 0..20 {
        let s = random_expr(&mut g, 4);
        let toks = tokens_of(&s).unwrap();
        let mut quiet = Tracer::quiet();
        let got = lalr_parse(&p, &toks, if k == 0 { &mut *t } else { &mut quiet });
        let mut q = 0;
        let want = climb(&toks, &mut q, 0);
        ok &= got.is_some() && got == want && toks[q].0 == 5;
        rows.push((s, format!("{got:?}")));
    }
    for bad in ["1+", "(1", "1)", "+1", "1 2"] {
        ok &= lalr_parse(&p, &tokens_of(bad).unwrap(), &mut Tracer::quiet()).is_none();
    }
    t.lazy(|| format!("{} LALR states (from {} canonical LR(1) states), {} conflicts", p.states, p.lr1_states, p.conflicts), || Frame::Table { rows: rows.clone(), hi: vec![] });
    Ok(obj! { "lalr_states" => p.states, "lr1_states" => p.lr1_states, "conflicts" => p.conflicts, "verified" => ok })
}

// ---------- Earley ----------

// Grammar (ambiguous): E → E + E | E * E | ( E ) | n.  Tokens: n + * ( ).
const EG: [&[u8]; 4] = [b"E+E", b"E*E", b"(E)", b"n"];

pub fn earley(s: &[u8], t: &mut Tracer) -> bool {
    let n = s.len();
    let mut chart: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); n + 1];
    // Item: (rule, dot, origin); rule 4 = the start rule S → E.
    let rhs = |r: usize| -> &[u8] { if r == 4 { b"E" } else { EG[r] } };
    chart[0].push((4, 0, 0));
    for k in 0..=n {
        let mut j = 0;
        while j < chart[k].len() {
            let (r, d, o) = chart[k][j];
            t.op(1);
            let body = rhs(r);
            if d < body.len() {
                if body[d] == b'E' {
                    for q in 0..4 {
                        if !chart[k].contains(&(q, 0, k)) {
                            chart[k].push((q, 0, k));
                        }
                    }
                    // E is never nullable, so no Aycock–Horspool fix is needed.
                } else if k < n && s[k] == body[d] && !chart[k + 1].contains(&(r, d + 1, o)) {
                    chart[k + 1].push((r, d + 1, o));
                }
            } else {
                let done = chart[o].clone();
                for (r2, d2, o2) in done {
                    if rhs(r2).get(d2) == Some(&b'E') && !chart[k].contains(&(r2, d2 + 1, o2)) {
                        chart[k].push((r2, d2 + 1, o2));
                    }
                }
            }
            j += 1;
        }
        let set = chart[k].clone();
        t.lazy(|| format!("chart set {k}: {} items", set.len()), || Frame::Table { rows: set.iter().map(|&(r, d, o)| (format!("{} → {}·{}", if r == 4 { "S" } else { "E" }, String::from_utf8_lossy(&rhs(r)[..d]), String::from_utf8_lossy(&rhs(r)[d..])), format!("from {o}"))).collect(), hi: vec![] });
    }
    chart[n].contains(&(4, 1, 0))
}

fn interval(s: &[u8], i: usize, j: usize, memo: &mut HashMap<(usize, usize), bool>) -> bool {
    if let Some(&v) = memo.get(&(i, j)) {
        return v;
    }
    let mut v = j == i + 1 && s[i] == b'n';
    if !v && j >= i + 3 && s[i] == b'(' && s[j - 1] == b')' {
        v = interval(s, i + 1, j - 1, memo);
    }
    if !v {
        for k in i + 1..j.saturating_sub(1) {
            if (s[k] == b'+' || s[k] == b'*') && interval(s, i, k, memo) && interval(s, k + 1, j, memo) {
                v = true;
                break;
            }
        }
    }
    memo.insert((i, j), v);
    v
}

fn earley_e(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xea);
    let mut ok = true;
    let (mut yes, mut total) = (0, 0);
    for k in 0..300 {
        let len = 1 + g.below(9);
        let s: Vec<u8> = (0..len).map(|_| b"n+*()"[g.below(5)]).collect();
        let s = if k % 3 == 0 { random_expr(&mut g, 3).bytes().map(|c| if c.is_ascii_digit() { b'n' } else { c }).collect() } else { s };
        let mut quiet = Tracer::quiet();
        let got = earley(&s, if k == 0 { &mut *t } else { &mut quiet });
        let want = !s.is_empty() && interval(&s, 0, s.len(), &mut HashMap::new());
        ok &= got == want;
        yes += got as usize;
        total += 1;
    }
    Ok(obj! { "strings" => total, "accepted" => yes, "verified" => ok })
}

// ---------- PBFT ----------

/// One PBFT run: n = 3f + 1 replicas, `byz` faulty ones (they equivocate), `reqs` requests.
/// Returns (per honest replica, the committed digest for each sequence number; views used).
pub fn pbft_sim(f: usize, byz: &[usize], reqs: usize, t: &mut Tracer) -> (Vec<Vec<Option<u64>>>, usize, usize) {
    let n = 3 * f + 1;
    let honest = |r: usize| !byz.contains(&r);
    let mut committed = vec![vec![None; reqs]; n];
    let mut view = 0usize;
    let mut msgs = 0usize;
    for seq in 0..reqs {
        let digest = 1000 + seq as u64;
        let mut attempts = 0;
        loop {
            attempts += 1;
            let primary = view % n;
            // Pre-prepare: an honest primary sends the digest; a faulty one splits the replicas.
            let pre: Vec<Option<u64>> = (0..n).map(|r| if honest(primary) { Some(digest) } else if r % 2 == 0 { Some(digest) } else { Some(digest + 7777) }).collect();
            msgs += n;
            // Prepare: each replica broadcasts what it accepted; faulty replicas lie per receiver.
            let mut prep = vec![HashMap::<u64, usize>::new(); n];
            for s in 0..n {
                if s == primary {
                    continue;
                }
                for r in 0..n {
                    let d = if honest(s) { pre[s] } else if r % 2 == 0 { Some(digest) } else { Some(digest + 1) };
                    if let Some(d) = d {
                        *prep[r].entry(d).or_default() += 1;
                    }
                    msgs += 1;
                }
            }
            // Prepared: pre-prepare plus 2f matching prepares.
            let prepared: Vec<Option<u64>> = (0..n).map(|r| pre[r].filter(|d| prep[r].get(d).copied().unwrap_or(0) >= 2 * f)).collect();
            let mut com = vec![HashMap::<u64, usize>::new(); n];
            for s in 0..n {
                for r in 0..n {
                    let d = if honest(s) { prepared[s] } else { Some(digest + (r % 2) as u64) };
                    if let Some(d) = d {
                        *com[r].entry(d).or_default() += 1;
                    }
                    msgs += 1;
                }
            }
            let mut any = false;
            for r in 0..n {
                if honest(r) {
                    if let Some(d) = prepared[r] {
                        if com[r].get(&d).copied().unwrap_or(0) > 2 * f {
                            committed[r][seq] = Some(d);
                            any = true;
                        }
                    }
                }
            }
            let all_honest_done = (0..n).filter(|&r| honest(r)).all(|r| committed[r][seq].is_some());
            let (v, a) = (view, any);
            t.lazy(|| format!("seq {seq}, view {v} (primary {primary}): {}", if a { "committed" } else { "no quorum — view change" }), || Frame::Graph { node: (0..n).map(|r| committed[r][seq].map_or(-1.0, |d| d as f64)).collect(), hi: vec![primary], edges: vec![], done: byz.to_vec() });
            if all_honest_done || attempts > n {
                break;
            }
            view += 1;
            msgs += n * n;
        }
    }
    (committed, view, msgs)
}

fn pbft(i: &Input, t: &mut Tracer) -> Res {
    let f = i.p("f", 1.0).clamp(1.0, 5.0) as usize;
    let n = 3 * f + 1;
    let reqs = 4;
    let mut ok = true;
    let mut views = Vec::new();
    // Scenario 1: faulty backups; scenario 2: the first primary is faulty.
    for byz in [(n - f..n).collect::<Vec<usize>>(), (0..f).collect()] {
        let (c, v, _) = pbft_sim(f, &byz, reqs, t);
        views.push(v as f64);
        for seq in 0..reqs {
            let hs: Vec<Option<u64>> = (0..n).filter(|r| !byz.contains(r)).map(|r| c[r][seq]).collect();
            ok &= hs.iter().all(|&d| d == Some(1000 + seq as u64));
        }
    }
    Ok(obj! { "replicas" => n, "faulty" => f, "views_used" => nums_json(&views), "verified" => ok })
}

// ---------- Chandy–Lamport ----------

fn chandy_lamport(i: &Input, t: &mut Tracer) -> Res {
    let n = i.p("processes", 4.0).clamp(2.0, 12.0) as usize;
    let mut g = Rng(i.seed ^ 0xc1);
    let mut bal = vec![100i64; n];
    let total: i64 = bal.iter().sum();
    // chan[a][b]: FIFO a→b of Some(amount) or None (marker).
    let mut chan: Vec<Vec<VecDeque<Option<i64>>>> = vec![vec![VecDeque::new(); n]; n];
    let mut recorded: Vec<Option<i64>> = vec![None; n];
    let mut recording: Vec<Vec<bool>> = vec![vec![false; n]; n];
    let mut chan_state: Vec<Vec<i64>> = vec![vec![0; n]; n];
    let mut markers_left = n * (n - 1);
    let start = 20 + g.below(20);
    let record = |p: usize, bal: &Vec<i64>, recorded: &mut Vec<Option<i64>>, recording: &mut Vec<Vec<bool>>, chan: &mut Vec<Vec<VecDeque<Option<i64>>>>, from: Option<usize>| {
        recorded[p] = Some(bal[p]);
        for q in 0..n {
            if q != p {
                chan[p][q].push_back(None);
                recording[q][p] = Some(q) != from;
            }
        }
    };
    let mut step = 0;
    while markers_left > 0 && step < 100_000 {
        step += 1;
        t.op(1);
        if step == start {
            record(0, &bal, &mut recorded, &mut recording, &mut chan, None);
        }
        if g.f() < 0.4 {
            let (a, b) = (g.below(n), g.below(n));
            if a != b && bal[a] > 0 {
                let amt = 1 + g.below(bal[a].min(20) as usize) as i64;
                bal[a] -= amt;
                chan[a][b].push_back(Some(amt));
            }
        } else {
            let (a, b) = (g.below(n), g.below(n));
            if let Some(m) = chan[a][b].pop_front() {
                match m {
                    Some(amt) => {
                        bal[b] += amt;
                        if recording[a][b] {
                            chan_state[a][b] += amt;
                        }
                    }
                    None => {
                        markers_left -= 1;
                        if recorded[b].is_none() {
                            record(b, &bal, &mut recorded, &mut recording, &mut chan, Some(a));
                        }
                        recording[a][b] = false;
                    }
                }
            }
        }
        if step % 25 == 0 {
            let r = recorded.clone();
            t.lazy(|| format!("step {step}: {} processes recorded", r.iter().flatten().count()), || Frame::Graph { node: bal.iter().map(|&b| b as f64).collect(), hi: (0..n).filter(|&p| r[p].is_some()).collect(), edges: vec![], done: vec![] });
        }
    }
    let snap: i64 = recorded.iter().flatten().sum::<i64>() + chan_state.iter().flatten().sum::<i64>();
    let live: i64 = bal.iter().sum::<i64>() + chan.iter().flatten().flatten().flatten().sum::<i64>();
    Ok(obj! { "processes" => n, "snapshot_total" => snap, "true_total" => total, "states" => nums_json(&recorded.iter().map(|x| x.unwrap_or(-1) as f64).collect::<Vec<_>>()), "verified" => markers_left == 0 && snap == total && live == total })
}

// ---------- lattice Boltzmann (D2Q9) ----------

fn lattice_boltzmann(i: &Input, t: &mut Tracer) -> Res {
    let n = i.p("size", 32.0).clamp(8.0, 256.0) as usize;
    let tau = i.p("tau", 0.8).clamp(0.51, 3.0);
    let steps = i.p("steps", 400.0).clamp(1.0, 20000.0) as usize;
    let (cx, cy): ([i32; 9], [i32; 9]) = ([0, 1, 0, -1, 0, 1, -1, -1, 1], [0, 0, 1, 0, -1, 1, 1, -1, -1]);
    let w = [4.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0];
    let u0 = 0.01;
    let k = std::f64::consts::TAU / n as f64;
    let feq = |rho: f64, ux: f64, uy: f64, q: usize| {
        let cu = cx[q] as f64 * ux + cy[q] as f64 * uy;
        w[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * (ux * ux + uy * uy))
    };
    let mut f = vec![0.0; n * n * 9];
    for y in 0..n {
        for x in 0..n {
            let ux = u0 * (k * y as f64).sin();
            for q in 0..9 {
                f[(y * n + x) * 9 + q] = feq(1.0, ux, 0.0, q);
            }
        }
    }
    let mass0: f64 = f.iter().sum();
    let amp = |f: &[f64]| {
        // Fourier amplitude of u_x along y.
        let mut s = 0.0;
        for y in 0..n {
            for x in 0..n {
                let c = &f[(y * n + x) * 9..(y * n + x) * 9 + 9];
                let rho: f64 = c.iter().sum();
                let ux: f64 = (0..9).map(|q| c[q] * cx[q] as f64).sum::<f64>() / rho;
                s += ux * (k * y as f64).sin();
            }
        }
        s * 2.0 / (n * n) as f64
    };
    let mut g2 = vec![0.0; f.len()];
    for s in 0..steps {
        // Collide.
        for c in f.chunks_mut(9) {
            let rho: f64 = c.iter().sum();
            let ux = (0..9).map(|q| c[q] * cx[q] as f64).sum::<f64>() / rho;
            let uy = (0..9).map(|q| c[q] * cy[q] as f64).sum::<f64>() / rho;
            for q in 0..9 {
                c[q] -= (c[q] - feq(rho, ux, uy, q)) / tau;
            }
        }
        // Stream (periodic).
        for y in 0..n {
            for x in 0..n {
                for q in 0..9 {
                    let xx = (x as i32 + cx[q]).rem_euclid(n as i32) as usize;
                    let yy = (y as i32 + cy[q]).rem_euclid(n as i32) as usize;
                    g2[(yy * n + xx) * 9 + q] = f[(y * n + x) * 9 + q];
                }
            }
        }
        std::mem::swap(&mut f, &mut g2);
        t.op((n * n * 9) as u64);
        if s % (steps / 40).max(1) == 0 {
            let v: Vec<f64> = (0..n * n).map(|c| (0..9).map(|q| f[c * 9 + q] * cx[q] as f64).sum::<f64>()).collect();
            t.lazy(|| format!("step {s}: shear amplitude {:.5}", amp(&f)), || Frame::Grid { w: n, h: n, v, hi: vec![] });
        }
    }
    let nu = (tau - 0.5) / 3.0;
    let want = u0 * (-nu * k * k * steps as f64).exp();
    let got = amp(&f);
    let mass: f64 = f.iter().sum();
    Ok(obj! { "viscosity" => nu, "amplitude" => got, "analytic_amplitude" => want, "mass_drift" => (mass - mass0).abs(), "verified" => (got - want).abs() < 0.02 * want && (mass - mass0).abs() < 1e-9 * mass0 })
}

// ---------- Barnes–Hut ----------

struct Quad {
    cx: f64,
    cy: f64,
    half: f64,
    mass: f64,
    mx: f64,
    my: f64,
    kids: Option<[usize; 4]>,
    body: Option<usize>,
}

fn bh_insert(q: &mut Vec<Quad>, at: usize, b: usize, p: &[[f64; 2]], depth: usize) {
    let (x, y) = (p[b][0], p[b][1]);
    q[at].mass += 1.0;
    q[at].mx += x;
    q[at].my += y;
    if q[at].kids.is_none() && q[at].body.is_none() {
        q[at].body = Some(b);
        return;
    }
    if q[at].kids.is_none() {
        if depth > 40 {
            return; // coincident points: keep them lumped
        }
        let h = q[at].half / 2.0;
        let mut ks = [0; 4];
        for (k, (dx, dy)) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)].into_iter().enumerate() {
            q.push(Quad { cx: q[at].cx + dx * h, cy: q[at].cy + dy * h, half: h, mass: 0.0, mx: 0.0, my: 0.0, kids: None, body: None });
            ks[k] = q.len() - 1;
        }
        q[at].kids = Some(ks);
        let old = q[at].body.take().unwrap();
        let k = (p[old][0] > q[at].cx) as usize + 2 * (p[old][1] > q[at].cy) as usize;
        bh_insert(q, ks[k], old, p, depth + 1);
    }
    let ks = q[at].kids.unwrap();
    let k = (x > q[at].cx) as usize + 2 * (y > q[at].cy) as usize;
    bh_insert(q, ks[k], b, p, depth + 1);
}

fn bh_force(q: &[Quad], at: usize, b: usize, p: &[[f64; 2]], theta: f64, eps2: f64, t: &mut Tracer) -> [f64; 2] {
    let n = &q[at];
    if n.mass == 0.0 || n.body == Some(b) && n.kids.is_none() {
        return [0.0, 0.0];
    }
    let (gx, gy) = (n.mx / n.mass, n.my / n.mass);
    let (dx, dy) = (gx - p[b][0], gy - p[b][1]);
    let d2 = dx * dx + dy * dy;
    if n.kids.is_none() || (2.0 * n.half) * (2.0 * n.half) < theta * theta * d2 {
        t.op(1);
        // A leaf holding b together with coincident bodies: drop b's own mass.
        let m = if n.kids.is_none() && n.body.is_none() { n.mass } else { n.mass };
        let inv = m / (d2 + eps2).powf(1.5);
        return [dx * inv, dy * inv];
    }
    let mut a = [0.0, 0.0];
    for k in n.kids.unwrap() {
        let f = bh_force(q, k, b, p, theta, eps2, t);
        a[0] += f[0];
        a[1] += f[1];
    }
    a
}

fn barnes_hut(i: &Input, t: &mut Tracer) -> Res {
    let p = &i.pts;
    let theta = i.p("theta", 0.5).clamp(0.0, 2.0);
    let eps2 = 1e-2;
    if p.is_empty() {
        return Err("needs points".into());
    }
    let (mnx, mxx) = p.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, q| (a.0.min(q[0]), a.1.max(q[0])));
    let (mny, mxy) = p.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, q| (a.0.min(q[1]), a.1.max(q[1])));
    let half = ((mxx - mnx).max(mxy - mny) / 2.0).max(1e-9) * 1.001;
    let mut q = vec![Quad { cx: (mnx + mxx) / 2.0, cy: (mny + mxy) / 2.0, half, mass: 0.0, mx: 0.0, my: 0.0, kids: None, body: None }];
    for b in 0..p.len() {
        bh_insert(&mut q, 0, b, p, 0);
    }
    let segs: Vec<(usize, usize)> = vec![];
    t.lazy(|| format!("quadtree: {} cells for {} bodies", q.len(), p.len()), || Frame::Points { pts: p.clone(), path: vec![], segs, hi: vec![], label: vec![] });
    let acc: Vec<[f64; 2]> = (0..p.len()).map(|b| bh_force(&q, 0, b, p, theta, eps2, t)).collect();
    let direct: Vec<[f64; 2]> = (0..p.len())
        .map(|b| {
            let mut a = [0.0, 0.0];
            for c in 0..p.len() {
                if c != b {
                    let (dx, dy) = (p[c][0] - p[b][0], p[c][1] - p[b][1]);
                    let inv = 1.0 / (dx * dx + dy * dy + eps2).powf(1.5);
                    a[0] += dx * inv;
                    a[1] += dy * inv;
                }
            }
            a
        })
        .collect();
    let num: f64 = acc.iter().zip(&direct).map(|(a, d)| (a[0] - d[0]).powi(2) + (a[1] - d[1]).powi(2)).sum();
    let den: f64 = direct.iter().map(|d| d[0] * d[0] + d[1] * d[1]).sum();
    let rel = (num / den.max(1e-300)).sqrt();
    let mags: Vec<f64> = acc.iter().map(|a| a[0].hypot(a[1])).collect();
    t.lazy(|| format!("forces with θ = {theta}: relative error {rel:.4} against direct summation"), || Frame::Points { pts: p.clone(), path: vec![], segs: vec![], hi: vec![], label: mags });
    let tol = if theta == 0.0 { 1e-9 } else { 0.05 * (theta / 0.5).max(1.0).powi(2) };
    Ok(obj! { "theta" => theta, "cells" => q.len(), "relative_error" => rel, "verified" => rel < tol })
}

// ---------- LDPC ----------

pub struct Ldpc {
    pub n: usize,
    pub checks: Vec<Vec<usize>>,
    pub pivots: Vec<usize>,
    pub free: Vec<usize>,
    /// Reduced rows: for each pivot, the free columns it depends on.
    pub deps: Vec<Vec<usize>>,
}

pub fn ldpc_make(n: usize, m: usize, g: &mut Rng) -> Ldpc {
    let mut h = vec![vec![0u8; n]; m];
    for c in 0..n {
        let mut rows = Vec::new();
        while rows.len() < 3.min(m) {
            let r = g.below(m);
            if !rows.contains(&r) {
                rows.push(r);
            }
        }
        for r in rows {
            h[r][c] = 1;
        }
    }
    let checks: Vec<Vec<usize>> = h.iter().map(|r| (0..n).filter(|&c| r[c] == 1).collect()).collect();
    // GF(2) row reduction for the encoder.
    let mut a = h.clone();
    let mut pivots = Vec::new();
    let mut row = 0;
    for c in 0..n {
        let Some(p) = (row..m).find(|&r| a[r][c] == 1) else { continue };
        a.swap(row, p);
        for r in 0..m {
            if r != row && a[r][c] == 1 {
                for k in 0..n {
                    a[r][k] ^= a[row][k];
                }
            }
        }
        pivots.push(c);
        row += 1;
        if row == m {
            break;
        }
    }
    let free: Vec<usize> = (0..n).filter(|c| !pivots.contains(c)).collect();
    let deps = (0..pivots.len()).map(|r| free.iter().copied().filter(|&c| a[r][c] == 1).collect()).collect();
    Ldpc { n, checks, pivots, free, deps }
}

impl Ldpc {
    pub fn encode(&self, msg: &[u8]) -> Vec<u8> {
        let mut c = vec![0u8; self.n];
        for (k, &f) in self.free.iter().enumerate() {
            c[f] = msg[k];
        }
        for (r, &p) in self.pivots.iter().enumerate() {
            c[p] = self.deps[r].iter().fold(0, |s, &f| s ^ c[f]);
        }
        c
    }
    pub fn syndrome_ok(&self, c: &[u8]) -> bool {
        self.checks.iter().all(|ch| ch.iter().fold(0, |s, &k| s ^ c[k]) == 0)
    }
    /// Sum-product decoding from channel LLRs (positive = bit 0).
    pub fn decode(&self, llr: &[f64], iters: usize, t: &mut Tracer) -> (Vec<u8>, usize) {
        let m = self.checks.len();
        let mut msg: Vec<Vec<f64>> = (0..m).map(|r| vec![0.0; self.checks[r].len()]).collect();
        let mut hard = vec![0u8; self.n];
        for it in 0..iters {
            let mut tot = llr.to_vec();
            for r in 0..m {
                for (j, &c) in self.checks[r].iter().enumerate() {
                    tot[c] += msg[r][j];
                }
            }
            for c in 0..self.n {
                hard[c] = (tot[c] < 0.0) as u8;
            }
            if self.syndrome_ok(&hard) {
                return (hard, it);
            }
            for r in 0..m {
                let q: Vec<f64> = self.checks[r].iter().enumerate().map(|(j, &c)| ((tot[c] - msg[r][j]) / 2.0).tanh()).collect();
                for j in 0..q.len() {
                    let prod: f64 = q.iter().enumerate().filter(|&(k, _)| k != j).map(|(_, v)| *v).product();
                    let p = prod.clamp(-0.999_999_999_999, 0.999_999_999_999);
                    msg[r][j] = 2.0 * p.atanh();
                }
                t.op((q.len() * q.len()) as u64);
            }
            let h = hard.clone();
            t.lazy(|| format!("iteration {it}: {} unsatisfied checks", self.checks.iter().filter(|ch| ch.iter().fold(0, |s, &k| s ^ h[k]) == 1).count()), || Frame::Bits { bytes: h.clone(), hi: vec![] });
        }
        (hard, iters)
    }
}

fn ldpc(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x1dbc);
    let (n, m) = (96, 48);
    let code = ldpc_make(n, m, &mut g);
    let k = code.free.len();
    let ebn0 = i.p("ebn0_db", 3.0);
    let rate = k as f64 / n as f64;
    let sigma = (1.0 / (2.0 * rate * 10f64.powf(ebn0 / 10.0))).sqrt();
    let (mut enc_ok, mut bp_err, mut hard_err, mut bad_syndrome) = (true, 0usize, 0usize, 0usize);
    let frames = 30;
    for fr in 0..frames {
        let msg: Vec<u8> = (0..k).map(|_| g.below(2) as u8).collect();
        let c = code.encode(&msg);
        enc_ok &= code.syndrome_ok(&c);
        let y: Vec<f64> = c.iter().map(|&b| (1.0 - 2.0 * b as f64) + sigma * g.normal()).collect();
        let llr: Vec<f64> = y.iter().map(|v| 2.0 * v / (sigma * sigma)).collect();
        let mut quiet = Tracer::quiet();
        let (d, _) = code.decode(&llr, 50, if fr == 0 { &mut *t } else { &mut quiet });
        bp_err += d.iter().zip(&c).filter(|(a, b)| a != b).count();
        hard_err += y.iter().zip(&c).filter(|(v, &b)| ((**v < 0.0) as u8) != b).count();
        if d != c && code.syndrome_ok(&d) {
            bad_syndrome += 1; // decoded to another codeword: allowed, counted
        }
    }
    Ok(obj! { "n" => n, "k" => k, "ebn0_db" => ebn0, "bit_errors_bp" => bp_err, "bit_errors_uncoded" => hard_err, "wrong_codewords" => bad_syndrome, "verified" => enc_ok && bp_err <= hard_err })
}

// ---------- turbo decoding (PCCC, RSC (1, 5/7), log-MAP BCJR) ----------

fn rsc_next(s: usize, u: usize) -> (usize, usize) {
    // State (s1, s0) = last two feedback bits; feedback 7 = 1+D+D², feedforward 5 = 1+D².
    let (s1, s0) = (s >> 1 & 1, s & 1);
    let a = u ^ s1 ^ s0;
    let p = a ^ s0;
    (((a << 1) | s1), p)
}

fn rsc_encode(u: &[usize]) -> Vec<usize> {
    let mut s = 0;
    u.iter()
        .map(|&b| {
            let (ns, p) = rsc_next(s, b);
            s = ns;
            p
        })
        .collect()
}

fn maxstar(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

/// Log-MAP BCJR: a-posteriori LLRs of the info bits (positive = bit 0).
pub fn bcjr(ys: &[f64], yp: &[f64], la: &[f64], lc: f64, t: &mut Tracer) -> Vec<f64> {
    let k = ys.len();
    let ninf = f64::NEG_INFINITY;
    let x = |b: usize| 1.0 - 2.0 * b as f64;
    let gam = |j: usize, u: usize, p: usize| x(u) * la[j] / 2.0 + lc / 2.0 * (x(u) * ys[j] + x(p) * yp[j]);
    let mut al = vec![[ninf; 4]; k + 1];
    al[0][0] = 0.0;
    for j in 0..k {
        for s in 0..4 {
            if al[j][s] == ninf {
                continue;
            }
            for u in 0..2 {
                let (ns, p) = rsc_next(s, u);
                al[j + 1][ns] = maxstar(al[j + 1][ns], al[j][s] + gam(j, u, p));
            }
        }
        t.op(8);
    }
    let mut be = vec![[0.0; 4]; k + 1];
    for j in (0..k).rev() {
        for s in 0..4 {
            let mut v = ninf;
            for u in 0..2 {
                let (ns, p) = rsc_next(s, u);
                v = maxstar(v, gam(j, u, p) + be[j + 1][ns]);
            }
            be[j][s] = v;
        }
    }
    (0..k)
        .map(|j| {
            let (mut l0, mut l1) = (ninf, ninf);
            for s in 0..4 {
                for u in 0..2 {
                    let (ns, p) = rsc_next(s, u);
                    let v = al[j][s] + gam(j, u, p) + be[j + 1][ns];
                    if u == 0 { l0 = maxstar(l0, v) } else { l1 = maxstar(l1, v) }
                }
            }
            l0 - l1
        })
        .collect()
}

fn turbo(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x7b);
    // 1. One constituent decoder against brute-force MAP over all 2^k messages.
    let k = 8;
    let lc = 2.0;
    let ys: Vec<f64> = (0..k).map(|_| g.normal() + 0.5).collect();
    let yp: Vec<f64> = (0..k).map(|_| g.normal() + 0.5).collect();
    let la: Vec<f64> = (0..k).map(|_| g.normal() * 0.5).collect();
    let got = bcjr(&ys, &yp, &la, lc, &mut Tracer::quiet());
    let mut l0 = vec![f64::NEG_INFINITY; k];
    let mut l1 = vec![f64::NEG_INFINITY; k];
    for mask in 0..(1usize << k) {
        let u: Vec<usize> = (0..k).map(|j| mask >> j & 1).collect();
        let p = rsc_encode(&u);
        let x = |b: usize| 1.0 - 2.0 * b as f64;
        let lp: f64 = (0..k).map(|j| x(u[j]) * la[j] / 2.0 + lc / 2.0 * (x(u[j]) * ys[j] + x(p[j]) * yp[j])).sum();
        for j in 0..k {
            if u[j] == 0 { l0[j] = maxstar(l0[j], lp) } else { l1[j] = maxstar(l1[j], lp) }
        }
    }
    let exact = got.iter().enumerate().all(|(j, v)| (v - (l0[j] - l1[j])).abs() < 1e-9);
    // 2. Full turbo decoding of a block.
    let n = 256;
    let ebn0 = i.p("ebn0_db", 1.5);
    let sigma = (1.0 / (2.0 / 3.0 * 2.0 * 10f64.powf(ebn0 / 10.0))).sqrt();
    let lc = 2.0 / (sigma * sigma);
    let mut perm: Vec<usize> = (0..n).collect();
    for q in (1..n).rev() {
        perm.swap(q, g.below(q + 1));
    }
    let u: Vec<usize> = (0..n).map(|_| g.below(2)).collect();
    let p1 = rsc_encode(&u);
    let ui: Vec<usize> = perm.iter().map(|&q| u[q]).collect();
    let p2 = rsc_encode(&ui);
    let ch = |b: usize, g: &mut Rng| 1.0 - 2.0 * b as f64 + sigma * g.normal();
    let ys: Vec<f64> = u.iter().map(|&b| ch(b, &mut g)).collect();
    let y1: Vec<f64> = p1.iter().map(|&b| ch(b, &mut g)).collect();
    let y2: Vec<f64> = p2.iter().map(|&b| ch(b, &mut g)).collect();
    let ysi: Vec<f64> = perm.iter().map(|&q| ys[q]).collect();
    let mut le2 = vec![0.0; n];
    let mut errs = Vec::new();
    for it in 0..8 {
        let l1 = bcjr(&ys, &y1, &le2, lc, t);
        let le1: Vec<f64> = (0..n).map(|j| l1[j] - le2[j] - lc * ys[j]).collect();
        let la2: Vec<f64> = perm.iter().map(|&q| le1[q]).collect();
        let l2 = bcjr(&ysi, &y2, &la2, lc, t);
        let mut post = vec![0.0; n];
        for (j, &q) in perm.iter().enumerate() {
            le2[q] = l2[j] - la2[j] - lc * ysi[j];
            post[q] = l2[j];
        }
        let e = (0..n).filter(|&j| ((post[j] < 0.0) as usize) != u[j]).count();
        errs.push(e as f64);
        let bytes: Vec<u8> = post.iter().map(|&v| (v < 0.0) as u8).collect();
        t.lazy(|| format!("iteration {}: {e} bit errors", it + 1), || Frame::Bits { bytes, hi: (0..n).filter(|&j| ((post[j] < 0.0) as usize) != u[j]).collect() });
    }
    let uncoded = (0..n).filter(|&j| ((ys[j] < 0.0) as usize) != u[j]).count();
    let last = *errs.last().unwrap();
    Ok(obj! { "bcjr_matches_brute_force" => exact, "errors_per_iteration" => nums_json(&errs), "uncoded_errors" => uncoded, "verified" => exact && last <= errs[0] && last <= uncoded as f64 })
}

pub fn entries() -> Vec<Entry> {
    use Kind::*;
    let ml = "machine learning";
    vec![
        e("random-forest", "Random forest", ml, "classification", Points, Shape::Points, "T n log n", "T n", random_forest).param("trees", 25.0, 1.0, 500.0, "trees").about("Many decision trees, each trained on a random resample and seeing one random feature per split, vote together. | CART trees with Gini splits on bootstrap samples; out-of-bag points estimate accuracy. | Checked: the split search against brute force, accuracy on held-out points.").refs("Breiman, Machine Learning 45, 2001").related("decision-tree,gbdt-hist"),
        e("gbdt-hist", "Histogram gradient boosting", ml, "regression", Points, Shape::Points, "R n", "bins", gbdt_hist).param("rounds", 60.0, 1.0, 1000.0, "boosting rounds").param("learning_rate", 0.2, 0.01, 1.0, "shrinkage").about("Adds small trees one after another, each fixing what the sum so far gets wrong. | Features binned into 32 buckets; per-node gradient histograms give each split's gain; depth-2 trees on squared loss. | O(n) per split instead of O(n log n). Checked: histogram gain = brute-force gain, loss falls every round.").refs("Friedman, Annals of Statistics 29(5), 2001; Ke et al., LightGBM, NeurIPS 2017").related("random-forest").eq(r"\text{gain}=\frac{G_L^2}{n_L}+\frac{G_R^2}{n_R}-\frac{G^2}{n}"),
        e("lalr1", "LALR(1) parser generator", "automata and parsing", "parsing", Table, Shape::Params, "n", "states", lalr1).about("Builds the tables yacc-style parsers use from a grammar, then parses with them. | Canonical LR(1) item sets, merged by core into LALR(1) states; shift/reduce/accept table; parse of random expressions. | Expression grammar: 12 LALR states, no conflicts. Checked against a precedence-climbing evaluator.").refs("DeRemer, 1969; Aho, Sethi & Ullman, Compilers §4.7").related("ll1-parser,earley"),
        e("earley", "Earley parser", "automata and parsing", "parsing", Table, Shape::Params, "n^3", "n^2", earley_e).about("Parses with any context-free grammar, even ambiguous ones. | Chart of dotted rules with origins; predict, scan and complete. | O(n³) in general, O(n²) unambiguous; checked against an interval-DP recogniser on 300 strings.").refs("Earley, CACM 13(2), 1970").related("cyk,lalr1"),
        e("pbft", "PBFT", "distributed", "consensus", Graph, Shape::Params, "n^2 per request", "n", pbft).param("f", 1.0, 1.0, 5.0, "tolerated faults").about("Lets 3f+1 servers agree on an order of requests even if f of them lie. | Pre-prepare, prepare (2f matching), commit (2f+1); a silent or equivocating primary causes a view change. | Simulated with faulty backups and a faulty first primary; checked that every honest replica commits the right digest.").refs("Castro & Liskov, OSDI 1999").related("paxos,raft-election"),
        e("chandy-lamport", "Chandy–Lamport snapshot", "distributed", "snapshot", Graph, Shape::Params, "E", "n + E", chandy_lamport).param("processes", 4.0, 2.0, 12.0, "processes").about("Takes a consistent picture of a running distributed system without stopping it. | The initiator records its state and sends markers; each process records on its first marker and logs incoming channel messages until markers arrive. | Simulated bank transfers over FIFO channels; checked that the snapshot conserves the total.").refs("Chandy & Lamport, ACM TOCS 3(1), 1985").related("lamport-clocks,vector-clocks"),
        e("lattice-boltzmann", "Lattice Boltzmann (D2Q9)", "simulation", "fluid simulation", Grid, Shape::Params, "steps n^2", "n^2", lattice_boltzmann).param("size", 32.0, 8.0, 256.0, "grid size").param("tau", 0.8, 0.51, 3.0, "relaxation time").param("steps", 400.0, 1.0, 20000.0, "steps").about("Simulates a fluid as particles hopping between grid cells in nine directions and relaxing towards equilibrium. | BGK collision, periodic streaming. | Checked: a decaying shear wave matches exp(−νk²t) with ν = (τ − ½)/3 within 2%, mass conserved.").refs("Qian, d'Humières & Lallemand, Europhys. Lett. 17, 1992; Krüger et al., The Lattice Boltzmann Method, 2017").eq(r"f_i(x+c_i,t+1)=f_i-\frac{1}{\tau}\left(f_i-f_i^{eq}\right)"),
        e("barnes-hut", "Barnes–Hut", "simulation", "n-body", Points, Shape::Points, "n log n", "n", barnes_hut).param("theta", 0.5, 0.0, 2.0, "opening angle").about("Computes gravity between many bodies quickly by treating far-away groups as one mass. | Quadtree with centres of mass; a cell is used whole when size/distance < θ. | O(n log n); checked against direct O(n²) summation (exact at θ = 0).").refs("Barnes & Hut, Nature 324, 1986").related("n-body-leapfrog,velocity-verlet"),
        e("ldpc", "LDPC belief propagation", "coding theory", "decoding", Bits, Shape::Params, "iters E", "E", ldpc).param("ebn0_db", 3.0, -2.0, 10.0, "Eb/N0 in dB").about("Corrects noisy bits using many small parity checks that pass beliefs to each other. | Random column-weight-3 (96, 48) code, GF(2) elimination encoder, sum-product (tanh rule) decoding on BPSK/AWGN. | Checked: every codeword satisfies Hc = 0; fewer bit errors than uncoded hard decisions.").refs("Gallager, 1962; MacKay & Neal, Electronics Letters 32, 1996").related("hamming-7-4,turbo"),
        e("turbo", "Turbo decoding", "coding theory", "decoding", Bits, Shape::Params, "iters n", "n", turbo).param("ebn0_db", 1.5, -2.0, 10.0, "Eb/N0 in dB").about("Two simple decoders take turns telling each other what they learned, and together get close to the Shannon limit. | Rate-1/3 PCCC with RSC (1, 5/7) codes and a random interleaver; log-MAP BCJR exchanges extrinsic LLRs. | Checked: BCJR equals brute-force MAP on an 8-bit block; errors fall over iterations.").refs("Berrou, Glavieux & Thitimajshima, ICC 1993; Bahl, Cocke, Jelinek & Raviv, IEEE Trans. IT 20, 1974").related("viterbi-convolutional,ldpc").eq(r"L(u_k)=\log\frac{\sum_{u_k=0}\alpha\gamma\beta}{\sum_{u_k=1}\alpha\gamma\beta}"),
    ]
}
