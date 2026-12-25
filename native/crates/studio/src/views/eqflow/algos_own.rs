//! Algorithms with an equation of their own: the recurrence, update or formula by name, filled
//! with the values of the running step. Each is compared with the snapshot before it is shown.

use std::sync::Arc;

use modeldive_analysis::algo::{num, Frame};

use super::algos::{fv, node_names, numbers, Now};
use super::ex::{self, at, var, Ex};
use super::{Motion, Stage, Vals};
use crate::lang::{tr, trf};

pub fn stages(now: &Now) -> Vec<Stage> {
    let mut out = Vec::new();
    let id = now.x.id.as_str();
    match id {
        "levenshtein" => out.extend(table(now, Rule::Edit)),
        "lcs" => out.extend(table(now, Rule::Common)),
        "needleman-wunsch" => out.extend(table(now, Rule::Align { ma: 1.0, mi: -1.0, gap: -2.0, local: false })),
        "smith-waterman" => out.extend(table(now, Rule::Align { ma: 2.0, mi: -1.0, gap: -1.0, local: true })),
        "bio.needleman_wunsch" => out.extend(table(now, Rule::Align { ma: 1.0, mi: -1.0, gap: -1.0, local: false })),
        "bio.smith_waterman" => out.extend(table(now, Rule::Align { ma: 3.0, mi: -3.0, gap: -2.0, local: true })),
        "floyd-warshall" => out.extend(through(now)),
        "knapsack-01" => out.extend(knapsack(now)),
        "matrix-chain" => out.extend(chain(now)),
        "pagerank" => out.extend(rank(now)),
        "euclid-gcd" => out.extend(divide(now)),
        "integer-sqrt" => out.extend(root(now)),
        "newton" => out.extend(newton(now)),
        "bisection" => out.extend(halve(now)),
        "euler-method" => out.extend(euler(now)),
        "horner" => out.extend(horner(now)),
        "dft" => out.extend(frequency(now)),
        "pascal-binomial" => out.extend(pascal(now)),
        "catalan-dp" => out.extend(catalan(now)),
        "fibonacci-memo" => out.extend(fibonacci(now)),
        "kadane" => out.extend(kadane(now)),
        "game-of-life" => out.extend(life(now)),
        "k-means" | "k-means-plus-plus" => out.extend(centre(now)),
        "monte-carlo-pi" => out.extend(pi(now)),
        "fenwick-tree" => out.extend(fenwick(now)),
        "binary-search" => out.extend(middle(now)),
        "gray-code" => out.extend(gray(now)),
        "lamport-clocks" => out.extend(clock(now)),
        "huffman" => out.extend(huffman(now)),
        "bellman-ford" | "dijkstra" | "spfa" | "bfs" => out.extend(relax(now, id == "bfs")),
        _ => out.extend(super::algos_more::stages(now)),
    }
    out
}

enum Rule {
    Edit,
    Common,
    Align { ma: f64, mi: f64, gap: f64, local: bool },
}

fn card(now: &Now, id: &str, title: String, plain: String, formula: &str, idea: &'static str) -> Stage {
    Stage::new(id, &now.group(), title, plain, formula, idea)
}

/// A table filled row by row from its three neighbours.
fn table(now: &Now, rule: Rule) -> Option<Stage> {
    let Frame::Matrix { m, .. } = &now.step.frame else { return None };
    let (a, b) = (now.input.text.as_bytes().to_vec(), now.input.pat.as_bytes().to_vec());
    if a.is_empty() || b.is_empty() || m.r != a.len() + 1 || m.c != b.len() + 1 {
        return None;
    }
    let (i, c) = ((now.k + 1).min(m.r - 1), m.c);
    let (up, row) = (m.v[(i - 1) * c..i * c].to_vec(), m.v[i * c..(i + 1) * c].to_vec());
    let p = |k: &str, d: f64| now.input.p(k, d);
    let (plain, tex, title) = match &rule {
        Rule::Edit => (tr("The fewest edits that turn one beginning into the other. The last edit removed a letter, added one, or changed one; the cheapest wins. Equal letters cost nothing."), "D_{i,j} = \\min(D_{i-1,j-1} + s,\\, D_{i-1,j} + 1,\\, D_{i,j-1} + 1)", tr("The cheapest of three edits")),
        Rule::Common => (tr("When the two letters are equal, the common part grows by one. When not, the better of the two shorter cases is kept."), "L_{i,j} = \\max(L_{i-1,j-1} + s,\\, L_{i-1,j},\\, L_{i,j-1})", tr("Grow the common part")),
        Rule::Align { local: false, .. } => (tr("The best way to line up both beginnings: put the two letters together, or leave a gap in one of them. The highest score wins."), "H_{i,j} = \\max(H_{i-1,j-1} + s,\\, H_{i-1,j} + g,\\, H_{i,j-1} + g)", tr("The best of three ways to line up")),
        Rule::Align { .. } => (tr("As in a full alignment, but a bad stretch may be dropped: no score falls below zero, so the best local match stands out."), "H_{i,j} = \\max(0,\\, H_{i-1,j-1} + s,\\, H_{i-1,j} + g,\\, H_{i,j-1} + g)", tr("The best of three ways, or a fresh start")),
    };
    let (ma, mi, gap) = match &rule {
        Rule::Align { ma, mi, gap, .. } => (p("match", *ma), p("mismatch", *mi), p("gap", *gap)),
        Rule::Edit => (0.0, 1.0, 1.0),
        Rule::Common => (1.0, 0.0, 0.0),
    };
    let (low, zero) = (matches!(rule, Rule::Edit), matches!(rule, Rule::Align { local: true, .. }));
    let s: Vec<f64> = (0..c).map(|j| if j == 0 { 0.0 } else if a[i - 1] == b[j - 1] { ma } else { mi }).collect();
    let names: Vec<String> = std::iter::once("–".to_string()).chain(b.iter().map(|b| (*b as char).to_string())).collect();
    let (u2, r2, s2) = (up.clone(), row.clone(), s.clone());
    let focus = (1..c).max_by(|&x, &y| (row[x] - up[x]).abs().total_cmp(&(row[y] - up[y]).abs())).unwrap_or(1);
    Some(
        card(now, "own-table", title, plain, tex, "biology-sequences")
            .motion(Motion::Heat { rows: m.r, cols: c, data: Arc::new(fv(&m.v)), boxed: Some((i - 1, focus - 1, 2, 2)) })
            .input(Vals::new("H_{i-1}", tr("the row above"), fv(&up)).names(names.clone()))
            .input(Vals::new("H_i", trf("this row, for the letter \"{}\"", &[&(a[i - 1] as char)]), fv(&row)).names(names.clone()))
            .input(Vals::new("s", tr("the score of the two letters"), fv(&s)).names(names.clone()))
            .output(Vals::new("H_i", tr("this row, filled"), fv(&row)).names(names))
            .focus(focus)
            .calc(move |j, _| {
                if j == 0 {
                    return Some(at("H_{i,0}", *r2.first()?, 1, 0));
                }
                let mut v = vec![
                    ex::add(vec![at("H_{i-1,j-1}", *u2.get(j - 1)?, 0, j - 1), at("s", s2[j], 2, j)]),
                    ex::add(vec![at("H_{i-1,j}", u2[j], 0, j), var("g", gap)]),
                    ex::add(vec![at("H_{i,j-1}", r2[j - 1], 1, j - 1), var("g", gap)]),
                ];
                if zero {
                    v.insert(0, ex::n(0.0));
                }
                Some(if low { ex::min(v) } else { ex::max(v) })
            }),
    )
}

/// All shortest paths: is the way through node k shorter?
fn through(now: &Now) -> Option<Stage> {
    let (Frame::Matrix { m, .. }, Some(Frame::Matrix { m: o, .. })) = (&now.step.frame, now.before.as_ref().map(|s| &s.frame)) else { return None };
    let (n, k) = (m.c, *numbers(&now.step.note).first()? as usize);
    let v = |x: f64| if x == -1.0 { f64::INFINITY } else { x };
    let i = (0..m.r).filter(|i| *i != k).max_by_key(|&i| (0..n).filter(|&j| m.at(i, j) != o.at(i, j)).count())?;
    let get = |m: &modeldive_analysis::algo::Mat, r: usize| (0..n).map(|j| v(m.at(r, j))).collect::<Vec<f64>>();
    let (old, new, via) = (get(o, i), get(m, i), get(o, k));
    let dik = old[k];
    let focus = (0..n).find(|&j| old[j] != new[j]).unwrap_or(0);
    let (a, b) = (old.clone(), via.clone());
    Some(
        card(now, "own-through", trf("From node {}: is the way through node {} shorter?", &[&i, &k]), tr("Keep the way known so far, or go to the middle node first and on from there. The smaller number stays."), "d'_{i,j} = \\min(d_{i,j},\\, d_{i,k} + d_{k,j})", "graphs")
            .input(Vals::new("d_i", trf("known distances from node {}", &[&i]), fv(&old)).names(node_names(n)))
            .input(Vals::new("d_k", trf("known distances from node {}", &[&k]), fv(&via)).names(node_names(n)))
            .output(Vals::new("d'_i", tr("distances after this step"), fv(&new)).names(node_names(n)))
            .focus(focus)
            .calc(move |j, _| Some(ex::min(vec![at("d_{i,j}", *a.get(j)?, 0, j), ex::add(vec![at("d_{i,k}", dik, 0, k), at("d_{k,j}", b[j], 1, j)])]))),
    )
}

fn knapsack(now: &Now) -> Option<Stage> {
    let Frame::Matrix { m, .. } = &now.step.frame else { return None };
    let q = numbers(&now.step.note);
    let (k, w, v) = (*q.first()? as usize, *q.get(1)? as usize, *q.get(2)?);
    if k == 0 || k >= m.r {
        return None;
    }
    let c = m.c;
    let (up, row) = (m.v[(k - 1) * c..k * c].to_vec(), m.v[k * c..(k + 1) * c].to_vec());
    let focus = (0..c).rev().find(|&x| up[x] != row[x]).unwrap_or(c - 1);
    let u = up.clone();
    Some(
        card(now, "own-item", trf("Item {}: weight {}, value {}. Take it or leave it?", &[&k, &w, &v]), tr("For every size of the bag: the best without this item, or the best of the smaller bag plus the value of the item."), "V'_c = \\max(V_c,\\, V_{c-w} + v)", "numbers")
            .motion(Motion::Merge(Arc::new(fv(&up)), Arc::new(fv(&row))))
            .input(Vals::new("V", tr("best value for each bag size, without it"), fv(&up)).names(node_names(c)))
            .output(Vals::new("V'", tr("best value for each bag size, with the choice"), fv(&row)).names(node_names(c)))
            .focus(focus)
            .calc(move |x, _| {
                let leave = at(format!("V_{{{x}}}"), *u.get(x)?, 0, x);
                Some(if x >= w { ex::max(vec![leave, ex::add(vec![at(format!("V_{{{}}}", x - w), u[x - w], 0, x - w), var("v", v)])]) } else { leave })
            }),
    )
}

fn chain(now: &Now) -> Option<Stage> {
    let Frame::Matrix { m, .. } = &now.step.frame else { return None };
    let p: Vec<f64> = now.input.nums.iter().map(|x| x.abs().max(1.0)).collect();
    let len = *numbers(&now.step.note).first()? as usize;
    let n = m.c;
    if p.len() != n + 1 || len < 2 || len > n {
        return None;
    }
    let b = len - 1;
    let cost: Vec<f64> = (0..b).map(|k| m.at(0, k) + m.at(k + 1, b) + p[0] * p[k + 1] * p[b + 1]).collect();
    let (left, right): (Vec<f64>, Vec<f64>) = (0..b).map(|k| (m.at(0, k), m.at(k + 1, b))).unzip();
    let best = (0..b).min_by(|&x, &y| cost[x].total_cmp(&cost[y]))?;
    let (l, r, p2) = (left.clone(), right.clone(), p.clone());
    Some(
        card(now, "own-chain", trf("Where to split the first {} matrices", &[&len]), tr("Try every place for the last multiplication: the price of the left part, of the right part, and of joining them. The cheapest split wins."), "m = \\min_k (m_{1,k} + m_{k+1,n} + p_0 p_k p_n)", "matrix-multiply")
            .motion(Motion::Bars { before: Arc::new(fv(&left)), after: Arc::new(fv(&cost)), names: (1..=b).map(|k| k.to_string()).collect(), hot: Some(best) })
            .input(Vals::new("l", tr("the price of the left part, for each split"), fv(&left)))
            .input(Vals::new("r", tr("the price of the right part, for each split"), fv(&right)))
            .input(Vals::new("p", tr("the sizes of the matrices"), fv(&p)))
            .output(Vals::one("m", tr("the cheapest price"), m.at(0, b) as f32))
            .calc(move |_, _| Some(ex::add(vec![at(format!("l_{{{best}}}"), l[best], 0, best), at(format!("r_{{{best}}}"), r[best], 1, best), ex::mul(vec![at("p_0", p2[0], 2, 0), at(format!("p_{{{}}}", best + 1), p2[best + 1], 2, best + 1), at(format!("p_{{{}}}", b + 1), p2[b + 1], 2, b + 1)])]))),
    )
}

fn rank(now: &Now) -> Option<Stage> {
    let Frame::Graph { node, .. } = &now.step.frame else { return None };
    let a = now.input.graph.adj();
    let n = a.len();
    if n == 0 || node.len() != n || a.iter().any(|v| v.is_empty()) {
        return None;
    }
    let d = now.input.p("damping", 0.85);
    let old = match now.before.as_ref().map(|s| &s.frame) {
        Some(Frame::Graph { node, .. }) => node.clone(),
        _ => vec![1.0 / n as f64; n],
    };
    let from: Vec<Vec<usize>> = (0..n).map(|v| (0..n).flat_map(|u| a[u].iter().filter(move |e| e.0 == v).map(move |_| u)).collect()).collect();
    let o = old.clone();
    let deg: Vec<f64> = a.iter().map(|v| v.len() as f64).collect();
    Some(
        card(now, "own-rank", tr("Collect rank from the pages that link here"), tr("Every page splits its rank evenly over its links. A page collects those shares, and everyone gets a small gift for visitors who jump at random."), "r'_v = \\frac{1-d}{n} + d \\sum_{u \\to v} \\frac{r_u}{k_u}", "graphs")
            .input(Vals::new("r", tr("the ranks one step earlier"), fv(&old)).names(node_names(n)))
            .input(Vals::new("k", tr("how many links each page has"), fv(&deg)).names(node_names(n)))
            .output(Vals::new("r'", tr("the new ranks"), fv(node)).names(node_names(n)))
            .focus(super::build::largest(&fv(node)))
            .calc(move |v, k| {
                let f = from.get(v)?;
                let sum = ex::sum_top(f.iter().map(|&u| o[u] / deg[u]).enumerate().collect(), k, |i| ex::div(at(format!("r_{{{}}}", f[i]), o[f[i]], 0, f[i]), at(format!("k_{{{}}}", f[i]), deg[f[i]], 1, f[i])));
                Some(ex::add(vec![ex::div(ex::sub(ex::n(1.0), var("d", d)), ex::n(n as f64)), ex::mul(vec![var("d", d), sum])]))
            }),
    )
}

/// One pair of numbers in, one number out.
pub(super) fn small(now: &Now, id: &str, title: String, plain: String, formula: &str, idea: &'static str, ins: Vec<(&str, String, f64)>, out: (&str, String, f64), e: Ex) -> Stage {
    let mut s = card(now, id, title, plain, formula, idea);
    for (t, l, v) in ins {
        s = s.input(Vals::one(t, l, v as f32));
    }
    s.output(Vals::one(out.0, out.1, out.2 as f32)).calc(move |_, _| Some(e.clone()))
}

fn divide(now: &Now) -> Option<Stage> {
    let v = numbers(&now.step.note);
    let [a, q, b, r] = v[..] else { return None };
    Some(small(now, "own-divide", trf("{} goes into {} {} times", &[&b, &a, &q]), tr("Whatever divides both numbers also divides what is left over. So the pair can be replaced by the smaller number and the rest, until nothing is left."), "r = a - q\\, b", "numbers", vec![("a", tr("the larger number"), a), ("q", tr("whole times it fits"), q), ("b", tr("the smaller number"), b)], ("r", tr("what is left over"), r), ex::sub(at("a", a, 0, 0), ex::mul(vec![at("q", q, 1, 0), at("b", b, 2, 0)]))))
}

fn root(now: &Now) -> Option<Stage> {
    let x = |f: &Frame| if let Frame::Table { rows, .. } = f { rows.first()?.1.parse::<f64>().ok() } else { None };
    let (y, o) = (x(&now.step.frame)?, x(&now.before.as_ref()?.frame)?);
    let n = now.input.p("n", 1_000_000_007.0);
    let whole = |v: &[f64]| ((v[0] + (v[1] / v[0]).floor()) / 2.0).floor();
    Some(small(now, "own-root", tr("Average a guess with its partner"), tr("If the guess is too large, the number divided by it is too small. Their average is closer. Only whole numbers are kept."), "x' = \\left\\lfloor \\frac{x + \\lfloor n / x \\rfloor}{2} \\right\\rfloor", "functions-graphs", vec![("x", tr("the guess before"), o), ("n", tr("the number whose root is wanted"), n)], ("x'", tr("the better guess"), y), ex::fun("\\operatorname{half}", whole, vec![at("x", o, 0, 0), at("n", n, 1, 0)])))
}

fn newton(now: &Now) -> Option<Stage> {
    let Frame::Series { marks, .. } = &now.step.frame else { return None };
    let ([x, f], next) = (*marks.first()?, marks.get(1)?[0]);
    let d = num::func(now.input.p("f", 0.0) as usize, x).1;
    Some(small(now, "own-newton", tr("Slide down the tangent"), tr("At the guess, the curve is replaced by its straight tangent. Where the tangent meets zero is the next guess."), "x' = x - \\frac{f(x)}{f'(x)}", "derivative", vec![("x", tr("the guess"), x), ("f", tr("the height of the curve there"), f), ("f'", tr("its slope there"), d)], ("x'", tr("the next guess"), next), ex::sub(at("x", x, 0, 0), ex::div(at("f(x)", f, 1, 0), at("f'(x)", d, 2, 0)))))
}

fn halve(now: &Now) -> Option<Stage> {
    let Frame::Series { marks, .. } = &now.step.frame else { return None };
    let [a, b, m] = marks[..] else { return None };
    Some(small(now, "own-middle", if m[1] > 0.0 { tr("The middle lies above zero") } else { tr("The middle lies below zero") }, tr("The curve crosses zero somewhere between the two ends. Look at the middle, and keep the half in which the sign changes."), "m = \\frac{a + b}{2}", "functions-graphs", vec![("a", tr("the left end"), a[0]), ("b", tr("the right end"), b[0])], ("m", tr("the middle"), m[0]), ex::div(ex::add(vec![at("a", a[0], 0, 0), at("b", b[0], 1, 0)]), ex::n(2.0))))
}

fn euler(now: &Now) -> Option<Stage> {
    let (l, steps, end) = (now.input.p("lambda", -1.0), now.input.p("steps", 20.0), now.input.p("T", 2.0));
    let h = end / steps;
    // The note carries y to six digits, which is what the picture shows.
    let y = |s: &str| numbers(s).last().copied();
    let new = y(&now.step.note)?;
    let old = match &now.before {
        Some(b) => y(&b.note)?,
        None => 1.0,
    };
    Some(small(now, "own-euler", tr("Follow the slope for a short while"), tr("The equation says how fast the value changes at this moment. Pretend that speed stays the same for one small step."), "y' = y + h\\, \\lambda\\, y", "derivative", vec![("y", tr("the value now"), old), ("h", tr("the length of the step"), h), ("\\lambda", tr("the growth rate"), l)], ("y'", tr("the value one step later"), new), ex::add(vec![at("y", old, 0, 0), ex::mul(vec![at("h", h, 1, 0), at("\\lambda", l, 2, 0), at("y", old, 0, 0)])])))
}

fn horner(now: &Now) -> Option<Stage> {
    let Frame::Array { v, hi, .. } = &now.step.frame else { return None };
    let (k, x) = (*hi.first()?, now.input.p("x", 3.0));
    let run = |n: usize| v[..n].iter().fold(0.0, |s, a| s * x + a);
    let (old, new, a) = (run(k), run(k + 1), v[k]);
    Some(
        card(now, "own-horner", trf("Coefficient {}", &[&k]), tr("Multiply what you have by x, then add the next coefficient. No powers are ever worked out."), "p' = p\\, x + a_k", "functions-graphs")
            .input(Vals::one("p", tr("the value so far"), old as f32))
            .input(Vals::one("x", tr("where the polynomial is evaluated"), x as f32))
            .input(Vals::new("a", tr("the coefficients"), fv(v)))
            .output(Vals::one("p'", tr("the value with this coefficient"), new as f32))
            .calc(move |_, _| Some(ex::add(vec![ex::mul(vec![at("p", old, 0, 0), at("x", x, 1, 0)]), at(format!("a_{{{k}}}"), a, 2, k)]))),
    )
}

/// One frequency of a wave: how much of it turns along at that speed.
fn frequency(now: &Now) -> Option<Stage> {
    let Frame::Array { v, hi, .. } = &now.step.frame else { return None };
    let k = *hi.first()?;
    let mut x = if now.input.nums.is_empty() { (0..32).map(|k| (k as f64 * 0.4).sin()).collect() } else { now.input.nums.clone() };
    let n = x.len().next_power_of_two();
    x.resize(n, 0.0);
    let turn = move |j: usize| std::f64::consts::TAU * (k * j) as f64 / n as f64;
    let cos: Vec<f64> = (0..n).map(|j| turn(j).cos()).collect();
    let sin: Vec<f64> = (0..n).map(|j| turn(j).sin()).collect();
    let (x2, c2, s2) = (x.clone(), cos.clone(), sin.clone());
    Some(
        card(now, "own-wave", trf("How much of frequency {} is in the signal", &[&k]), tr("Multiply the signal by a cosine and by a sine of that speed and add up. If the signal swings along, the sums are large; if not, they cancel."), "|X_k| = \\sqrt{(\\sum_j x_j \\cos\\theta_j)^2 + (\\sum_j x_j \\sin\\theta_j)^2}", "fourier-waves")
            .input(Vals::new("x", tr("the signal"), fv(&x)))
            .input(Vals::new("\\cos", tr("the cosine at this speed"), fv(&cos)))
            .input(Vals::new("\\sin", tr("the sine at this speed"), fv(&sin)))
            .output(Vals::one("|X|", tr("the strength of this frequency"), *v.get(k)? as f32))
            .calc(move |_, t| {
                let sum = |w: &[f64], name: &str, i: usize| ex::sum_top(x2.iter().zip(w).map(|(a, b)| a * b).enumerate().collect(), t.min(3), |j| ex::mul(vec![at(format!("x_{{{j}}}"), x2[j], 0, j), at(format!("{name}_{{{j}}}"), w[j], i, j)]));
                Some(ex::sqrt(ex::add(vec![ex::sq(sum(&c2, "\\cos", 1)), ex::sq(sum(&s2, "\\sin", 2))])))
            }),
    )
}

fn pascal(now: &Now) -> Option<Stage> {
    let Frame::Array { v, .. } = &now.step.frame else { return None };
    let old = match &now.before.as_ref()?.frame {
        Frame::Array { v, .. } => v.clone(),
        _ => return None,
    };
    let o = old.clone();
    Some(
        card(now, "own-pascal", trf("Row {} of the triangle", &[&(v.len() - 1)]), tr("Every number is the sum of the two above it. It counts the ways to choose some things out of many: either the last thing is chosen, or it is not."), "C_{n,k} = C_{n-1,k-1} + C_{n-1,k}", "probability")
            .motion(Motion::Merge(Arc::new(fv(&old)), Arc::new(fv(v))))
            .input(Vals::new("C", tr("the row above"), fv(&old)))
            .output(Vals::new("C'", tr("this row"), fv(v)))
            .focus(v.len() / 2)
            .calc(move |k, _| {
                let mut t = Vec::new();
                if k > 0 {
                    t.push(at(format!("C_{{{}}}", k - 1), *o.get(k - 1)?, 0, k - 1));
                }
                if let Some(x) = o.get(k) {
                    t.push(at(format!("C_{{{k}}}"), *x, 0, k));
                }
                Some(ex::add(t))
            }),
    )
}

fn catalan(now: &Now) -> Option<Stage> {
    let Frame::Array { v, .. } = &now.step.frame else { return None };
    let n = v.len().checked_sub(1).filter(|n| *n > 0)?;
    let c = v.clone();
    Some(
        card(now, "own-catalan", trf("Catalan number {}", &[&n]), tr("Split the problem at every place: the ways for the left part times the ways for the right part, all added up."), "C_n = \\sum_{i=0}^{n-1} C_i\\, C_{n-1-i}", "numbers")
            .motion(Motion::Terms)
            .input(Vals::new("C", tr("the numbers known so far"), fv(&v[..n])).names(node_names(n)))
            .output(Vals::one("C_n", tr("the next number"), v[n] as f32))
            .calc(move |_, k| Some(ex::sum_top((0..n).map(|i| c[i] * c[n - 1 - i]).enumerate().collect(), k, |i| ex::mul(vec![at(format!("C_{{{i}}}"), c[i], 0, i), at(format!("C_{{{}}}", n - 1 - i), c[n - 1 - i], 0, n - 1 - i)])))),
    )
}

fn fibonacci(now: &Now) -> Option<Stage> {
    let Frame::Array { v, hi, .. } = &now.step.frame else { return None };
    let k = hi.first().copied().filter(|k| *k >= 2 && *k < v.len())?;
    let (a, b) = (v[k - 1], v[k - 2]);
    Some(
        card(now, "own-sum", trf("Fibonacci number {}", &[&k]), tr("Each number is the sum of the two before it. They are looked up in the table, so nothing is worked out twice."), "F_k = F_{k-1} + F_{k-2}", "recurrence")
            .input(Vals::new("F", tr("the numbers known so far"), fv(&v[..k])).names(node_names(k)))
            .output(Vals::one("F_k", tr("the next number"), v[k] as f32))
            .calc(move |_, _| Some(ex::add(vec![at(format!("F_{{{}}}", k - 1), a, 0, k - 1), at(format!("F_{{{}}}", k - 2), b, 0, k - 2)]))),
    )
}

fn kadane(now: &Now) -> Option<Stage> {
    let Frame::Array { v, hi, range, .. } = &now.step.frame else { return None };
    let (k, (from, _)) = (*hi.first()?, (*range)?);
    // The best sum that ends just before k, worked out the way the run did.
    let old = v[1..k].iter().fold(v[0], |s, x| (s + x).max(*x));
    let new: f64 = v[from..=k].iter().sum();
    let x = v[k];
    Some(
        card(now, "own-kadane", if from == k { tr("Start again here") } else { tr("Carry on with the run of values") }, tr("The best stretch ending here either continues the one before, or starts afresh with this value alone, whichever is larger."), "s' = \\max(a_k,\\, s + a_k)", "numbers")
            .input(Vals::new("a", tr("the values"), fv(v)))
            .input(Vals::one("s", tr("the best sum ending one place earlier"), old as f32))
            .output(Vals::one("s'", tr("the best sum ending here"), new as f32))
            .calc(move |_, _| Some(ex::max(vec![at(format!("a_{{{k}}}"), x, 0, k), ex::add(vec![at("s", old, 1, 0), at(format!("a_{{{k}}}"), x, 0, k)])]))),
    )
}

fn life(now: &Now) -> Option<Stage> {
    let (Frame::Grid { w, h, v, .. }, Some(Frame::Grid { v: o, .. })) = (&now.step.frame, now.before.as_ref().map(|s| &s.frame)) else { return None };
    let (w, h) = (*w, *h);
    let i = (0..w * h).find(|&i| v[i] > o[i]).or_else(|| (0..w * h).find(|&i| v[i] != o[i]))?;
    let (x, y) = (i % w, i / w);
    let near: Vec<f64> = [h - 1, 0, 1].iter().flat_map(|dy| [w - 1, 0, 1].map(|dx| (dx, *dy))).filter(|d| *d != (0, 0)).map(|(dx, dy)| o[((y + dy) % h) * w + (x + dx) % w]).collect();
    let was = o[i];
    let rule = |a: &[f64]| (a[0] == 3.0 || (a[1] > 0.5 && a[0] == 2.0)) as u8 as f64;
    let n2 = near.clone();
    Some(
        card(now, "own-life", if v[i] > 0.5 { trf("The cell at column {}, row {} comes to life", &[&x, &y]) } else { trf("The cell at column {}, row {} dies", &[&x, &y]) }, tr("Count the living neighbours. Three of them make a cell alive; two keep a living one alive; any other number ends it."), "c' = \\operatorname{rule}(\\sum_j n_j,\\, c)", "convolution")
            .motion(Motion::Heat { rows: h, cols: w, data: Arc::new(fv(v)), boxed: (x > 0 && y > 0 && x + 1 < w && y + 1 < h).then_some((y.saturating_sub(1), x.saturating_sub(1), 3, 3)) })
            .input(Vals::new("n", tr("the eight neighbours, one step earlier"), fv(&near)))
            .input(Vals::one("c", tr("the cell itself, one step earlier"), was as f32))
            .output(Vals::one("c'", tr("the cell now"), v[i] as f32))
            .calc(move |_, _| Some(ex::fun("\\operatorname{rule}", rule, vec![ex::add(n2.iter().enumerate().map(|(j, v)| at(format!("n_{{{j}}}"), *v, 0, j)).collect()), at("c", was, 1, 0)]))),
    )
}

/// A cluster's centre is the average of its points.
fn centre(now: &Now) -> Option<Stage> {
    let Frame::Points { pts, label, .. } = &now.step.frame else { return None };
    let n = now.input.pts.len();
    if label.len() < n || pts.len() <= n {
        return None;
    }
    let mine: Vec<usize> = (0..n).filter(|&i| label[i] == label[0]).collect();
    let mean = [0, 1].map(|k| mine.iter().map(|&i| pts[i][k]).sum::<f64>() / mine.len() as f64);
    // The run draws its centres after the points: only shown when it holds this one.
    let c = pts[n..].iter().find(|c| (c[0] - mean[0]).abs() + (c[1] - mean[1]).abs() < 1e-6 * (1.0 + mean[0].abs() + mean[1].abs()))?;
    let (a, b): (Vec<[f64; 2]>, Vec<[f64; 2]>) = (mine.iter().map(|&i| pts[i]).collect(), mine.iter().map(|&i| pts[i]).collect());
    let count = mine.len();
    Some(
        card(now, "own-centre", tr("Move the centre to the middle of its group"), trf("The first group has {} points. Its centre moves to their average, across and up.", &[&count]), "\\mu = \\frac{1}{n} \\sum_i x_i", "clustering")
            .motion(Motion::Points { pts: Arc::new(pts[..n].iter().zip(label).map(|(p, l)| (p[0] as f32, p[1] as f32, l.max(0.0) as usize)).collect()), hot: mine, line: None })
            .input(Vals::picked("x", tr("the points of the group on this axis"), count, move |k| a.iter().map(|p| p[k.min(1)] as f32).collect()))
            .output(Vals::new("\\mu", tr("the new centre"), fv(c)).names(vec!["x".into(), "y".into()]))
            .calc(move |k, t| Some(ex::div(ex::sum_top(b.iter().map(|p| p[k.min(1)]).enumerate().collect(), t, |i| at(format!("x_{{{i}}}"), b[i][k.min(1)], 0, i)), ex::n(count as f64)))),
    )
}

fn pi(now: &Now) -> Option<Stage> {
    let Frame::Points { pts, label, .. } = &now.step.frame else { return None };
    let shown = *numbers(&now.step.note).last()?;
    let inside = pts.iter().filter(|p| p[0] * p[0] + p[1] * p[1] <= 1.0).count() as f64;
    let n = pts.len() as f64;
    if label.len() != pts.len() || (4.0 * inside / n - shown).abs() > 1e-4 {
        return None;
    }
    Some(small(now, "own-pi", tr("Count the darts inside the circle"), tr("Throw points at a square. The share that lands inside the quarter circle is a quarter of pi."), "\\pi \\approx 4\\, \\frac{m}{n}", "sampling", vec![("m", tr("points inside"), inside), ("n", tr("all points"), n)], ("\\pi", tr("the estimate"), shown), ex::mul(vec![ex::n(4.0), ex::div(at("m", inside, 0, 0), at("n", n, 1, 0))])))
}

/// Which stretch of the array a cell of the tree sums.
fn fenwick(now: &Now) -> Option<Stage> {
    let Frame::Array { v, hi, .. } = &now.step.frame else { return None };
    let (k, a) = (*hi.first()?, now.input.nums.clone());
    if a.len() != v.len() || k >= a.len() {
        return None;
    }
    let seen = move |i: usize| if i <= k { a[i] } else { 0.0 };
    let low = |i: usize| (i + 1) - ((i + 1) & (i + 1).wrapping_neg());
    let vals: Vec<f64> = (0..v.len()).map(&seen).collect();
    let u = vals.clone();
    Some(
        card(now, "own-fenwick", trf("Add value {} to every sum that covers it", &[&k]), tr("Each cell keeps the sum of a stretch whose length is a power of two. Any sum from the start is then put together from a few cells."), "F_i = \\sum_{j = \\text{low}(i)}^{i} a_j", "numbers")
            .motion(Motion::Terms)
            .input(Vals::new("a", tr("the values added so far"), fv(&vals)))
            .output(Vals::new("F", tr("the sums the tree keeps"), fv(v)))
            .focus((0..v.len()).filter(|&i| low(i) <= k && k <= i).max_by_key(|&i| (i <= k, i - low(i)))?)
            .calc(move |i, t| Some(ex::sum_top((low(i)..=i).map(|j| (j, u[j])).collect(), t, |j| at(format!("a_{{{j}}}"), u[j], 0, j)))),
    )
}

fn middle(now: &Now) -> Option<Stage> {
    let Frame::Array { hi, range, .. } = &now.step.frame else { return None };
    let (m, (a, b)) = (*hi.first()? as f64, (*range)?);
    let (a, b) = (a as f64, b as f64);
    Some(small(now, "own-half", tr("Look in the middle"), tr("The values are sorted, so one look in the middle rules out half of what is left."), "m = \\left\\lfloor \\frac{a + b}{2} \\right\\rfloor", "numbers", vec![("a", tr("where the stretch starts"), a), ("b", tr("where it ends"), b)], ("m", tr("the place to look at"), m), ex::fun("\\operatorname{floor}", |v| v[0].floor(), vec![ex::div(ex::add(vec![at("a", a, 0, 0), at("b", b, 1, 0)]), ex::n(2.0))])))
}

fn gray(now: &Now) -> Option<Stage> {
    let Frame::Array { v, .. } = &now.step.frame else { return None };
    let n = v.len();
    let xor = |a: &[f64]| ((a[0] as u64) ^ ((a[0] as u64) >> 1)) as f64;
    Some(
        card(now, "own-gray", tr("Flip only one bit at a time"), tr("Lay the number over itself, moved by one bit, and mark where they differ. Neighbouring codes then differ in one single bit."), "g_n = n \\oplus \\lfloor n / 2 \\rfloor", "numbers")
            .input(Vals::new("n", tr("the numbers in order"), (0..n).map(|i| i as f32).collect::<Vec<_>>()))
            .output(Vals::new("g", tr("their codes"), fv(v)))
            .focus(n.saturating_sub(1).min(5))
            .calc(move |i, _| Some(ex::fun("\\operatorname{gray}", xor, vec![at("n", i as f64, 0, i)]))),
    )
}

fn clock(now: &Now) -> Option<Stage> {
    let v = numbers(&now.step.note);
    let [_, sent, to, got] = v[..] else { return None };
    let own = match now.before.as_ref().map(|s| &s.frame) {
        Some(Frame::Graph { node, .. }) => *node.get(to as usize)?,
        None => 0.0,
        _ => return None,
    };
    Some(small(now, "own-clock", trf("Computer {} sets its clock", &[&to]), tr("A message cannot arrive before it was sent. The receiver takes the later of the two clocks and counts one on."), "C' = \\max(C,\\, C_m) + 1", "numbers", vec![("C", tr("the receiver's clock"), own), ("C_m", tr("the time written on the message"), sent)], ("C'", tr("the receiver's clock now"), got), ex::add(vec![ex::max(vec![at("C", own, 0, 0), at("C_m", sent, 1, 0)]), ex::n(1.0)])))
}

/// The two rarest pieces are joined; their counts add up.
fn huffman(now: &Now) -> Option<Stage> {
    let Frame::Tree { nodes, .. } = &now.step.frame else { return None };
    let weight = |i: usize| numbers(nodes[i].0.rsplit(' ').next().unwrap_or("")).last().copied();
    let p = (0..nodes.len()).rev().find(|p| nodes.iter().filter(|n| n.1 == Some(*p)).count() == 2)?;
    let kids: Vec<usize> = (0..nodes.len()).filter(|i| nodes[*i].1 == Some(p)).collect();
    let (a, b, c) = (weight(kids[0])?, weight(kids[1])?, weight(p)?);
    Some(small(now, "own-merge", tr("Join the two rarest"), tr("The two smallest counts are put under one new node, which counts for both. Rare symbols end up deep and get long codes."), "w = w_1 + w_2", "entropy", vec![("w_1", trf("count of {}", &[&nodes[kids[0]].0]), a), ("w_2", trf("count of {}", &[&nodes[kids[1]].0]), b)], ("w", tr("count of the new node"), c), ex::add(vec![at("w_1", a, 0, 0), at("w_2", b, 1, 0)])))
}

/// A shorter way was found: the distance of the node before it plus the edge between them.
fn relax(now: &Now, hops: bool) -> Option<Stage> {
    let Frame::Graph { node, hi, .. } = &now.step.frame else { return None };
    let old = match now.before.as_ref().map(|s| &s.frame) {
        Some(Frame::Graph { node, .. }) => node.clone(),
        _ => return None,
    };
    let g = &now.input.graph;
    let ends = |e: &(usize, usize, f64)| if g.directed { vec![(e.0, e.1, e.2)] } else { vec![(e.0, e.1, e.2), (e.1, e.0, e.2)] };
    let fits = |v: usize| g.edges.iter().flat_map(ends).map(|(u, t, w)| (u, t, if hops { 1.0 } else { w })).find(|&(u, t, w)| t == v && node[u].is_finite() && (node[u] + w - node[v]).abs() < 1e-9 && (hi.is_empty() || hi.contains(&u)));
    let v = (0..node.len()).find(|&v| old[v] != node[v] && fits(v).is_some()).or_else(|| hi.first().copied().filter(|v| old.get(*v).is_some_and(|o| *o == node[*v])));
    // A round over all edges can improve the neighbour again afterwards: any edge that fits.
    let any = |v: usize| g.edges.iter().flat_map(ends).any(|(u, t, w)| t == v && node[u].is_finite() && (node[u] + if hops { 1.0 } else { w } - node[v]).abs() < 1e-9);
    let v = v.or_else(|| (0..node.len()).find(|&v| old[v] != node[v] && any(v))).or_else(|| if hi.is_empty() { (0..node.len()).rev().find(|&v| any(v)) } else { None })?;
    let (u, _, w) = g.edges.iter().flat_map(ends).map(|(u, t, w)| (u, t, if hops { 1.0 } else { w })).find(|&(u, t, w)| t == v && node[u].is_finite() && (node[u] + w - node[v]).abs() < 1e-9)?;
    let (d, before) = (node.clone(), old[v]);
    let names = node_names(node.len());
    Some(
        card(now, "own-relax", trf("The way to node {} goes through node {}", &[&v, &u]), tr("Is it shorter to go to a neighbour first and take the edge from there? Then the known distance is replaced."), "d'_v = \\min(d_v,\\, d_u + w_{u,v})", "graphs")
            .input(Vals::new("d", tr("the distances now"), fv(node)).names(names))
            .input(Vals::one("w", trf("the edge from {} to {}", &[&u, &v]), w as f32))
            .input(Vals::one("d_v", tr("the distance known one step earlier"), before as f32))
            .output(Vals::one("d'_v", trf("the distance to node {}", &[&v]), node[v] as f32))
            .calc(move |_, _| Some(ex::min(vec![at("d_v", before, 2, 0), ex::add(vec![at(format!("d_{{{u}}}"), d[u], 0, u), at("w", w, 1, 0)])]))),
    )
}
