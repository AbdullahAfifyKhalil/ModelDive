//! Algorithms as equations. A run keeps snapshots of its data; the cards work out what happened
//! between the last snapshot and this one: the comparison, the row operation, the distance, the
//! bits that flipped. Algorithms with an equation of their own have it in `algos_own`; every
//! algorithm has its bill of operations, checked against the counters.

use std::sync::Arc;

use modeldive_analysis::algo::{self, Counters, Entry, Frame, Input, Kind, Mat, Step};

use super::ex::{self, at, var};
use super::{algos_own, Motion, Stage, Vals};
use crate::lang::{tr, trf};

/// What the view holds of a run: the step shown, the one before it, and the input.
pub struct Now {
    pub x: Entry,
    pub input: Input,
    pub before: Option<Step>,
    pub step: Step,
    pub counters: Counters,
    pub k: usize,
    pub total: usize,
    /// The size its growth is measured in.
    pub n: usize,
}

impl Now {
    /// Step `k` of a finished run (the last one when `k` is past the end).
    pub fn of(x: &Entry, input: &Input, run: &algo::Run, k: usize, n: usize) -> Now {
        let total = run.steps.len();
        let k = k.min(total.saturating_sub(1));
        // A run that kept no snapshot still has its counters.
        let empty = Step { note: String::new(), frame: Frame::Table { rows: Vec::new(), hi: Vec::new() }, at: run.counters };
        let step = run.steps.get(k).cloned().unwrap_or(empty);
        let counters = if k + 1 >= total { run.counters } else { step.at };
        Now { x: x.clone(), input: input.clone(), before: k.checked_sub(1).and_then(|b| run.steps.get(b)).cloned(), step, counters, k, total, n }
    }
    pub fn group(&self) -> String {
        trf("Step {} of {}", &[&(self.k + 1), &self.total.max(1)])
    }
}

/// How much of an algorithm its cards work out.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Depth {
    /// Only the count of its operations and how it grows.
    Cost,
    /// Also what the step did to the data.
    Data,
    /// Also the algorithm's own equation.
    Own,
}

pub fn depth(s: &[Stage]) -> Depth {
    let has = |p: &str| s.iter().any(|s| s.id.starts_with(p) && s.calc.is_some());
    if has("own") {
        Depth::Own
    } else if has("data") {
        Depth::Data
    } else {
        Depth::Cost
    }
}

pub(super) fn fv(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| if x.is_nan() { 0.0 } else { x as f32 }).collect()
}

/// Every number written in a step's note, in order.
pub(super) fn numbers(s: &str) -> Vec<f64> {
    let b: Vec<char> = s.replace('−', "-").chars().collect();
    let (mut out, mut i) = (Vec::new(), 0);
    while i < b.len() {
        let neg = b[i] == '-' && b.get(i + 1).is_some_and(|c| c.is_ascii_digit()) && !(i > 0 && b[i - 1].is_alphanumeric());
        if b[i].is_ascii_digit() || neg {
            let s0 = i;
            i += 1;
            while i < b.len() && (b[i].is_ascii_digit() || (b[i] == '.' && b.get(i + 1).is_some_and(|c| c.is_ascii_digit())) || (b[i] == 'e' && b.get(i + 1).is_some_and(|c| *c == '-' || c.is_ascii_digit())) || (b[i] == '-' && b[i - 1] == 'e')) {
                i += 1;
            }
            out.extend(b[s0..i].iter().collect::<String>().parse::<f64>().ok());
        } else {
            i += 1;
        }
    }
    out
}

/// The cards of one step.
pub fn stages(now: &Now) -> Vec<Stage> {
    let mut v = algos_own::stages(now);
    v.retain(super::nets::agrees);
    let mut d = data(now);
    d.retain(super::nets::agrees);
    v.extend(d);
    if v.is_empty() {
        v.push(state(now));
    }
    v.push(work(now));
    v.extend(growth(now));
    v
}

/// Nothing to work out from this snapshot: what the algorithm says it did, and what it holds.
fn state(now: &Now) -> Stage {
    let (tex, vals, names): (&str, Vec<f32>, Vec<String>) = match &now.step.frame {
        Frame::Array { v, .. } => ("a", fv(v), Vec::new()),
        Frame::Graph { node, .. } => ("d", fv(node), Vec::new()),
        Frame::Grid { v, .. } => ("g", fv(v), Vec::new()),
        Frame::Matrix { m, .. } => ("M", fv(&m.v), Vec::new()),
        Frame::Bits { bytes, .. } => ("b", bytes.iter().map(|b| *b as f32).collect(), Vec::new()),
        Frame::Points { pts, .. } => ("p", pts.iter().flatten().map(|v| *v as f32).collect(), Vec::new()),
        Frame::Series { xy, .. } => ("y", xy.iter().map(|p| p[1] as f32).collect(), Vec::new()),
        Frame::Table { rows, .. } => {
            let r: Vec<(String, f32)> = rows.iter().filter_map(|(k, v)| Some((k.clone(), v.trim().parse::<f32>().ok().filter(|v| v.is_finite())?))).collect();
            ("v", r.iter().map(|x| x.1).collect(), r.into_iter().map(|x| x.0).collect())
        }
        _ => ("v", Vec::new(), Vec::new()),
    };
    let formula = if now.x.eq.is_empty() { format!("T(n) = O({})", big_o(&now.x.time)) } else { now.x.eq.clone() };
    let title = if now.step.note.is_empty() { tr("What the algorithm holds now") } else { now.step.note.clone() };
    let idea = idea(now.step.frame.kind());
    let calcless = Stage::new("now", &now.group(), title, crate::lang::tr_dyn(&now.x.about[0]), &formula, idea).output(Vals::new(tex, tr("the values it holds now"), vals).names(names));
    calcless.note(Some(tr("These are the run's own values. This step records only its outcome, so there is nothing between two snapshots to work out.")))
}

fn idea(k: Kind) -> &'static str {
    match k {
        Kind::Graph | Kind::Tree => "graphs",
        Kind::Points => "vectors",
        Kind::Matrix => "matrix-multiply",
        Kind::Series => "functions-graphs",
        Kind::Grid => "convolution",
        _ => "numbers",
    }
}

/// The stated complexity as TeX.
pub(super) fn big_o(s: &str) -> String {
    let s = s.trim().trim_start_matches("O(").replace('·', "\\cdot ").replace("log", "\\log ").replace("sqrt", "\\sqrt").replace('√', "\\sqrt ");
    let open = s.matches('(').count();
    if s.ends_with(')') && s.matches(')').count() > open { s[..s.len() - 1].to_string() } else { s }
}

/// The bill: every operation the run counted up to this step.
fn work(now: &Now) -> Stage {
    let c = now.counters;
    let v = [c.cmp, c.swap, c.read, c.write, c.ops].map(|v| v as f32);
    Stage::new("work", &tr("What it costs"), tr("Count the work so far"), tr("The run counts everything it does to the data. This is the honest price of the algorithm, whatever computer it runs on."), "T = c_1 + c_2 + c_3 + c_4 + c_5", "numbers")
        .motion(Motion::Terms)
        .input(Vals::new("c", tr("operations counted"), v.to_vec()).names(vec![tr("comparisons"), tr("swaps"), tr("reads"), tr("writes"), tr("other operations")]))
        .output(Vals::one("T", tr("all operations"), c.total() as f32))
        .calc(move |_, _| Some(ex::add(v.iter().enumerate().map(|(i, v)| at(format!("c_{{{}}}", i + 1), *v, 0, i)).collect())))
}

/// The same work beside the growth its stated complexity promises.
fn growth(now: &Now) -> Option<Stage> {
    let n = now.n.max(1) as f64;
    let f = algo::curve(&now.x.time, n).filter(|f| f.is_finite() && *f > 0.0)?;
    let t = now.counters.total() as f64;
    Some(
        Stage::new("growth", &tr("What it costs"), tr("Compare with the promised growth"), trf("Its time is written O({}). Here is that amount for this input, and how many operations each unit of it cost.", &[&now.x.time]), "r = \\frac{T}{f(n)}", "functions-graphs")
            .input(Vals::one("T", tr("all operations"), t as f32).from("work", 0))
            .input(Vals::new("f", tr("the size of the input, and the growth for it"), vec![n as f32, f as f32]).names(vec!["n".into(), "f(n)".into()]))
            .output(Vals::one("r", tr("operations per unit of growth"), (t / f) as f32))
            .calc(move |_, _| Some(ex::div(at("T", t, 0, 0), at("f(n)", f, 1, 1)))),
    )
}

/// What the step did to its data structure.
fn data(now: &Now) -> Vec<Stage> {
    let before = now.before.as_ref().map(|s| &s.frame);
    let mut out = Vec::new();
    match (&now.step.frame, before) {
        (Frame::Array { v, hi, sel, range }, b) => array(now, v, hi, sel, *range, b, &mut out),
        (Frame::Graph { node, hi, .. }, b) => {
            degree(now, hi, &mut out);
            if let Some(Frame::Graph { node: o, .. }) = b {
                out.extend(change(now, "d", tr("the value of every node"), o, node, node_names(node.len())));
            }
        }
        (Frame::Grid { v, .. }, Some(Frame::Grid { v: o, .. })) => out.extend(change(now, "g", tr("the value of every cell"), o, v, Vec::new())),
        (Frame::Grid { w, h, v, .. }, _) => out.extend(slope(now, *w, *h, v)),
        (Frame::Matrix { m, .. }, b) => {
            if let Some(Frame::Matrix { m: o, .. }) = b {
                match row_operation(now, o, m) {
                    Some(s) => out.push(s),
                    None => out.extend(change(now, "M", tr("every entry, row after row"), &o.v, &m.v, Vec::new())),
                }
            }
            if out.is_empty() {
                out.extend(row_sums(now, m));
            }
        }
        (Frame::Text { text, pat, at, table, .. }, b) => {
            out.extend(matches(now, text, pat, *at));
            if let Some(Frame::Text { table: o, .. }) = b {
                let f = |t: &[i64]| t.iter().map(|v| *v as f64).collect::<Vec<_>>();
                out.extend(change(now, "t", tr("the helper table"), &f(o), &f(table), Vec::new()));
            }
            if out.is_empty() {
                out.extend(letters(now, text.as_bytes(), true));
            }
        }
        (Frame::Points { pts, path, segs, hi, .. }, _) => super::algos_shape::points(now, pts, path, segs, hi, &mut out),
        (Frame::Tree { nodes, hi }, _) => super::algos_shape::tree(now, nodes, hi, &mut out),
        (Frame::Bits { bytes, .. }, b) => {
            if let Some(Frame::Bits { bytes: o, .. }) = b.filter(|b| matches!(b, Frame::Bits { bytes: o, .. } if o.len() == bytes.len() && o != bytes)) {
                super::algos_shape::flips(now, o, bytes, &mut out);
            }
            out.extend(letters(now, bytes, false));
        }
        (Frame::Table { rows, .. }, b) => {
            let num = |r: &[(String, String)]| -> Option<Vec<f64>> { r.iter().map(|x| x.1.trim().parse::<f64>().ok().filter(|v| v.is_finite())).collect() };
            if let (Some(v), Some(Frame::Table { rows: o, .. })) = (num(rows), b) {
                if let Some(o) = num(o).filter(|q| q.len() == v.len() && o.iter().zip(rows).all(|(a, b)| a.0 == b.0)) {
                    out.extend(change(now, "v", tr("the values in the table"), &o, &v, rows.iter().map(|r| r.0.clone()).collect()));
                }
            }
        }
        (Frame::Series { xy, marks }, _) => super::algos_shape::series(now, xy, marks, &mut out),
    }
    out
}

pub(super) fn node_names(n: usize) -> Vec<String> {
    (0..n).map(|i| i.to_string()).collect()
}

/// new = old + change, for data the step altered.
pub(super) fn change(now: &Now, tex: &str, label: String, old: &[f64], new: &[f64], names: Vec<String>) -> Option<Stage> {
    if old.len() != new.len() || new.is_empty() {
        return None;
    }
    let d: Vec<f64> = new.iter().zip(old).map(|(a, b)| if a == b { 0.0 } else { a - b }).collect();
    let focus = (0..d.len()).filter(|&i| d[i] != 0.0 && d[i].is_finite()).max_by(|&a, &b| d[a].abs().total_cmp(&d[b].abs()))?;
    let n = d.iter().filter(|v| **v != 0.0).count();
    let (o, d2, t) = (old.to_vec(), d.clone(), tex.to_string());
    let (w, z) = (new.to_vec(), Arc::new(fv(old)));
    // A value that was infinite has no finite change: it is set, not added to.
    Some(
        Stage::new("data-change", &now.group(), if now.step.note.is_empty() { tr("What this step changed") } else { now.step.note.clone() }, trf("Compare the data with one step earlier: {} of {} values are different now.", &[&n, &d.len()]), &format!("{tex}'_i = {tex}_i + \\Delta_i"), "vectors")
            .motion(Motion::Merge(z, Arc::new(d.iter().map(|v| if v.is_finite() { *v as f32 } else { 0.0 }).collect::<Vec<_>>())))
            .input(Vals::new(tex, tr("one step earlier"), fv(old)).names(names.clone()))
            .input(Vals::new("\\Delta", tr("what was added"), d.iter().map(|v| if v.is_finite() { *v as f32 } else { 0.0 }).collect::<Vec<_>>()).names(names.clone()))
            .output(Vals::new(&format!("{tex}'"), label, fv(new)).names(names))
            .focus(focus)
            .calc(move |i, _| {
                if !o.get(i)?.is_finite() || !w[i].is_finite() {
                    return Some(var(format!("{t}'_{{{i}}}"), w[i]));
                }
                Some(ex::add(vec![at(format!("{t}_{{{i}}}"), o[i], 0, i), at(format!("\\Delta_{{{i}}}"), d2[i], 1, i)]))
            }),
    )
}

/// How many letters of the pattern agree where it lies now.
fn matches(now: &Now, text: &str, pat: &str, from: usize) -> Option<Stage> {
    let (t, p) = (text.as_bytes(), pat.as_bytes());
    let w = t.get(from..(from + p.len()).min(t.len())).filter(|w| !w.is_empty())?.to_vec();
    let code = |b: &[u8]| b.iter().map(|b| *b as f32).collect::<Vec<_>>();
    let name = |b: &[u8]| b.iter().map(|b| (*b as char).to_string()).collect::<Vec<_>>();
    let p: Vec<u8> = p[..w.len()].to_vec();
    let same = w.iter().zip(&p).filter(|(a, b)| a == b).count();
    let whole = same == pat.len();
    Some(
        Stage::new("data-match", &now.group(), if whole { tr("The pattern fits here") } else { tr("Lay the pattern on the text") }, trf("The pattern starts at place {}. A letter that agrees counts one, any other counts nothing. All {} must agree for a find.", &[&from, &pat.len()]), "m = \\sum_j [t_{s+j} = p_j]", "distance-similarity")
            .motion(Motion::Terms)
            .input(Vals::new("t", tr("the text under the pattern"), code(&w)).names(name(&w)))
            .input(Vals::new("p", tr("the pattern"), code(&p)).names(name(&p)))
            .output(Vals::one("m", tr("letters that agree"), same as f32))
            .note(Some(tr("Letters are kept as numbers: a is 97, b is 98 and so on.")))
            .calc(move |_, _| Some(ex::add((0..w.len()).map(|j| ex::fun("\\operatorname{same}", |v| (v[0] == v[1]) as u8 as f64, vec![at(format!("t_{{{}}}", from + j), w[j], 0, j), at(format!("p_{{{j}}}"), p[j], 1, j)])).collect()))),
    )
}

/// How surprising the symbols are: the least bits per symbol any code can reach.
fn letters(now: &Now, b: &[u8], text: bool) -> Option<Stage> {
    if b.is_empty() {
        return None;
    }
    let mut count = [0usize; 256];
    b.iter().for_each(|x| count[*x as usize] += 1);
    let mut s: Vec<usize> = (0..256).filter(|&i| count[i] > 0).collect();
    s.sort_by_key(|&i| std::cmp::Reverse(count[i]));
    let p: Vec<f64> = s.iter().map(|&i| count[i] as f64 / b.len() as f64).collect();
    let h: f64 = -p.iter().map(|p| p * p.log2()).sum::<f64>();
    let names = s.iter().map(|&i| if text || (32..127).contains(&i) { (i as u8 as char).to_string() } else { i.to_string() }).collect();
    let q = p.clone();
    Some(
        Stage::new("data-entropy", &now.group(), tr("How much is really said here"), tr("Count how often each symbol appears. Rare symbols carry more news. The sum is the average news per symbol, in bits, and no code can use fewer."), "H = \\sum_s p_s \\log_2 \\frac{1}{p_s}", "entropy")
            .motion(Motion::Terms)
            .input(Vals::new("p", tr("the share of each symbol"), fv(&p)).names(names))
            .output(Vals::one("H", tr("bits per symbol"), h.max(0.0) as f32))
            .calc(move |_, k| Some(ex::sum_top(q.iter().map(|p| -p * p.log2()).enumerate().collect(), k, |i| ex::mul(vec![at(format!("p_{{{i}}}"), q[i], 0, i), ex::log2(ex::div(ex::n(1.0), at(format!("p_{{{i}}}"), q[i], 0, i)))])))),
    )
}

/// One neighbour minus the other, both ways: where a finished picture changes fastest.
fn slope(now: &Now, w: usize, h: usize, v: &[f64]) -> Option<Stage> {
    if w < 3 || h < 3 || v.len() < w * h {
        return None;
    }
    let g = |x: usize, y: usize| (v[y * w + x + 1] - v[y * w + x - 1], v[(y + 1) * w + x] - v[(y - 1) * w + x]);
    let (x, y) = (1..h - 1).flat_map(|y| (1..w - 1).map(move |x| (x, y))).max_by(|a, b| {
        let l = |p: &(usize, usize)| { let (a, b) = g(p.0, p.1); a * a + b * b };
        l(a).total_cmp(&l(b))
    })?;
    let (dx, dy) = g(x, y);
    if dx == 0.0 && dy == 0.0 {
        return None;
    }
    let near = [v[y * w + x - 1], v[y * w + x + 1], v[(y - 1) * w + x], v[(y + 1) * w + x]];
    Some(
        Stage::new("data-slope", &now.group(), tr("Where the result changes fastest"), trf("At column {}, row {} the finished grid is steepest. Subtract the neighbours on both sides, across and down, and take the length.", &[&x, &y]), "s = \\sqrt{(r - l)^2 + (d - u)^2}", "derivative")
            .motion(Motion::Heat { rows: h, cols: w, data: Arc::new(fv(v)), boxed: Some((y - 1, x - 1, 3, 3)) })
            .input(Vals::new("v", tr("the four neighbours"), fv(&near)).names(vec![tr("left"), tr("right"), tr("above"), tr("below")]))
            .output(Vals::one("s", tr("the steepness there"), (dx * dx + dy * dy).sqrt() as f32))
            .calc(move |_, _| Some(ex::sqrt(ex::add(vec![ex::sq(ex::sub(at("r", near[1], 0, 1), at("l", near[0], 0, 0))), ex::sq(ex::sub(at("d", near[3], 0, 3), at("u", near[2], 0, 2)))])))),
    )
}

fn row_sums(now: &Now, m: &Mat) -> Option<Stage> {
    if m.r == 0 || m.c == 0 {
        return None;
    }
    let (m2, m3) = (Arc::new(m.v.clone()), Arc::new(m.v.clone()));
    let (r, c) = (m.r, m.c);
    let s: Vec<f64> = m.v.chunks(c).map(|r| r.iter().sum()).collect();
    let focus = super::build::largest(&fv(&s));
    Some(
        Stage::new("data-rows", &now.group(), tr("Add up every row"), tr("The finished table, one sum per row. Choose a row to see its entries."), "s_i = \\sum_j M_{i,j}", "matrix-multiply")
            .motion(Motion::Heat { rows: r, cols: c, data: Arc::new(fv(&m.v)), boxed: Some((focus, 0, 1, c)) })
            .input(Vals::picked("M", tr("the entries of this row"), c, move |i| fv(m2.get(i * c..(i + 1) * c).unwrap_or(&[]))).whole(vec![r, c]))
            .output(Vals::new("s", tr("the sum of each row"), fv(&s)))
            .focus(focus)
            .calc(move |i, k| {
                let row = m3.get(i * c..(i + 1) * c)?;
                Some(ex::sum_top(row.iter().copied().enumerate().collect(), k, |j| at(format!("M_{{{i},{j}}}"), row[j], 0, j)))
            }),
    )
}

/// The step of elimination: one row minus a multiple of another. Found by solving for the
/// multiple, and kept only when it explains every entry of the row.
fn row_operation(now: &Now, o: &Mat, m: &Mat) -> Option<Stage> {
    if o.r != m.r || o.c != m.c || m.c < 3 {
        return None;
    }
    let c = m.c;
    let row = |m: &Mat, i: usize| m.v[i * c..(i + 1) * c].to_vec();
    let size = m.v.iter().chain(&o.v).fold(0f64, |a, v| if v.is_finite() { a.max(v.abs()) } else { a }).max(1e-12);
    for i in (0..m.r).filter(|&i| row(m, i) != row(o, i)) {
        let (a, b) = (row(o, i), row(m, i));
        for j in (0..m.r).filter(|&j| j != i) {
            for (src, p) in [(o, row(o, j)), (m, row(m, j))] {
                let _ = src;
                let (pp, pd): (f64, f64) = p.iter().zip(a.iter().zip(&b)).fold((0.0, 0.0), |s, (p, (a, b))| (s.0 + p * p, s.1 + p * (a - b)));
                if pp == 0.0 || p.iter().filter(|v| v.abs() > 1e-9 * size).count() < 2 {
                    continue;
                }
                let f = pd / pp;
                if f.abs() < 1e-12 || p.iter().zip(a.iter().zip(&b)).any(|(p, (a, b))| (a - f * p - b).abs() > 1e-9 * size) {
                    continue;
                }
                let focus = (0..c).max_by(|&x, &y| (a[x] - b[x]).abs().total_cmp(&(a[y] - b[y]).abs()))?;
                let (a2, p2) = (a.clone(), p.clone());
                return Some(
                    Stage::new("data-row", &now.group(), trf("Take row {} away from row {}", &[&(j + 1), &(i + 1)]), tr("A multiple of one row is taken away from another. The multiple is chosen so that an entry becomes zero, and the solution of the system stays the same."), "r'_j = r_j - f\\, p_j", "matrix-multiply")
                        .motion(Motion::Merge(Arc::new(fv(&a)), Arc::new(p.iter().map(|v| (-f * v) as f32).collect::<Vec<_>>())))
                        .input(Vals::new("r", trf("row {} before", &[&(i + 1)]), fv(&a)))
                        .input(Vals::new("p", trf("row {}, taken away", &[&(j + 1)]), fv(&p)))
                        .input(Vals::one("f", tr("how much of it"), f as f32))
                        .output(Vals::new("r'", trf("row {} after", &[&(i + 1)]), fv(&b)))
                        .focus(focus)
                        .calc(move |k, _| Some(ex::sub(at(format!("r_{{{k}}}"), *a2.get(k)?, 0, k), ex::mul(vec![at("f", f, 2, 0), at(format!("p_{{{k}}}"), p2[k], 1, k)])))),
                );
            }
        }
    }
    None
}

/// Every edge has two ends: the neighbours of each node.
fn degree(now: &Now, hi: &[usize], out: &mut Vec<Stage>) {
    let g = &now.input.graph;
    if g.n == 0 || g.edges.is_empty() {
        return;
    }
    let v = hi.first().copied().filter(|v| *v < g.n).unwrap_or(0);
    let near: Vec<(usize, f64)> = g.edges.iter().filter_map(|e| if e.0 == v { Some((e.1, e.2)) } else if e.1 == v && !g.directed { Some((e.0, e.2)) } else { None }).collect();
    if near.is_empty() {
        return;
    }
    let w: Vec<f64> = near.iter().map(|x| x.1).collect();
    let total: f64 = w.iter().sum();
    out.push(
        Stage::new("data-node", &now.group(), trf("The roads out of node {}", &[&v]), tr("Everything a graph algorithm does at a node, it does along its edges. Here they are with their weights, and their sum."), "s_v = \\sum_{u \\sim v} w_{v,u}", "graphs")
            .motion(Motion::Terms)
            .input(Vals::new("w", tr("the weight of each edge"), fv(&w)).names(near.iter().map(|x| format!("{v}–{}", x.0)).collect()))
            .output(Vals::one("s", tr("the sum of its edge weights"), total as f32))
            .calc(move |_, k| Some(ex::sum_top(w.iter().copied().enumerate().collect(), k, |i| at(format!("w_{{{i}}}"), w[i], 0, i)))),
    );
}

/// Arrays: the comparison or move of the step, and for sorting how far there is to go.
fn array(now: &Now, v: &[f64], hi: &[usize], sel: &[usize], range: Option<(usize, usize)>, before: Option<&Frame>, out: &mut Vec<Stage>) {
    let all = |v: &[f64]| fv(v);
    let two: Option<(usize, usize)> = match hi {
        [a, b] if a != b && *a < v.len() && *b < v.len() => Some((*a, *b)),
        _ => None,
    };
    if let Some((i, j)) = two {
        let (x, y) = (v[i], v[j]);
        let title = if x > y { trf("{} is larger than {}", &[&ex::num(x), &ex::num(y)]) } else if x < y { trf("{} is smaller than {}", &[&ex::num(x), &ex::num(y)]) } else { trf("{} equals {}", &[&ex::num(x), &ex::num(y)]) };
        out.push(
            Stage::new("data-compare", &now.group(), title, tr("A comparison is a subtraction whose sign is read: above zero, the first is larger; below zero, the second."), &format!("d = a_{{{i}}} - a_{{{j}}}"), "numbers")
                .input(Vals::new("a", tr("the array"), all(v)))
                .output(Vals::one("d", tr("the difference"), (x - y) as f32))
                .calc(move |_, _| Some(ex::sub(at(format!("a_{{{i}}}"), x, 0, i), at(format!("a_{{{j}}}"), y, 0, j)))),
        );
    } else if let (Some(&i), true) = (hi.first().filter(|i| **i < v.len()), now.step.note.starts_with("compare")) {
        // "compare a[4] = 20 with 33": the second value is held outside the array.
        if let Some(&y) = numbers(&now.step.note).get(2) {
            let x = v[i];
            out.push(
                Stage::new("data-compare", &now.group(), now.step.note.clone(), tr("A comparison is a subtraction whose sign is read: above zero, the first is larger; below zero, the second."), &format!("d = a_{{{i}}} - h"), "numbers")
                    .input(Vals::new("a", tr("the array"), all(v)))
                    .input(Vals::one("h", tr("the value held in hand"), y as f32))
                    .output(Vals::one("d", tr("the difference"), (x - y) as f32))
                    .calc(move |_, _| Some(ex::sub(at(format!("a_{{{i}}}"), x, 0, i), at("h", y, 1, 0)))),
            );
        }
    }
    if let (Some(&i), "search", Some(Frame::Array { .. })) = (hi.first().filter(|i| **i < v.len()), if now.x.family == "searching" { "search" } else { "" }, Some(&now.step.frame)) {
        let (x, y) = (v[i], now.input.target);
        if two.is_none() {
            out.push(
                Stage::new("data-target", &now.group(), if x == y { tr("Found it") } else { tr("Compare with the wanted value") }, tr("The sign of the difference says on which side to look on. Zero means found."), &format!("d = a_{{{i}}} - t"), "numbers")
                    .input(Vals::new("a", tr("the array"), all(v)))
                    .input(Vals::one("t", tr("the wanted value"), y as f32))
                    .output(Vals::one("d", tr("the difference"), (x - y) as f32))
                    .calc(move |_, _| Some(ex::sub(at(format!("a_{{{i}}}"), x, 0, i), at("t", y, 1, 0)))),
            );
        }
        if let Some((lo, up)) = range.filter(|r| r.1 > r.0) {
            out.push(
                Stage::new("data-left", &now.group(), tr("How much is left to search"), tr("Everything outside this stretch is already ruled out."), "\\ell = b - a", "numbers")
                    .input(Vals::new("r", tr("where the stretch starts and ends"), vec![lo as f32, up as f32]).names(vec!["a".into(), "b".into()]))
                    .output(Vals::one("\\ell", tr("places left"), (up - lo) as f32))
                    .calc(move |_, _| Some(ex::sub(at("b", up as f64, 0, 1), at("a", lo as f64, 0, 0)))),
            );
        }
    }
    if let Some(Frame::Array { v: o, .. }) = before {
        let (mut p, mut q) = (o.clone(), v.to_vec());
        p.sort_by(f64::total_cmp);
        q.sort_by(f64::total_cmp);
        let moved: Vec<usize> = (0..v.len()).filter(|&i| o.get(i) != Some(&v[i])).collect();
        if o.len() == v.len() && p == q && moved.len() == 2 {
            let (i, j) = (moved[0], moved[1]);
            let old = o.clone();
            out.push(
                Stage::new("data-swap", &now.group(), trf("Places {} and {} trade values", &[&i, &j]), tr("Nothing is lost and nothing is new: each of the two places takes what the other held."), &format!("a'_{{{i}}} = a_{{{j}}}, \\quad a'_{{{j}}} = a_{{{i}}}"), "vectors")
                    .motion(Motion::Bars { before: Arc::new(all(o)), after: Arc::new(all(v)), names: node_names(v.len()), hot: Some(i) })
                    .input(Vals::new("a", tr("one step earlier"), all(o)))
                    .output(Vals::new("a'", tr("the array now"), all(v)))
                    .focus(i)
                    .calc(move |k, _| {
                        let from = if k == i { j } else if k == j { i } else { k };
                        Some(at(format!("a_{{{from}}}"), *old.get(from)?, 0, from))
                    }),
            );
        } else {
            out.extend(change(now, "a", tr("the array now"), o, v, Vec::new()));
        }
    }
    let _ = sel;
    if now.x.problem == "sort" && (2..=64).contains(&v.len()) {
        disorder(v, out);
    } else if out.is_empty() && !v.is_empty() {
        let s: f64 = v.iter().sum();
        let v2 = v.to_vec();
        out.push(
            Stage::new("data-mean", &now.group(), if now.step.note.is_empty() { tr("The values together") } else { now.step.note.clone() }, tr("What the run holds now, and its average."), "\\bar{a} = \\frac{1}{n} \\sum_i a_i", "mean-variance")
                .motion(Motion::Terms)
                .input(Vals::new("a", tr("the values it holds now"), all(v)))
                .output(Vals::one("\\bar{a}", tr("their average"), (s / v.len() as f64) as f32))
                .calc(move |_, k| Some(ex::div(ex::sum_top(v2.iter().copied().enumerate().collect(), k, |i| at(format!("a_{{{i}}}"), v2[i], 0, i)), ex::n(v2.len() as f64)))),
        );
    }
}

/// Inversions: pairs in the wrong order. A sorted array has none.
fn disorder(v: &[f64], out: &mut Vec<Stage>) {
    let n = v.len();
    let c: Vec<f64> = (0..n).map(|i| (i + 1..n).filter(|&j| v[i] > v[j]).count() as f64).collect();
    let total: f64 = c.iter().sum();
    let (v2, c2) = (v.to_vec(), c.clone());
    let focus = super::build::largest(&fv(&c));
    let names: Vec<String> = v.iter().map(|x| ex::num(*x)).collect();
    if n > 1 && focus + 1 < n {
        out.push(
            Stage::new("data-late", &tr("How far from sorted"), tr("How many smaller values come later"), tr("For every value, count the smaller ones still standing to its right. Each such pair is in the wrong order."), "c_i = \\sum_{j > i} [a_i > a_j]", "numbers")
                .motion(Motion::Bars { before: Arc::new(fv(v)), after: Arc::new(fv(&c)), names: names.clone(), hot: Some(focus) })
                .input(Vals::new("a", tr("the array"), fv(v)))
                .output(Vals::new("c", tr("wrong pairs that start here"), fv(&c)).names(names.clone()))
                .focus(focus)
                .calc(move |i, k| {
                    let t: Vec<(usize, f64)> = (i + 1..v2.len()).map(|j| (j, (v2[i] > v2[j]) as u8 as f64)).collect();
                    if t.is_empty() {
                        return Some(ex::n(0.0));
                    }
                    Some(ex::sum_top(t, k, |j| ex::fun("\\operatorname{more}", |v| (v[0] > v[1]) as u8 as f64, vec![at(format!("a_{{{i}}}"), v2[i], 0, i), at(format!("a_{{{j}}}"), v2[j], 0, j)])))
                }),
        );
    }
    out.push(
        Stage::new("data-disorder", &tr("How far from sorted"), if total == 0.0 { tr("Nothing is out of order: sorted") } else { trf("{} pairs are still in the wrong order", &[&total]) }, tr("Every sorting algorithm works this number down to zero. Swapping two neighbours can lower it by one at most; cleverer moves lower it by many."), "I = \\sum_i c_i", "numbers")
            .motion(Motion::Terms)
            .input(Vals::new("c", tr("wrong pairs that start here"), fv(&c)).names(names).from("data-late", 0))
            .output(Vals::one("I", tr("pairs in the wrong order"), total as f32))
            .calc(move |_, k| Some(ex::sum_top(c2.iter().copied().enumerate().collect(), k, |i| at(format!("c_{{{i}}}"), c2[i], 0, i)))),
    );
}
