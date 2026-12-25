//! What a step did to points, trees, curves and bits.

use std::sync::Arc;

use super::algos::{fv, Now};
use super::ex::{self, at};
use super::{Motion, Stage, Vals};
use crate::lang::{tr, trf};

type P = [f64; 2];

fn pair(tex: &str, label: String, p: P) -> Vals {
    Vals::new(tex, label, vec![p[0] as f32, p[1] as f32]).names(vec!["x".into(), "y".into()])
}

fn cloud(pts: &[P], label: usize) -> Arc<Vec<(f32, f32, usize)>> {
    Arc::new(pts.iter().map(|p| (p[0] as f32, p[1] as f32, label)).collect())
}

fn length(tex: [&str; 2], a: P, b: P) -> ex::Ex {
    ex::sqrt(ex::add((0..2).map(|k| ex::sq(ex::sub(at(format!("{}_{}", tex[1], ["x", "y"][k]), b[k], 1, k), at(format!("{}_{}", tex[0], ["x", "y"][k]), a[k], 0, k)))).collect()))
}

pub(super) fn points(now: &Now, pts: &[P], path: &[usize], segs: &[(usize, usize)], hi: &[usize], out: &mut Vec<Stage>) {
    let ok = |v: &[usize]| v.iter().all(|&i| i < pts.len());
    // A corner: does the way turn left or right?
    let corner = if hi.len() == 3 && ok(hi) { Some([hi[0], hi[1], hi[2]]) } else { path.len().checked_sub(3).map(|k| [path[k], path[k + 1], path[k + 2]]).filter(|c| ok(c)) };
    if let (Some(c), "geometry") = (corner, now.x.family.as_str()) {
        let [o, a, b] = c.map(|i| pts[i]);
        let v = (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
        let d = move |t: &str, p: P, k: usize, i: usize| ex::sub(at(format!("{t}_{}", ["x", "y"][k]), p[k], i, k), at(format!("o_{}", ["x", "y"][k]), o[k], 0, k));
        out.push(
            Stage::new("data-turn", &now.group(), if v > 0.0 { tr("The way turns left") } else if v < 0.0 { tr("The way turns right") } else { tr("The three points are on one line") }, tr("Two arrows from the first point span an area. Its sign tells the direction of the turn, with no angle worked out."), "c = (a - o) \\times (b - o)", "vectors")
                .motion(Motion::Points { pts: cloud(pts, 0), hot: c.to_vec(), line: None })
                .input(pair("o", tr("the first point"), o))
                .input(pair("a", tr("the corner"), a))
                .input(pair("b", tr("the next point"), b))
                .output(Vals::one("c", tr("above zero: left; below zero: right"), v as f32))
                .calc(move |_, _| Some(ex::sub(ex::mul(vec![d("a", a, 0, 1), d("b", b, 1, 2)]), ex::mul(vec![d("a", a, 1, 1), d("b", b, 0, 2)])))),
        );
    }
    let last = path.len().checked_sub(2).map(|k| (path[k], path[k + 1])).filter(|p| ok(&[p.0, p.1]));
    let near = if hi.len() == 2 && ok(hi) { Some((hi[0], hi[1])) } else { last.or(segs.last().copied().filter(|p| ok(&[p.0, p.1]))) };
    if let Some((i, j)) = near.filter(|p| p.0 != p.1) {
        let (a, b) = (pts[i], pts[j]);
        let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
        out.push(
            Stage::new("data-distance", &now.group(), trf("From point {} to point {}", &[&i, &j]), tr("How far across and how far up, squared, added, and the root of it: the length of the straight way."), "d = \\sqrt{(b_x - a_x)^2 + (b_y - a_y)^2}", "distance-similarity")
                .motion(Motion::Points { pts: cloud(pts, 0), hot: vec![i, j], line: None })
                .input(pair("a", trf("point {}", &[&i]), a))
                .input(pair("b", trf("point {}", &[&j]), b))
                .output(Vals::one("d", tr("the distance"), d as f32))
                .calc(move |_, _| Some(length(["a", "b"], a, b))),
        );
    }
    // The whole way: a tour, a route, an outline.
    let legs: Vec<(usize, usize)> = if path.len() > 2 { path.windows(2).map(|w| (w[0], w[1])).collect() } else { segs.to_vec() };
    if legs.len() > 1 && legs.iter().all(|l| ok(&[l.0, l.1])) {
        let l: Vec<f64> = legs.iter().map(|&(i, j)| ((pts[i][0] - pts[j][0]).powi(2) + (pts[i][1] - pts[j][1]).powi(2)).sqrt()).collect();
        let total: f64 = l.iter().sum();
        let l2 = l.clone();
        out.push(
            Stage::new("data-length", &now.group(), tr("Add up all the lines drawn"), tr("The length of every line on the picture, added together."), "L = \\sum_k d_k", "vectors")
                .motion(Motion::Terms)
                .input(Vals::new("d", tr("the length of each line"), fv(&l)).names(legs.iter().map(|l| format!("{}–{}", l.0, l.1)).collect()))
                .output(Vals::one("L", tr("the total length"), total as f32))
                .calc(move |_, k| Some(ex::sum_top(l2.iter().copied().enumerate().collect(), k, |i| at(format!("d_{{{i}}}"), l2[i], 0, i)))),
        );
    }
    if out.is_empty() && !pts.is_empty() {
        let n = pts.len() as f64;
        let m = [0, 1].map(|k| pts.iter().map(|p| p[k]).sum::<f64>() / n);
        let (a, b) = (pts.to_vec(), pts.to_vec());
        out.push(
            Stage::new("data-centre", &now.group(), if now.step.note.is_empty() { tr("The middle of the points") } else { now.step.note.clone() }, tr("Average all the points across, then up: their centre."), "m_k = \\frac{1}{n} \\sum_i p_{i,k}", "mean-variance")
                .motion(Motion::Points { pts: cloud(pts, 0), hot: Vec::new(), line: None })
                .input(Vals::picked("p", tr("every point's value on this axis"), pts.len(), move |k| a.iter().map(|p| p[k.min(1)] as f32).collect()).whole(vec![pts.len(), 2]))
                .output(pair("m", tr("the centre"), m))
                .calc(move |k, t| Some(ex::div(ex::sum_top(b.iter().map(|p| p[k.min(1)]).enumerate().collect(), t, |i| at(format!("p_{{{i},{k}}}"), b[i][k.min(1)], 0, i)), ex::n(b.len() as f64)))),
        );
    }
}

pub(super) fn tree(now: &Now, nodes: &[(String, Option<usize>)], hi: &[usize], out: &mut Vec<Stage>) {
    if nodes.len() < 2 {
        return;
    }
    let up = |i: usize| {
        let (mut d, mut p) = (0usize, nodes[i].1);
        while let Some(q) = p.filter(|q| *q < nodes.len() && d <= nodes.len()) {
            d += 1;
            p = nodes[q].1;
        }
        d as f64
    };
    let depth: Vec<f64> = (0..nodes.len()).map(up).collect();
    let par: Vec<Option<usize>> = nodes.iter().map(|n| n.1).collect();
    let deepest = super::build::largest(&fv(&depth));
    let focus = hi.first().copied().filter(|i| *i < nodes.len() && par[*i].is_some()).unwrap_or(deepest);
    let names: Vec<String> = nodes.iter().map(|n| super::build::cut(&n.0, 8)).collect();
    let (d2, d3) = (depth.clone(), depth.clone());
    out.push(
        Stage::new("data-depth", &now.group(), tr("How deep every node sits"), tr("A node is one step below its parent. The number is how many steps a search from the top needs to reach it."), "h_v = h_{\\text{parent}(v)} + 1", "graphs")
            .motion(Motion::Bars { before: Arc::new(vec![0.0; depth.len()]), after: Arc::new(fv(&depth)), names: names.clone(), hot: Some(focus) })
            .input(Vals::new("h", tr("the depth of every node"), fv(&depth)).names(names.clone()))
            .output(Vals::new("h", tr("the depth of every node"), fv(&depth)).names(names.clone()))
            .focus(focus)
            .calc(move |i, _| match par.get(i)? {
                Some(p) => Some(ex::add(vec![at(format!("h_{{{p}}}"), *d2.get(*p)?, 0, *p), ex::n(1.0)])),
                None => Some(ex::n(0.0)),
            }),
    );
    let mean = depth.iter().sum::<f64>() / depth.len() as f64;
    out.push(
        Stage::new("data-reach", &now.group(), tr("The average way down"), trf("The deepest of its {} nodes is {} steps down. A tree kept in balance keeps both numbers small.", &[&nodes.len(), &depth[deepest]]), "\\bar{h} = \\frac{1}{n} \\sum_v h_v", "mean-variance")
            .motion(Motion::Terms)
            .input(Vals::new("h", tr("the depth of every node"), fv(&depth)).names(names).from("data-depth", 0))
            .output(Vals::one("\\bar{h}", tr("steps on average"), mean as f32))
            .calc(move |_, k| Some(ex::div(ex::sum_top(d3.iter().copied().enumerate().collect(), k, |i| at(format!("h_{{{i}}}"), d3[i], 0, i)), ex::n(d3.len() as f64)))),
    );
}

pub(super) fn series(now: &Now, xy: &[P], marks: &[P], out: &mut Vec<Stage>) {
    // The iterates when the run marks them, else the end of the curve it has drawn so far.
    let two = |v: &[P]| v.len().checked_sub(2).map(|k| (v[k], v[k + 1])).filter(|(a, b)| a[0] != b[0] && a.iter().chain(b).all(|v| v.is_finite()));
    let marked = marks.len() < 60;
    let Some((a, b)) = two(marks).filter(|_| marked).or_else(|| {
        // The steepest piece of the curve says more than its flat end.
        let k = (1..xy.len()).filter(|&k| xy[k][0] != xy[k - 1][0] && xy[k][1].is_finite() && xy[k - 1][1].is_finite()).max_by(|&i, &j| (xy[i][1] - xy[i - 1][1]).abs().total_cmp(&(xy[j][1] - xy[j - 1][1]).abs()))?;
        Some((xy[k - 1], xy[k]))
    }) else { return };
    let s = (b[1] - a[1]) / (b[0] - a[0]);
    out.push(
        Stage::new("data-rate", &now.group(), if now.step.note.is_empty() { tr("How fast the curve climbs here") } else { now.step.note.clone() }, tr("Between two points of the curve: how much it rose, divided by how far it went. Where the curve moves most, this number is largest."), "s = \\frac{b_y - a_y}{b_x - a_x}", "derivative")
            .motion(Motion::Points { pts: cloud(&xy.iter().step_by((xy.len() / 200).max(1)).copied().chain([a, b]).filter(|p| p.iter().all(|v| v.is_finite())).collect::<Vec<_>>(), 0), hot: Vec::new(), line: None })
            .input(pair("a", tr("one point"), a))
            .input(pair("b", tr("the next point"), b))
            .output(Vals::one("s", tr("rise per unit"), s as f32))
            .calc(move |_, _| Some(ex::div(ex::sub(at("b_y", b[1], 1, 1), at("a_y", a[1], 0, 1)), ex::sub(at("b_x", b[0], 1, 0), at("a_x", a[0], 0, 0))))),
    );
}

/// Byte by byte: which bits the step turned over, and how many.
pub(super) fn flips(now: &Now, o: &[u8], b: &[u8], out: &mut Vec<Stage>) {
    let f: Vec<f64> = o.iter().zip(b).map(|(a, b)| (a ^ b).count_ones() as f64).collect();
    let total: f64 = f.iter().sum();
    let (o2, b2, f2) = (o.to_vec(), b.to_vec(), f.clone());
    let code = |v: &[u8]| v.iter().map(|b| *b as f32).collect::<Vec<_>>();
    let focus = super::build::largest(&fv(&f));
    out.push(
        Stage::new("data-flip", &now.group(), if now.step.note.is_empty() { tr("Which bits turned over") } else { now.step.note.clone() }, tr("Lay the bytes of the last step over these ones. Exclusive or gives a one wherever two bits differ; count the ones."), "f_i = \\operatorname{ones}(b_i \\oplus b'_i)", "numbers")
            .motion(Motion::Bars { before: Arc::new(code(o)), after: Arc::new(code(b)), names: Vec::new(), hot: Some(focus) })
            .input(Vals::new("b", tr("one step earlier"), code(o)))
            .input(Vals::new("b'", tr("the bytes now"), code(b)))
            .output(Vals::new("f", tr("bits turned over in each byte"), fv(&f)))
            .focus(focus)
            .calc(move |i, _| Some(ex::fun("\\operatorname{ones}", |v| ((v[0] as u32) ^ (v[1] as u32)).count_ones() as f64, vec![at(format!("b_{{{i}}}"), *o2.get(i)?, 0, i), at(format!("b'_{{{i}}}"), *b2.get(i)?, 1, i)]))),
    );
    let bits = b.len() as f64 * 8.0;
    out.push(
        Stage::new("data-mix", &now.group(), tr("The share of all bits that changed"), trf("{} of {} bits are different from the step before. A good cipher or hash changes about half.", &[&total, &bits]), "q = \\frac{1}{8n} \\sum_i f_i", "probability")
            .motion(Motion::Terms)
            .input(Vals::new("f", tr("bits turned over in each byte"), fv(&f)).from("data-flip", 0))
            .output(Vals::one("q", tr("the share changed"), (total / bits) as f32))
            .calc(move |_, k| Some(ex::div(ex::sum_top(f2.iter().copied().enumerate().collect(), k, |i| at(format!("f_{{{i}}}"), f2[i], 0, i)), ex::n(bits)))),
    );
}
