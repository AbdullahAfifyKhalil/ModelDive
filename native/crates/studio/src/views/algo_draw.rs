//! Drawing for the Algorithms view: one 2-D picture per data-structure kind of the trace frames
//! (`modeldive_analysis::algo::Frame`), the complexity chart, and the 3-D room per kind built as
//! a shared-protocol scene (`xr::scene::Scene`) for the `f3d::Stage` and the headset.

use modeldive_analysis::algo::{Frame, Input, Kind};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{Font, Theme, Ui};

use crate::xr::scene::{Edge, Node, Scene};

fn fmt(v: f64) -> String {
    if !v.is_finite() {
        return if v > 0.0 { "∞".into() } else { "−∞".into() };
    }
    if v.fract() == 0.0 && v.abs() < 1e9 {
        format!("{}", v as i64)
    } else if v.abs() >= 1000.0 || v.abs() < 0.01 {
        format!("{v:.2e}")
    } else {
        format!("{v:.2}")
    }
}

/// Positions for a graph: a circle relaxed by a few deterministic spring iterations (0..1).
pub fn layout_graph(n: usize, edges: &[(usize, usize, f64)]) -> Vec<(f32, f32)> {
    let mut p: Vec<(f32, f32)> = (0..n).map(|k| {
        let a = k as f32 / n.max(1) as f32 * std::f32::consts::TAU;
        (0.5 + 0.42 * a.cos(), 0.5 + 0.42 * a.sin())
    }).collect();
    if n > 2 && n <= 300 {
        let k = (1.0 / n as f32).sqrt() * 0.9;
        for it in 0..60 {
            let temp = 0.05 * (1.0 - it as f32 / 60.0);
            let mut d = vec![(0.0f32, 0.0f32); n];
            for a in 0..n {
                for b in a + 1..n {
                    let (dx, dy) = (p[a].0 - p[b].0, p[a].1 - p[b].1);
                    let dist = (dx * dx + dy * dy).sqrt().max(1e-3);
                    let f = k * k / dist;
                    d[a].0 += dx / dist * f;
                    d[a].1 += dy / dist * f;
                    d[b].0 -= dx / dist * f;
                    d[b].1 -= dy / dist * f;
                }
            }
            for &(u, v, _) in edges {
                if u >= n || v >= n || u == v {
                    continue;
                }
                let (dx, dy) = (p[u].0 - p[v].0, p[u].1 - p[v].1);
                let dist = (dx * dx + dy * dy).sqrt().max(1e-3);
                let f = dist * dist / k;
                d[u].0 -= dx / dist * f;
                d[u].1 -= dy / dist * f;
                d[v].0 += dx / dist * f;
                d[v].1 += dy / dist * f;
            }
            for a in 0..n {
                let len = (d[a].0 * d[a].0 + d[a].1 * d[a].1).sqrt().max(1e-6);
                p[a].0 = (p[a].0 + d[a].0 / len * len.min(temp)).clamp(0.04, 0.96);
                p[a].1 = (p[a].1 + d[a].1 / len * len.min(temp)).clamp(0.04, 0.96);
            }
        }
    }
    p
}

/// A tree laid out by depth (rows) and leaf order (columns): (x 0..1, depth).
pub fn layout_tree(nodes: &[(String, Option<usize>)]) -> (Vec<(f32, usize)>, usize) {
    let n = nodes.len();
    let mut kids = vec![Vec::new(); n];
    let mut roots = Vec::new();
    for (k, (_, p)) in nodes.iter().enumerate() {
        match p {
            Some(p) if *p < n && *p != k => kids[*p].push(k),
            _ => roots.push(k),
        }
    }
    let mut x = vec![0.0f32; n];
    let mut depth = vec![0usize; n];
    let mut leaf = 0.0f32;
    let mut maxd = 0;
    // Iterative post-order: leaves get consecutive x, parents the mean of their children.
    for &r in &roots {
        let mut st = vec![(r, 0usize, false)];
        while let Some((u, d, done)) = st.pop() {
            depth[u] = d;
            maxd = maxd.max(d);
            if done || kids[u].is_empty() {
                if kids[u].is_empty() {
                    x[u] = leaf;
                    leaf += 1.0;
                } else {
                    x[u] = kids[u].iter().map(|&c| x[c]).sum::<f32>() / kids[u].len() as f32;
                }
                continue;
            }
            st.push((u, d, true));
            for &c in kids[u].iter().rev() {
                if depth[c] == 0 && c != r {
                    st.push((c, d + 1, false));
                }
            }
        }
    }
    let w = (leaf - 1.0).max(1.0);
    (x.iter().zip(&depth).map(|(&a, &d)| (if leaf <= 1.0 { 0.5 } else { a / w }, d)).collect(), maxd)
}

fn small(ui: &mut Ui, r: Rect, s: &str, c: Color) {
    ui.label(r, s, 10.5, Font::Mono, c);
}

/// Draw one frame of a trace in `r`.
pub fn draw_frame(ui: &mut Ui, r: Rect, f: &Frame, input: &Input, th: &Theme) {
    ui.canvas.push_clip(r);
    let hi = th.warning;
    let sel = th.good;
    let base = th.series;
    match f {
        Frame::Array { v, hi: h, sel: s, range } => {
            let n = v.len().max(1);
            let (lo, hi_v) = v.iter().filter(|x| x.is_finite()).fold((0.0f64, 0.0f64), |a, &x| (a.0.min(x), a.1.max(x)));
            let span = (hi_v - lo).max(1e-12);
            let bw = r.w / n as f32;
            let zero = r.bottom() - 16.0 - ((0.0 - lo) / span) as f32 * (r.h - 30.0);
            if let Some((a, b)) = range {
                ui.canvas.fill_rect(Rect::new(r.x + *a as f32 * bw, r.y, (*b - *a) as f32 * bw, r.h - 14.0), th.selection.with_alpha(0.45));
            }
            for (k, &x) in v.iter().enumerate() {
                let xv = if x.is_finite() { x } else { hi_v };
                let top = r.bottom() - 16.0 - ((xv - lo) / span) as f32 * (r.h - 30.0);
                let (y0, y1) = if top < zero { (top, zero) } else { (zero, top) };
                // The taller a bar, the deeper its colour; what the step touches stands out and is
                // marked by a dot above it.
                let u = (((xv - lo) / span) as f32).clamp(0.0, 1.0);
                let marked = h.contains(&k);
                let c = if marked { hi } else if s.contains(&k) { sel } else { th.surface.mix(base, 0.38 + 0.5 * u) };
                let bar = Rect::new(r.x + k as f32 * bw + bw * 0.12, y0, (bw * 0.76).max(1.0), (y1 - y0).max(1.0));
                if bar.w >= 6.0 {
                    ui.canvas.fill_round_rect(bar, (bar.w * 0.25).min(5.0).min(bar.h / 2.0), c);
                } else {
                    ui.canvas.fill_rect(bar, c);
                }
                if marked && bar.w >= 6.0 && bar.y - 8.0 > r.y {
                    ui.canvas.fill_circle(bar.x + bar.w / 2.0, bar.y - 7.0, 3.0, hi);
                }
                if n <= 40 && bw >= 18.0 {
                    let lab = fmt(x);
                    ui.label_center(Rect::new(r.x + k as f32 * bw, r.bottom() - 14.0, bw, 12.0), &lab, if n <= 20 { 10.5 } else { 8.5 }, Font::Mono, th.ink2);
                }
            }
        }
        Frame::Graph { node, hi: h, edges, done } => {
            let n = node.len();
            let g = &input.graph;
            let use_edges = g.n == n;
            let pos = layout_graph(n, if use_edges { &g.edges } else { &[] });
            let at = |k: usize| (r.x + 14.0 + pos[k].0 * (r.w - 28.0), r.y + 14.0 + pos[k].1 * (r.h - 28.0));
            if use_edges {
                for (k, &(u, v, w)) in g.edges.iter().enumerate() {
                    if u >= n || v >= n {
                        continue;
                    }
                    let (a, b) = (at(u), at(v));
                    let on = edges.contains(&k);
                    ui.canvas.line(a.0, a.1, b.0, b.1, if on { 2.6 } else { 1.0 }, if on { th.series_strong } else { th.grid });
                    if g.edges.len() <= 40 {
                        small(ui, Rect::new((a.0 + b.0) / 2.0 - 12.0, (a.1 + b.1) / 2.0 - 7.0, 24.0, 12.0), &fmt(w), th.muted);
                    }
                }
            }
            let rad = (180.0 / (n as f32).sqrt().max(1.0)).clamp(3.0, 13.0);
            for k in 0..n {
                let (x, y) = at(k);
                let c = if h.contains(&k) { hi } else if done.contains(&k) { sel } else { th.surface };
                ui.canvas.fill_circle(x, y, rad, c);
                ui.canvas.stroke_circle(x, y, rad, 1.2, th.ink2);
                if n <= 60 {
                    ui.label_center(Rect::new(x - 20.0, y - 6.0, 40.0, 12.0), &k.to_string(), 9.5, Font::Medium, th.ink);
                    let v = node[k];
                    if v != 0.0 || n <= 12 {
                        small(ui, Rect::new(x + rad + 1.0, y - rad - 10.0, 46.0, 12.0), &fmt(v), th.ink2);
                    }
                }
            }
        }
        Frame::Grid { w, h, v, hi: hh } => {
            let (w, h) = ((*w).max(1), (*h).max(1));
            let cs = (r.w / w as f32).min(r.h / h as f32);
            let ox = r.x + (r.w - cs * w as f32) / 2.0;
            let oy = r.y + (r.h - cs * h as f32) / 2.0;
            let mx = v.iter().copied().filter(|x| x.is_finite()).fold(0.0f64, f64::max).max(1.0);
            let categorical = v.iter().all(|&x| x == x.floor() && (0.0..=4.0).contains(&x));
            for y in 0..h {
                for x in 0..w {
                    let k = y * w + x;
                    let val = v.get(k).copied().unwrap_or(0.0);
                    let c = if categorical {
                        match val as i64 {
                            1 => th.ink2,
                            2 => th.series.with_alpha(0.55),
                            3 => th.warning.with_alpha(0.6),
                            4 => th.good,
                            _ => th.inset,
                        }
                    } else {
                        th.sequential((val / mx) as f32)
                    };
                    ui.canvas.fill_rect(Rect::new(ox + x as f32 * cs, oy + y as f32 * cs, (cs - if cs > 6.0 { 1.0 } else { 0.0 }).max(0.5), (cs - if cs > 6.0 { 1.0 } else { 0.0 }).max(0.5)), c);
                    if hh.contains(&k) {
                        ui.canvas.stroke_round_rect(Rect::new(ox + x as f32 * cs, oy + y as f32 * cs, cs, cs), 2.0, 2.0, hi);
                    }
                }
            }
        }
        Frame::Text { text, pat, at, hi: h, table } => {
            let chars: Vec<char> = text.chars().collect();
            let n = chars.len().max(1);
            let cw = (r.w / n as f32).clamp(6.0, 28.0);
            let ox = r.x;
            let y = r.y + 10.0;
            for (k, ch) in chars.iter().enumerate() {
                let rr = Rect::new(ox + k as f32 * cw, y, cw - 1.0, 24.0);
                if rr.x > r.right() {
                    break;
                }
                ui.canvas.fill_round_rect(rr, 3.0, if h.contains(&k) { hi.with_alpha(0.7) } else { th.inset });
                ui.label_center(rr, &ch.to_string(), if cw >= 14.0 { 13.0 } else { 9.0 }, Font::Mono, th.ink);
            }
            for (k, ch) in pat.chars().enumerate() {
                let rr = Rect::new(ox + (*at + k) as f32 * cw, y + 30.0, cw - 1.0, 24.0);
                if rr.x > r.right() {
                    break;
                }
                ui.canvas.fill_round_rect(rr, 3.0, th.series.with_alpha(0.35));
                ui.label_center(rr, &ch.to_string(), if cw >= 14.0 { 13.0 } else { 9.0 }, Font::Mono, th.ink);
            }
            if !table.is_empty() {
                let ty = y + if pat.is_empty() { 34.0 } else { 64.0 };
                let tw = (r.w / table.len().max(1) as f32).clamp(6.0, 28.0).min(cw.max(14.0));
                for (k, v) in table.iter().enumerate() {
                    let rr = Rect::new(ox + k as f32 * tw, ty, tw - 1.0, 18.0);
                    if rr.x > r.right() {
                        break;
                    }
                    ui.canvas.fill_round_rect(rr, 2.0, th.wash);
                    ui.label_center(rr, &v.to_string(), 9.5, Font::Mono, th.ink2);
                }
            }
        }
        Frame::Matrix { m, hi: h } => {
            let (rows, cols) = (m.r.max(1), m.c.max(1));
            let cs = (r.w / cols as f32).min(r.h / rows as f32);
            let ox = r.x + (r.w - cs * cols as f32) / 2.0;
            let oy = r.y;
            let mx = m.v.iter().copied().filter(|x| x.is_finite()).fold(0.0f64, |a, b| a.max(b.abs())).max(1e-12);
            for a in 0..m.r {
                for b in 0..m.c {
                    let v = m.v[a * m.c + b];
                    let rr = Rect::new(ox + b as f32 * cs, oy + a as f32 * cs, cs - 1.0, cs - 1.0);
                    ui.canvas.fill_rect(rr, th.diverging((v / mx) as f32));
                    if h.contains(&(a, b)) {
                        ui.canvas.stroke_round_rect(rr, 2.0, 2.0, hi);
                    }
                    if cs >= 24.0 {
                        ui.label_center(rr, &fmt(v), 9.0, Font::Mono, th.ink);
                    }
                }
            }
        }
        Frame::Points { pts, path, segs, hi: h, label } => {
            if pts.is_empty() {
                ui.canvas.pop_clip();
                return;
            }
            let fin: Vec<&[f64; 2]> = pts.iter().filter(|p| p[0].is_finite() && p[1].is_finite()).collect();
            let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for p in &fin {
                x0 = x0.min(p[0]);
                x1 = x1.max(p[0]);
                y0 = y0.min(p[1]);
                y1 = y1.max(p[1]);
            }
            let (sx, sy) = ((x1 - x0).max(1e-9), (y1 - y0).max(1e-9));
            let at = |p: &[f64; 2]| (r.x + 10.0 + ((p[0] - x0) / sx) as f32 * (r.w - 20.0), r.bottom() - 10.0 - ((p[1] - y0) / sy) as f32 * (r.h - 20.0));
            for &(a, b) in segs {
                if a < pts.len() && b < pts.len() {
                    let (p, q) = (at(&pts[a]), at(&pts[b]));
                    ui.canvas.line(p.0, p.1, q.0, q.1, 1.6, th.series_strong.with_alpha(0.8));
                }
            }
            if path.len() >= 2 {
                let pl: Vec<(f32, f32)> = path.iter().filter(|&&k| k < pts.len()).map(|&k| at(&pts[k])).collect();
                ui.canvas.polyline(&pl, 2.2, th.series_strong);
                if path.len() >= 3 && path.first() != path.last() {
                    let (a, b) = (pl[pl.len() - 1], pl[0]);
                    ui.canvas.line(a.0, a.1, b.0, b.1, 1.2, th.series_strong.with_alpha(0.5));
                }
            }
            for (k, p) in pts.iter().enumerate() {
                if !p[0].is_finite() || !p[1].is_finite() {
                    continue;
                }
                let (x, y) = at(p);
                let c = match label.get(k) {
                    Some(&l) if l >= 0.0 => th.palette[(l as usize) % th.palette.len()],
                    Some(_) => th.muted,
                    None => th.ink2,
                };
                let big = h.contains(&k);
                ui.canvas.fill_circle(x, y, if big { 5.5 } else { 3.2 }, if big { hi } else { c });
            }
        }
        Frame::Tree { nodes, hi: h } => {
            let (pos, maxd) = layout_tree(nodes);
            let rowh = ((r.h - 20.0) / (maxd + 1) as f32).min(60.0);
            let at = |k: usize| (r.x + 16.0 + pos[k].0 * (r.w - 32.0), r.y + 14.0 + pos[k].1 as f32 * rowh);
            for (k, (_, p)) in nodes.iter().enumerate() {
                if let Some(p) = p {
                    if *p < nodes.len() {
                        let (a, b) = (at(k), at(*p));
                        ui.canvas.line(a.0, a.1, b.0, b.1, 1.2, th.grid);
                    }
                }
            }
            let small_tree = nodes.len() <= 64;
            for (k, (l, _)) in nodes.iter().enumerate() {
                let (x, y) = at(k);
                let c = if h.contains(&k) { hi } else { th.surface };
                if small_tree {
                    let w = (ui.text_width(l, 10.0, Font::Mono) + 10.0).clamp(18.0, 120.0);
                    let rr = Rect::new(x - w / 2.0, y - 9.0, w, 18.0);
                    ui.canvas.fill_round_rect(rr, 5.0, c);
                    ui.canvas.stroke_round_rect(rr, 5.0, 1.0, th.ink2);
                    ui.label_center(rr, l, 10.0, Font::Mono, th.ink);
                } else {
                    ui.canvas.fill_circle(x, y, 3.0, if h.contains(&k) { hi } else { th.series });
                }
            }
        }
        Frame::Bits { bytes, hi: h } => {
            let per = if bytes.len() <= 64 { 16 } else { 32 };
            let cw = (r.w / per as f32).min(30.0);
            for (k, b) in bytes.iter().enumerate() {
                let (x, y) = (r.x + (k % per) as f32 * cw, r.y + (k / per) as f32 * 22.0);
                if y > r.bottom() - 20.0 {
                    break;
                }
                let rr = Rect::new(x, y, cw - 2.0, 20.0);
                let printable = b.is_ascii_graphic();
                ui.canvas.fill_round_rect(rr, 3.0, if h.contains(&k) { hi.with_alpha(0.7) } else { th.sequential(*b as f32 / 255.0).with_alpha(0.55) });
                let s = if *b <= 1 && bytes.iter().all(|x| *x <= 1) { b.to_string() } else if printable && bytes.iter().all(|x| x.is_ascii_graphic() || *x == b' ') { (*b as char).to_string() } else { format!("{b:02x}") };
                ui.label_center(rr, &s, 10.0, Font::Mono, th.ink);
            }
        }
        Frame::Table { rows, hi: h } => {
            let rh = 20.0;
            let kw = rows.iter().map(|(k, _)| k.chars().count()).max().unwrap_or(4) as f32 * 7.0 + 14.0;
            for (k, (a, b)) in rows.iter().enumerate() {
                let y = r.y + k as f32 * rh;
                if y > r.bottom() - rh {
                    break;
                }
                if h.contains(&k) {
                    ui.canvas.fill_rect(Rect::new(r.x, y, r.w, rh), th.selection);
                }
                ui.label(Rect::new(r.x + 4.0, y + 2.0, kw.min(r.w * 0.45), 16.0), a, 11.0, Font::Medium, th.ink2);
                ui.label(Rect::new(r.x + kw.min(r.w * 0.45) + 8.0, y + 2.0, r.w - kw - 12.0, 16.0), b, 11.0, Font::Mono, th.ink);
            }
        }
        Frame::Series { xy, marks } => {
            let all: Vec<&[f64; 2]> = xy.iter().chain(marks.iter()).filter(|p| p[0].is_finite() && p[1].is_finite()).collect();
            if !all.is_empty() {
                let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
                for p in &all {
                    x0 = x0.min(p[0]);
                    x1 = x1.max(p[0]);
                    y0 = y0.min(p[1]);
                    y1 = y1.max(p[1]);
                }
                let (sx, sy) = ((x1 - x0).max(1e-12), (y1 - y0).max(1e-12));
                let at = |p: &[f64; 2]| (r.x + 30.0 + ((p[0] - x0) / sx) as f32 * (r.w - 40.0), r.bottom() - 18.0 - ((p[1] - y0) / sy) as f32 * (r.h - 28.0));
                ui.canvas.line(r.x + 30.0, r.bottom() - 18.0, r.right() - 10.0, r.bottom() - 18.0, 1.0, th.axis);
                ui.canvas.line(r.x + 30.0, r.y + 10.0, r.x + 30.0, r.bottom() - 18.0, 1.0, th.axis);
                if y0 < 0.0 && y1 > 0.0 {
                    let z = at(&[x0, 0.0]).1;
                    ui.canvas.line(r.x + 30.0, z, r.right() - 10.0, z, 1.0, th.grid);
                }
                small(ui, Rect::new(r.x, r.y + 4.0, 30.0, 12.0), &fmt(y1), th.muted);
                small(ui, Rect::new(r.x, r.bottom() - 30.0, 30.0, 12.0), &fmt(y0), th.muted);
                small(ui, Rect::new(r.x + 30.0, r.bottom() - 14.0, 60.0, 12.0), &fmt(x0), th.muted);
                small(ui, Rect::new(r.right() - 60.0, r.bottom() - 14.0, 50.0, 12.0), &fmt(x1), th.muted);
                let pl: Vec<(f32, f32)> = xy.iter().filter(|p| p[0].is_finite() && p[1].is_finite()).map(at).collect();
                ui.canvas.polyline(&pl, 1.8, th.series);
                for p in marks.iter().filter(|p| p[0].is_finite() && p[1].is_finite()) {
                    let (x, y) = at(p);
                    ui.canvas.fill_circle(x, y, 3.5, hi);
                }
            }
        }
    }
    ui.canvas.pop_clip();
}

/// The complexity chart: measured operations at each size against c·f(n).
pub fn complexity_chart(ui: &mut Ui, r: Rect, pts: &[(usize, u64)], fitted: &dyn Fn(f64) -> Option<f64>, th: &Theme, legend: (&str, &str)) {
    ui.canvas.fill_round_rect(r, 6.0, th.inset);
    if pts.len() < 2 {
        return;
    }
    let xmax = pts.iter().map(|p| p.0).max().unwrap_or(1) as f64;
    let ymax = pts.iter().map(|p| p.1 as f64).chain(pts.iter().filter_map(|p| fitted(p.0 as f64))).fold(1.0, f64::max);
    let plot = Rect::new(r.x + 44.0, r.y + 38.0, r.w - 56.0, (r.h - 60.0).max(40.0));
    let at = |x: f64, y: f64| (plot.x + (x / xmax) as f32 * plot.w, plot.bottom() - (y / ymax) as f32 * plot.h);
    ui.canvas.line(plot.x, plot.bottom(), plot.right(), plot.bottom(), 1.0, th.axis);
    ui.canvas.line(plot.x, plot.y, plot.x, plot.bottom(), 1.0, th.axis);
    for k in 1..=3 {
        let y = plot.bottom() - plot.h * k as f32 / 3.0;
        ui.canvas.line(plot.x, y, plot.right(), y, 1.0, th.grid);
        small(ui, Rect::new(r.x + 2.0, y - 6.0, 40.0, 12.0), &fmt(ymax * k as f64 / 3.0), th.muted);
    }
    small(ui, Rect::new(plot.x, plot.bottom() + 4.0, 40.0, 12.0), "0", th.muted);
    small(ui, Rect::new(plot.right() - 40.0, plot.bottom() + 4.0, 40.0, 12.0), &format!("n={}", xmax as usize), th.muted);
    let curve: Vec<(f32, f32)> = (0..=60).filter_map(|j| {
        let x = xmax * j as f64 / 60.0;
        fitted(x.max(1.0)).map(|y| at(x, y.min(ymax * 1.2)))
    }).collect();
    ui.canvas.polyline(&curve, 2.0, th.warning);
    let meas: Vec<(f32, f32)> = pts.iter().map(|p| at(p.0 as f64, p.1 as f64)).collect();
    ui.canvas.polyline(&meas, 1.5, th.series.with_alpha(0.6));
    for &(x, y) in &meas {
        ui.canvas.fill_circle(x, y, 3.5, th.series_strong);
    }
    let m0 = ui.at(r, 10.0, 14.0, r.y + 4.0, 14.0);
    ui.canvas.fill_circle(m0.x + m0.w * 0.5, m0.y + 7.0, 3.5, th.series_strong);
    ui.label(ui.at(r, 28.0, (r.w - 36.0).max(40.0), r.y + 4.0, 14.0), legend.0, 10.5, Font::Regular, th.ink2);
    let m1 = ui.at(r, 10.0, 14.0, r.y + 20.0, 14.0);
    ui.canvas.line(m1.x, m1.y + 7.0, m1.right(), m1.y + 7.0, 2.0, th.warning);
    ui.label(ui.at(r, 28.0, (r.w - 36.0).max(40.0), r.y + 20.0, 14.0), legend.1, 10.5, Font::Regular, th.ink2);
}

fn rgb(c: Color) -> [u8; 3] {
    super::f3d::rgb(c)
}

/// The 3-D room for a frame: the data structure as a space to walk inside (metres, y up).
pub fn scene(title: &str, kind: Kind, f: &Frame, input: &Input, th: &Theme) -> Scene {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let (c_base, c_hi, c_sel, c_floor) = (rgb(th.series), rgb(th.warning), rgb(th.good), rgb(th.inset));
    // A floor under every room.
    nodes.push(Node::cube("floor", "panel", [0.0, -0.02, -3.0], [4.0, 0.02, 4.0], c_floor).alpha(0.6).label(title));
    match f {
        Frame::Array { v, hi, sel, .. } => {
            let n = v.len().max(1);
            let mx = v.iter().filter(|x| x.is_finite()).fold(1e-9f64, |a, b| a.max(b.abs()));
            let w = (6.0 / n as f32).min(0.4);
            for (k, &x) in v.iter().enumerate() {
                let h = ((x.abs() / mx) as f32 * 2.0).max(0.02);
                let c = if hi.contains(&k) { c_hi } else if sel.contains(&k) { c_sel } else { c_base };
                nodes.push(Node::cube(format!("a{k}"), "unit", [-3.0 + (k as f32 + 0.5) * 6.0 / n as f32, h / 2.0, -2.5], [w * 0.4, h / 2.0, 0.15], c).label(fmt(x)).info(format!("a[{k}] = {}", fmt(x))));
            }
        }
        Frame::Graph { node, hi, edges: he, done } => {
            let n = node.len();
            let use_edges = input.graph.n == n;
            let pos = layout_graph(n, if use_edges { &input.graph.edges } else { &[] });
            for k in 0..n {
                let c = if hi.contains(&k) { c_hi } else if done.contains(&k) { c_sel } else { c_base };
                nodes.push(Node::sphere(format!("v{k}"), "unit", [(pos[k].0 - 0.5) * 6.0, 0.4 + (node[k].is_finite() as u8 as f32) * 0.1, -3.0 + (pos[k].1 - 0.5) * 6.0], 0.12, c).label(k.to_string()).info(format!("node {k}: {}", fmt(node[k]))));
            }
            if use_edges {
                for (k, &(u, v, w)) in input.graph.edges.iter().enumerate() {
                    if u < n && v < n {
                        edges.push(Edge::new(format!("e{k}"), format!("v{u}"), format!("v{v}"), if he.contains(&k) { 1.0 } else { 0.25 }, if he.contains(&k) { c_hi } else { rgb(th.grid) }).arc(if input.graph.directed { 0.15 } else { 0.0 }));
                        let _ = w;
                    }
                }
            }
        }
        Frame::Grid { w, h, v, hi } => {
            // Walls rise as blocks: a maze or a grid to walk through.
            let (w, h) = ((*w).max(1), (*h).max(1));
            let cs = (8.0 / w.max(h) as f32).min(0.5);
            let mx = v.iter().copied().fold(1.0f64, f64::max);
            let categorical = v.iter().all(|&x| x == x.floor() && (0.0..=4.0).contains(&x));
            for y in 0..h.min(64) {
                for x in 0..w.min(64) {
                    let k = y * w + x;
                    let val = v.get(k).copied().unwrap_or(0.0);
                    if val == 0.0 && !hi.contains(&k) {
                        continue;
                    }
                    let (height, c) = if categorical {
                        match val as i64 {
                            1 => (1.2, rgb(th.ink2)),
                            2 => (0.04, c_base),
                            3 => (0.08, c_hi),
                            4 => (0.12, c_sel),
                            _ => (0.02, c_floor),
                        }
                    } else {
                        ((val / mx) as f32 * 1.5 + 0.02, rgb(th.sequential((val / mx) as f32)))
                    };
                    let c = if hi.contains(&k) { c_hi } else { c };
                    nodes.push(Node::cube(format!("g{k}"), "unit", [(x as f32 - w as f32 / 2.0) * cs, height / 2.0, -3.0 + (y as f32 - h as f32 / 2.0) * cs], [cs * 0.48, height / 2.0, cs * 0.48], c));
                }
            }
        }
        Frame::Text { text, pat, at, hi, .. } => {
            for (k, ch) in text.chars().take(80).enumerate() {
                let c = if hi.contains(&k) { c_hi } else { c_base };
                nodes.push(Node::cube(format!("t{k}"), "unit", [-3.5 + k as f32 * 0.3, 0.15, -2.5], [0.13, 0.15, 0.13], c).label(ch.to_string()));
            }
            for (k, ch) in pat.chars().take(80).enumerate() {
                nodes.push(Node::cube(format!("p{k}"), "unit", [-3.5 + (*at + k) as f32 * 0.3, 0.6, -2.5], [0.13, 0.15, 0.13], c_sel).label(ch.to_string()));
            }
        }
        Frame::Matrix { m, .. } => {
            let vals: Vec<f32> = m.v.iter().map(|&x| if x.is_finite() { x as f32 } else { 0.0 }).collect();
            nodes.push(Node::panel("matrix", [0.0, 1.4, -4.0], 3.0, 2.4).heat(m.r, m.c, &vals).label(title));
            let mx = vals.iter().fold(1e-9f32, |a, b| a.max(b.abs()));
            for a in 0..m.r.min(24) {
                for b in 0..m.c.min(24) {
                    let v = vals[a * m.c + b];
                    let h = (v.abs() / mx * 1.0).max(0.01);
                    nodes.push(Node::cube(format!("m{a}_{b}"), "unit", [-2.0 + b as f32 * 4.0 / m.c.max(1) as f32, h / 2.0, -2.0 + a as f32 * 2.0 / m.r.max(1) as f32], [0.06, h / 2.0, 0.04], rgb(th.diverging(v / mx))));
                }
            }
        }
        Frame::Points { pts, path, segs, hi, label } => {
            let fin: Vec<&[f64; 2]> = pts.iter().filter(|p| p[0].is_finite() && p[1].is_finite()).collect();
            let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for p in &fin {
                x0 = x0.min(p[0]);
                x1 = x1.max(p[0]);
                y0 = y0.min(p[1]);
                y1 = y1.max(p[1]);
            }
            let at = |p: &[f64; 2]| [((p[0] - x0) / (x1 - x0).max(1e-9) - 0.5) as f32 * 6.0, 0.1, -3.0 + ((p[1] - y0) / (y1 - y0).max(1e-9) - 0.5) as f32 * 6.0];
            for (k, p) in pts.iter().enumerate().take(600) {
                if !p[0].is_finite() || !p[1].is_finite() {
                    continue;
                }
                let c = if hi.contains(&k) { c_hi } else { label.get(k).map(|&l| rgb(th.palette[(l.max(0.0) as usize) % th.palette.len()])).unwrap_or(c_base) };
                nodes.push(Node::sphere(format!("q{k}"), "unit", at(p), if hi.contains(&k) { 0.09 } else { 0.05 }, c));
            }
            for w in path.windows(2) {
                if w[0] < pts.len().min(600) && w[1] < pts.len().min(600) {
                    edges.push(Edge::new(format!("path{}_{}", w[0], w[1]), format!("q{}", w[0]), format!("q{}", w[1]), 0.9, c_sel));
                }
            }
            for &(a, b) in segs.iter().take(600) {
                if a < pts.len().min(600) && b < pts.len().min(600) {
                    edges.push(Edge::new(format!("s{a}_{b}"), format!("q{a}"), format!("q{b}"), 0.6, c_hi));
                }
            }
        }
        Frame::Tree { nodes: tn, hi } => {
            let (pos, maxd) = layout_tree(tn);
            for (k, (l, _)) in tn.iter().enumerate().take(400) {
                let c = if hi.contains(&k) { c_hi } else { c_base };
                nodes.push(Node::sphere(format!("n{k}"), "unit", [(pos[k].0 - 0.5) * 7.0, 2.6 - pos[k].1 as f32 * (2.4 / (maxd + 1) as f32), -3.0], 0.1, c).label(l.clone()));
            }
            for (k, (_, p)) in tn.iter().enumerate().take(400) {
                if let Some(p) = p {
                    if *p < tn.len().min(400) {
                        edges.push(Edge::new(format!("t{k}"), format!("n{p}"), format!("n{k}"), 0.5, rgb(th.grid)));
                    }
                }
            }
        }
        Frame::Bits { bytes, .. } => {
            let vals: Vec<f32> = bytes.iter().map(|&b| b as f32).collect();
            let cols = 16usize.min(vals.len().max(1));
            let rows = vals.len().div_ceil(cols).max(1);
            let mut padded = vals.clone();
            padded.resize(rows * cols, 0.0);
            nodes.push(Node::panel("bits", [0.0, 1.4, -4.0], 3.2, 2.0).heat(rows, cols, &padded).label(title));
        }
        Frame::Table { rows, .. } => {
            for (k, (a, b)) in rows.iter().take(24).enumerate() {
                nodes.push(Node::panel(format!("row{k}"), [0.0, 2.6 - k as f32 * 0.12, -4.0], 3.0, 0.1).label(format!("{a}: {b}")));
            }
        }
        Frame::Series { xy, marks } => {
            let ys: Vec<f32> = xy.iter().map(|p| p[1] as f32).collect();
            nodes.push(Node::panel("curve", [0.0, 1.4, -4.0], 3.2, 1.8).bars(&ys).label(title));
            for (k, m) in marks.iter().enumerate().take(50) {
                nodes.push(Node::sphere(format!("mark{k}"), "unit", [(k as f32 - marks.len() as f32 / 2.0) * 0.2, 0.3, -2.5], 0.06, c_hi).label(fmt(m[1])));
            }
        }
    }
    if nodes.len() == 1 {
        // Nothing in the structure at this step (an empty input): a sign says so.
        nodes.push(Node::panel("empty", [0.0, 1.2, -4.0], 2.0, 0.4).label(format!("{title}: —")));
    }
    Scene { source: "Algorithms".into(), style: "algorithm".into(), title: title.into(), family: format!("algorithm:{}", kind.name()), nodes, edges, timeline: None }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_analysis::algo::{run, sample, Registry};

    #[test]
    fn every_kind_draws_a_room() {
        let r = Registry::load(None);
        let th = Theme::light();
        let mut kinds = std::collections::HashSet::new();
        for x in r.entries.iter().filter(|x| x.implemented()) {
            let i = sample(x);
            let out = run(x, &i, 3);
            if let Some(s) = out.steps.last() {
                let sc = scene(&x.name, x.kind, &s.frame, &i, &th);
                assert!(sc.nodes.len() > 1, "{}: empty room", x.id);
                // Every edge joins existing nodes.
                for e in &sc.edges {
                    assert!(sc.nodes.iter().any(|n| n.id == e.a) && sc.nodes.iter().any(|n| n.id == e.b), "{}: dangling edge {}", x.id, e.id);
                }
                kinds.insert(s.frame.kind());
            }
        }
        assert_eq!(kinds.len(), Kind::ALL.len(), "every data-structure kind appears: {kinds:?}");
    }

    #[test]
    fn tree_layout_is_bounded() {
        let nodes = vec![("a".to_string(), None), ("b".into(), Some(0)), ("c".into(), Some(0)), ("d".into(), Some(1))];
        let (p, d) = layout_tree(&nodes);
        assert_eq!(d, 2);
        assert!(p.iter().all(|q| (0.0..=1.0).contains(&q.0)));
    }
}
