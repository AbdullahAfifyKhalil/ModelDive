//! The pictures of the Bioinformatics tabs, each drawn as the page's main thing: centred, as big
//! as its room allows, and moving while a step is under way (a table's marked cells light up, a
//! tree grows its branches, a pattern drops onto its text).

use modeldive_analysis::algo;
use modeldive_core::bio::Tree;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{Font, Ui};

fn number(v: f64) -> String {
    if !v.is_finite() {
        return if v > 0.0 { "∞".into() } else { "−∞".into() };
    }
    if v.fract() == 0.0 && v.abs() < 1e6 {
        format!("{}", v as i64)
    } else if v.abs() >= 100.0 {
        format!("{v:.0}")
    } else {
        format!("{v:.1}")
    }
}

/// A table of numbers as a field of cells, centred in `r`.
pub struct Table<'a> {
    pub rows: usize,
    pub cols: usize,
    pub at: &'a dyn Fn(usize, usize) -> f64,
    /// The marked cells, in order (a path is joined with a line).
    pub lit: &'a [(usize, usize)],
    /// How far the step has come, 0 to 1: the marked cells light up with it.
    pub k: f32,
    pub accent: Color,
    /// Only the cells whose row + column lies under this are filled yet.
    pub front: Option<f32>,
    /// Square cells (a table read as a table) or cells that fill the room.
    pub square: bool,
    /// The largest side of a cell.
    pub cell: f32,
}

/// Draw the table; returns the room its cells took.
pub fn table(ui: &mut Ui, r: Rect, tb: &Table) -> Rect {
    let t = ui.theme.clone();
    let (n, c) = (tb.rows.max(1), tb.cols.max(1));
    let (mut cw, mut ch) = ((r.w / c as f32).min(tb.cell), (r.h / n as f32).min(tb.cell));
    if tb.square {
        cw = cw.min(ch);
        ch = cw;
    }
    let grid = Rect::new(r.x + (r.w - cw * c as f32) / 2.0, r.y + (r.h - ch * n as f32) / 2.0, cw * c as f32, ch * n as f32);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..n {
        for j in 0..c {
            let v = (tb.at)(i, j);
            if v.is_finite() {
                (lo, hi) = (lo.min(v), hi.max(v));
            }
        }
    }
    let span = (hi - lo).max(1e-9);
    let gap = if cw.min(ch) > 7.0 { 1.0 } else { 0.0 };
    let round = if cw.min(ch) >= 12.0 { 3.0 } else { 0.0 };
    let words = cw >= 26.0 && ch >= 20.0;
    for i in 0..n {
        for j in 0..c {
            let cell = Rect::new(grid.x + j as f32 * cw, grid.y + i as f32 * ch, cw - gap, ch - gap);
            // The edge of what is filled is soft: the cells on it are half there.
            let there = tb.front.map_or(1.0, |f| (f - (i + j) as f32 + 1.0).clamp(0.0, 1.0));
            let v = (tb.at)(i, j);
            let u = if v.is_finite() { ((v - lo) / span) as f32 } else { 0.0 };
            let fill = t.inset.mix(t.inset.mix(t.series_strong, 0.06 + 0.94 * u), there);
            if round > 0.0 {
                ui.canvas.fill_round_rect(cell, round, fill);
            } else {
                ui.canvas.fill_rect(cell, fill);
            }
            if words && there > 0.5 {
                ui.label_center(cell, &number(v), 9.5, Font::Mono, if u > 0.55 { t.on_accent } else { t.ink2 });
            }
        }
    }
    let mid = |&(i, j): &(usize, usize)| (grid.x + (j as f32 + 0.5) * cw - gap / 2.0, grid.y + (i as f32 + 0.5) * ch - gap / 2.0);
    let inside = |p: &&(usize, usize)| p.0 < n && p.1 < c;
    let lit: Vec<(usize, usize)> = tb.lit.iter().filter(inside).copied().collect();
    let path = lit.len() >= 2 && lit.windows(2).all(|w| w[0].0.abs_diff(w[1].0) <= 1 && w[0].1.abs_diff(w[1].1) <= 1);
    if path {
        // A path is one line through its cells, drawn as far as the step has come.
        let pts: Vec<(f32, f32)> = lit.iter().map(mid).collect();
        ui.canvas.polyline(&pts, (cw.min(ch) * 0.34).clamp(2.0, 5.0), tb.accent);
        let dot = (cw.min(ch) * 0.3).clamp(1.6, 5.0);
        for p in &pts {
            ui.canvas.fill_circle(p.0, p.1, dot, tb.accent);
        }
        if let Some(p) = pts.first() {
            ui.canvas.stroke_circle(p.0, p.1, dot + 3.0 + 5.0 * (1.0 - tb.k), 1.5, tb.accent.with_alpha(0.35 + 0.4 * tb.k));
        }
    } else {
        for p in &lit {
            let cell = Rect::new(grid.x + p.1 as f32 * cw, grid.y + p.0 as f32 * ch, cw - gap, ch - gap);
            let grow = 4.0 * (1.0 - tb.k);
            ui.canvas.stroke_round_rect(Rect::new(cell.x - grow, cell.y - grow, cell.w + 2.0 * grow, cell.h + 2.0 * grow), round + grow, 2.0, tb.accent.with_alpha(0.35 + 0.65 * tb.k));
        }
    }
    grid
}

/// A tree read from its root at the leading side to its leaves; `grow` (0 to 1) is how far from
/// the root the branches have come. Any node without a parent is a root (a forest is drawn too).
pub fn tree(ui: &mut Ui, r: Rect, tr_: &Tree, grow: f32, lit: &[usize], accent: Color) {
    let t = ui.theme.clone();
    let n = tr_.nodes.len();
    if n == 0 {
        return;
    }
    let kids: Vec<Vec<usize>> = (0..n).map(|i| tr_.children(i)).collect();
    let roots: Vec<usize> = (0..n).filter(|&i| tr_.nodes[i].2.is_none_or(|p| p >= n)).collect();
    // How far each node is from its root, and which of the root's branches it hangs on.
    let mut depth = vec![0.0f64; n];
    let mut clade = vec![0usize; n];
    let mut leaves = Vec::new();
    let mut stack: Vec<usize> = roots.iter().rev().copied().collect();
    let mut seen = vec![false; n];
    let mut next = 0;
    while let Some(i) = stack.pop() {
        if std::mem::replace(&mut seen[i], true) {
            continue;
        }
        if let Some(p) = tr_.nodes[i].2.filter(|p| *p < n) {
            depth[i] = depth[p] + tr_.nodes[i].1.max(0.0);
            clade[i] = if tr_.nodes[p].2.is_none() {
                next += 1;
                next
            } else {
                clade[p]
            };
        }
        if kids[i].is_empty() {
            leaves.push(i);
        }
        stack.extend(kids[i].iter().rev());
    }
    let far = depth.iter().cloned().fold(1e-9, f64::max);
    let name_w = leaves.iter().map(|&i| ui.text_width(&tr_.nodes[i].0, 12.5, Font::Medium)).fold(0.0f32, f32::max).min(150.0) + 18.0;
    let row = (r.h / leaves.len().max(1) as f32).min(84.0);
    let top = r.y + (r.h - row * leaves.len() as f32) / 2.0;
    let mut y = vec![top; n];
    for (k, &i) in leaves.iter().enumerate() {
        y[i] = top + row * (k as f32 + 0.5);
    }
    // A parent stands midway between its children (children are found before parents going back).
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| depth[*b].total_cmp(&depth[*a]));
    for &i in &order {
        if !kids[i].is_empty() {
            y[i] = kids[i].iter().map(|&c| y[c]).sum::<f32>() / kids[i].len() as f32;
        }
    }
    let rtl = ui.state.rtl;
    let w = (r.w - name_w - 16.0).max(40.0);
    let place = |d: f64| {
        let f = (d / far) as f32 * w + 8.0;
        if rtl { r.right() - f } else { r.x + f }
    };
    let reach = grow.clamp(0.0, 1.0) as f64 * far;
    let tint = |i: usize| if clade[i] == 0 { t.ink2 } else { t.palette[(clade[i] - 1) % t.palette.len()] };
    let lengths = tr_.nodes.iter().any(|x| x.2.is_some() && (x.1 - 1.0).abs() > 1e-9);
    for i in 0..n {
        let col = tint(i);
        if let Some(p) = tr_.nodes[i].2.filter(|p| *p < n) {
            if depth[p] > reach {
                continue;
            }
            let (xp, xe) = (place(depth[p]), place(depth[i].min(reach)));
            ui.canvas.line(xp, y[p], xp, y[i], 2.0, col.with_alpha(0.55));
            ui.canvas.line(xp, y[i], xe, y[i], 2.4, col);
            if depth[i] > reach {
                // The growing tip.
                ui.canvas.fill_circle(xe, y[i], 3.4, col);
                continue;
            }
            if lengths && (place(depth[i]) - xp).abs() > 40.0 && row >= 22.0 {
                ui.label_center(Rect::new((xp + xe) / 2.0 - 24.0, y[i] - 16.0, 48.0, 13.0), &crate::lang::digits(&format!("{:.2}", tr_.nodes[i].1)), 10.0, Font::Regular, t.muted);
            }
        }
        if depth[i] > reach {
            continue;
        }
        let x = place(depth[i]);
        if lit.contains(&i) {
            ui.canvas.stroke_circle(x, y[i], 8.0, 2.0, accent);
        }
        if kids[i].is_empty() {
            ui.canvas.fill_circle(x, y[i], 4.5, col);
            let lw = ui.text_width(&tr_.nodes[i].0, 12.5, Font::Medium).min(150.0) + 4.0;
            let lr = if rtl { Rect::new(x - 10.0 - lw, y[i] - 9.0, lw, 18.0) } else { Rect::new(x + 10.0, y[i] - 9.0, lw, 18.0) };
            if rtl {
                ui.label_right(lr, &tr_.nodes[i].0, 12.5, Font::Medium, t.ink);
            } else {
                ui.label(lr, &tr_.nodes[i].0, 12.5, Font::Medium, t.ink);
            }
        } else {
            ui.canvas.fill_circle(x, y[i], 3.4, t.surface);
            ui.canvas.stroke_circle(x, y[i], 3.4, 1.6, col);
            // A cluster that has a name of its own (a join under way) says it.
            let name = &tr_.nodes[i].0;
            if !name.is_empty() && name.chars().count() <= 14 && row >= 26.0 {
                let lw = ui.text_width(name, 10.0, Font::Regular) + 4.0;
                ui.label(Rect::new(x - lw / 2.0, y[i] + 6.0, lw, 13.0), name, 10.0, Font::Regular, t.muted);
            }
        }
    }
}

/// Letters as coloured cells in one row; the ones `lit` says are ringed.
#[allow(clippy::too_many_arguments)]
fn letters(ui: &mut Ui, x: f32, y: f32, cw: f32, chars: &[char], from: usize, lit: &dyn Fn(usize) -> bool, accent: Color, alpha: f32) {
    let dark = ui.theme.dark;
    for (k, ch) in chars.iter().enumerate() {
        let cell = Rect::new(x + k as f32 * cw, y, cw - 3.0, 26.0);
        let bc = super::bio_base_color(*ch, dark);
        ui.canvas.fill_round_rect(cell, 5.0, bc.with_alpha(alpha * if dark { 0.26 } else { 0.14 }));
        if cw >= 13.0 {
            ui.label_center(cell, &ch.to_string(), if cw >= 18.0 { 13.5 } else { 11.0 }, Font::Bold, bc.with_alpha(alpha));
        }
        if lit(from + k) {
            ui.canvas.stroke_round_rect(cell, 5.0, 2.0, accent.with_alpha(alpha));
        }
    }
}

/// One traced frame of an algorithm as the page's picture. `k` (0 to 1) is how far the step
/// has come; what the step touches moves with it.
pub fn frame(ui: &mut Ui, r: Rect, f: &algo::Frame, input: &algo::Input, k: f32, accent: Color) {
    let t = ui.theme.clone();
    let ease = 1.0 - (1.0 - k) * (1.0 - k);
    match f {
        algo::Frame::Matrix { m, hi } => {
            let at = |i: usize, j: usize| m.v.get(i * m.c + j).copied().unwrap_or(0.0).max(-50.0);
            table(ui, r, &Table { rows: m.r, cols: m.c, at: &at, lit: hi, k: ease, accent, front: None, square: true, cell: 46.0 });
        }
        algo::Frame::Tree { nodes, hi } => {
            let tree_ = Tree { nodes: nodes.iter().map(|(l, p)| (l.clone(), 1.0, *p)).collect() };
            let room = Rect::new(r.x + (r.w - r.w.min(860.0)) / 2.0, r.y, r.w.min(860.0), r.h);
            tree(ui, room, &tree_, 1.0, hi, accent);
        }
        algo::Frame::Text { text, pat, at, hi, .. } => {
            let chars: Vec<char> = text.chars().collect();
            let pc: Vec<char> = pat.chars().collect();
            let cw = (r.w / chars.len().max(1) as f32).clamp(15.0, 30.0);
            let room = ((r.w / cw).floor() as usize).max(1);
            // The window follows the place the step looks at.
            let from = if chars.len() <= room { 0 } else { at.saturating_sub(room / 3).min(chars.len() - room) };
            let shown = &chars[from..(from + room).min(chars.len())];
            let x = r.x + (r.w - shown.len() as f32 * cw) / 2.0;
            let y = r.y + (r.h - if pc.is_empty() { 26.0 } else { 70.0 }) / 2.0;
            letters(ui, x, y, cw, shown, from, &|i| hi.contains(&i), accent, 1.0);
            if !pc.is_empty() && *at + pc.len() > from && *at < from + room {
                // The pattern drops onto the place it is tried at.
                let first = at.saturating_sub(from);
                let skip = from.saturating_sub(*at);
                let take = (room - first).min(pc.len() - skip);
                let px = x + first as f32 * cw;
                let py = y + 44.0 - 14.0 * (1.0 - ease);
                ui.canvas.fill_round_rect(Rect::new(px - 4.0, py - 4.0, take as f32 * cw + 5.0, 34.0), 8.0, accent.with_alpha(0.12 * ease));
                ui.canvas.stroke_round_rect(Rect::new(px - 4.0, py - 4.0, take as f32 * cw + 5.0, 34.0), 8.0, 1.2, accent.with_alpha(0.6 * ease));
                letters(ui, px, py, cw, &pc[skip..skip + take], 0, &|_| false, accent, 0.35 + 0.65 * ease);
            }
        }
        algo::Frame::Table { rows, hi } => {
            let rh = 30.0;
            let w = r.w.min(640.0);
            let fit = ((r.h / rh).floor() as usize).max(1);
            // When not all fit, the ones the step touches are the ones shown.
            let from = if rows.len() <= fit { 0 } else { hi.first().copied().unwrap_or(0).saturating_sub(fit / 2).min(rows.len() - fit) };
            let shown = rows.len().min(fit);
            let x = r.x + (r.w - w) / 2.0;
            let y0 = r.y + (r.h - shown as f32 * rh) / 2.0;
            let kw = rows.iter().map(|(a, _)| ui.text_width(a, 12.0, Font::Medium)).fold(0.0f32, f32::max).min(w * 0.42) + 16.0;
            for (n, (a, b)) in rows.iter().enumerate().skip(from).take(shown) {
                let line = Rect::new(x, y0 + (n - from) as f32 * rh, w, rh - 4.0);
                let on = hi.contains(&n);
                ui.canvas.fill_round_rect(line, 7.0, if on { t.surface.mix(accent, 0.10 + 0.12 * ease) } else { t.inset.with_alpha(0.55) });
                if on {
                    ui.canvas.stroke_round_rect(line, 7.0, 1.4, accent.with_alpha(0.4 + 0.5 * ease));
                }
                ui.label(ui.at(line, 10.0, kw - 10.0, line.y, line.h), a, 12.0, Font::Medium, t.ink2);
                ui.label(ui.at(line, kw + 6.0, (w - kw - 14.0).max(20.0), line.y, line.h), b, 12.5, Font::Mono, t.ink);
            }
        }
        algo::Frame::Array { v, hi, sel, .. } if v.len() > 1 => {
            // A line over its ground instead of a bar for every value.
            let room = Rect::new(r.x + (r.w - r.w.min(900.0)) / 2.0, r.y + (r.h - r.h.min(320.0)) / 2.0, r.w.min(900.0), r.h.min(320.0));
            let (lo, top) = v.iter().filter(|x| x.is_finite()).fold((0.0f64, 1e-9f64), |a, &x| (a.0.min(x), a.1.max(x)));
            let span = (top - lo).max(1e-9);
            let at = |i: usize| {
                let x = v[i];
                (room.x + 6.0 + (room.w - 12.0) * i as f32 / (v.len() - 1) as f32, room.bottom() - 10.0 - (((if x.is_finite() { x } else { top }) - lo) / span) as f32 * (room.h - 30.0))
            };
            let pts: Vec<(f32, f32)> = (0..v.len()).map(at).collect();
            ui.canvas.line(room.x, room.bottom() - 10.0, room.right(), room.bottom() - 10.0, 1.0, t.border);
            ui.canvas.fill_under(&pts, room.bottom() - 10.0, t.series.with_alpha(0.14));
            ui.canvas.polyline(&pts, 2.0, t.series);
            if v.len() <= 40 {
                for p in &pts {
                    ui.canvas.fill_circle(p.0, p.1, 2.6, t.series);
                }
            }
            for (set, col) in [(sel, t.good), (hi, accent)] {
                for &i in set.iter().filter(|i| **i < v.len()) {
                    let p = pts[i];
                    ui.canvas.line(p.0, p.1, p.0, room.bottom() - 10.0, 1.2, col.with_alpha(0.5));
                    ui.canvas.fill_circle(p.0, p.1, 3.5 + 2.5 * ease, col);
                    if set.len() <= 6 {
                        let l = crate::lang::digits(&number(v[i]));
                        let lw = ui.text_width(&l, 10.5, Font::Mono) + 4.0;
                        ui.label_center(Rect::new(p.0 - lw / 2.0, p.1 - 20.0, lw, 13.0), &l, 10.5, Font::Mono, t.ink);
                    }
                }
            }
        }
        algo::Frame::Graph { node, hi, done, .. } if input.graph.n != node.len() && !node.is_empty() => {
            // Nodes whose links are not given stand in a ring, in their order.
            let n = node.len();
            let (cx, cy) = (r.x + r.w / 2.0, r.y + r.h / 2.0);
            let (rx, ry) = ((r.w / 2.0 - 24.0).min(r.h * 1.7).max(20.0), (r.h / 2.0 - 18.0).max(20.0));
            let rad = (std::f32::consts::PI * (rx + ry) / n as f32 * 0.36).clamp(2.5, 12.0);
            let groups = node.iter().all(|v| v.fract() == 0.0 && (0.0..24.0).contains(v)) && node.iter().any(|v| *v > 0.0);
            let at = |i: usize| {
                let a = i as f32 / n as f32 * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
                (cx + a.cos() * rx, cy + a.sin() * ry)
            };
            let ring: Vec<(f32, f32)> = (0..=n).map(|i| at(i % n)).collect();
            ui.canvas.polyline(&ring, 1.0, t.border);
            for (i, v) in node.iter().enumerate() {
                let (x, y) = at(i);
                let col = if groups { t.palette[*v as usize % t.palette.len()] } else if done.contains(&i) { t.good } else { t.series };
                if hi.contains(&i) {
                    // A few marked nodes stand out; when the step marks them all, they only take its colour.
                    let few = hi.len() <= 6;
                    ui.canvas.fill_circle(x, y, rad + if few { 1.5 + 2.0 * ease } else { 0.0 }, accent);
                    if few {
                        ui.canvas.stroke_circle(x, y, rad + 5.0 + 5.0 * (1.0 - ease), 1.5, accent.with_alpha(0.3 + 0.4 * ease));
                    }
                } else {
                    ui.canvas.fill_circle(x, y, rad, col.with_alpha(if done.contains(&i) || groups { 0.95 } else { 0.55 }));
                }
            }
        }
        _ => {
            // Graphs, grids, points and curves have their picture already.
            let room = Rect::new(r.x + (r.w - r.w.min(940.0)) / 2.0, r.y + (r.h - r.h.min(460.0)) / 2.0, r.w.min(940.0), r.h.min(460.0));
            super::super::algo_draw::draw_frame(ui, room, f, input, &t);
        }
    }
}

/// A row of numbers as an area under a line: a quality profile, a histogram, a depth.
pub fn area(ui: &mut Ui, r: Rect, v: &[f64], title: &str, color: Color) {
    let t = ui.theme.clone();
    crate::components::stagecraft::ground(ui, r);
    ui.label(Rect::new(r.x + 12.0, r.y + 8.0, r.w - 24.0, 18.0), title, 12.0, Font::Bold, t.ink);
    let plot = r.pad(12.0, if title.is_empty() { 10.0 } else { 32.0 }, 12.0, 10.0);
    if v.is_empty() || plot.h < 8.0 {
        return;
    }
    let top = v.iter().cloned().filter(|x| x.is_finite()).fold(1e-9, f64::max);
    // No more points than the room can show: a long row is read as the mean of each stretch.
    let bins = (plot.w as usize).max(2);
    let binned: Vec<f64>;
    let v = if v.len() > bins {
        binned = (0..bins).map(|k| { let (a, b) = (k * v.len() / bins, ((k + 1) * v.len() / bins).max(k * v.len() / bins + 1)); v[a..b].iter().filter(|x| x.is_finite()).sum::<f64>() / (b - a) as f64 }).collect();
        &binned[..]
    } else {
        v
    };
    let step = plot.w / v.len().max(1) as f32;
    let pts: Vec<(f32, f32)> = v.iter().enumerate().map(|(i, &x)| (plot.x + (i as f32 + 0.5) * step, plot.bottom() - ((if x.is_finite() { x } else { 0.0 }) / top) as f32 * (plot.h - 4.0))).collect();
    ui.canvas.line(plot.x, plot.bottom(), plot.right(), plot.bottom(), 1.0, t.border);
    if pts.len() == 1 {
        ui.canvas.fill_circle(pts[0].0, pts[0].1, 3.0, color);
        return;
    }
    ui.canvas.fill_under(&pts, plot.bottom(), color.with_alpha(0.18));
    ui.canvas.polyline(&pts, 1.8, color);
}
