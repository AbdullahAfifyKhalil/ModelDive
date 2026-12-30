//! The picture of Design: the network itself, every block a solid shape as tall as its share of
//! the parameters, repeated layers standing one behind another, a signal running through and
//! the shape of what passes written on each link; and the machines it could be trained on.

use modeldive_ui::a11y::Role;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{Cursor, Font, Ui};

use super::build_parts::{clock, folded, link, machine, slab, Machine};
use crate::lang::tr;

/// One block as it is drawn.
pub struct Node {
    pub index: usize,
    pub title: String,
    pub repeat: usize,
    /// The shape of what leaves it.
    pub shape: String,
    pub weights: f64,
    /// Its parameters in words.
    pub words: String,
    pub color: Color,
    pub about: String,
}

/// The least width one block needs with its name under it.
const SLOT: f32 = 118.0;

/// Draw the network in `r`; `input` is the shape that goes in. Returns the block that was clicked.
pub fn network(ui: &mut Ui, wid: u64, r: Rect, nodes: &[Node], input: &str, sel: usize) -> Option<usize> {
    if nodes.is_empty() {
        return None;
    }
    // The ends, where the data comes in and goes out, keep a little room when there is any.
    let end = if r.w > 560.0 { 54.0 } else { 16.0 };
    let per = (((r.w - 2.0 * end) / SLOT).floor() as usize).clamp(1, nodes.len());
    let rows = nodes.len().div_ceil(per);
    // Rows as full as each other: seven blocks stand 4 and 3, never 6 and 1.
    let per = nodes.len().div_ceil(rows);
    let row_h = (r.h / rows as f32).max(150.0);
    let mut hit = None;
    if row_h * rows as f32 > r.h + 1.0 {
        ui.scroll(wid, r, |ui, a| {
            hit = field(ui, Rect::new(a.x, a.y, a.w - 8.0, row_h * rows as f32), nodes, input, sel, (per, row_h, end));
            row_h * rows as f32
        });
    } else {
        hit = field(ui, r, nodes, input, sel, (per, row_h, end));
    }
    hit
}

/// Where a block stands: the front of its first slab, how many slabs, their thickness and gap,
/// and how far they go back.
struct Place {
    slot: Rect,
    front: Rect,
    count: usize,
    thick: f32,
    gap: f32,
    back: f32,
}

impl Place {
    fn width(&self) -> f32 {
        self.count as f32 * self.thick + (self.count - 1) as f32 * self.gap + self.back
    }
    fn mid(&self) -> (f32, f32) {
        (self.front.x + self.width() / 2.0, self.front.y + self.front.h / 2.0 - self.back * 0.25)
    }
}

fn field(ui: &mut Ui, r: Rect, nodes: &[Node], input: &str, sel: usize, (per, row_h, end): (usize, f32, f32)) -> Option<usize> {
    let t = ui.theme.clone();
    let rtl = ui.state.rtl;
    let time = clock(ui);
    let most = nodes.iter().map(|n| n.weights).fold(1.0, f64::max);
    let slot_w = (r.w - 2.0 * end) / per as f32;
    let words_h = 54.0;
    let places: Vec<Place> = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| {
            let (col, row) = (i % per, i / per);
            // A row that is not full stands in the middle.
            let here = if (row + 1) * per > nodes.len() { nodes.len() - row * per } else { per };
            let lead = end + (per - here) as f32 * slot_w / 2.0;
            let slot = ui.at(r, lead + col as f32 * slot_w, slot_w, r.y + row as f32 * row_h, row_h);
            let room = slot.h - words_h - 14.0;
            let share = ((n.weights / most).max(0.0) as f32).sqrt();
            let tall = (room * 0.88).min(250.0);
            let h = 30.0 + (tall - 30.0).max(0.0) * share;
            let count = n.repeat.clamp(1, 9);
            let back = (h * 0.2).clamp(9.0, (slot_w * 0.22).min(38.0));
            let wide = (slot_w * 0.66 - back).max(20.0);
            let (thick, gap) = if count == 1 { (wide.min(34.0), 0.0) } else { let one = (wide / (count as f32 * 1.5)).min(16.0); (one, one * 0.5) };
            let all = count as f32 * thick + (count - 1) as f32 * gap + back;
            let y = slot.y + 8.0 + (room - h) / 2.0 + back * 0.25;
            Place { slot, front: Rect::new(slot.x + (slot.w - all) / 2.0, y, thick, h), count, thick, gap, back }
        })
        .collect();

    // The ground under the chosen block and the one pointed at.
    let mut hit = None;
    for (n, p) in nodes.iter().zip(&places) {
        let b = p.slot.inset(4.0);
        let on = n.index == sel;
        let over = ui.hover(b);
        if on {
            ui.canvas.fill_round_rect(b, 12.0, n.color.with_alpha(if t.dark { 0.16 } else { 0.08 }));
            ui.canvas.stroke_round_rect(b, 12.0, 1.5, n.color.with_alpha(0.75));
        } else if over {
            ui.canvas.fill_round_rect(b, 12.0, t.wash);
        }
        if over {
            ui.set_cursor(Cursor::Hand);
            ui.tooltip(b, format!("{}\n{}", n.title, n.about));
        }
        if ui.clicked(b) | ui.a11y_control(Role::Button, b, &n.title, on) {
            hit = Some(n.index);
        }
    }

    // The links, under the blocks: in from the edge, from block to block, out at the other edge.
    let line = t.muted.with_alpha(0.45);
    let dir = if rtl { -1.0 } else { 1.0 };
    let lead_edge = |y: f32| (if rtl { r.right() - 4.0 } else { r.x + 4.0 }, y);
    let trail_edge = |y: f32| (if rtl { r.x + 4.0 } else { r.right() - 4.0 }, y);
    let first = places[0].mid();
    link(ui.canvas, vec![lead_edge(first.1), first], time, line, nodes[0].color, 2);
    for i in 1..nodes.len() {
        let (a, b) = (places[i - 1].mid(), places[i].mid());
        if places[i].slot.y > places[i - 1].slot.y + 1.0 {
            // On to the next row: out at the end, down between the rows, in again at the start.
            let turn = places[i].slot.y;
            link(ui.canvas, vec![a, trail_edge(a.1), trail_edge(turn), lead_edge(turn), lead_edge(b.1), b], time, line, nodes[i].color, 8);
        } else {
            link(ui.canvas, vec![a, b], time, line, nodes[i].color, 2);
        }
    }
    let last = places[places.len() - 1].mid();
    link(ui.canvas, vec![last, trail_edge(last.1)], time, line, nodes[nodes.len() - 1].color, 2);

    // The blocks. The signal reaches them one after another, slab by slab.
    let lap = nodes.len() as f32 + 1.0;
    let at = (time * 1.1).rem_euclid(lap);
    for (i, (n, p)) in nodes.iter().zip(&places).enumerate() {
        for k in 0..p.count {
            // Seen from the front right, a slab further right stands nearer.
            let order = if rtl { p.count - 1 - k } else { k };
            let here = i as f32 + 0.15 + 0.7 * order as f32 / p.count as f32;
            let d = at - here;
            let lit = (-d * d * 14.0).exp();
            let x = p.front.x + k as f32 * (p.thick + p.gap);
            slab(ui.canvas, Rect::new(x, p.front.y, p.thick, p.front.h), p.back, n.color, t.surface, 0.5 + 0.42 * lit);
        }
        // Its name, and how many parameters it holds.
        let w = p.slot.w - 14.0;
        let y = p.slot.bottom() - words_h;
        let title = if n.repeat > 1 { format!("{} ×{}", n.title, crate::lang::digits(&n.repeat.to_string())) } else { n.title.clone() };
        let used = folded(ui, Rect::new(p.slot.x + 7.0, y, w, 32.0), &title, 12.0, if n.index == sel { Font::Bold } else { Font::Medium }, t.ink, 2);
        ui.label_center(Rect::new(p.slot.x + 7.0, y + used + 1.0, w, 14.0), &n.words, 11.0, Font::Mono, t.ink2);
    }

    // What passes along each link, where there is room to write it.
    for i in 0..nodes.len() {
        let same_row = i + 1 < nodes.len() && places[i + 1].slot.y < places[i].slot.y + 1.0;
        let near = |p: &Place, out: bool| if out == !rtl { p.front.x + p.width() } else { p.front.x };
        let from = near(&places[i], true);
        let to = if same_row { near(&places[i + 1], false) } else { trail_edge(0.0).0 };
        shape_on(ui, from, to, last_or(&places, i), &nodes[i].shape, dir);
    }
    let to = if rtl { places[0].front.x + places[0].width() } else { places[0].front.x };
    shape_on(ui, lead_edge(0.0).0, to, first.1, input, dir);
    hit
}

fn last_or(places: &[Place], i: usize) -> f32 {
    let a = places[i].mid().1;
    match places.get(i + 1) {
        Some(b) if b.slot.y < places[i].slot.y + 1.0 => (a + b.mid().1) / 2.0,
        _ => a,
    }
}

/// A shape over the link between two places, or on hover when it is too long for it.
fn shape_on(ui: &mut Ui, from: f32, to: f32, y: f32, shape: &str, dir: f32) {
    let t = ui.theme.clone();
    let (a, b) = if dir > 0.0 { (from, to) } else { (to, from) };
    let room = b - a;
    if room < 10.0 {
        return;
    }
    let w = ui.text_width(shape, 10.5, Font::Mono) + 10.0;
    let mid = (a + b) / 2.0;
    if w <= room + 6.0 {
        let c = Rect::new(mid - w / 2.0, y - 26.0, w, 17.0);
        ui.canvas.fill_round_rect(c, 5.0, t.surface.with_alpha(0.9));
        ui.label_center(c, shape, 10.5, Font::Mono, t.ink2);
    } else {
        ui.tooltip(Rect::new(a, y - 12.0, room, 24.0), shape.to_string());
    }
}

/// One machine it could be trained on: its name, how long training takes, whether it fits.
pub struct Device {
    pub name: String,
    pub seconds: f64,
    pub words: String,
    pub fits: bool,
}

/// How high the machines stand in a width, for one gap between them.
pub fn machines_height(w: f32, n: usize) -> f32 {
    let rows = n.div_ceil(machines_across(w, n));
    rows as f32 * (TILE + 8.0) - 8.0
}

const TILE: f32 = 82.0;

fn machines_across(w: f32, n: usize) -> usize {
    [8usize, 4, 2, 1].into_iter().find(|&k| (w + 8.0) / k as f32 >= 126.0).unwrap_or(1).clamp(1, n.max(1))
}

/// The machines as small tiles. What moves in each goes round faster on a faster machine.
pub fn machines(ui: &mut Ui, r: Rect, list: &[Device], good: Color, bad: Color) {
    let t = ui.theme.clone();
    let time = clock(ui);
    let per = machines_across(r.w, list.len());
    let w = (r.w + 8.0) / per as f32 - 8.0;
    for (i, d) in list.iter().enumerate() {
        let b = ui.at(r, (i % per) as f32 * (w + 8.0), w, r.y + (i / per) as f32 * (TILE + 8.0), TILE);
        let col = if d.fits { good } else { bad };
        ui.canvas.fill_round_rect(b, 10.0, if d.fits { t.surface } else { t.surface.mix(col, if t.dark { 0.14 } else { 0.07 }) });
        ui.canvas.stroke_round_rect(b, 10.0, 1.0, col.with_alpha(0.4));
        let pace = 0.9 / (1.0 + (1.0 + d.seconds.max(0.0)).ln() as f32 * 0.35);
        let turn = if d.fits { time * pace + i as f32 * 0.21 } else { 0.0 };
        machine(ui.canvas, ui.at(b, 8.0, 42.0, b.y + 9.0, 32.0), Machine::of(&d.name), turn, col);
        ui.label(ui.at(b, 57.0, b.w - 63.0, b.y + 8.0, 20.0), &d.words, 15.0, Font::Bold, t.ink);
        let fit = if d.fits { tr("✓ Fits") } else { tr("✕ OOM") };
        ui.label(ui.at(b, 57.0, b.w - 63.0, b.y + 28.0, 14.0), &fit, 11.0, Font::Bold, col);
        folded(ui, Rect::new(b.x + 6.0, b.y + 48.0, b.w - 12.0, 30.0), &d.name, 10.5, Font::Regular, t.ink2, 2);
        ui.tooltip(b, format!("{}\n{} · {}", d.name, d.words, fit));
    }
}
