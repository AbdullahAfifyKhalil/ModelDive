//! The model on the table: a tower of slabs for each part of it, and what happens when one is
//! picked up and let go somewhere else.

use std::collections::BTreeMap;

use modeldive_engine::edit::room::{agreement, bell};
use modeldive_engine::edit::table::{Piece, Spot};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, Ui};

use super::super::f3d::{mix, rgb};
use super::{why, Mindbreaker, SOURCE};
use crate::lang::{mark, tr, trf};
use crate::xr::scene::{Cell, Edge, Node, Pick, Scene};
use crate::Ctx;

/// From a tower to the shelf its removed pieces wait on.
const SHELF: f32 = 0.62;
/// Between two towers.
const APART: f32 = 1.35;

/// A piece's place on the stage.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub id: u32,
    pub p: [f32; 3],
    pub half: [f32; 3],
    pub tower: usize,
}

/// What letting go does.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Letgo {
    Put(Spot),
    Double,
    Nothing,
}

pub const PADS: [&str; 2] = [mark("Drop here to double it"), mark("Drop here to take it out")];

/// The id of the piece a part of the scene belongs to: `p7`, or `s7|mlp` inside it.
fn owner(node: &str) -> Option<u32> {
    node.strip_prefix(['p', 's'])?.split('|').next()?.parse().ok()
}

impl Mindbreaker {
    /// Where every piece stands.
    pub(super) fn places(&self) -> Vec<Place> {
        let towers = self.table.stacks.iter().enumerate().filter(|(s, _)| self.table.pieces.iter().any(|p| p.stack == Some(*s))).map(|(s, _)| s).collect::<Vec<_>>();
        let first = self.table.pieces.iter().find_map(|p| p.stack);
        let last = self.table.pieces.iter().rev().find_map(|p| p.stack);
        let tower = |s: Option<usize>| s.and_then(|s| towers.iter().position(|t| *t == s)).unwrap_or(0);
        let mut seen_block = false;
        let mut col: Vec<(usize, &Piece)> = Vec::with_capacity(self.table.pieces.len());
        for p in &self.table.pieces {
            seen_block |= p.stack.is_some();
            col.push((if p.stack.is_some() { tower(p.stack) } else if seen_block { tower(last) } else { tower(first) }, p));
        }
        let n = towers.len().max(1);
        let tallest = (0..n).map(|t| col.iter().filter(|c| c.0 == t && !c.1.off).count()).max().unwrap_or(1).max(1);
        let pitch = (1.7 / tallest as f32).clamp(0.02, 0.26);
        let step = pitch * (1.0 + 2.2 * self.explode);
        let most = self.table.pieces.iter().map(|p| p.numel).max().unwrap_or(1).max(1) as f32;
        let mut ys = vec![0f32; n];
        col.into_iter()
            .map(|(t, p)| {
                let x = (t as f32 - (n as f32 - 1.0) / 2.0) * APART;
                // Blocks are as wide as each other; what stands beside them as its share of weights says.
                let size = if p.stack.is_some() { 1.0 } else { 0.45 + 0.55 * ((p.numel as f32).ln_1p() / most.ln_1p()) };
                let half = [0.36 * size, pitch * 0.4, 0.27 * size];
                if p.off {
                    return Place { id: p.id, p: [x + SHELF, ys[t], 0.0], half: half.map(|h| h * 0.8), tower: t };
                }
                let y = ys[t];
                // The chosen piece of a tall tower is taller, with room above it: one can look inside.
                let more = if self.chosen == Some(p.id) && tallest > 9 { (0.3 - step).max(0.0) } else { 0.0 };
                ys[t] += step + more;
                Place { id: p.id, p: [x, y + more * 0.25, 0.0], half: [half[0], half[1] + more * 0.25, half[2]], tower: t }
            })
            .collect()
    }

    fn step(&self, all: &[Place]) -> f32 {
        let mut y: Vec<f32> = all.iter().filter(|a| a.tower == 0 && self.table.get(a.id).is_some_and(|p| !p.off)).map(|a| a.p[1]).collect();
        y.sort_by(f32::total_cmp);
        y.windows(2).map(|w| w[1] - w[0]).filter(|d| *d > 1e-5).reduce(f32::min).unwrap_or(0.1)
    }

    /// What letting go of a piece at this point does.
    pub(super) fn letgo(&self, all: &[Place], id: u32, at: [f32; 3]) -> Letgo {
        let (Some(me), Some(piece)) = (all.iter().find(|a| a.id == id), self.table.get(id)) else { return Letgo::Nothing };
        let axis = me.p[0] - if piece.off { SHELF } else { 0.0 };
        let away = ((at[0] - axis).powi(2) + at[2].powi(2)).sqrt();
        if away > SHELF * 0.72 {
            return if piece.off { Letgo::Nothing } else { Letgo::Put(Spot::Bin) };
        }
        let step = self.step(all);
        let standing = |a: &&Place| a.tower == me.tower && self.table.get(a.id).is_some_and(|p| !p.off);
        let near = all.iter().filter(standing).filter(|a| a.id != id).min_by(|a, b| (a.p[1] - at[1]).abs().total_cmp(&(b.p[1] - at[1]).abs()));
        if let Some(s) = piece.stack {
            if !piece.off && (at[1] - me.p[1]).abs() < step * 0.55 {
                return Letgo::Nothing;
            }
            let blocks = || all.iter().filter(standing).filter(|a| a.id != id && self.table.get(a.id).is_some_and(|p| p.stack == Some(s)));
            return Letgo::Put(blocks().find(|a| a.p[1] > at[1]).map_or(Spot::End(s), |a| Spot::Before(a.id)));
        }
        if piece.off {
            return Letgo::Put(Spot::Before(id));
        }
        match near.filter(|a| (a.p[1] - at[1]).abs() < step * 0.6 && (at[1] - me.p[1]).abs() > step * 0.55) {
            Some(a) => Letgo::Put(Spot::With(a.id)),
            None => Letgo::Nothing,
        }
    }

    /// In words, while the piece is in the hand.
    pub(super) fn says(&self, id: u32, l: Letgo) -> (String, bool) {
        let name = |i: u32| self.table.get(i).map(|p| self.title(p)).unwrap_or_default();
        match l {
            Letgo::Nothing => (trf("{}: drag it along the model to move it, or away from it to take it out", &[&name(id)]), true),
            Letgo::Double => (trf("Let go to double {}", &[&name(id)]), true),
            Letgo::Put(Spot::Bin) if self.table.get(id).is_some_and(|p| p.stack.is_none()) => (trf("Let go to silence {}", &[&name(id)]), true),
            Letgo::Put(Spot::Bin) => (trf("Let go to take {} out", &[&name(id)]), true),
            Letgo::Put(Spot::Before(b)) if b == id => (trf("Let go to put {} back", &[&name(id)]), true),
            Letgo::Put(Spot::Before(b)) => (trf("Let go to put it before {}", &[&name(b)]), true),
            Letgo::Put(Spot::End(_)) => (tr("Let go to put it at the end"), true),
            Letgo::Put(Spot::With(b)) if self.table.fits(&self.own, id, b) => (trf("Let go and it changes places with {}", &[&name(b)]), true),
            Letgo::Put(Spot::With(_)) => (why(modeldive_engine::edit::table::Refused::Shapes), false),
        }
    }

    /// How far a piece moved when both models were measured.
    fn moved(&self, id: u32) -> Option<f32> {
        self.report.as_ref().and_then(|r| r.1.moved.iter().find(|m| m.id == id)).map(|m| m.by)
    }

    /// What the heat shows: the behaviour's separation, else how far each piece moved, else size.
    pub(super) fn heat(&self, p: &Piece) -> f32 {
        if let (Some(f), Some(at)) = (&self.found, self.floor_of(p)) {
            let most = f.floors.iter().map(|x| x.fisher).fold(1e-6, f32::max);
            return f.floors.get(at).map_or(0.0, |x| x.fisher / most);
        }
        if self.found.is_none() {
            if self.report.is_some() {
                let most = self.report.iter().flat_map(|r| &r.1.moved).map(|m| m.by).fold(1e-9, f32::max);
                return self.moved(p.id).unwrap_or(0.0) / most;
            }
            let most = self.table.pieces.iter().map(|p| p.numel).max().unwrap_or(1).max(2) as f32;
            return (p.numel as f32).ln_1p() / most.ln_1p();
        }
        0.0
    }

    pub(super) fn heat_means(&self) -> String {
        match (&self.found, &self.report) {
            (Some(_), _) => tr("Brighter blocks tell the two groups of examples apart better."),
            (None, Some(_)) => tr("Brighter pieces are further from the original."),
            _ => tr("Brighter pieces hold more weights."),
        }
    }

    fn build(&self, ui: &Ui, all: &[Place], gap: Option<Letgo>, hand: Option<u32>) -> Scene {
        let th = ui.theme;
        let (mut nodes, mut edges) = (Vec::new(), Vec::new());
        let step = self.step(all);
        // The brush over the blocks, as light along the spine.
        let brush = if self.cut.touches() && !self.cut.dirs.is_empty() { bell(if self.in_row() { self.table.blocks(0).count() } else { self.cut.dirs.len() }, self.cut.centre, self.cut.radius) } else { Vec::new() };
        let agree = self.found.as_ref().map(|f| agreement(&self.cut.dirs, f.best)).unwrap_or_default();
        let long = self.found.as_ref().map(|f| f.floors.iter().map(|x| x.norm).fold(1e-6, f32::max)).unwrap_or(1.0);
        let lift = |a: &Place| -> f32 {
            // Pieces above the gap make room for what is in the hand.
            let above = match gap {
                Some(Letgo::Put(Spot::Before(b))) if Some(b) != hand => all.iter().find(|x| x.id == b).is_some_and(|b| b.tower == a.tower && a.p[1] >= b.p[1] - 1e-4),
                Some(Letgo::Put(Spot::End(s))) => self.table.get(a.id).is_some_and(|p| p.stack != Some(s)) && all.iter().filter(|x| self.table.get(x.id).is_some_and(|p| p.stack == Some(s))).all(|x| x.tower == a.tower && x.p[1] < a.p[1]),
                _ => false,
            };
            if above && Some(a.id) != hand { step * 0.9 } else { 0.0 }
        };
        let mut n = 0;
        let mut spine: BTreeMap<usize, (String, f32)> = BTreeMap::new();
        for (a, p) in all.iter().zip(&self.table.pieces) {
            let mut at = a.p;
            at[1] += lift(a);
            let color = match p.stack {
                _ if p.block.model.is_some() => th.palette[3],
                Some(s) => th.palette[[0, 2, 4, 5][s % 4]],
                None if self.table.stacks.is_empty() => th.palette[self.table.pieces.iter().position(|x| x.id == p.id).unwrap_or(0) % th.palette.len()],
                None => th.palette[6].mix(th.muted, 0.35),
            };
            let picked = self.chosen == Some(p.id);
            let heat = self.look == 2;
            let c = if heat { rgb(th.sequential(0.12 + 0.88 * self.heat(p))) } else if p.touched() && !p.off { mix(color, th.warning, 0.45) } else { rgb(color) };
            let half = a.half;
            let see_through = self.look == 3;
            let built = self.built(p, half, th, heat.then_some(c), self.look == 1);
            let mut info = trf("{} weights", &[&crate::util::count(p.numel as f64)]);
            info.push_str(&format!("\n{}", p.name));
            if p.off {
                info.push_str(&format!("\n{}", if p.stack.is_some() { tr("Taken out. Drag it back to put it in again.") } else { tr("Silenced. Drag it back to wake it.") }));
            }
            let layer = p.stack.map(|_| p.block.index);
            let mut node = Node::cube(format!("p{}", p.id), "layer", [at[0], at[1] - built.down, at[2]], built.half, c).pick(Pick { layer, ..Default::default() }).info(info).label(self.title(p));
            node = node.alpha(if p.off { 0.28 } else if picked { 1.0 } else if see_through { 0.3 } else { 0.96 });
            node.cells = built.cells.iter().take(if self.look == 1 && !p.off { 1 } else { usize::MAX }).copied().collect();
            nodes.push(node);
            if p.off {
                continue;
            }
            // The names of what lies on the chosen tray.
            if picked && self.look != 1 && built.parts.len() > 1 {
                for x in &built.parts {
                    let (d, key) = (x.d, x.rest.trim_matches(['.', '/']).trim_end_matches(".weight").to_string());
                    nodes.push(Node::sphere(format!("s{}|{key}", p.id), "part", [at[0] + d[0], at[1] - built.down + d[1] + x.h[1], at[2] + d[2]], 0.004, rgb(th.ink2)).label(key.clone()).pick(Pick { layer, ..Default::default() }));
                }
            }
            // Every tensor on a tray of its own.
            if self.look == 1 {
                let of: BTreeMap<String, u64> = self.tensors(p).into_iter().map(|(r, t)| (r, t.numel())).collect();
                for (k, x) in built.parts.iter().enumerate() {
                    let key = x.rest.trim_matches(['.', '/']).trim_end_matches(".weight");
                    let count = trf("{} weights", &[&crate::util::count(of.get(&x.rest).copied().unwrap_or(0) as f64)]);
                    let name = format!("{} · {key}", self.title(p));
                    let foot = built.half[1] * 0.5;
                    let mut node = Node::cube(format!("s{}|{key}", p.id), "part", [at[0] + x.d[0], at[1] - built.down + x.d[1] + foot, at[2] + x.d[2]], [x.h[0], foot, x.h[2]], rgb(th.palette[(k + 1) % 8]))
                        .info(format!("{name}\n{count}"))
                        .pick(Pick { layer, ..Default::default() });
                    if picked {
                        node = node.label(key.to_string());
                    }
                    node.cells = built.cells[x.cells.clone()].iter().map(|c| Cell { d: [c.d[0] - x.d[0], c.d[1] - x.d[1], c.d[2] - x.d[2]], ..*c }).collect();
                    nodes.push(node);
                }
            }
            // Which way the behaviour points after this block, against the clearest one.
            if let (3, Some(k)) = (self.look, self.floor_of(p)) {
                if let (Some(f), Some(d)) = (self.found.as_ref().and_then(|f| f.floors.get(k)), agree.get(k)) {
                    let len = 0.12 + 0.6 * f.norm / long;
                    let turn = d.clamp(-1.0, 1.0).acos();
                    let tip = format!("v{}", p.id);
                    let shade = rgb(th.diverging(*d));
                    nodes.push(Node::sphere(tip.clone(), "marker", [at[0] + len * turn.cos(), at[1], at[2] + len * turn.sin()], 0.016, shade).info(trf("Points {}° away from the clearest block; its length is {}", &[&format!("{:.0}", turn.to_degrees()), &format!("{:.1}", f.norm)])));
                    edges.push(Edge::new(format!("ve{}", p.id), format!("p{}", p.id), tip, 0.8, shade));
                }
            }
            let lit = if self.in_row() { (p.stack == Some(0)).then_some(n) } else { self.floor_of(p) };
            if let Some(at_brush) = lit {
                if let Some(b) = brush.get(at_brush).filter(|b| **b > 0.03) {
                    nodes.push(Node::cube(format!("b{}", p.id), "marker", [at[0], at[1], a.half[2] + 0.012], [a.half[0] * b, half[1] * 0.55, 0.006], rgb(th.warning)).alpha(0.25 + 0.7 * b).info(trf("The brush covers {}% here", &[&format!("{:.0}", b * 100.0)])));
                }
                n += 1;
            }
            // The spine every block writes to, behind them.
            let bead = format!("z{}", p.id);
            nodes.push(Node::sphere(bead.clone(), "spine", [a.p[0], at[1], -0.36], 0.013, rgb(th.axis)));
            if let Some((below, _)) = spine.insert(a.tower, (bead.clone(), at[1])) {
                edges.push(Edge::new(format!("ze{}", p.id), below, bead.clone(), 0.55, rgb(th.axis)));
            }
            edges.push(Edge::new(format!("zr{}", p.id), bead, format!("p{}", p.id), 0.18, mix(th.axis, th.page, 0.3)));
        }
        Scene { source: SOURCE.into(), style: "table".into(), title: tr("Mindbreaker"), family: "any".into(), nodes, edges, timeline: None }
    }

    /// The stage, and the picking up and letting go on it.
    pub(super) fn draw_stage(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        if let Some(m) = &ctx.model {
            self.look_inside(&m.source);
        }
        let inside = self.inside_key();
        if self.looking_inside() {
            ui.wake_in(0.2);
        }
        let all = self.places();
        // Which piece is in the hand, and where over the stage it is.
        let hand = self.held.as_ref().and_then(|(n, o)| owner(n).map(|id| (id, *o)));
        let carried = hand.filter(|(_, o)| o.iter().map(|v| v * v).sum::<f32>().sqrt() > 0.03);
        let pads = {
            let w = ((r.w - 36.0) / 2.0).min(230.0);
            [ui.at(r, 12.0, w, r.bottom() - 52.0, 40.0), ui.at(r, 24.0 + w, w, r.bottom() - 52.0, 40.0)]
        };
        let (mx, my) = ui.input.mouse;
        let letgo = carried.map(|(id, o)| {
            let block = self.table.get(id).is_some_and(|p| p.stack.is_some());
            if pads[0].contains(mx, my) && block {
                return (id, Letgo::Double);
            }
            if pads[1].contains(mx, my) {
                return (id, Letgo::Put(Spot::Bin));
            }
            let b = all.iter().find(|a| a.id == id).map_or([0.0; 3], |a| a.p);
            (id, self.letgo(&all, id, [b[0] + o[0], b[1] + o[1], b[2] + o[2]]))
        });
        let key = format!("{}:{}:{:.3}:{:?}:{:?}:{}:{}:{:.2}:{:.1}:{:.1}:{}:{:?}", self.rev, self.look, self.explode, self.chosen, letgo, t.dark, self.found.is_some(), self.cut.strength, self.cut.centre, self.cut.radius, self.dirty.is_some(), self.report.as_ref().map(|r| r.0))
            + &self.chosen.and_then(|c| self.table.get(c)).map(|p| format!("{:.2}:{:.2}:{:.2}", p.level, p.prune, p.noise)).unwrap_or_default()
            + &format!(":{inside}");
        if self.stage.needs_key(&key) {
            let s = self.build(ui, &all, letgo.map(|l| l.1), letgo.map(|l| l.0));
            self.stage.set(key, s, ui.input.time);
        }
        self.stage.s3.quiet = true;
        let before = self.stage.s3.selected().first().cloned();
        let controls: &[Rect] = if carried.is_some() { &pads } else { &[] };
        // While something is carried the pads are places to drop on, not things in the way.
        self.stage.draw(ui, ctx, r, if carried.is_some() { &[] } else { controls }, self.now.as_ref().is_some_and(|n| n.1.result.is_none()));
        let after = self.stage.s3.selected().first().cloned();
        if before != after {
            if let Some(n) = &after {
                if let Some(id) = owner(n) {
                    self.choose(id);
                    if let Some((_, key)) = n.split_once('|') {
                        if let Some(p) = self.table.get(id) {
                            self.part = self.tensors(p).into_iter().map(|t| t.0).find(|r| r.trim_matches(['.', '/']).trim_end_matches(".weight") == key || r.trim_start_matches(['.', '/']).split(['.', '/']).next() == Some(key)).unwrap_or_default();
                        }
                    }
                }
            }
        }
        let was = std::mem::take(&mut self.held);
        self.held = self.stage.s3.grabbed().map(|(n, o)| (n.to_string(), o));
        if was.is_some() && self.held.is_none() {
            let done = match letgo {
                Some((id, Letgo::Put(s))) => self.put(id, s),
                Some((id, Letgo::Double)) => self.double(id),
                _ => Ok(()),
            };
            if let Err(e) = done {
                ctx.notify(modeldive_ui::NoticeKind::Warning, e);
            }
        }
        if let Some((id, l)) = letgo.filter(|_| self.held.is_some()) {
            let block = self.table.get(id).is_some_and(|p| p.stack.is_some());
            for (k, pad) in pads.iter().enumerate().filter(|(k, _)| *k == 1 || block) {
                let over = pad.contains(mx, my);
                let c = if k == 1 { t.critical } else { t.good };
                ui.canvas.fill_round_rect(*pad, 9.0, t.surface.with_alpha(0.92));
                ui.canvas.fill_round_rect(*pad, 9.0, c.with_alpha(if over { 0.32 } else { 0.10 }));
                ui.canvas.stroke_round_rect(*pad, 9.0, if over { 2.0 } else { 1.0 }, c);
                ui.label_center(pad.pad(8.0, 0.0, 8.0, 0.0), &tr(PADS[k]), 12.0, Font::Medium, t.ink);
            }
            let (text, good) = self.says(id, l);
            let w = (ui.text_width(&text, 12.5, Font::Medium) + 28.0).min(r.w - 24.0);
            let pill = Rect::new(r.x + (r.w - w) / 2.0, r.y + 12.0, w, 28.0);
            ui.canvas.fill_round_rect(pill, 14.0, if good { t.series } else { t.critical });
            ui.label_center(pill.pad(12.0, 0.0, 12.0, 0.0), &text, 12.5, Font::Medium, t.on_accent);
            ui.state.animating = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_core::TensorInfo;
    use modeldive_engine::edit::table::Table;

    fn page() -> Mindbreaker {
        let mut v = vec![TensorInfo::new("embed.weight", vec![8, 4], "float32", 128)];
        v.extend((0..6).map(|l| TensorInfo::new(format!("layers.{l}.fc.weight"), vec![4, 4], "float32", 64)));
        v.push(TensorInfo::new("lm_head.weight", vec![8, 4], "float32", 128));
        Mindbreaker { table: Table::new(&v), own: v, ..Default::default() }
    }

    #[test]
    fn a_piece_goes_where_it_is_let_go() {
        let mut m = page();
        let all = m.places();
        let id = |m: &Mindbreaker, b: usize| m.table.pieces.iter().find(|p| p.stack.is_some() && p.block.index == b).unwrap().id;
        let (a, e) = (id(&m, 0), id(&m, 4));
        let at = |i: u32| all.iter().find(|p| p.id == i).unwrap().p;
        // Along the tower it moves, away from it it is taken out, where it stood nothing happens.
        let under = |i: u32| { let p = at(i); [p[0] + 0.1, p[1] - 0.02, p[2]] };
        assert_eq!(m.letgo(&all, a, under(e)), Letgo::Put(Spot::Before(e)));
        assert_eq!(m.letgo(&all, a, [at(a)[0] + 0.9, 0.3, 0.0]), Letgo::Put(Spot::Bin));
        assert_eq!(m.letgo(&all, a, at(a)), Letgo::Nothing);
        assert_eq!(m.letgo(&all, a, [at(a)[0], 9.0, 0.0]), Letgo::Put(Spot::End(0)));
        // The two of one shape beside the blocks change places.
        let (first, last) = (m.table.pieces[0].id, m.table.pieces[7].id);
        assert_eq!(m.letgo(&all, first, at(last)), Letgo::Put(Spot::With(last)));
        // From the shelf it goes back in.
        m.table.put(&m.own.clone(), a, Spot::Bin).unwrap();
        let all = m.places();
        let axis = all.iter().find(|p| p.id == e).unwrap().p;
        assert!(matches!(m.letgo(&all, a, axis), Letgo::Put(Spot::Before(_) | Spot::End(_))));
        assert_eq!(owner("s12|mlp"), Some(12));
        assert_eq!(owner("z12"), None);
    }
}
