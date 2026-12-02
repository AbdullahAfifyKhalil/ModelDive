//! Tutorial scenes for recommenders, measured on the loaded model and its dataset: items as
//! vectors (the map and one popular item's nearest neighbours), dot-product scoring (one user's
//! best item taken apart), feature crosses (DeepFM field pairs, DCN cross layers, or what the
//! model has instead), and attention over a history (sequential models).

use std::sync::Arc;

use modeldive_engine::rec::{Explain, PartKind};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, Ui};

use super::graph_core::class_colour;
use super::rec_run::RecRun;
use super::recommend::{part_bars, part_label};
use crate::glossary::{c, GOLD, INK, MUTED, PANEL, PINK, TEAL};
use crate::lang::{tr, trf};

pub struct RecLesson {
    pub run: Arc<RecRun>,
    /// A popular item and its nearest items (cosine).
    pub item: usize,
    pub near: Vec<(usize, f32)>,
    pub user_label: String,
    pub top: Vec<(usize, f32)>,
    pub explain: Option<Explain>,
}

impl std::fmt::Debug for RecLesson {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RecLesson(item {})", self.item)
    }
}

pub fn measure(run: &Arc<RecRun>) -> Result<super::tutorial_data::Measured, String> {
    let started = std::time::Instant::now();
    let first = run.model.first_item;
    let item = run.popularity.iter().enumerate().max_by_key(|(_, p)| **p).map_or(first, |(k, _)| k + first);
    let near = run.model.nearest(&run.vectors, item, 6);
    let user = run.users.first().copied().unwrap_or(0);
    let q = run.user_query(user);
    let a = run.answer(&q, 8, None)?;
    let user_label = if run.model.arch.sequential() { trf("a history of {} items", &[&q.history.len()]) } else { trf("user {}", &[&user]) };
    let d = RecLesson { run: run.clone(), item, near, user_label, top: a.top, explain: a.explain };
    Ok(super::tutorial_data::Measured { rec: Some(Arc::new(d)), seconds: started.elapsed().as_secs_f64(), ..Default::default() })
}

fn frame(ui: &mut Ui, r: Rect) -> Rect {
    let w = r.w.min(900.0);
    let h = r.h.min(380.0);
    let g = Rect::new(r.x + (r.w - w) / 2.0, r.y + (r.h - h) / 2.0, w, h);
    ui.canvas.fill_round_rect(g, 10.0, c(PANEL));
    g.inset(14.0)
}

/// Items as vectors: the map, with one popular item and its nearest neighbours.
pub fn embed(ui: &mut Ui, r: Rect, t: f32, d: &RecLesson) {
    let g = frame(ui, r);
    let (head, body) = g.take_top(20.0);
    let run = &d.run;
    ui.label(head, &trf("{} items as points ({}); close points are similar items", &[&run.model.items, &run.space]), 11.0, Font::Bold, c(INK));
    let (mapr, list) = body.take_left(body.h.min(body.w * 0.5));
    let to = |p: [f32; 2]| (mapr.x + (p[0] * 0.47 + 0.5) * mapr.w, mapr.y + (p[1] * 0.47 + 0.5) * mapr.h);
    let first = run.model.first_item;
    for (k, p) in run.map.iter().enumerate() {
        let (x, y) = to(*p);
        ui.canvas.fill_rect(Rect::new(x - 1.0, y - 1.0, 2.0, 2.0), class_colour(run.cluster.get(k).copied().unwrap_or(0) as i64).with_alpha(0.5));
    }
    let grow = (t / 1.5).clamp(0.0, 1.0);
    if let Some(p) = run.map.get(d.item.wrapping_sub(first)) {
        let (cx, cy) = to(*p);
        for (i, _) in d.near.iter().take((grow * d.near.len() as f32).ceil() as usize) {
            if let Some(q) = run.map.get(i.wrapping_sub(first)) {
                let (x, y) = to(*q);
                ui.canvas.line(cx, cy, x, y, 1.0, c(GOLD).with_alpha(0.6));
                ui.canvas.fill_circle(x, y, 3.0, c(GOLD));
            }
        }
        ui.canvas.stroke_circle(cx, cy, 7.0, 2.0, c(PINK));
    }
    let l = list.pad(16.0, 0.0, 0.0, 0.0);
    ui.label(Rect::new(l.x, l.y, l.w, 14.0), &trf("most rated: {}", &[&run.title(d.item)]), 10.5, Font::Bold, c(PINK));
    ui.label(Rect::new(l.x, l.y + 16.0, l.w, 14.0), &tr("its nearest items (cosine similarity):"), 9.5, Font::Mono, c(MUTED));
    for (k, (i, cos)) in d.near.iter().enumerate() {
        ui.label(Rect::new(l.x, l.y + 36.0 + k as f32 * 16.0, l.w, 15.0), &format!("{cos:.2}  {}", run.title(*i)), 10.0, Font::Mono, c(INK));
    }
    if grow < 1.0 {
        ui.state.animating = true;
    }
}

/// One user's best item, its score taken apart.
pub fn dot(ui: &mut Ui, r: Rect, t: f32, d: &RecLesson) {
    let g = frame(ui, r);
    let (head, body) = g.take_top(20.0);
    let Some(e) = &d.explain else {
        ui.label(head, &tr("this model gives scores only"), 11.0, Font::Bold, c(INK));
        return;
    };
    let run = &d.run;
    ui.label(head, &trf("for {}: {} scores {}", &[&d.user_label, &run.title(e.item), &format!("{:.3}", e.score)]), 11.0, Font::Bold, c(INK));
    let note = if e.exact { tr("the parts add up to the score") } else { tr("each part: how much the score drops without it") };
    ui.label(Rect::new(body.x, body.y, body.w, 14.0), &note, 9.5, Font::Mono, c(MUTED));
    let mut rows: Vec<(String, f32)> = e.parts.iter().filter(|p| !matches!(p.kind, PartKind::Cross | PartKind::History)).map(|p| (part_label(run, p.kind, &p.name), p.value)).collect();
    rows.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
    let n = ((t / 2.0).clamp(0.0, 1.0) * rows.len() as f32).ceil() as usize;
    part_bars(ui, Rect::new(body.x, body.y + 20.0, body.w, body.h - 20.0), &rows[..n.min(rows.len())], c(TEAL));
    if n < rows.len() {
        ui.state.animating = true;
    }
}

/// Feature crosses: FM pairs, DCN cross layers, or what the model has instead.
pub fn cross(ui: &mut Ui, r: Rect, _t: f32, d: &RecLesson) {
    let g = frame(ui, r);
    let (head, body) = g.take_top(20.0);
    let run = &d.run;
    let Some(e) = &d.explain else { return };
    let pairs: Vec<(String, f32)> = e.parts.iter().filter(|p| p.kind == PartKind::Pair).map(|p| (p.name.clone(), p.value)).collect();
    let cross: Vec<(String, f32)> = e.parts.iter().filter(|p| p.kind == PartKind::Cross).map(|p| (p.name.clone(), p.value)).collect();
    if !pairs.is_empty() {
        ui.label(head, &trf("DeepFM: {} field pairs, each a dot product — for {}", &[&pairs.len(), &run.title(e.item)]), 11.0, Font::Bold, c(INK));
        let mut p = pairs;
        p.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        part_bars(ui, body, &p, c(GOLD));
    } else if !cross.is_empty() {
        ui.label(head, &tr("DCN-v2: cross layers multiply the input fields with the previous layer"), 11.0, Font::Bold, c(INK));
        ui.label(Rect::new(body.x, body.y, body.w, 14.0), &tr("how far each cross layer moves the vector:"), 9.5, Font::Mono, c(MUTED));
        part_bars(ui, Rect::new(body.x, body.y + 20.0, body.w, body.h - 20.0), &cross, c(GOLD));
    } else {
        ui.label(head, &trf("{} has no explicit feature crosses", &[&run.model.arch.name()]), 11.0, Font::Bold, c(INK));
        ui.paragraph(Rect::new(body.x, body.y, body.w, body.h), &tr("Here user and item meet only in the final dot product or inside an MLP."), 11.0, Font::Regular, c(MUTED));
    }
}

/// Attention of the last position over the history.
pub fn attend(ui: &mut Ui, r: Rect, t: f32, d: &RecLesson) {
    let g = frame(ui, r);
    let (head, body) = g.take_top(20.0);
    let run = &d.run;
    match &d.explain {
        Some(e) if !e.attention.is_empty() => {
            ui.label(head, &trf("{}: attention over {} before scoring {}", &[&run.model.arch.name(), &d.user_label, &run.title(e.item)]), 11.0, Font::Bold, c(INK));
            let rows: Vec<(String, f32)> = e.history.iter().zip(&e.attention).rev().take(14).map(|(i, w)| (run.title(*i), *w)).collect();
            let n = ((t / 1.5).clamp(0.0, 1.0) * rows.len() as f32).ceil() as usize;
            part_bars(ui, body, &rows[..n.min(rows.len())], c(GOLD));
            if n < rows.len() {
                ui.state.animating = true;
            }
        }
        _ => {
            ui.label(head, &trf("{} reads no history", &[&run.model.arch.name()]), 11.0, Font::Bold, c(INK));
            ui.paragraph(body, &tr("It scores a user id, not a sequence of items."), 11.0, Font::Regular, c(MUTED));
        }
    }
}
