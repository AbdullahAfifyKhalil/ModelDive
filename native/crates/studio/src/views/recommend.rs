//! Recommend: pick a user (or type an item history), get the top-k items with their scores and
//! the nearest items in embedding space, take a score apart (per latent dimension, field, field
//! pair, cross layer, or attention over the history), and look at the item embedding map
//! coloured by cluster or genre.

use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::rec::{PartKind, Query};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, Font, Ui};

use super::graph_core::class_colour;
use super::media::{loading, panel, stage};
use super::rec_run::{Answer, RecRun};
use super::View;
use crate::glossary::{c, BG, GOLD, INK, MUTED, PINK, TEAL};
use crate::jobs::Job;
use crate::lang::{mark, tr, trf};
use crate::{Ctx, ModelKind};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tab {
    Top,
    Explain,
    Map,
}

impl Tab {
    fn parse(s: &str) -> Option<Tab> {
        Some(match s {
            "top" | "list" => Tab::Top,
            "explain" => Tab::Explain,
            "map" | "embedding" => Tab::Map,
            _ => return None,
        })
    }
}

pub struct Recommend {
    user: Option<usize>,
    history_text: String,
    typed: bool,
    k: usize,
    tab: Tab,
    by_genre: bool,
    selected: Option<usize>,
    job: Option<(String, Job<Answer>)>,
    /// The item points rasterised once per (size, colouring): (key, width, pixels).
    map_cache: Option<(String, usize, Vec<u32>)>,
    /// The answer on show (best item, length, history) and when it came: its scores grow in.
    shown: Option<(Option<usize>, usize, usize)>,
    shown_at: f64,
    /// The item whose neighbours are drawn and since when.
    near_of: Option<usize>,
    near_at: f64,
}

impl Default for Recommend {
    fn default() -> Self {
        let env = |k: &str| std::env::var(k).ok();
        let history_text = env("MODELDIVE_REC_HISTORY").unwrap_or_default();
        Recommend {
            user: env("MODELDIVE_REC_USER").and_then(|v| v.parse().ok()),
            typed: !history_text.is_empty(),
            history_text,
            k: env("MODELDIVE_REC_K").and_then(|v| v.parse().ok()).unwrap_or(10),
            tab: env("MODELDIVE_REC_TAB").and_then(|v| Tab::parse(&v)).unwrap_or(Tab::Top),
            by_genre: env("MODELDIVE_REC_COLOR").is_some_and(|v| v == "genre"),
            selected: env("MODELDIVE_REC_ITEM").and_then(|v| v.parse().ok()),
            job: None,
            map_cache: None,
            shown: None,
            shown_at: 0.0,
            near_of: None,
            near_at: 0.0,
        }
    }
}

/// Item ids from typed text: numbers, or (part of) titles, separated by commas.
pub fn parse_history(run: &RecRun, text: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(i) = part.trim_start_matches('#').parse::<usize>() {
            if run.model.item_ids().contains(&i) {
                out.push(i);
            }
            continue;
        }
        let low = part.to_lowercase();
        if let Some(i) = run.model.item_ids().find(|&i| run.title(i).to_lowercase().contains(&low)) {
            out.push(i);
        }
    }
    out
}

/// A part's name for the screen.
pub fn part_label(run: &RecRun, kind: PartKind, name: &str) -> String {
    match kind {
        PartKind::Dim => trf("dimension {}", &[&name]),
        PartKind::Bias => trf("bias: {}", &[&name]),
        PartKind::History => name.parse::<usize>().map(|i| run.title(i)).unwrap_or_else(|_| name.to_string()),
        _ => name.to_string(),
    }
}

/// Signed bars, largest |value| first; returns the height used.
pub fn part_bars(ui: &mut Ui, r: Rect, rows: &[(String, f32)], colour: Color) -> f32 {
    let top = rows.iter().map(|x| x.1.abs()).fold(1e-6f32, f32::max);
    let rh = 15.0;
    let mid = r.x + r.w * 0.64;
    let half = r.w * 0.24;
    let mut y = r.y;
    for (name, v) in rows {
        if y + rh > r.bottom() {
            break;
        }
        ui.label(Rect::new(r.x, y, r.w * 0.36, rh), name, 9.5, Font::Mono, c(INK));
        let w = half * v.abs() / top;
        let x = if *v >= 0.0 { mid } else { mid - w };
        ui.canvas.fill_rect(Rect::new(x, y + 3.0, w.max(1.0), rh - 6.0), if *v >= 0.0 { colour } else { c(PINK) });
        ui.label_right(Rect::new(r.right() - 64.0, y, 64.0, rh), &format!("{v:+.3}"), 9.5, Font::Mono, c(MUTED));
        y += rh;
    }
    ui.canvas.line(mid, r.y, mid, y, 1.0, c(MUTED).with_alpha(0.5));
    y - r.y
}

impl Recommend {
    fn query(&self, run: &RecRun) -> Query {
        if self.typed || run.users.is_empty() {
            Query { user: self.user.filter(|_| !run.model.arch.sequential()), history: parse_history(run, &self.history_text) }
        } else {
            run.user_query(self.user.unwrap_or(run.users[0]))
        }
    }

    fn key(&self) -> String {
        format!("{:?}|{}|{}|{}|{:?}", self.user, self.typed, self.history_text, self.k, self.selected)
    }

    fn answer(&self) -> Option<&Answer> {
        self.job.as_ref().and_then(|(_, j)| j.result.as_ref()).and_then(|r| r.as_ref().ok())
    }

    fn top_list(&mut self, ui: &mut Ui, r: Rect, run: &RecRun, a: &Answer) {
        let p = panel(ui, r, &trf("TOP {} · {}", &[&a.top.len(), &run.model.arch.name()]));
        let top = a.top.first().map_or(1.0, |t| t.1);
        let low = a.top.last().map_or(0.0, |t| t.1);
        let span = (top - low).abs().max(1e-6);
        // A new answer draws itself in: the scores slide out to their places.
        let now = ui.input.time;
        let sig = (a.top.first().map(|t| t.0), a.top.len(), a.query.history.len());
        if self.shown != Some(sig) {
            self.shown = Some(sig);
            self.shown_at = now;
        }
        let grow = if now > 0.0 { ((now - self.shown_at) / 0.7).clamp(0.0, 1.0) as f32 } else { 1.0 };
        let grow = 1.0 - (1.0 - grow).powi(3);
        if grow < 1.0 {
            ui.state.animating = true;
        }
        // Enough room for each row to breathe, never more rows than fit.
        let rh = ((p.h - 4.0) / a.top.len().max(1) as f32).clamp(18.0, 64.0);
        let (x0, x1) = (p.x + p.w * 0.6, p.right() - 66.0);
        let mut trail: Vec<(f32, f32)> = Vec::new();
        let mut marks: Vec<(f32, f32, bool, Color)> = Vec::new();
        for (k, (i, s)) in a.top.iter().enumerate() {
            let y = p.y + k as f32 * rh;
            if y + rh > p.bottom() {
                break;
            }
            let row = Rect::new(p.x, y, p.w, rh - 1.0);
            let sel = self.selected == Some(*i);
            let hover = ui.hover(row);
            if sel || hover {
                ui.canvas.fill_round_rect(row, 4.0, c(GOLD).with_alpha(if sel { 0.14 } else { 0.06 }));
            }
            let col = if self.by_genre { run.genre(*i).map_or(c(MUTED), |g| class_colour(g as i64)) } else { class_colour(run.cluster.get(i - run.model.first_item).copied().unwrap_or(0) as i64) };
            ui.label(Rect::new(p.x + 6.0, y, p.w * 0.58 - 6.0, rh), &format!("{}. {}", k + 1, run.title(*i)), 11.5, Font::Mono, c(if sel { GOLD } else { INK }));
            // Where the score stands between the last and the first of the list.
            let u = (0.08 + 0.92 * (s - low) / span) * grow;
            let (dx, dy) = (x0 + (x1 - x0) * u, y + rh / 2.0);
            ui.canvas.line(x0, dy, x1, dy, 1.0, c(MUTED).with_alpha(0.16));
            trail.push((dx, dy));
            marks.push((dx, dy, sel, col));
            ui.label_right(Rect::new(p.right() - 56.0, y, 56.0, rh), &format!("{s:.3}"), 10.5, Font::Mono, c(MUTED));
            if ui.clicked(row) {
                self.selected = Some(*i);
            }
        }
        ui.canvas.polyline(&trail, 1.5, c(TEAL).with_alpha(0.55));
        for (dx, dy, sel, col) in marks {
            if sel {
                ui.canvas.stroke_circle(dx, dy, 7.5, 1.5, c(GOLD));
            }
            ui.canvas.fill_circle(dx, dy, 4.5, col);
        }
    }

    fn side(&mut self, ui: &mut Ui, r: Rect, run: &RecRun, a: &Answer) {
        match self.tab {
            Tab::Top => {
                // The history keeps a strip as tall as it needs; the picture takes the rest.
                let hist_h = (40.0 + a.query.history.len() as f32 * 15.0).clamp(56.0, r.h * 0.4);
                let (hist_r, near_r) = r.take_bottom(hist_h);
                let item = self.selected.or_else(|| a.top.first().map(|t| t.0));
                let p = panel(ui, near_r, &trf("NEAREST TO {} · {}", &[&item.map(|i| run.title(i)).unwrap_or_default(), &run.space]));
                // The item in the middle and its neighbours around it: the nearer, the more alike.
                let now = ui.input.time;
                if self.near_of != item {
                    self.near_of = item;
                    self.near_at = now;
                }
                let grow = if now > 0.0 { ((now - self.near_at) / 0.6).clamp(0.0, 1.0) as f32 } else { 1.0 };
                let grow = 1.0 - (1.0 - grow).powi(3);
                if grow < 1.0 {
                    ui.state.animating = true;
                }
                let (cx, cy) = (p.x + p.w / 2.0, p.y + p.h / 2.0);
                // Circles stay circles: the smaller of the two rooms decides.
                let rx = (p.w / 2.0 - 90.0).min(p.h / 2.0 - 16.0).max(30.0);
                let ry = rx;
                let n = a.near.len().max(1);
                let far = a.near.iter().map(|x| 1.0 - x.1).fold(1e-6f32, f32::max);
                for ring in [0.5f32, 1.0] {
                    let pts: Vec<(f32, f32)> = (0..=48).map(|k| { let t = k as f32 / 48.0 * std::f32::consts::TAU; (cx + t.cos() * rx * ring, cy + t.sin() * ry * ring) }).collect();
                    ui.canvas.polyline(&pts, 1.0, c(MUTED).with_alpha(0.14));
                }
                for (k, (i, cos)) in a.near.iter().enumerate() {
                    let ang = -std::f32::consts::FRAC_PI_2 + (k as f32 + 0.5) / n as f32 * std::f32::consts::TAU;
                    let d = (0.3 + 0.7 * (1.0 - cos) / far) * grow;
                    let (x, y) = (cx + ang.cos() * rx * d, cy + ang.sin() * ry * d);
                    ui.canvas.line(cx, cy, x, y, 1.0 + 2.5 * cos.max(0.0), c(TEAL).with_alpha(0.2 + 0.6 * cos.max(0.0)));
                    let col = if self.by_genre { run.genre(*i).map_or(c(MUTED), |g| class_colour(g as i64)) } else { class_colour(run.cluster.get(i.wrapping_sub(run.model.first_item)).copied().unwrap_or(0) as i64) };
                    let hit = Rect::new(x - 9.0, y - 9.0, 18.0, 18.0);
                    ui.canvas.fill_circle(x, y, if ui.hover(hit) { 7.0 } else { 5.5 }, col);
                    let title: String = run.title(*i).chars().take(22).collect();
                    let tw = ui.text_width(&title, 10.5, Font::Mono) + 4.0;
                    let lr = if ang.cos() >= 0.0 { Rect::new(x + 9.0, y - 8.0, tw, 16.0) } else { Rect::new(x - 9.0 - tw, y - 8.0, tw, 16.0) };
                    ui.label(lr, &title, 10.5, Font::Mono, c(INK));
                    ui.tooltip(hit, format!("{} · cos {cos:.2}", run.title(*i)));
                    if ui.clicked(hit) {
                        self.selected = Some(*i);
                    }
                }
                ui.canvas.fill_circle(cx, cy, 9.0, c(GOLD).with_alpha(0.3));
                ui.canvas.fill_circle(cx, cy, 6.0, c(GOLD));
                let h = &a.query.history;
                let p = panel(ui, hist_r.pad(0.0, 8.0, 0.0, 0.0), &trf("HISTORY · {} items (newest first)", &[&h.len()]));
                for (k, i) in h.iter().rev().enumerate() {
                    let y = p.y + k as f32 * 15.0;
                    if y + 15.0 > p.bottom() {
                        break;
                    }
                    ui.label(Rect::new(p.x, y, p.w, 15.0), &run.title(*i), 11.0, Font::Mono, c(MUTED));
                }
            }
            Tab::Explain => {
                let Some(e) = &a.explain else {
                    let p = panel(ui, r, &tr("WHY THIS SCORE"));
                    ui.label(p, &tr("this model gives scores only"), 10.0, Font::Mono, c(MUTED));
                    return;
                };
                let p = panel(ui, r, &trf("WHY {} SCORES {}", &[&run.title(e.item), &format!("{:.3}", e.score)]));
                let note = if e.exact { tr("the parts add up to the score") } else { tr("each part: how much the score drops without it") };
                ui.label(Rect::new(p.x, p.y, p.w, 14.0), &note, 9.5, Font::Mono, c(MUTED));
                let mut y = p.y + 20.0;
                if !e.attention.is_empty() {
                    ui.label(Rect::new(p.x, y, p.w, 14.0), &tr("ATTENTION OF THE LAST POSITION OVER THE HISTORY"), 9.5, Font::Bold, c(INK));
                    y += 16.0;
                    let rows: Vec<(String, f32)> = e.history.iter().zip(&e.attention).rev().take(10).map(|(i, w)| (run.title(*i), *w)).collect();
                    y += part_bars(ui, Rect::new(p.x, y, p.w, p.h * 0.45), &rows, c(GOLD)) + 8.0;
                }
                let mut rows: Vec<(String, f32)> = e.parts.iter().filter(|x| x.kind != PartKind::Cross).map(|x| (part_label(run, x.kind, &x.name), x.value)).collect();
                rows.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
                part_bars(ui, Rect::new(p.x, y, p.w, p.bottom() - y), &rows, c(TEAL));
            }
            Tab::Map => {
                let p = panel(ui, r, &trf("ITEM MAP · {} · first two principal components", &[&run.space]));
                let (foot, plot) = p.take_bottom(16.0);
                let side = plot.w.min(plot.h);
                let q = Rect::new(plot.x + (plot.w - side) / 2.0, plot.y, side, side);
                self.map(ui, q, run, a);
                let text = if self.by_genre { tr("colour: first genre · gold: the top items · rings: the history") } else { tr("colour: k-means cluster · gold: the top items · rings: the history") };
                ui.label(foot, &text, 9.0, Font::Mono, c(MUTED));
            }
        }
    }

    pub fn map(&mut self, ui: &mut Ui, q: Rect, run: &RecRun, a: &Answer) {
        let to = |p: [f32; 2]| (q.x + (p[0] * 0.47 + 0.5) * q.w, q.y + (p[1] * 0.47 + 0.5) * q.h);
        let first = run.model.first_item;
        // The points are drawn into a picture once and reused while size and colouring hold.
        let side = (q.w.max(1.0) * 2.0) as usize;
        let key = format!("{side}|{}|{}", self.by_genre, run.map.len());
        if self.map_cache.as_ref().is_none_or(|m| m.0 != key) {
            let bg = c(BG);
            let mut px = vec![modeldive_ui::canvas::pixel(bg); side * side];
            for (k, p) in run.map.iter().enumerate() {
                let col = if self.by_genre { run.genre(k + first).map_or(c(MUTED), |g| class_colour(g as i64)) } else { class_colour(run.cluster.get(k).copied().unwrap_or(0) as i64) };
                let v = modeldive_ui::canvas::pixel(bg.mix(col, 0.7));
                let (x, y) = ((p[0] * 0.47 + 0.5) * side as f32, (p[1] * 0.47 + 0.5) * side as f32);
                for dy in -2i32..2 {
                    for dx in -2i32..2 {
                        let (xx, yy) = (x as i32 + dx, y as i32 + dy);
                        if xx >= 0 && yy >= 0 && (xx as usize) < side && (yy as usize) < side {
                            px[yy as usize * side + xx as usize] = v;
                        }
                    }
                }
            }
            self.map_cache = Some((key, side, px));
        }
        if let Some((_, w, px)) = &self.map_cache {
            ui.canvas.draw_image(px, *w, *w, q, true);
        }
        for i in a.query.history.iter().rev().take(30) {
            if let Some(p) = run.map.get(i.wrapping_sub(first)) {
                let (x, y) = to(*p);
                ui.canvas.stroke_circle(x, y, 4.0, 1.0, c(INK).with_alpha(0.7));
            }
        }
        for (i, _) in &a.top {
            if let Some(p) = run.map.get(i.wrapping_sub(first)) {
                let (x, y) = to(*p);
                ui.canvas.fill_circle(x, y, 3.5, c(GOLD));
            }
        }
        if let Some(s) = self.selected.and_then(|s| run.map.get(s.wrapping_sub(first))) {
            let (x, y) = to(*s);
            ui.canvas.stroke_circle(x, y, 7.0, 2.0, c(PINK));
        }
        if ui.clicked(q) {
            let (mx, my) = ui.input.mouse;
            self.selected = (0..run.map.len()).min_by(|&a, &b| {
                let d = |k: usize| {
                    let (x, y) = to(run.map[k]);
                    (x - mx).powi(2) + (y - my).powi(2)
                };
                d(a).total_cmp(&d(b))
            }).map(|k| k + first);
        }
        if ui.hover(q) {
            let (mx, my) = ui.input.mouse;
            if let Some(k) = (0..run.map.len()).min_by(|&a, &b| {
                let d = |k: usize| {
                    let (x, y) = to(run.map[k]);
                    (x - mx).powi(2) + (y - my).powi(2)
                };
                d(a).total_cmp(&d(b))
            }) {
                ui.tip_here(run.title(k + first));
            }
        }
    }
}

impl View for Recommend {
    fn name(&self) -> &'static str {
        mark("Recommend")
    }
    fn group(&self) -> &'static str {
        mark("Run")
    }
    fn hint(&self) -> &'static str {
        mark("Run a recommender: top items for a user or a history, why they score, and the item map")
    }
    fn applies(&self, kind: ModelKind) -> bool {
        kind == ModelKind::Recommender
    }
    fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|(_, j)| j.result.is_none())
    }
    fn reset(&mut self) {
        *self = Recommend::default();
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "model, dataset, user, history [item ids], top [{item, title, score}], explanation {item, score, exact, parts [{kind, name, value}], attention [..]}, nearest [{item, title, cosine}], tab, seconds.");
        vec![
            A::new("user", mark("Recommend for a user"), "Show the top items for a user id of the dataset (their history comes from the data).").int("id", "User id.").req().int("k", "How many items (1–50).").returns("data", data.clone()),
            A::new("history", mark("Recommend after a history"), "Recommend after a typed item history: item ids or (parts of) titles, comma-separated, oldest first.").str("items", "e.g. \"Star Wars, Fargo, 50\".").req().int("k", "How many items (1–50).").returns("data", data.clone()),
            A::new("explain", mark("Explain a score"), "Take one item's score apart (latent dimensions, fields, field pairs, cross layers, attention over the history).").int("item", "Item id (default: the best item).").returns("data", data.clone()),
            A::new("select", mark("Select an item"), "Select an item: its nearest items and its place on the map.").int("item", "Item id.").req().returns("data", data.clone()),
            A::new("tab", mark("Show a side panel"), "Side panel: top (nearest items and history), explain, or map.").str("tab", "top | explain | map").req(),
            A::new("colour", mark("Colour the item map"), "Colour the item map by k-means cluster or first genre.").str("by", "cluster | genre").req(),
            A::new("read", mark("Read the recommendations"), "The last answer: top items with scores, the explanation, the nearest items.").read_only().returns("data", data),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let k = args.get("k").and_then(Json::as_i64).map(|v| v.clamp(1, 50) as usize);
        match action {
            "user" => {
                self.user = args.get("id").and_then(Json::as_i64).map(|v| v.max(0) as usize);
                self.typed = false;
                self.k = k.unwrap_or(self.k);
                self.selected = None;
                Some(format!("user {:?}", self.user))
            }
            "history" => {
                self.history_text = args.get("items").and_then(Json::as_str)?.to_string();
                self.typed = true;
                self.k = k.unwrap_or(self.k);
                self.selected = None;
                Some(format!("history {}", self.history_text))
            }
            "explain" => {
                self.selected = args.get("item").and_then(Json::as_i64).map(|v| v.max(0) as usize).or(self.selected);
                self.tab = Tab::Explain;
                Some("explain".into())
            }
            "select" => {
                self.selected = args.get("item").and_then(Json::as_i64).map(|v| v.max(0) as usize);
                Some(format!("item {:?}", self.selected))
            }
            "tab" => {
                self.tab = args.get("tab").and_then(Json::as_str).and_then(Tab::parse).unwrap_or(self.tab);
                Some(format!("{:?}", self.tab))
            }
            "colour" => {
                self.by_genre = args.get("by").and_then(Json::as_str) == Some("genre");
                Some(if self.by_genre { "genre" } else { "cluster" }.into())
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn data(&self, ctx: &Ctx) -> Json {
        let mut j = obj! { "user" => self.user.map(|u| u as i64), "typed_history" => self.typed.then(|| self.history_text.clone()), "k" => self.k as i64, "tab" => format!("{:?}", self.tab).to_lowercase() };
        let run = ctx.model.as_ref().and_then(|m| m.rec.as_ref()).and_then(|jb| jb.result.as_ref()).and_then(|r| r.as_ref().ok()).cloned();
        if let (Some(run), Some(a)) = (run, self.answer()) {
            j.insert("model", run.model.summary());
            j.insert("dataset", run.data.as_ref().map(|d| d.name.clone()));
            j.insert("history", Json::Array(a.query.history.iter().map(|&i| Json::from(i as i64)).collect()));
            j.insert("top", Json::Array(a.top.iter().map(|(i, s)| obj! { "item" => *i as i64, "title" => run.title(*i), "score" => *s as f64 }).collect()));
            j.insert("nearest", Json::Array(a.near.iter().map(|(i, s)| obj! { "item" => *i as i64, "title" => run.title(*i), "cosine" => *s as f64 }).collect()));
            if let Some(e) = &a.explain {
                j.insert("explanation", obj! {
                    "item" => e.item as i64, "title" => run.title(e.item), "score" => e.score as f64, "exact" => e.exact,
                    "parts" => Json::Array(e.parts.iter().map(|p| obj! { "kind" => format!("{:?}", p.kind).to_lowercase(), "name" => p.name.clone(), "value" => p.value as f64 }).collect()),
                    "attention" => Json::Array(e.attention.iter().map(|&w| Json::from(w as f64)).collect()),
                });
            }
            j.insert("seconds", a.seconds);
        }
        j
    }
    fn context(&self, ctx: &Ctx) -> String {
        format!("Recommend view (recommender). {}", self.data(ctx).to_compact().chars().take(1500).collect::<String>())
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        if crate::components::remote::run_choice(ui, ctx, r) {
            return;
        }
        let Some(m) = ctx.model.as_mut() else { return };
        let Some(run) = loading(ui, r, m.rec(), &tr("Loading the recommender")) else { return };
        if self.user.is_none() && !self.typed {
            self.user = run.users.first().copied();
        }
        let (bar, rest) = r.take_top(40.0);
        let bar = crate::components::header::ask_chip(ui, bar);
        let bar = bar.pad(0.0, 3.0, 4.0, 3.0);
        // The three words of the tabs need the most room.
        let mut x = bar.x;
        let cols = [0.2, 0.24, 0.14, 0.42].map(|share| {
            let w = (bar.w - 30.0) * share;
            x += w + 10.0;
            Rect::new(x - w - 10.0, bar.y, w, bar.h)
        });
        // Who: a user slider, or a typed history.
        if !run.users.is_empty() && !self.typed {
            let pos = run.users.iter().position(|&u| Some(u) == self.user).unwrap_or(0);
            let mut v = pos as f32;
            ui.label(Rect::new(cols[0].x, cols[0].y - 2.0, cols[0].w, 12.0), &trf("user {} · {} items rated", &[&run.users[pos], &run.user_query(run.users[pos]).history.len()]), 9.0, Font::Mono, c(MUTED));
            if ui.slider(id("rec-user"), cols[0].pad(0.0, 10.0, 0.0, 0.0), &mut v, 0.0, (run.users.len().max(2) - 1) as f32) {
                self.user = run.users.get(v.round() as usize).copied();
                self.selected = None;
            }
        }
        let ph = tr("type items: ids or titles, comma-separated");
        let hist_r = if run.users.is_empty() || self.typed { Rect::new(cols[0].x, cols[0].y, cols[0].w + cols[1].w + 8.0, cols[0].h) } else { cols[1] };
        if ui.text_field(id("rec-history"), hist_r, &mut self.history_text, &ph) {
            self.typed = !self.history_text.trim().is_empty();
            self.selected = None;
        }
        let mut kv = self.k as f32;
        ui.label(Rect::new(cols[2].x, cols[2].y - 2.0, cols[2].w, 12.0), &trf("top {}", &[&self.k]), 9.0, Font::Mono, c(MUTED));
        if ui.slider(id("rec-k"), cols[2].pad(0.0, 10.0, 0.0, 0.0), &mut kv, 1.0, 30.0) {
            self.k = kv.round() as usize;
        }
        let tabs = [tr("top items"), tr("explain"), tr("item map")];
        let refs: Vec<&str> = tabs.iter().map(String::as_str).collect();
        let at = [Tab::Top, Tab::Explain, Tab::Map].iter().position(|t| *t == self.tab).unwrap_or(0);
        if let Some(k) = ui.segmented(cols[3], &refs, at) {
            self.tab = [Tab::Top, Tab::Explain, Tab::Map][k];
        }
        let key = self.key();
        if self.job.as_ref().is_none_or(|(k, _)| *k != key) {
            let q = self.query(&run);
            let (k, sel) = (self.k, self.selected);
            let r2: Arc<RecRun> = run.clone();
            self.job = Some((key, Job::spawn_model(move |_| r2.answer(&q, k, sel)).named(&tr("Recommend"))));
        }
        let a = match self.job.as_mut().map(|(_, j)| j.done().cloned()) {
            Some(Some(Ok(a))) => a,
            Some(Some(Err(e))) => return super::error(ui, rest, &e),
            _ => {
                if let Some(prev) = self.answer().cloned() {
                    prev
                } else {
                    ui.state.animating = true;
                    return super::working(ui, rest, &tr("Recommend"), 0.4);
                }
            }
        };
        let who = match a.query.user {
            Some(u) if !self.typed => trf("user {}", &[&u]),
            _ => trf("{} items of history", &[&a.query.history.len()]),
        };
        let data = run.data.as_ref().map(|d| format!("{} · {} items", d.name, run.model.items)).or_else(|| run.data_note.clone()).unwrap_or_else(|| trf("{} items", &[&run.model.items]));
        let items = [(mark("Model"), run.model.summary()), (mark("Data"), data), (mark("User"), who), (mark("Took"), format!("{:.1} ms", a.seconds * 1000.0))];
        let inner = stage(ui, rest.pad(0.0, 8.0, 0.0, 0.0), &items, &tr("ready"), false);
        let (lr, sr) = inner.take_left(inner.w * 0.52);
        self.top_list(ui, lr, &run, &a);
        self.side(ui, sr.pad(10.0, 0.0, 0.0, 0.0), &run, &a);
    }
}
