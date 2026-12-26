//! The model's vocabulary: where its tokens sit in its embedding space, and how text is cut into tokens.

use modeldive_core::Json;
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts::{self, Orbit};
use modeldive_ui::{id, Font, Ui};

use crate::lang::{mark, tr, trf};
use super::{empty, error, header, working, View};
use crate::jobs::Job;
use crate::util::{self, arr, f, floats, s};
use crate::Ctx;

#[derive(Default)]
pub struct Embeddings {
    table: Option<String>,
    job: Option<Job<Json>>,
    orbit: Orbit,
    cloud: charts::CloudCache,
    search: String,
    neighbours: Option<Job<Vec<(usize, f64)>>>,
    focus: Option<usize>,
    flat: bool,
    /// The finished projection, read out of its JSON once.
    map: Option<std::sync::Arc<Map>>,
    /// A search or focus asked for through `act`, carried out once the map is ready.
    pending: Option<Pending>,
}

enum Pending {
    Find(String),
    Row(usize),
}

/// A finished projection, ready to draw every frame without touching the JSON again.
struct Map {
    points: Vec<[f32; 3]>,
    flat: Vec<(f32, f32)>,
    norms: Vec<f32>,
    labels: Vec<String>,
    index: Vec<usize>,
    lo: f32,
    hi: f32,
}

impl Map {
    fn read(j: &Json) -> Map {
        let (xs, ys, zs) = (floats(j, "x"), floats(j, "y"), floats(j, "z"));
        let norms = floats(j, "norm");
        let labels: Vec<String> = arr(j, "label").iter().map(|v| v.as_str().unwrap_or("").to_string()).collect();
        let index: Vec<usize> = arr(j, "index").iter().filter_map(Json::as_i64).map(|v| v as usize).collect();
        let (lo, hi) = norms.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        let scale = xs.iter().chain(&ys).chain(&zs).map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-6);
        let points: Vec<[f32; 3]> = (0..xs.len().min(ys.len())).map(|i| [xs[i] / scale, ys[i] / scale, zs.get(i).copied().unwrap_or(0.0) / scale]).collect();
        let flat = points.iter().map(|p| (p[0], p[1])).collect();
        Map { points, flat, norms, labels, index, lo, hi }
    }
}

impl View for Embeddings {
    fn name(&self) -> &'static str {
        mark("Embeddings")
    }
    fn group(&self) -> &'static str {
        mark("Model")
    }
    fn hint(&self) -> &'static str {
        mark("Every token as a point: tokens the model treats alike sit close together")
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn context(&self, _ctx: &Ctx) -> String {
        format!("Embeddings of {}; {} rows near the focus.", self.table.as_deref().unwrap_or("the embedding table"), self.focus.map_or("no row chosen".to_string(), |f| format!("row {f} chosen,")))
    }
    fn apply(&mut self, _ctx: &mut Ctx, target: &crate::workspace::Target) {
        // An embedding table chosen in Tensors is the one shown.
        if let Some(t) = &target.tensor {
            if self.table.as_deref() != Some(t) {
                self.table = Some(t.clone());
                self.job = None;
                self.focus = None;
                self.map = None;
            }
        }
    }
    fn reset(&mut self) {
        *self = Embeddings::default();
    }
    fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none()) || self.pending.is_some() || self.neighbours.as_ref().is_some_and(|j| j.result.is_none())
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "table, rows, shown, explained (fraction of spread per direction), layout, focus {row, token}, neighbours [{row, token, similarity}].");
        vec![
            A::new("table", mark("Choose the embedding table"), "Show the rows of another embedding table (a 2-D weight tensor whose rows are tokens or classes) and project them again.").str("name", "The tensor's name (see tensors.list).").req().long().returns("data", data.clone()),
            A::new("find", mark("Find a token in the map"), "Find a token by its text, focus it and list its nearest tokens (cosine similarity of the embedding rows).").str("text", "The token text (exact match first, then contains).").req().long().returns("data", data.clone()),
            A::new("focus", mark("Focus a row"), "Focus one row of the embedding table by its index and list its nearest rows.").int("row", "Row index (token id).").req().range(0.0, 1.0e9).long().returns("data", data.clone()),
            A::new("layout", mark("3D or flat"), "Draw the map in 3D (drag to turn) or flat (the first two directions).").choice("layout", "The layout.", &["3d", "flat"]).req().returns("data", data.clone()),
            A::new("read", mark("Read the map"), "The projection's summary, the focus and its neighbours, as data.").read_only().returns("data", data),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "table" => {
                let t = args.get("name").and_then(Json::as_str)?.to_string();
                self.table = Some(t.clone());
                self.job = None;
                self.focus = None;
                self.map = None;
                self.neighbours = None;
                Some(format!("projecting {t}"))
            }
            "find" => {
                let q = args.get("text").and_then(Json::as_str)?.to_string();
                self.search = q.clone();
                self.pending = Some(Pending::Find(q.clone()));
                Some(format!("looking for \"{q}\""))
            }
            "focus" => {
                let r = args.get("row").and_then(Json::as_i64).filter(|v| *v >= 0)? as usize;
                self.pending = Some(Pending::Row(r));
                Some(format!("focusing row {r}"))
            }
            "layout" => {
                self.flat = args.get("layout").and_then(Json::as_str)? == "flat";
                Some(if self.flat { "flat".into() } else { "3d".into() })
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn data(&self, ctx: &Ctx) -> Json {
        use modeldive_core::obj;
        let j = self.job.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok());
        let tokens = ctx.model.as_ref().and_then(|m| m.tokens.clone());
        let name = |row: usize| tokens.as_ref().and_then(|v| v.get(row)).map(|s| util::visible(s)).unwrap_or_default();
        let map = self.map.as_ref();
        let focus = self.focus.and_then(|i| map.map(|m| (m.index.get(i).copied().unwrap_or(i), m.labels.get(i).cloned().unwrap_or_default())));
        let near: Vec<Json> = self.neighbours.as_ref().and_then(|n| n.result.as_ref()).and_then(|r| r.as_ref().ok()).map(|l| l.iter().map(|(row, sim)| obj! { "row" => *row as i64, "token" => name(*row), "similarity" => *sim }).collect()).unwrap_or_default();
        obj! {
            "table" => self.table.clone(),
            "rows" => j.map(|j| f(j, "rows") as i64),
            "shown" => j.map(|j| f(j, "shown") as i64),
            "explained" => j.map(|j| Json::Array(floats(j, "explained").iter().map(|v| Json::from(*v as f64)).collect())),
            "layout" => if self.flat { "flat" } else { "3d" },
            "focus" => focus.map(|(row, label)| obj! { "row" => row as i64, "token" => util::visible(&label) }),
            "neighbours" => Json::Array(near),
            "ready" => self.map.is_some(),
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let Some(m) = ctx.model.as_ref() else { return };
        let t = ui.theme.clone();
        let source = m.source.clone();
        let tokens = m.tokens.clone();
        if self.table.is_none() {
            let tables = modeldive_analysis::projection::vocabulary_tables(source.as_ref(), tokens.as_deref().map(|v| v.as_slice()));
            self.table = tables.first().map(|t| t.name.clone());
        }
        let Some(table) = self.table.clone() else {
            empty(ui, r, &tr("No embedding table"), &tr("This model has no table of token vectors to place in space."));
            return;
        };
        let body = header(ui, r, &tr("Embeddings"), &tr("Each point is one token: the list of numbers the model starts from when it reads it. Tokens used in the same way end up close together. Drag to turn, scroll to zoom."));
        let job = self.job.get_or_insert_with(|| {
            let source = source.clone();
            let tokens = tokens.clone();
            let table = table.clone();
            Job::spawn(move |p| {
                crate::jobs::with_analysis(p, |progress| modeldive_analysis::projection::project(source.as_ref(), tokens.as_deref().map(|v| v.as_slice()), &table, progress).map_err(|e| e.to_string()))
            })
        });
        let j = match job.done() {
            None => {
                let (k, msg) = job.progress.get();
                working(ui, body, &format!("{}…", if msg.is_empty() { tr("Finding the main directions") } else { msg.clone() }), k);
                return;
            }
            Some(Err(e)) => {
                error(ui, body, &e.clone());
                return;
            }
            Some(Ok(j)) => j.clone(),
        };
        let map = self.map.get_or_insert_with(|| std::sync::Arc::new(Map::read(&j))).clone();
        let (points, norms, labels, index, nlo, nhi) = (&map.points, &map.norms, &map.labels, &map.index, map.lo, map.hi);
        let (side, view) = body.take_right(300.0);
        let view = view.pad(0.0, 0.0, 14.0, 0.0);
        let near: Vec<usize> = self.neighbours.as_mut().and_then(|n| n.ok().cloned()).unwrap_or_default().iter().filter_map(|(row, _)| index.iter().position(|&x| x == *row)).collect();
        let focus = self.focus;
        let color = |i: usize| {
            if Some(i) == focus {
                t.critical
            } else if near.contains(&i) {
                t.warning
            } else {
                t.sequential(0.25 + 0.75 * (norms.get(i).copied().unwrap_or(0.0) - nlo) / (nhi - nlo).max(1e-6))
            }
        };
        let label = |i: usize| trf("{}\nrow {} · length {}", &[&util::visible(labels.get(i).map(String::as_str).unwrap_or("")), &index.get(i).copied().unwrap_or(i), &util::num(norms.get(i).copied().unwrap_or(0.0) as f64)]);
        let hovered = if self.flat {
            ui.card(view);
            charts::scatter(ui, view.inset(4.0), &map.flat, &color, &label)
        } else {
            {
            // The colours change with the focus and its neighbours.
            let version = focus.map_or(0, |f| f as u64 + 1) ^ ((near.len() as u64) << 32) ^ (std::sync::Arc::as_ptr(&map) as u64);
            charts::cloud3d_cached(ui, id("embed3d"), view, &mut self.orbit, &mut self.cloud, version, points, &color, &label)
        }
        };
        match self.pending.take() {
            Some(Pending::Find(q)) => {
                let q = q.trim().to_lowercase();
                if let Some(i) = labels.iter().position(|l| util::visible(l).trim().to_lowercase() == q).or_else(|| labels.iter().position(|l| l.to_lowercase().contains(&q))) {
                    self.focus = Some(i);
                    self.neighbours = Some(nearest(m, &table, index.get(i).copied().unwrap_or(i)));
                } else {
                    let msg = trf("No token like “{}” among the points shown", &[&q]);
                    ctx.notice_kind = Some((modeldive_ui::NoticeKind::Warning, msg.clone()));
                    ctx.notice = Some((msg, 0.0));
                }
            }
            Some(Pending::Row(row)) => {
                self.focus = index.iter().position(|&x| x == row);
                self.neighbours = Some(nearest(m, &table, row));
            }
            None => {}
        }
        if let (Some(h), true) = (hovered, ui.input.double) {
            self.focus = Some(h);
            self.neighbours = Some(nearest(m, &table, index.get(h).copied().unwrap_or(h)));
        }

        // Open with one token chosen, so its neighbours can be read at once.
        if self.neighbours.is_none() && self.focus.is_none() {
            let long = |l: &String| util::visible(l).trim().chars().filter(|c| c.is_alphabetic()).count();
            let first = labels.iter().position(|l| util::visible(l).trim().eq_ignore_ascii_case("the")).or_else(|| labels.iter().position(|l| long(l) > 2)).or_else(|| labels.iter().position(|l| util::visible(l).trim() == "a")).or_else(|| labels.iter().position(|l| long(l) > 0));
            if let Some(i) = first {
                self.focus = Some(i);
                self.neighbours = Some(nearest(m, &table, index.get(i).copied().unwrap_or(i)));
            }
        }

        // Side panel: view choice, search, neighbours.
        let mut y = side.y;
        modeldive_ui::audit::bind("layout");
        if let Some(k) = super::segmented(ui, Rect::new(side.x, y, side.w, 30.0), &["3D", mark("Flat")], self.flat as usize) {
            self.flat = k == 1;
        }
        y += 42.0;
        ui.label(Rect::new(side.x, y, side.w, 18.0), &trf("Table: {}", &[&table]), 11.5, Font::Regular, t.muted);
        y += 22.0;
        let explained = floats(&j, "explained");
        if !explained.is_empty() {
            let total: f32 = explained.iter().sum();
            ui.label(Rect::new(side.x, y, side.w, 18.0), &trf("Shown directions explain {}% of the spread", &[&format!("{:.1}", total * 100.0)]), 12.0, Font::Regular, t.ink2);
            y += 24.0;
        }
        ui.label(Rect::new(side.x, y, side.w, 18.0), &trf("{} of {} tokens shown", &[&util::thousands(f(&j, "shown") as u64), &util::thousands(f(&j, "rows") as u64)]), 12.0, Font::Regular, t.muted);
        y += 30.0;
        modeldive_ui::audit::bind("find");
        if ui.text_field(id("embed-search"), Rect::new(side.x, y, side.w, 32.0), &mut self.search, &tr("Find a token…")) {
            let q = self.search.trim().to_lowercase();
            if let Some(i) = labels.iter().position(|l| util::visible(l).trim().to_lowercase() == q).or_else(|| labels.iter().position(|l| l.to_lowercase().contains(&q))) {
                self.focus = Some(i);
                self.neighbours = Some(nearest(m, &table, index.get(i).copied().unwrap_or(i)));
            }
        }
        y += 40.0;
        ui.label(Rect::new(side.x, y, side.w, 18.0), &tr("Double-click a point, or search, to see its nearest tokens."), 11.5, Font::Regular, t.muted);
        y += 28.0;
        if let Some(n) = self.neighbours.as_mut() {
            match n.done() {
                None => working(ui, Rect::new(side.x, y, side.w, 30.0), &tr("Finding neighbours"), 0.0),
                Some(Err(e)) => {
                    let e = e.clone();
                    ui.paragraph(Rect::new(side.x, y, side.w, 60.0), &e, 12.0, Font::Regular, t.critical);
                }
                Some(Ok(list)) => {
                    let list = list.clone();
                    let all_tokens = tokens.clone();
                    if let Some(fi) = self.focus {
                        ui.label(Rect::new(side.x, y, side.w, 22.0), &trf("Nearest to “{}”", &[&util::visible(labels.get(fi).map(String::as_str).unwrap_or(""))]), 13.0, Font::Bold, t.ink);
                        y += 28.0;
                    }
                    for (row, sim) in list.iter().take(((side.bottom() - y) / 24.0).max(0.0) as usize) {
                        let name = all_tokens.as_ref().and_then(|v| v.get(*row)).map(|s| util::visible(s)).unwrap_or_else(|| trf("row {}", &[&row]));
                        ui.label(Rect::new(side.x, y, side.w - 60.0, 22.0), &name, 12.5, Font::Mono, t.ink);
                        ui.label_right(Rect::new(side.x, y, side.w, 22.0), &format!("{sim:.3}"), 12.0, Font::Regular, t.ink2);
                        y += 24.0;
                    }
                }
            }
        }
        let _ = s(&j, "method");
    }
}

fn nearest(m: &crate::Opened, table: &str, row: usize) -> Job<Vec<(usize, f64)>> {
    let source = m.source.clone();
    let table = table.to_string();
    Job::spawn(move |_| modeldive_analysis::projection::nearest_rows(source.as_ref(), &table, row as u64, 24).map_err(|e| e.to_string()))
}
