//! Comparing two models tensor by tensor, and explaining how a model is trained, with code.

use crate::lang::{mark, tr, tr_s, trf};
use std::sync::Arc;

use modeldive_core::{Json, Source};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::{empty, error, header, working, View};
use crate::components::stagecraft;
use crate::jobs::Job;
use crate::util::{self, arr, f, s};
use crate::Ctx;

/// Other models in the folder of the open one, newest first: `(name, path, bytes)`.
pub(crate) fn beside(open: &std::path::Path) -> Vec<(String, std::path::PathBuf, u64)> {
    let Some(dir) = open.parent() else { return Vec::new() };
    let is_dir = open.is_dir();
    let mut out: Vec<(std::time::SystemTime, String, std::path::PathBuf, u64)> = Vec::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten().take(400) {
        let p = e.path();
        let name = e.file_name().to_string_lossy().to_string();
        if p == open || name.starts_with('.') || name.contains(".optim.") || p.is_dir() != is_dir {
            continue;
        }
        let size = if is_dir {
            let weights = |q: &std::path::Path| q.extension().is_some_and(|x| x == "safetensors" || x == "gguf") && !q.to_string_lossy().contains(".optim.");
            std::fs::read_dir(&p).into_iter().flatten().flatten().filter(|f| weights(&f.path())).filter_map(|f| f.metadata().ok()).map(|m| m.len()).sum()
        } else if p.extension() == open.extension() {
            e.metadata().map(|m| m.len()).unwrap_or(0)
        } else {
            0
        };
        if size > 0 {
            out.push((e.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), name, p, size));
        }
    }
    out.sort_by_key(|x| std::cmp::Reverse(x.0));
    out.into_iter().take(5).map(|(_, n, p, s)| (n, p, s)).collect()
}

/// `(layer, mean relative change)` of the shared tensors, in layer order.
fn by_layer(tensors: &[Json]) -> Vec<(usize, f64)> {
    let mut sums: std::collections::BTreeMap<usize, (f64, usize)> = Default::default();
    for r in tensors {
        if let Some(l) = super::model::layer_of(s(r, "name")) {
            let e = sums.entry(l).or_default();
            e.0 += f(r, "relative_change");
            e.1 += 1;
        }
    }
    sums.into_iter().map(|(l, (v, n))| (l, v / n.max(1) as f64)).collect()
}

/// What the comparison says, in a sentence.
fn verdict(j: &Json) -> String {
    let rows = arr(j, "tensors");
    if rows.is_empty() {
        return tr("They share no tensor of the same name and shape: two different designs.");
    }
    if f(j, "changed") == 0.0 {
        return tr("Every shared tensor is the same: two copies of one model.");
    }
    let mut cos: Vec<f64> = rows.iter().map(|r| f(r, "cosine")).collect();
    cos.sort_by(f64::total_cmp);
    let mid = cos[cos.len() / 2];
    if mid > 0.98 {
        tr("Very close: one is a light change of the other, such as a fine-tune or a conversion.")
    } else if mid > 0.6 {
        tr("Related, but far apart: more training, a merge or strong rounding.")
    } else {
        tr("Same design, unrelated weights: they were trained apart, or from different starts.")
    }
}


#[derive(Default)]
pub struct Compare {
    other: Option<String>,
    other_input: String,
    beside: Option<(std::path::PathBuf, Vec<(String, std::path::PathBuf, u64)>)>,
    job: Option<Job<Json>>,
    waiting: bool,
    filter: String,
    table: crate::components::table::Table,
    /// When the result shown came: its picture rises from then.
    since: Option<f64>,
    /// Whether the list of every tensor is open under the picture.
    listing: bool,
}

impl View for Compare {
    /// The run recorded while it formed, as curves in the headset (6p).
    fn scene(&self, _ctx: &Ctx) -> Option<crate::xr::scene::Scene> {
        crate::recordings::view_scene(self.name())
    }
    fn name(&self) -> &'static str {
        mark("Compare")
    }
    fn group(&self) -> &'static str {
        mark("Compare")
    }
    fn hint(&self) -> &'static str {
        mark("Put two models side by side: which tensors changed, by how much, and which are the same")
    }
    fn context(&self, _ctx: &Ctx) -> String {
        match (&self.other, self.job.as_ref().and_then(|j| j.result.as_ref())) {
            (Some(o), Some(Ok(j))) => format!("Comparing with {o}: {}", j.to_compact().chars().take(1500).collect::<String>()),
            (Some(o), _) => format!("Comparing with {o}: working."),
            _ => "Compare view: no second model chosen.".into(),
        }
    }
    fn reset(&mut self) {
        self.job = None;
    }
    fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none())
    }
    fn wants_path(&self) -> bool {
        self.waiting
    }
    fn cancel_path(&mut self) {
        self.waiting = false;
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "other, changed, identical, only_in_a, only_in_b, sampled, filter, tensors [{name, relative_change, cosine, max_abs_diff}] (filtered, largest change first, at most 500).");
        vec![
            A::new("with", mark("Compare with a model"), "Compare the open model tensor by tensor with a second model (a fine-tune, merge or another checkpoint): a file, folder or hf://owner/repo.").path("path", "The second model.").req().long().returns("data", data.clone()),
            A::new("filter", mark("Filter tensors"), "Only list tensors whose names contain these words.").str("text", "Words (empty: all).").req().returns("data", data.clone()),
            A::new("read", mark("Read the comparison"), "The comparison's counts and the changed tensors, as data.").read_only().returns("data", data),
            A::new("open", mark("Open a tensor elsewhere"), "Open one compared tensor in Tensors, Health or (for a layer) Attention.").str("tensor", "The tensor's name.").req().choice("view", "Where to open it.", &["Tensors", "Health", "Attention"]),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "with" => {
                let p = args.get("path").and_then(Json::as_str)?.to_string();
                ctx.model.as_ref()?;
                self.path_chosen(ctx, &p);
                Some(format!("comparing with {p}"))
            }
            "filter" => {
                self.filter = args.get("text").and_then(Json::as_str)?.to_string();
                Some(format!("filter \"{}\"", self.filter))
            }
            "read" => Some("read".into()),
            "open" => {
                let name = args.get("tensor").and_then(Json::as_str)?.to_string();
                let view = args.get("view").and_then(Json::as_str).unwrap_or("Tensors").to_string();
                let mut target = crate::workspace::Target::new().tensor(&name);
                target.layer = super::model::layer_of(&name);
                ctx.open_in(&view, target);
                Some(format!("opening {name} in {view}"))
            }
            _ => None,
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        use modeldive_core::obj;
        let Some(Ok(j)) = self.job.as_ref().and_then(|j| j.result.as_ref()) else {
            return obj! { "other" => self.other.clone(), "ready" => false, "filter" => self.filter.clone() };
        };
        let words: Vec<String> = self.filter.to_lowercase().split_whitespace().map(String::from).collect();
        let mut rows: Vec<Json> = arr(j, "tensors").iter().filter(|r| words.iter().all(|w| s(r, "name").to_lowercase().contains(w))).cloned().collect();
        rows.sort_by(|a, b| f(b, "relative_change").total_cmp(&f(a, "relative_change")));
        rows.truncate(500);
        obj! {
            "other" => self.other.clone(), "ready" => true, "filter" => self.filter.clone(),
            "changed" => f(j, "changed") as i64, "identical" => f(j, "identical") as i64,
            "only_in_a" => Json::Array(arr(j, "only_in_a").to_vec()), "only_in_b" => Json::Array(arr(j, "only_in_b").to_vec()),
            "sampled" => j.get("sampled").and_then(Json::as_bool).unwrap_or(false), "tensors" => Json::Array(rows),
        }
    }
    fn path_chosen(&mut self, ctx: &mut Ctx, path: &str) {
        self.waiting = false;
        self.other = Some(path.to_string());
        let Some(m) = ctx.model.as_ref() else { return };
        let a = m.source.clone();
        let path = path.to_string();
        self.job = Some(Job::spawn(move |p| {
            // The other model may be on Hugging Face too (hf://owner/repo or a Hub URL).
            let path = match modeldive_core::remote::hub::resolve(&path, &|_, _| {}) {
                Some(r) => r.map_err(|e| crate::remote::explain(&e))?,
                None => std::path::PathBuf::from(&path),
            };
            let b: Arc<dyn Source> = Arc::from(modeldive_core::open(&path).map_err(|e| e.to_string())?);
            crate::jobs::with_analysis(p, |progress| modeldive_analysis::scan::diff(a.as_ref(), b.as_ref(), progress).map_err(|e| e.to_string()))
        }).named(&tr("Comparing two models")));
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        // MODELDIVE_COMPARE=path: compare with that model straight away (snapshots, tests).
        if self.other.is_none() && ctx.model.is_some() {
            if let Ok(p) = std::env::var("MODELDIVE_COMPARE") {
                self.path_chosen(ctx, &p);
            }
        }
        let t = ui.theme.clone();
        let body = header(ui, r, &tr("Compare"), &tr("Choose a second model with the same tensors (a fine-tune, a merge, another checkpoint) to see what changed."));
        let choose_l = tr_s(if self.other.is_some() { mark("Compare with another…") } else { mark("Choose a model to compare…") });
        let choose_w = (ui.button_width(choose_l) + 6.0).max(196.0).min(body.w);
        if ui.button(ui.at(body, 0.0, choose_w, body.y, 34.0), choose_l, ButtonKind::Primary) {
            self.waiting = true;
            modeldive_ui::request_open(true);
        }
        let mut bar_h = 48.0f32;
        if let Some(o) = &self.other {
            let demo_l = tr_s("Load built-in demo model");
            let demo_w = ui.button_width(demo_l) + 4.0;
            let mut x = choose_w + 10.0;
            if x + demo_w + 120.0 < body.w {
                let dr = ui.at(body, x, demo_w, body.y, 34.0);
                if ui.button(dr, demo_l, ButtonKind::Normal) {
                    match crate::demo_model::ensure() {
                        Ok(dir) => {
                            let p = dir.display().to_string();
                            self.path_chosen(ctx, &p);
                            return;
                        }
                        Err(e) => ctx.notify(modeldive_ui::NoticeKind::Error, e),
                    }
                }
                x += demo_w + 12.0;
            }
            ui.label(ui.at(body, x, (body.w - x).max(40.0), body.y, 34.0), o, 12.5, Font::Mono, t.ink2);
        } else {
            let demo_l = tr_s("Load built-in demo model");
            let demo_w = (ui.button_width(demo_l) + 4.0).min(body.w);
            let (dx, dy) = if choose_w + 10.0 + demo_w <= body.w {
                (choose_w + 10.0, body.y)
            } else {
                bar_h = 88.0;
                (0.0, body.y + 40.0)
            };
            let dr = ui.at(body, dx, demo_w, dy, 34.0);
            if ui.button(dr, demo_l, ButtonKind::Normal) {
                match crate::demo_model::ensure() {
                    Ok(dir) => {
                        let p = dir.display().to_string();
                        self.path_chosen(ctx, &p);
                        return;
                    }
                    Err(e) => ctx.notify(modeldive_ui::NoticeKind::Error, e),
                }
            }
            if ui.hover(dr) {
                ui.tooltip(dr, tr_s("Compare against ModelDive's built-in instant <1 MB Transformer"));
            }
        }
        let area = body.pad(0.0, bar_h, 0.0, 0.0);
        if self.job.is_none() {
            // 1-click starter links & direct Hugging Face / path input when model B is not chosen yet.
            let inner_w = 660.0f32.min(area.w).max(200.0);
            let mut y = area.y + 2.0;
            let go_l = tr_s("Compare");
            let gw = (ui.button_width(go_l) + 6.0).min(inner_w * 0.35);
            let fw = (inner_w - gw - 8.0).max(120.0);
            let enter = ui.text_field(
                id("cmp-other-input"),
                ui.at(area, 0.0, fw, y, 32.0),
                &mut self.other_input,
                tr_s("Paste a local path, hf://owner/repo, or huggingface.co link"),
            );
            let can_go = !self.other_input.trim().is_empty();
            if (ui.button_enabled(ui.at(area, fw + 8.0, gw, y, 32.0), go_l, ButtonKind::Normal, can_go) || enter) && can_go {
                let target = self.other_input.trim().to_string();
                self.path_chosen(ctx, &target);
                return;
            }
            y += 50.0;
            // Models that stand beside the open one: an earlier checkpoint, a converted copy.
            let here = ctx.model.as_ref().map(|m| m.path.clone()).unwrap_or_default();
            if self.beside.as_ref().is_none_or(|b| b.0 != here) {
                let list = beside(&here);
                self.beside = Some((here, list));
            }
            let list = self.beside.as_ref().map(|b| b.1.clone()).unwrap_or_default();
            let mut pick = None;
            if !list.is_empty() {
                ui.label(ui.at(area, 0.0, inner_w, y, 18.0), &tr("Beside the open model"), 12.5, Font::Bold, t.ink);
                y += 26.0;
                for (k, (name, _, size)) in list.iter().enumerate() {
                    let row = ui.at(area, 0.0, inner_w, y, 36.0);
                    let hov = ui.hover(row);
                    ui.canvas.fill_round_rect(row, 8.0, if hov { t.series.with_alpha(0.14) } else { t.surface });
                    if hov {
                        ui.set_cursor(modeldive_ui::Cursor::Hand);
                    }
                    ui.label(ui.at(row, 14.0, row.w - 120.0, row.y + 9.0, 18.0), name, 12.5, Font::Medium, t.ink);
                    ui.label_right(row.pad(0.0, 9.0, 14.0, 9.0), &util::bytes(*size as f64), 12.0, Font::Regular, t.muted);
                    if ui.clicked(row) | ui.a11y_control(modeldive_ui::a11y::Role::Button, row, name, false) {
                        pick = Some(k);
                    }
                    y += 42.0;
                }
                y += 10.0;
            }
            if let Some(k) = pick {
                let p = list[k].1.display().to_string();
                self.path_chosen(ctx, &p);
                return;
            }
            ui.paragraph(
                ui.at(area, 0.0, inner_w, y, 60.0),
                &tr("The two need the same tensors: a model and its fine-tune, two checkpoints of one run, a merge. You then see which layers moved, how far, and which stayed as they were. A model on Hugging Face is compared from samples, without downloading it."),
                12.5,
                Font::Regular,
                t.muted,
            );
            return;
        }
        let Some(job) = self.job.as_mut() else { return };
        let j = match job.done() {
            None => {
                self.since = None;
                let (k, msg) = job.progress.get();
                return working(ui, area, &format!("{}…", if msg.is_empty() { tr("Comparing") } else { msg.clone() }), k);
            }
            Some(Err(e)) => return error(ui, area, &e.clone()),
            Some(Ok(j)) => j.clone(),
        };
        // The picture: how far each layer moved, as one line over the model's depth, with the
        // layer that moved most marked. It rises from the ground when the result comes.
        let now = ui.input.time;
        let since = *self.since.get_or_insert(now);
        let grow = if now > 0.0 { ((now - since) / 1.8).clamp(0.0, 1.0) as f32 } else { 1.0 };
        if grow < 1.0 {
            ui.state.animating = true;
        }
        // The whole list of tensors is one press away; until then the picture has the page.
        let all = arr(&j, "tensors");
        let (stage, mut list) = if self.listing { area.take_top((area.h * 0.45).max(200.0)) } else { (area, Rect::new(area.x, area.bottom(), area.w, 0.0)) };
        stagecraft::ground(ui, stage);
        let only = |k: &str| arr(&j, k).len().to_string();
        stagecraft::chips(ui, stage, 10.0, &[
            (format!("{} {}", tr("Changed tensors"), util::thousands(f(&j, "changed") as u64)), Some(t.warning), String::new()),
            (format!("{} {}", tr("Identical"), util::thousands(f(&j, "identical") as u64)), None, String::new()),
            (format!("{} {}", tr("Only in this model"), only("only_in_a")), None, String::new()),
            (format!("{} {}", tr("Only in the other"), only("only_in_b")), None, String::new()),
        ]);
        let word = tr("Tensors");
        let bw = ui.button_width(&word).max(90.0);
        if ui.button(ui.at(stage, stage.w - bw - 10.0, bw, stage.y + 8.0, 28.0), &word, if self.listing { ButtonKind::Primary } else { ButtonKind::Normal }) {
            self.listing = !self.listing;
        }
        // The two models face each other: a column for each layer, a cell for each tensor, this
        // model above the line and the other below. A scan runs along them; behind it every cell
        // of the other model takes the heat of how far it moved.
        let plot = stage.pad(20.0, 52.0, 20.0, 66.0);
        let mut said = None;
        if !all.is_empty() && plot.h > 60.0 {
            let mut groups: Vec<(Option<usize>, Vec<&Json>)> = Vec::new();
            for r in all {
                let l = super::model::layer_of(s(r, "name"));
                match groups.iter_mut().find(|g| g.0 == l) {
                    Some(g) => g.1.push(r),
                    None => groups.push((l, vec![r])),
                }
            }
            groups.sort_by_key(|g| g.0.map_or(0, |l| l + 1));
            let n = groups.len();
            let tall = groups.iter().map(|g| g.1.len()).max().unwrap_or(1);
            let colw = (plot.w / n as f32).min(120.0);
            let x0 = (plot.w - colw * n as f32) / 2.0;
            let half = plot.h / 2.0 - 12.0;
            let ch = (half / tall as f32).min(26.0);
            let mid = plot.y + plot.h / 2.0;
            let top = all.iter().map(|r| f(r, "relative_change")).fold(1e-12, f64::max);
            let scan = grow * (n as f32 + 0.5);
            // The layer that moved most has its number marked.
            let most = by_layer(all).into_iter().max_by(|a, b| a.1.total_cmp(&b.1)).map(|l| l.0);
            let names = [ctx.model.as_ref().map(|m| m.name()).unwrap_or_default(), self.other.as_deref().map(|o| std::path::Path::new(o).file_name().map_or(o.to_string(), |n| n.to_string_lossy().to_string())).unwrap_or_default()];
            ui.label(Rect::new(plot.x, plot.y - 4.0, plot.w, 14.0), &names[0], 11.0, Font::Medium, t.ink2);
            ui.label(Rect::new(plot.x, plot.bottom() - 10.0, plot.w, 14.0), &names[1], 11.0, Font::Medium, t.ink2);
            for (g, (layer, rows)) in groups.iter().enumerate() {
                let col = ui.at(plot, x0 + g as f32 * colw, colw, mid, 0.0);
                let lit = ((scan - g as f32) / 0.8).clamp(0.0, 1.0);
                if colw >= 22.0 || g % (30.0 / colw).ceil().max(1.0) as usize == 0 {
                    let label = layer.map_or("·".to_string(), |l| crate::lang::digits(&l.to_string()));
                    ui.label_center(Rect::new(col.x - 10.0, mid - 8.0, colw + 20.0, 16.0), &label, 10.5, if *layer == most { Font::Bold } else { Font::Regular }, if *layer == most { t.warning } else { t.muted });
                }
                for (k, r) in rows.iter().enumerate() {
                    let heat = ((f(r, "relative_change") / top) as f32).sqrt() * lit;
                    let moved = f(r, "relative_change") > 0.0;
                    let cw = (colw - 4.0).max(2.0);
                    let above = Rect::new(col.x + 2.0, mid - 12.0 - (k + 1) as f32 * ch, cw, (ch - 2.0).max(1.5));
                    let below = Rect::new(col.x + 2.0, mid + 12.0 + k as f32 * ch, cw, (ch - 2.0).max(1.5));
                    let rad = (ch / 4.0).min(5.0);
                    ui.canvas.fill_round_rect(above, rad, t.series.with_alpha(0.28));
                    let hot = if moved { t.series.with_alpha(0.28).mix(t.warning, heat.min(0.6) / 0.6).mix(t.critical, ((heat - 0.6) / 0.4).clamp(0.0, 1.0)) } else { t.series.with_alpha(0.28) };
                    ui.canvas.fill_round_rect(below, rad, hot);
                    if ui.hover(above) || ui.hover(below) {
                        ui.canvas.stroke_round_rect(above, rad, 1.6, t.ink);
                        ui.canvas.stroke_round_rect(below, rad, 1.6, t.ink);
                        ui.canvas.line(col.x + colw / 2.0, above.bottom(), col.x + colw / 2.0, below.y, 1.2, t.ink.with_alpha(0.5));
                        said = Some(format!("{} · {} {:.3}% · {} {:.6} · {} {}", s(r, "name"), tr("Relative change"), f(r, "relative_change") * 100.0, tr("Cosine"), f(r, "cosine"), tr("Largest difference"), util::num(f(r, "max_abs_diff"))));
                    }
                }
                if lit > 0.0 && lit < 1.0 {
                    // The scan itself, on the column it is reading.
                    ui.canvas.fill_round_rect(Rect::new(col.x, plot.y + 12.0, colw, plot.h - 24.0), 6.0, t.series.with_alpha(0.12));
                }
            }
            ui.canvas.line(plot.x, mid - 11.0, plot.right(), mid - 11.0, 1.0, t.border.with_alpha(0.6));
            ui.canvas.line(plot.x, mid + 11.0, plot.right(), mid + 11.0, 1.0, t.border.with_alpha(0.6));
            // Pressing the picture reads it again.
            if ui.clicked(plot) && now > 0.0 {
                self.since = Some(now);
            }
        }
        let line = verdict(&j);
        stagecraft::caption(ui, stage, said.as_deref().unwrap_or(&line), &line, 8.0);
        if !self.listing {
            return;
        }
        list = list.pad(0.0, 10.0, 0.0, 0.0);
        if j.get("sampled").and_then(Json::as_bool) == Some(true) {
            let note = trf("A model is on Hugging Face: the first {} values of each tensor were compared, not every value.", &[&util::thousands(4096)]);
            let (n, rest) = list.take_top(26.0);
            ui.label(n, &note, 12.0, Font::Regular, t.warning);
            list = rest;
        }
        let (search, list) = list.take_top(40.0);
        ui.text_field(id("cmp-filter"), search.pad(0.0, 0.0, 0.0, 6.0), &mut self.filter, &tr("Filter tensors"));
        let words: Vec<String> = self.filter.to_lowercase().split_whitespace().map(String::from).collect();
        let rows: Vec<Json> = arr(&j, "tensors").iter().filter(|r| words.iter().all(|w| s(r, "name").to_lowercase().contains(w))).cloned().collect();
        if rows.is_empty() {
            return empty(ui, list, &tr("Nothing to list"), &tr("No shared tensor matches."));
        }
        ui.card(list);
        use crate::components::table::{Column, Value};
        let cols = [Column::new(mark("Tensor"), 0.5).mono(), Column::new(mark("Relative change"), 0.18), Column::new(mark("Cosine"), 0.14).mono(), Column::new(mark("Largest difference"), 0.18).mono()];
        let cell = |r: usize, c: usize| {
            let row = &rows[r];
            match c {
                0 => Value::Text(s(row, "name").to_string()),
                1 => Value::Num(f(row, "relative_change"), format!("{:.3}%", f(row, "relative_change") * 100.0)),
                2 => Value::Num(f(row, "cosine"), format!("{:.6}", f(row, "cosine"))),
                _ => Value::Num(f(row, "max_abs_diff"), util::num(f(row, "max_abs_diff"))),
            }
        };
        // A changed tensor can be looked at in Tensors and Health, and its layer elsewhere.
        let choices = |r: usize| {
            let name = s(&rows[r], "name");
            let mut target = crate::workspace::Target::new().tensor(name);
            target.layer = super::model::layer_of(name);
            let mut out = vec![(mark("Tensors"), target.clone()), (mark("Health"), target.clone())];
            if target.layer.is_some() {
                out.push((mark("Attention"), target));
            }
            out
        };
        self.table.draw(ui, ctx, "cmp-table", list.inset(6.0), &cols, rows.len(), 28.0, &cell, Some(&choices));
    }
}

// ---------------------------------------------------------------------------------------------

#[derive(Default)]
pub struct Code {
    learning: super::learning::Learning,
    code: Option<Job<Json>>,
    logic: Option<Job<Json>>,
    tab: usize,
    /// The first tab was picked for the kind of model open.
    chosen: bool,
}

const CODE_TABS: [&str; 3] = ["step", "words", "code"];

impl View for Code {
    fn name(&self) -> &'static str {
        mark("How it learns")
    }
    fn group(&self) -> &'static str {
        mark("Compare")
    }
    fn hint(&self) -> &'static str {
        mark("Teach the open model one sentence and see what changes; how it was trained, in plain words and as code")
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let done = |j: &Option<Job<Json>>| j.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).cloned();
        let mut s = self.learning.context();
        if let Some(j) = done(&self.logic) {
            s.push_str(&format!("\nIn plain words: {}", j.to_compact().chars().take(1500).collect::<String>()));
        }
        if let Some(j) = done(&self.code).filter(|_| self.tab == 2) {
            s.push_str(&format!("\nTraining code: {}", j.to_compact().chars().take(1500).collect::<String>()));
        }
        s
    }
    fn reset(&mut self) {
        self.learning.reset();
        self.chosen = false;
        self.code = None;
        self.logic = None;
    }
    fn busy(&self) -> bool {
        self.learning.busy() || self.code.as_ref().is_some_and(|j| j.result.is_none()) || self.logic.as_ref().is_some_and(|j| j.result.is_none())
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "tab, step (the last lesson: losses, words, layers, matrices), words (how a model like this learns, in plain words), code (training / fine-tuning code), each once ready.");
        vec![
            super::learning::Learning::action(),
            A::new("tab", mark("A real step, words or code"), "Show a real training step on the open model, how a model like this one learns in plain words, or the code to train or fine-tune it.").choice("tab", "Which.", &CODE_TABS).req().long().returns("data", data.clone()),
            A::new("read", mark("Read the explanation"), "The explanation and the training code (what has been worked out), as data.").read_only().returns("data", data),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "learn" => {
                if !super::learning::covers(ctx) {
                    return Some("a real step is taken with language models only; the words and code tabs explain this kind".into());
                }
                (self.tab, self.chosen) = (0, true);
                Some(self.learning.act(args))
            }
            "tab" => {
                self.chosen = true;
                self.tab = CODE_TABS.iter().position(|t| Some(*t) == args.get("tab").and_then(Json::as_str))?;
                Some(format!("showing {}", CODE_TABS[self.tab]))
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let get = |j: &Option<Job<Json>>| j.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).cloned();
        modeldive_core::obj! { "tab" => CODE_TABS[self.tab], "step" => self.learning.data(), "words" => get(&self.logic), "code" => get(&self.code) }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        if ctx.model.is_none() {
            return;
        }
        let t = ui.theme.clone();
        let body = header(ui, r, &tr("How it learns"), &tr("Learning is a small change to every weight that makes the right next word likelier. Teach the open model one sentence and watch it happen."));
        if !self.chosen {
            // A model without a gradient here opens on the explanation.
            (self.chosen, self.tab) = (true, usize::from(!super::learning::covers(ctx)));
        }
        modeldive_ui::audit::bind("tab");
        if let Some(k) = crate::components::segmented_strip(ui, "learn-tabs", Rect::new(body.x, body.y, body.w, 30.0), &[mark("A real step"), mark("In plain words"), mark("Training code")], self.tab) {
            self.tab = k;
        }
        let area = body.pad(0.0, 42.0, 0.0, 0.0);
        if self.tab == 0 {
            return self.learning.draw(ui, ctx, area);
        }
        let Some(m) = ctx.model.as_ref() else { return };
        let source = m.source.clone();
        let has_tokens = m.tokens.is_some();
        if self.tab == 1 {
            let job = self.logic.get_or_insert_with(|| Job::spawn(move |_| modeldive_analysis::logic::explain(source.as_ref(), has_tokens).map_err(|e| e.to_string())).named(&tr("Explaining the model's logic")));
            let j = match job.done() {
                None => return working(ui, area, &tr("Working it out"), 0.0),
                Some(Err(e)) => return error(ui, area, &e.clone()),
                Some(Ok(j)) => j.clone(),
            };
            let mut open_req: Option<(String, Option<String>)> = None;
            let mut switch_to_code = false;
            let kb = modeldive_analysis::knowledge::knowledge();
            ui.scroll(id("logic"), area, |ui, a| {
                let w = a.w.min(860.0);
                let mut y = a.y;
                y += ui.paragraph(Rect::new(a.x, y, w, 60.0), s(&j, "summary"), 14.0, Font::Regular, t.ink) + 18.0;
                for (i, step) in arr(&j, "steps").iter().enumerate() {
                    let inner_w = (w - 70.0).max(120.0);
                    let text_h = ui.paragraph_height(inner_w, s(step, "text"), 13.0, Font::Regular);
                    let facts = arr(step, "facts");
                    let links = arr(step, "links");
                    let knowledge: Vec<&str> = arr(step, "knowledge").iter().filter_map(Json::as_str).collect();
                    let facts_h = if facts.is_empty() { 0.0 } else { 30.0 };
                    let links_h = if links.is_empty() { 0.0 } else { 28.0 * links.len() as f32 + 4.0 };
                    let know_h = if knowledge.is_empty() { 0.0 } else { 28.0 };
                    let h = 50.0 + text_h + facts_h + links_h + know_h;
                    let card = Rect::new(a.x, y, w, h);
                    ui.card(card);
                    let num = Rect::new(card.x + 16.0, card.y + 14.0, 26.0, 26.0);
                    ui.canvas.fill_circle(num.x + 13.0, num.y + 13.0, 13.0, t.series.with_alpha(0.15));
                    ui.label_center(num, &(i + 1).to_string(), 12.5, Font::Bold, t.series_strong);
                    ui.label(Rect::new(card.x + 54.0, card.y + 14.0, inner_w, 24.0), s(step, "title"), 14.0, Font::Bold, t.ink);
                    ui.paragraph(Rect::new(card.x + 54.0, card.y + 42.0, inner_w, text_h), s(step, "text"), 13.0, Font::Regular, t.ink2);
                    let mut sy = card.y + 46.0 + text_h;
                    if !facts.is_empty() {
                        let mut fx = card.x + 54.0;
                        for fact in facts {
                            let label = format!("{}: {}", s(fact, "label"), s(fact, "value"));
                            if fx + 200.0 > card.right() {
                                break;
                            }
                            fx += ui.badge(fx, sy, &label, t.series_strong) + 8.0;
                        }
                        sy += facts_h;
                    }
                    if !links.is_empty() {
                        for link in links {
                            let tab = s(link, "tab");
                            let lbl = s(link, "label");
                            let tensor = link.get("tensor").and_then(Json::as_str).map(str::to_string);
                            let arrow = if ui.state.rtl { "←" } else { "→" };
                            let text = format!("{arrow} {lbl}");
                            let lw = (ui.text_width(&text, 12.0, Font::Medium) + 16.0).min(inner_w);
                            let lr = Rect::new(card.x + 54.0, sy, lw, 22.0);
                            let hov = ui.hover(lr);
                            ui.canvas.fill_round_rect(lr, 5.0, if hov { t.series.with_alpha(0.18) } else { t.wash });
                            if hov {
                                ui.set_cursor(modeldive_ui::Cursor::Hand);
                            }
                            ui.label_center(lr, &text, 12.0, Font::Medium, if hov { t.series_strong } else { t.ink2 });
                            if ui.clicked(lr) {
                                if tab == "code" {
                                    switch_to_code = true;
                                } else {
                                    open_req = Some((tab.to_string(), tensor));
                                }
                            }
                            sy += 28.0;
                        }
                        sy += 4.0;
                    }
                    if !knowledge.is_empty() {
                        let mut kx = card.x + 54.0;
                        for kid in knowledge {
                            let entry = kb.get(kid);
                            let title = entry.and_then(|e| e.get("title")).and_then(Json::as_str).unwrap_or(kid);
                            let kw = (ui.text_width(title, 11.0, Font::Medium) + 14.0).min(inner_w);
                            if kx + kw > card.right() - 12.0 {
                                break;
                            }
                            let kr = Rect::new(kx, sy, kw, 20.0);
                            let hov = ui.hover(kr);
                            ui.canvas.fill_round_rect(kr, 10.0, if hov { t.series.with_alpha(0.16) } else { t.inset });
                            ui.canvas.stroke_round_rect(kr, 10.0, 1.0, t.border);
                            ui.label_center(kr, title, 11.0, Font::Medium, t.ink2);
                            if hov {
                                if let Some(e) = entry {
                                    let what = e.get("what").and_then(Json::as_str).unwrap_or("");
                                    let meaning = e.get("meaning").and_then(Json::as_str).unwrap_or("");
                                    let tip = if meaning.is_empty() { what.to_string() } else { format!("{what}\n\n{meaning}") };
                                    if !tip.is_empty() {
                                        ui.tooltip(kr, &tip);
                                    }
                                }
                            }
                            kx += kw + 6.0;
                        }
                    }
                    y += h + 12.0;
                }
                y - a.y
            });
            if switch_to_code {
                self.tab = 2;
            } else if let Some((tab, tensor)) = open_req {
                let view = match tab.as_str() {
                    "overview" => "Overview",
                    "architecture" => "Architecture",
                    "weights" => "Tensors",
                    "health" => "Health",
                    "map" => "Weight map",
                    "experts" => "Experts",
                    "live" => "Live",
                    _ => "Overview",
                };
                let mut target = crate::workspace::Target::new();
                if let Some(tn) = tensor {
                    target.layer = super::model::layer_of(&tn);
                    target = target.tensor(&tn);
                }
                ctx.open_in(view, target);
            }
        } else {
            let job = self.code.get_or_insert_with(|| Job::spawn(move |_| modeldive_analysis::codegen::generate(source.as_ref()).map_err(|e| e.to_string())).named(&tr("Writing the model as code")));
            let j = match job.done() {
                None => return working(ui, area, &tr("Writing the code"), 0.0),
                Some(Err(e)) => return error(ui, area, &e.clone()),
                Some(Ok(j)) => j.clone(),
            };
            ui.scroll(id("code"), area, |ui, a| {
                let w = a.w.min(980.0);
                let mut y = a.y;
                for note in arr(&j, "notes").iter().filter_map(Json::as_str) {
                    y += ui.paragraph(Rect::new(a.x, y, w, 40.0), &format!("• {note}"), 12.5, Font::Regular, t.ink2) + 4.0;
                }
                y += 10.0;
                for cell in arr(&j, "cells") {
                    let code = s(cell, "code");
                    let lines: Vec<&str> = code.lines().collect();
                    let explain_h = ui.paragraph_height(w - 32.0, s(cell, "explain"), 12.5, Font::Regular);
                    let code_h = lines.len() as f32 * 17.0 + 20.0;
                    let h = 46.0 + explain_h + code_h + 14.0;
                    let card = Rect::new(a.x, y, w, h);
                    ui.card(card);
                    ui.label(Rect::new(card.x + 16.0, card.y + 12.0, w - 120.0, 22.0), s(cell, "title"), 14.0, Font::Bold, t.ink);
                    if ui.button(Rect::new(card.right() - 86.0, card.y + 10.0, 70.0, 26.0), &tr("Copy"), ButtonKind::Normal) {
                        ui.state.clipboard_out = Some(code.to_string());
                    }
                    ui.paragraph(Rect::new(card.x + 16.0, card.y + 40.0, w - 32.0, explain_h), s(cell, "explain"), 12.5, Font::Regular, t.ink2);
                    let cr = Rect::new(card.x + 16.0, card.y + 46.0 + explain_h, w - 32.0, code_h);
                    ui.canvas.fill_round_rect(cr, 6.0, t.wash);
                    for (k, line) in lines.iter().enumerate() {
                        let ly = cr.y + 10.0 + k as f32 * 17.0;
                        if ly > ui.canvas.clip_rect().bottom() || ly + 17.0 < ui.canvas.clip_rect().y {
                            continue;
                        }
                        let color = if line.trim_start().starts_with('#') { t.muted } else { t.ink };
                        ui.text.draw(ui.canvas, line, cr.x + 12.0, ly + 12.5, 12.0, Font::Mono, color);
                    }
                    y += h + 12.0;
                }
                y - a.y
            });
        }
    }
}
