//! Failures: the failure explorer over an eval run (ROADMAP E15). Failures clustered by what the
//! model saw (its hidden-state sketch) on a 2-D map, accuracy sliced by every metadata field with
//! 95 % intervals, every example in a table, and an inspector for one example — its choices and
//! probabilities, its metadata, the examples nearest to it — that opens it in Live, Inspect tokens,
//! the logit lens or Attribution. Analysis is `pro::failures` over `pro::eval`'s rows.

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::{empty, error, View};
use crate::lang::{mark, tr, trf};
use crate::pro::{eval, failures};
use crate::util::{arr, f, s};
use crate::workspace::Target;
use crate::Ctx;

const TABS: [&str; 3] = [mark("Clusters"), mark("Slices"), mark("Examples")];
const TAB_IDS: [&str; 3] = ["clusters", "slices", "examples"];

#[derive(Default)]
pub struct Failures {
    run: String,
    rows: Vec<Json>,
    res: Option<Json>,
    err: String,
    tab: usize,
    selected: Option<usize>,
    cluster: Option<usize>,
    only_failures: bool,
    table: crate::components::table::Table,
    started: bool,
    runs: Vec<(String, String)>,
}

fn one_line(p: &str, n: usize) -> String {
    p.replace('\n', " ⏎ ").chars().take(n).collect()
}

impl Failures {
    fn open(&mut self, run: &str) {
        self.err.clear();
        self.selected = None;
        self.cluster = None;
        self.table = Default::default();
        match eval::load_rows(run) {
            Ok((detail, rows)) => {
                self.run = detail.get("record").and_then(Json::as_str).unwrap_or(run).to_string();
                self.res = Some(failures::analyse(&detail, &rows, 0));
                self.rows = rows;
            }
            Err(e) => {
                self.err = e;
                self.res = None;
                self.rows.clear();
            }
        }
    }

    fn refresh_runs(&mut self) {
        self.runs = crate::results::load("eval").iter().rev().take(40).map(|r| (r.id.clone(), format!("{} · {} · {}", r.model, r.title, r.when))).collect();
    }

    fn shown(&self) -> Vec<usize> {
        let fail = failures::failed(&self.rows);
        let members: Option<Vec<usize>> = self.cluster.and_then(|c| self.res.as_ref().and_then(|r| arr(r, "clusters").get(c).map(|cj| arr(cj, "members").iter().filter_map(|m| m.as_i64().map(|v| v as usize)).collect())));
        (0..self.rows.len()).filter(|i| (!self.only_failures || fail[*i]) && members.as_ref().is_none_or(|m| m.contains(i))).collect()
    }

    fn inspector(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        ui.card(r);
        let Some(i) = self.selected.filter(|i| *i < self.rows.len()) else {
            let inner = r.inset(18.0);
            ui.label(Rect::new(inner.x, inner.y, inner.w, 20.0), &tr("Pick an example"), 14.0, Font::Bold, t.ink);
            ui.paragraph(Rect::new(inner.x, inner.y + 28.0, inner.w, 80.0), &tr("Click a point on the map, a cluster's example or a row to see what the model was asked, what it answered, and the examples most like it."), 12.0, Font::Regular, t.ink2);
            return;
        };
        let row = self.rows[i].clone();
        let fail = failures::failed(&self.rows);
        let inner = r.inset(16.0);
        let mut y = inner.y;
        let (col, word) = if fail[i] { (t.critical, tr("Wrong")) } else { (t.good, tr("Right")) };
        ui.label(ui.at(inner, 0.0, inner.w - 90.0, y, 20.0), &trf("Example {}", &[&(i + 1)]), 14.0, Font::Bold, t.ink);
        let bw = ui.text_width(&word, 11.5, Font::Medium) + 14.0;
        let b = ui.at(inner, inner.w - bw, bw, y, 20.0);
        ui.canvas.fill_round_rect(b, 10.0, col.with_alpha(0.16));
        ui.label_center(b, &word, 11.5, Font::Medium, col);
        y += 28.0;
        let prompt = s(&row, "prompt").to_string();
        let ph = 110.0f32.min(inner.bottom() - y - 220.0).max(40.0);
        let pr = Rect::new(inner.x, y, inner.w, ph);
        ui.canvas.fill_round_rect(pr, 6.0, t.inset);
        let shown: String = prompt.chars().take(700).collect();
        ui.paragraph(pr.inset(8.0), &shown, 12.0, Font::Regular, t.ink);
        y += ph + 10.0;
        // Choices with the model's probabilities, or the answer it wrote.
        let choices: Vec<String> = arr(&row, "choices").iter().filter_map(|c| c.as_str().map(String::from)).collect();
        if !choices.is_empty() {
            let probs: Vec<f64> = arr(&row, "probs").iter().filter_map(Json::as_f64).collect();
            let (gold, pred) = (f(&row, "gold") as usize, f(&row, "pred") as usize);
            for (k, c) in choices.iter().enumerate().take(8) {
                let p = probs.get(k).copied().unwrap_or(0.0) as f32;
                let rr = Rect::new(inner.x, y, inner.w, 22.0);
                let lw = inner.w * 0.45;
                let mark_ = if k == gold { "✓ " } else if k == pred { "✗ " } else { "  " };
                ui.label(ui.at(rr, 0.0, lw, y + 2.0, 18.0), &format!("{mark_}{}", one_line(c, 40)), 11.5, if k == gold { Font::Medium } else { Font::Regular }, if k == gold { t.good } else if k == pred { t.critical } else { t.ink2 });
                let bar = ui.at(rr, lw + 6.0, inner.w - lw - 60.0, y + 6.0, 10.0);
                ui.canvas.fill_round_rect(bar, 3.0, t.track);
                let fill = ui.at(bar, 0.0, bar.w * p, bar.y, bar.h);
                ui.canvas.fill_round_rect(fill, 3.0, if k == gold { t.good } else if k == pred { t.critical } else { t.series });
                ui.label(ui.at(rr, inner.w - 50.0, 50.0, y + 2.0, 18.0), &format!("{:.1}%", p * 100.0), 11.0, Font::Mono, t.ink2);
                y += 24.0;
            }
        } else if row.get("output").is_some() {
            let pairs = [(tr("Expected"), arr(&row, "answers").iter().filter_map(Json::as_str).collect::<Vec<_>>().join(" | ")), (tr("Got"), s(&row, "output").to_string())];
            y += super::pairs(ui, Rect::new(inner.x, y, inner.w, 60.0), &pairs);
        } else {
            let pairs = [(tr("Perplexity"), format!("{:.2}", f(&row, "perplexity"))), (tr("Tokens"), format!("{}", f(&row, "tokens")))];
            y += super::pairs(ui, Rect::new(inner.x, y, inner.w, 60.0), &pairs);
        }
        y += 6.0;
        let meta: Vec<(String, String)> = row.get("meta").and_then(Json::as_object).map(|o| o.iter().map(|(k, v)| (k.clone(), v.as_str().unwrap_or("").to_string())).collect()).unwrap_or_default();
        if !meta.is_empty() && y + 30.0 < inner.bottom() - 150.0 {
            let m: Vec<(String, String)> = meta.into_iter().take(4).collect();
            y += super::pairs(ui, Rect::new(inner.x, y, inner.w, 120.0), &m) + 6.0;
        }
        // The nearest examples.
        ui.label(Rect::new(inner.x, y, inner.w, 18.0), &tr("Most similar examples"), 12.0, Font::Bold, t.ink);
        y += 22.0;
        let near = failures::nearest(&self.rows, i, 5);
        for (j, sim) in near {
            if y + 22.0 > inner.bottom() - 40.0 {
                break;
            }
            let rr = Rect::new(inner.x, y, inner.w, 22.0);
            if ui.hover(rr) {
                ui.canvas.fill_round_rect(rr, 4.0, t.wash);
            }
            let ok = !fail[j];
            ui.label(ui.at(rr, 4.0, 20.0, y + 2.0, 18.0), if ok { "✓" } else { "✗" }, 12.0, Font::Bold, if ok { t.good } else { t.critical });
            ui.label(ui.at(rr, 24.0, inner.w - 84.0, y + 2.0, 18.0), &one_line(s(&self.rows[j], "prompt"), 80), 11.5, Font::Regular, t.ink2);
            ui.label(ui.at(rr, inner.w - 56.0, 56.0, y + 2.0, 18.0), &format!("{sim:.2}"), 11.0, Font::Mono, t.muted);
            if ui.clicked(rr) {
                self.selected = Some(j);
            }
            y += 24.0;
        }
        // Open it elsewhere.
        let open = Rect::new(inner.x, inner.bottom() - 28.0, 150.0f32.min(inner.w), 26.0);
        let p = prompt.clone();
        let choices: Vec<crate::components::OpenIn> = vec![("Live", Target::new().prompt(&p).run()), ("Inspect tokens", Target::new().prompt(&p).run()), ("Logit lens", Target::new().prompt(&p).run()), ("Attribution", Target::new().prompt(&p).run())];
        crate::components::open_in_menu(ui, ctx, ui.at(inner, 0.0, open.w, open.y, open.h), None, id("fail-open-in"), &choices);
    }

    fn clusters(&mut self, ui: &mut Ui, r: Rect, res: &Json) {
        let t = ui.theme.clone();
        let map = arr(res, "map");
        let (top, bottom) = r.take_top((r.h - 176.0).max(160.0));
        let top = top.pad(0.0, 0.0, 0.0, 8.0);
        ui.card(top);
        let pts: Vec<(f32, f32)> = map.iter().map(|p| (f(p, "x") as f32, f(p, "y") as f32)).collect();
        let colour = |i: usize| {
            let p = &map[i];
            if p.get("failed").and_then(Json::as_bool) == Some(true) {
                let c = f(p, "cluster");
                if c >= 0.0 { t.palette[c as usize % 8] } else { t.critical }
            } else {
                t.muted.with_alpha(0.45)
            }
        };
        let rows = &self.rows;
        let label = |i: usize| one_line(rows.get(i).map(|r| s(r, "prompt")).unwrap_or(""), 70);
        let plot = top.inset(6.0).pad(0.0, 22.0, 0.0, 0.0);
        ui.label(Rect::new(top.x + 14.0, top.y + 8.0, top.w - 28.0, 16.0), &tr("Every example by what the model saw (grey: right; colour: a failure cluster)"), 11.5, Font::Medium, t.ink2);
        let hovered = charts::scatter(ui, plot, &pts, &colour, &label);
        if let Some(h) = hovered {
            if ui.input.pressed {
                self.selected = Some(h);
            }
        }
        // The clusters, largest first.
        let cl = arr(res, "clusters");
        if cl.is_empty() {
            return empty(ui, bottom, &tr("No failures"), &tr("Every example in this run was answered right."));
        }
        let n = cl.len().min(4);
        let cards = bottom.columns(n, 10.0);
        for (k, c) in cl.iter().enumerate().take(n) {
            let cr = cards[k];
            ui.card(cr);
            if self.cluster == Some(k) {
                ui.canvas.stroke_round_rect(cr, t.radius, 1.5, t.palette[k % 8]);
            }
            let inner = cr.inset(12.0);
            let dot = ui.at(inner, 0.0, 10.0, inner.y + 3.0, 10.0);
            ui.canvas.fill_circle(dot.x + 5.0, dot.y + 5.0, 5.0, t.palette[k % 8]);
            ui.label(ui.at(inner, 16.0, inner.w - 16.0, inner.y, 18.0), &trf("Cluster {} · {} failures", &[&(k + 1), &f(c, "size")]), 12.0, Font::Bold, t.ink);
            let mut y = inner.y + 24.0;
            for m in arr(c, "meta").iter().take(3) {
                ui.label(Rect::new(inner.x, y, inner.w, 16.0), &format!("{} · {:.0}% ({:.0}%)", s(m, "facet"), f(m, "share") * 100.0, f(m, "overall") * 100.0), 11.0, Font::Regular, t.ink2);
                y += 18.0;
            }
            let words: Vec<&str> = arr(c, "words").iter().filter_map(Json::as_str).collect();
            if !words.is_empty() {
                ui.label(Rect::new(inner.x, y, inner.w, 16.0), &words.join(", "), 11.0, Font::Mono, t.muted);
                y += 20.0;
            }
            let rep = f(c, "representative") as usize;
            let rr = Rect::new(inner.x, y, inner.w, (inner.bottom() - y - 30.0).max(18.0));
            ui.paragraph(rr, &one_line(self.rows.get(rep).map(|r| s(r, "prompt")).unwrap_or(""), 160), 11.0, Font::Regular, t.ink);
            let bw = (inner.w / 2.0 - 4.0).max(40.0);
            if ui.button(ui.at(inner, 0.0, bw, inner.bottom() - 24.0, 24.0), &tr("Example"), ButtonKind::Normal) {
                self.selected = Some(rep);
            }
            if ui.button(ui.at(inner, bw + 8.0, bw, inner.bottom() - 24.0, 24.0), &tr("Show all"), ButtonKind::Normal) {
                self.cluster = Some(k);
                self.only_failures = true;
                self.tab = 2;
            }
        }
    }

    fn slices(&mut self, ui: &mut Ui, r: Rect, res: &Json) {
        let t = ui.theme.clone();
        let sl = arr(res, "slices");
        if sl.is_empty() {
            return empty(ui, r, &tr("No slices"), &tr("Add metadata fields to the eval set (source, language, difficulty…) to compare accuracy across them."));
        }
        ui.card(r);
        let inner = r.inset(14.0);
        let overall = f(res, "accuracy") as f32;
        ui.label(Rect::new(inner.x, inner.y, inner.w, 18.0), &tr("Accuracy by slice, worst first, with 95% intervals"), 12.0, Font::Bold, t.ink);
        let lw = (inner.w * 0.36).min(300.0);
        let nw = 60.0;
        let plot_x = lw + nw + 10.0;
        let plot_w = (inner.w - plot_x - 60.0).max(60.0);
        let top = inner.y + 30.0;
        // The overall line.
        let ox = ui.at(inner, plot_x + plot_w * overall, 1.0, top, 1.0).x;
        let rows_fit = ((inner.bottom() - top - 20.0) / 24.0).max(1.0) as usize;
        ui.canvas.line(ox, top - 4.0, ox, top + rows_fit.min(sl.len()) as f32 * 24.0, 1.0, t.axis);
        ui.label(Rect::new(ox - 60.0, inner.bottom() - 16.0, 120.0, 14.0), &trf("overall {}", &[&format!("{:.1}%", overall * 100.0)]), 10.5, Font::Regular, t.muted);
        for (k, sj) in sl.iter().enumerate().take(rows_fit) {
            let y = top + k as f32 * 24.0;
            let rr = Rect::new(inner.x, y, inner.w, 22.0);
            let below = sj.get("below").and_then(Json::as_bool) == Some(true);
            let above = sj.get("above").and_then(Json::as_bool) == Some(true);
            ui.label(ui.at(rr, 0.0, lw, y + 2.0, 18.0), &format!("{} = {}", s(sj, "field"), s(sj, "value")), 11.5, if below { Font::Medium } else { Font::Regular }, if below { t.critical } else { t.ink2 });
            ui.label(ui.at(rr, lw, nw, y + 2.0, 18.0), &crate::util::thousands(f(sj, "rows") as u64), 11.0, Font::Mono, t.muted);
            let (lo, hi, acc) = (f(sj, "lo") as f32, f(sj, "hi") as f32, f(sj, "accuracy") as f32);
            let x0 = ui.at(rr, plot_x + plot_w * lo, 1.0, y, 1.0).x;
            let x1 = ui.at(rr, plot_x + plot_w * hi, 1.0, y, 1.0).x;
            let xa = ui.at(rr, plot_x + plot_w * acc, 1.0, y, 1.0).x;
            let c = if below { t.critical } else if above { t.good } else { t.series };
            ui.canvas.fill_round_rect(Rect::new(x0.min(x1), y + 8.0, (x1 - x0).abs().max(2.0), 6.0), 3.0, c.with_alpha(0.3));
            ui.canvas.fill_circle(xa, y + 11.0, 4.5, c);
            ui.label(ui.at(rr, inner.w - 56.0, 56.0, y + 2.0, 18.0), &format!("{:.1}%", acc * 100.0), 11.0, Font::Mono, t.ink);
            ui.tooltip(rr, trf("{} of {} right; 95% interval {}–{}", &[&format!("{:.0}", acc as f64 * f(sj, "rows")), &f(sj, "rows"), &format!("{:.1}%", lo * 100.0), &format!("{:.1}%", hi * 100.0)]));
        }
    }
}

impl View for Failures {
    fn name(&self) -> &'static str {
        mark("Failures")
    }
    fn group(&self) -> &'static str {
        mark("Test")
    }
    fn hint(&self) -> &'static str {
        mark("Where an eval run goes wrong: failure clusters, accuracy by slice, nearest examples and one example at a time")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let Some(r) = &self.res else { return "Failure explorer: no eval run opened yet (run one in Eval).".into() };
        let cl: Vec<String> = arr(r, "clusters").iter().take(4).map(|c| format!("{} failures ({})", f(c, "size"), arr(c, "meta").iter().map(|m| s(m, "facet").to_string()).collect::<Vec<_>>().join(", "))).collect();
        let worst: Vec<String> = arr(r, "slices").iter().take(3).map(|s_| format!("{}={} {:.1}% of {}", s(s_, "field"), s(s_, "value"), f(s_, "accuracy") * 100.0, f(s_, "rows"))).collect();
        format!("Failure explorer on run {}: {} rows, {} failures, accuracy {:.4}. Clusters: {}. Worst slices: {}.", self.run, f(r, "rows"), f(r, "failures"), f(r, "accuracy"), cl.join("; "), worst.join("; "))
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "run, rows, failures, accuracy, clusters [{cluster, size, members, representative, meta [{facet, share, overall}], words}], slices [{field, value, rows, accuracy, lo, hi, below, above}], selected {row, example, nearest [{row, similarity, correct}]}.");
        vec![
            A::new("open", mark("Open an eval run"), "Open an eval run's examples (a results-history id from Eval, or a rows .jsonl file; empty = the latest run).").str("run", "Record id or rows file.").int("row", "Example to select (0-based).").returns("data", data.clone()),
            A::new("tab", mark("Choose a tab"), "Show the failure clusters, the slices or the example table.").choice("tab", "Which tab.", &TAB_IDS).req().returns("data", data.clone()),
            A::new("select", mark("Select an example"), "Select an example: its probabilities, metadata and nearest examples.").int("row", "Example (0-based).").req().returns("data", data.clone()),
            A::new("cluster", mark("Show a cluster"), "Show only one failure cluster's examples (-1: all).").int("cluster", "Cluster number (0-based, largest first).").req().returns("data", data.clone()),
            A::new("read", mark("Read the failures"), "The analysis, as data.").read_only().returns("data", data),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        self.started = true;
        match action {
            "open" => {
                let run = args.get("run").and_then(Json::as_str).unwrap_or("").to_string();
                self.open(&run);
                self.selected = args.get("row").and_then(Json::as_i64).map(|r| r.max(0) as usize).filter(|r| *r < self.rows.len());
                if self.selected.is_some() {
                    self.tab = 2;
                }
                Some(if self.err.is_empty() { format!("opened {} ({} rows)", self.run, self.rows.len()) } else { self.err.clone() })
            }
            "tab" => {
                self.tab = TAB_IDS.iter().position(|t| Some(*t) == args.get("tab").and_then(Json::as_str))?;
                Some(format!("showing {}", TAB_IDS[self.tab]))
            }
            "select" => {
                let r = args.get("row").and_then(Json::as_i64)? as usize;
                (r < self.rows.len()).then(|| {
                    self.selected = Some(r);
                    format!("example {r}")
                })
            }
            "cluster" => {
                let c = args.get("cluster").and_then(Json::as_i64)?;
                self.cluster = (c >= 0).then_some(c as usize);
                self.only_failures = self.cluster.is_some();
                self.tab = 2;
                Some("filtered".into())
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let mut j = self.res.clone().unwrap_or_else(|| obj! { "run" => self.run.clone() });
        j.insert("run", self.run.clone());
        j.remove("map");
        if let Some(i) = self.selected.filter(|i| *i < self.rows.len()) {
            let fail = failures::failed(&self.rows);
            let near: Vec<Json> = failures::nearest(&self.rows, i, 5).into_iter().map(|(k, sim)| obj! { "row" => k, "similarity" => sim as f64, "correct" => !fail[k] }).collect();
            let mut ex = self.rows[i].clone();
            ex.remove("vec");
            j.insert("selected", obj! { "row" => i, "example" => ex, "nearest" => Json::Array(near) });
        }
        if !self.err.is_empty() {
            j.insert("error", self.err.clone());
        }
        j
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        if !self.started {
            self.started = true;
            let run = std::env::var("MODELDIVE_FAILURES_RUN").unwrap_or_default();
            if let Ok(tab) = std::env::var("MODELDIVE_FAILURES_TAB") {
                self.tab = TAB_IDS.iter().position(|x| *x == tab).unwrap_or(0);
            }
            self.open(&run);
            self.selected = std::env::var("MODELDIVE_FAILURES_ROW").ok().and_then(|v| v.parse().ok());
            if self.res.is_none() {
                self.err.clear();
            }
        }
        let r = super::header(ui, r, &tr("Failures"), &tr("Where an eval run goes wrong: the failures grouped by what the model saw, accuracy by every metadata field with honest intervals, and each example with the ones most like it."));
        if self.runs.is_empty() {
            self.refresh_runs();
        }
        let (bar, rest) = r.take_top(44.0);
        let names: Vec<String> = self.runs.iter().map(|r| r.1.clone()).collect();
        let chosen = self.runs.iter().position(|r| r.0 == self.run).unwrap_or(0);
        let refresh_x = if names.is_empty() {
            0.0
        } else {
            let dw = (bar.w * 0.5).min(520.0);
            if let Some(k) = ui.dropdown(id("fail-run"), ui.at(bar, 0.0, dw, bar.y + 3.0, 30.0), &names, chosen) {
                let idr = self.runs[k].0.clone();
                self.open(&idr);
            }
            dw + 10.0
        };
        if ui.button(ui.at(bar, refresh_x, 100.0, bar.y + 3.0, 30.0), &tr("Refresh"), ButtonKind::Normal) {
            self.refresh_runs();
            let run = self.run.clone();
            self.open(&run);
        }
        if !self.err.is_empty() {
            return error(ui, rest, &self.err.clone());
        }
        let Some(res) = self.res.clone() else {
            if super::empty_button(ui, rest, &tr("No eval run yet"), &tr("Run an eval set in Eval and its examples open here: the wrong answers grouped by what they have in common, the score for each topic, and every question with what the model chose. The 40-question quiz takes a small model a few seconds."), &tr("Open Eval")) {
                ctx.open_in("Eval", crate::workspace::Target::new());
            }
            return;
        };
        // The figures as chips: the room goes to the picture.
        let (tiles, rest) = rest.take_top(34.0);
        let worst = arr(&res, "slices").first().map(|w| format!("{} = {} · {:.0}%", s(w, "field"), s(w, "value"), f(w, "accuracy") * 100.0)).unwrap_or_else(|| "—".into());
        crate::components::stagecraft::chips(ui, Rect::new(tiles.x, tiles.y - 10.0, tiles.w, 44.0), 0.0, &[
            (format!("{} {:.1}%", tr("Accuracy"), f(&res, "accuracy") * 100.0), Some(t.series), String::new()),
            (format!("{} {} / {}", tr("Failures"), crate::util::thousands(f(&res, "failures") as u64), crate::util::thousands(f(&res, "rows") as u64)), Some(t.critical), tr("Examples")),
            (format!("{} {worst}", tr("Weakest slice")), None, String::new()),
        ]);
        let (tabs_r, rest) = rest.take_top(40.0);
        if let Some(k) = super::segmented(ui, ui.at(tabs_r, 0.0, 380.0f32.min(tabs_r.w), tabs_r.y, 30.0), &TABS, self.tab) {
            self.tab = k;
        }
        if self.tab == 2 {
            let mut on = self.only_failures;
            let lab = tr("Failures only");
            if ui.checkbox(ui.at(tabs_r, 400.0, 160.0, tabs_r.y + 4.0, 24.0), &lab, &mut on) {
                self.only_failures = on;
                if !on {
                    self.cluster = None;
                }
            }
            if let Some(c) = self.cluster {
                ui.label(ui.at(tabs_r, 570.0, 200.0, tabs_r.y + 6.0, 18.0), &trf("Cluster {}", &[&(c + 1)]), 11.5, Font::Medium, t.palette[c % 8]);
            }
        }
        let side_w = (rest.w * 0.38).clamp(280.0, 460.0);
        let (main, side) = if rest.w > 760.0 { (ui.at(rest, 0.0, rest.w - side_w - 12.0, rest.y, rest.h), ui.at(rest, rest.w - side_w, side_w, rest.y, rest.h)) } else { (rest, Rect::new(0.0, 0.0, 0.0, 0.0)) };
        match self.tab {
            0 => self.clusters(ui, main, &res),
            1 => self.slices(ui, main, &res),
            _ => {
                let shown = self.shown();
                let fail = failures::failed(&self.rows);
                ui.card(main);
                use crate::components::table::{Column, Value};
                let cols = [Column::new(mark("Row"), 0.09), Column::new(mark("Prompt"), 0.47), Column::new(mark("Expected"), 0.16), Column::new(mark("Got"), 0.16), Column::new(mark("Right"), 0.12)];
                let rows = &self.rows;
                let cell = |k: usize, c: usize| -> Value {
                    let i = shown[k];
                    let r = &rows[i];
                    let pick = |key: &str| {
                        let ix = r.get(key).and_then(Json::as_i64).unwrap_or(0) as usize;
                        arr(r, "choices").get(ix).and_then(Json::as_str).unwrap_or("").to_string()
                    };
                    match c {
                        0 => Value::Num(i as f64 + 1.0, format!("{}", i + 1)),
                        1 => Value::Text(one_line(s(r, "prompt"), 140)),
                        2 => Value::Text(if r.get("choices").is_some() { pick("gold") } else { arr(r, "answers").iter().filter_map(Json::as_str).collect::<Vec<_>>().join(" | ") }),
                        3 => Value::Text(if r.get("choices").is_some() { pick("pred") } else if r.get("output").is_some() { one_line(s(r, "output"), 60) } else { format!("{:.2}", f(r, "perplexity")) }),
                        _ => Value::Check(!fail[i]),
                    }
                };
                let ev = self.table.draw(ui, ctx, "fail-rows", main.inset(6.0), &cols, shown.len(), 28.0, &cell, None);
                if let Some(k) = ev.clicked.or(ev.activated) {
                    self.selected = shown.get(k).copied();
                }
            }
        }
        if side.w > 0.0 {
            self.inspector(ui, ctx, side);
        }
    }
}
