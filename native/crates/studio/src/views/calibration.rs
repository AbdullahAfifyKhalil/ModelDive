//! Calibration: bring a predictions file (probabilities + true labels from any classifier, run
//! anywhere) and see whether its confidence can be trusted — reliability diagram, ECE / MCE /
//! Brier / NLL with bootstrap intervals, the temperature that fixes it, per-slice numbers and the
//! most confident mistakes. ROADMAP E21 (with E16's bring-your-own data and E15's failure list).

use crate::lang::{mark, tr, trf};
use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::{empty, error, stat, working, View};
use crate::jobs::Job;
use crate::pro::calibration;
use crate::util::{arr, s};
use crate::Ctx;

pub struct Calibration {
    input: String,
    bins: usize,
    tab: usize,
    after: bool,
    job: Option<Job<Json>>,
    started: bool,
    slices: crate::components::table::Table,
    mistakes: crate::components::table::Table,
    choosing: bool,
}

impl Default for Calibration {
    fn default() -> Self {
        Calibration { input: String::new(), bins: 15, tab: 0, after: false, job: None, started: false, slices: Default::default(), mistakes: Default::default(), choosing: false }
    }
}

const TABS: [&str; 3] = [mark("Reliability"), mark("Slices"), mark("Confident mistakes")];
const TAB_IDS: [&str; 3] = ["reliability", "slices", "mistakes"];
const RESAMPLES: usize = 400;

fn f(j: &Json, k: &str) -> f64 {
    j.get(k).and_then(Json::as_f64).unwrap_or(0.0)
}

impl Calibration {
    fn start(&mut self) {
        let path = self.input.trim().to_string();
        if path.is_empty() {
            return;
        }
        let bins = self.bins;
        self.job = Some(
            Job::spawn(move |p| {
                p.set(0.05, tr("Reading the predictions"));
                calibration::analyse_file(&path, bins, RESAMPLES, &mut |k| {
                    p.set(0.1 + 0.9 * k, tr("Bootstrapping intervals"));
                    !p.cancelled()
                })
            })
            .named(&tr("Calibration")),
        );
    }

    fn result(&self) -> Option<&Json> {
        self.job.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok())
    }

    fn reliability(&self, ui: &mut Ui, r: Rect, res: &Json) {
        let t = ui.theme.clone();
        ui.card(r);
        let side = (r.h - 84.0).min(r.w * 0.6).max(60.0);
        let plot = Rect::new(r.x + 54.0, r.y + 20.0, side, side);
        ui.canvas.fill_rect(plot, t.inset);
        for k in 0..=4 {
            let v = k as f32 / 4.0;
            let y = plot.bottom() - v * plot.h;
            let x = plot.x + v * plot.w;
            ui.canvas.line(plot.x, y, plot.right(), y, 1.0, t.grid);
            ui.canvas.line(x, plot.y, x, plot.bottom(), 1.0, t.grid);
            ui.label(Rect::new(plot.x - 40.0, y - 8.0, 34.0, 16.0), &format!("{v:.2}"), 10.5, Font::Mono, t.muted);
            ui.label(Rect::new(x - 14.0, plot.bottom() + 4.0, 34.0, 16.0), &format!("{v:.2}"), 10.5, Font::Mono, t.muted);
        }
        ui.canvas.line(plot.x, plot.bottom(), plot.right(), plot.y, 1.5, t.axis);
        let which = if self.after { "after" } else { "before" };
        let sc = res.get(which).cloned().unwrap_or(Json::Null);
        let bins = arr(&sc, "bins");
        let total: f64 = bins.iter().map(|b| f(b, "count")).sum::<f64>().max(1.0);
        for b in bins {
            if f(b, "count") == 0.0 {
                continue;
            }
            let (lo, hi) = (f(b, "lo") as f32, f(b, "hi") as f32);
            let x0 = plot.x + lo * plot.w + 1.0;
            let w = (hi - lo) * plot.w - 2.0;
            let acc = f(b, "accuracy") as f32;
            let conf = f(b, "confidence") as f32;
            let bar = Rect::new(x0, plot.bottom() - acc * plot.h, w, acc * plot.h);
            ui.canvas.fill_rect(bar, t.series.with_alpha(0.85));
            // The gap to perfect calibration, from accuracy to confidence.
            let (a, c) = (plot.bottom() - acc * plot.h, plot.bottom() - conf * plot.h);
            let gap = Rect::new(x0, a.min(c), w, (a - c).abs());
            ui.canvas.fill_rect(gap, t.critical.with_alpha(0.28));
            // How many rows fell in the bin, as a strip under the axis.
            let share = (f(b, "count") / total) as f32;
            ui.canvas.fill_rect(Rect::new(x0, plot.bottom() + 22.0, w, 4.0 + 18.0 * share), t.muted.with_alpha(0.5));
        }
        ui.label(Rect::new(plot.x, plot.bottom() + 44.0, plot.w, 16.0), &tr("Confidence"), 11.5, Font::Medium, t.ink2);
        // The legend and reading, beside the plot.
        let lx = plot.right() + 28.0;
        let lw = (r.right() - lx - 16.0).max(0.0);
        if lw < 120.0 {
            return;
        }
        let dir = match s(res, "direction") {
            "overconfident" => tr("Overconfident: it is sure more often than it is right."),
            "underconfident" => tr("Underconfident: it is right more often than it says."),
            "balanced" => tr("Over- and underconfidence balance out."),
            _ => String::new(),
        };
        let mut y = plot.y;
        ui.label(Rect::new(lx, y, lw, 20.0), &tr("Accuracy in each confidence bin"), 12.5, Font::Bold, t.ink);
        y += 26.0;
        for (c, text) in [(t.series, tr("Accuracy")), (t.critical.with_alpha(0.35), tr("Gap to the diagonal")), (t.muted.with_alpha(0.5), tr("Rows in the bin"))] {
            let row = Rect::new(lx, y, lw, 18.0);
            let sw = ui.at(row, 0.0, 14.0, y + 3.0, 10.0);
            ui.canvas.fill_rect(sw, c);
            let tr_ = ui.at(row, 22.0, lw - 22.0, y, 18.0);
            ui.label(tr_, &text, 11.5, Font::Regular, t.ink2);
            y += 22.0;
        }
        y += 8.0;
        if !dir.is_empty() {
            ui.label(Rect::new(lx, y, lw, 18.0), &dir, 12.0, Font::Regular, t.ink);
            y += 24.0;
        }
        let temp = f(res, "temperature");
        let ea = f(res.get("after").unwrap_or(&Json::Null), "ece");
        ui.label(Rect::new(lx, y, lw, 18.0), &trf("Dividing its scores by {} brings the average gap to {}.", &[&format!("{temp:.2}"), &format!("{:.1}%", ea * 100.0)]), 12.0, Font::Regular, t.ink2);
    }
}

impl View for Calibration {
    /// The run recorded while it formed, as curves in the headset (6p).
    fn scene(&self, _ctx: &Ctx) -> Option<crate::xr::scene::Scene> {
        crate::recordings::view_scene(self.name())
    }
    fn name(&self) -> &'static str {
        mark("Calibration")
    }
    fn group(&self) -> &'static str {
        mark("Test")
    }
    fn hint(&self) -> &'static str {
        mark("Whether a classifier's confidence can be trusted, from a file of its predictions: reliability diagram, ECE, Brier, temperature scaling, slices and confident mistakes")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn wants_path(&self) -> bool {
        self.choosing
    }
    fn cancel_path(&mut self) {
        self.choosing = false;
    }
    fn accepts_drop(&self, path: &str) -> bool {
        let lower = path.to_ascii_lowercase();
        matches!(std::path::Path::new(&lower).extension().and_then(|s| s.to_str()), Some("csv" | "tsv" | "json" | "jsonl"))
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        self.choosing = false;
        self.input = path.to_string();
        self.start();
    }
    fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none())
    }
    fn context(&self, _ctx: &Ctx) -> String {
        match self.result() {
            Some(j) => {
                let b = j.get("before").cloned().unwrap_or(Json::Null);
                format!(
                    "Calibration view on {} ({} rows, {} classes). Accuracy {:.4}, ECE {:.4} ({} bins), MCE {:.4}, Brier {:.4}, NLL {:.4}; {}; temperature {:.3} gives ECE {:.4}. {} confident mistakes.",
                    s(j, "file"),
                    f(j, "rows"),
                    f(j, "classes"),
                    f(&b, "accuracy"),
                    f(&b, "ece"),
                    f(j, "bins"),
                    f(&b, "mce"),
                    f(&b, "brier"),
                    f(&b, "nll"),
                    s(j, "direction"),
                    f(j, "temperature"),
                    f(j.get("after").unwrap_or(&Json::Null), "ece"),
                    f(j, "mistakes_total")
                )
            }
            None => "Calibration view: no predictions file analysed yet (CSV/TSV with label + probability columns, or JSON lines with label and probs/logits).".into(),
        }
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "file, rows, classes, binary, bins, before {accuracy, ece, mce, brier, nll, bins [{lo, hi, count, confidence, accuracy}]}, temperature, after {same, after temperature scaling}, accuracy_ci [lo, hi], ece_ci [lo, hi], resamples, groups [{group, rows, accuracy, ece, brier, nll}], mistakes [{row, label, predicted, confidence, group}], mistakes_total, verdict well|slightly|fixable|poorly, direction overconfident|underconfident|balanced|n/a.");
        vec![
            A::new("analyse", mark("Analyse predictions"), "Read a predictions file (CSV/TSV: a label column and one probability column for binary or one per class; JSON lines {label, probs|logits|prob}; optional group column) and compute reliability, ECE/MCE (torchmetrics' equal-width bins), Brier and NLL (as sklearn), a fitted temperature, bootstrap 95% intervals, per-group scores and the most confident mistakes.").path("file", "The predictions file.").req().int("bins", "Confidence bins (default 15, as torchmetrics).").long().returns("data", data.clone()),
            A::new("tab", mark("Choose a tab"), "Show the reliability diagram, the per-slice table or the confident mistakes.").choice("tab", "Which tab.", &TAB_IDS).req().returns("data", data.clone()),
            A::new("scaled", mark("Show after temperature scaling"), "Draw the reliability diagram before or after temperature scaling.").bool("on", "After (true) or before (false).").req().returns("data", data.clone()),
            A::new("read", mark("Read the calibration"), "The last analysis, as data.").read_only().returns("data", data),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "analyse" => {
                self.input = args.get("file").and_then(Json::as_str)?.to_string();
                if let Some(b) = args.get("bins").and_then(Json::as_i64) {
                    self.bins = (b as usize).clamp(2, 100);
                }
                self.started = true;
                self.start();
                Some("analysing".into())
            }
            "tab" => {
                self.tab = TAB_IDS.iter().position(|t| Some(*t) == args.get("tab").and_then(Json::as_str))?;
                Some(format!("showing {}", TAB_IDS[self.tab]))
            }
            "scaled" => {
                self.after = args.get("on").and_then(Json::as_bool)?;
                Some(if self.after { "after scaling" } else { "before scaling" }.into())
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let mut j = self.result().cloned().unwrap_or_else(|| obj! { "file" => self.input.clone() });
        j.insert("tab", TAB_IDS[self.tab]);
        j.insert("showing_after", self.after);
        if let Some(Some(Err(e))) = self.job.as_ref().map(|j| j.result.as_ref()) {
            j.insert("error", e.to_string());
        }
        j
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let _ = ctx;
        if !self.started {
            self.started = true;
            if let Ok(p) = std::env::var("MODELDIVE_CALIB_FILE") {
                self.input = p;
                if let Ok(t) = std::env::var("MODELDIVE_CALIB_TAB") {
                    self.tab = TAB_IDS.iter().position(|x| *x == t).unwrap_or(0);
                }
                self.after = std::env::var("MODELDIVE_CALIB_AFTER").is_ok();
                self.start();
            } else if self.input.trim().is_empty() {
                // Open with something to read: the practice predictions.
                if let Ok(p) = crate::practice_data::path("predictions.csv") {
                    self.input = p.to_string_lossy().to_string();
                    self.start();
                }
            }
        }
        let t = ui.theme.clone();
        let r = super::header(ui, r, &tr("Calibration"), &tr("Does \"90% sure\" mean right nine times in ten? Bring the predictions of any classifier, probabilities and true labels, and see how far its confidence can be trusted, and the one number that fixes it."));
        let (bar, rest) = r.take_top(44.0);
        let bw = 110.0;
        let field = ui.at(bar, 0.0, (bar.w - 2.0 * bw - 20.0).max(80.0), bar.y + 3.0, 32.0);
        ui.text_field(id("calib-input"), field, &mut self.input, &tr("Predictions file: CSV, TSV or JSON lines with a label column"));
        if ui.button(ui.at(bar, bar.w - 2.0 * bw - 10.0, bw, bar.y + 3.0, 32.0), &tr("Choose…"), ButtonKind::Normal) {
            self.choosing = true;
            modeldive_ui::request_open(false);
        }
        let running = self.busy();
        if ui.button(ui.at(bar, bar.w - bw, bw, bar.y + 3.0, 32.0), &if running { tr("Stop") } else { tr("Analyse") }, if running { ButtonKind::Normal } else { ButtonKind::Primary }) {
            if running {
                if let Some(j) = &self.job {
                    j.progress.cancel();
                }
            } else {
                self.start();
            }
        }
        let (chosen, h) = crate::components::practice::row(ui, Rect::new(rest.x, rest.y, rest.w, 24.0), &["predictions"]);
        match chosen {
            Some(Ok(p)) => {
                self.input = p;
                self.start();
            }
            Some(Err(e)) => ctx.notify(modeldive_ui::NoticeKind::Warning, e),
            None => {}
        }
        let rest = rest.pad(0.0, h + 6.0, 0.0, 0.0);
        let Some(job) = self.job.as_mut() else {
            return empty(ui, rest, &tr("No predictions yet"), &tr("Choose or drop a file with one row per example: a label column and the predicted probabilities (one column for yes/no, one per class otherwise). A group column adds per-slice numbers."));
        };
        let res = match job.done() {
            None => {
                let (k, msg) = job.progress.get();
                return working(ui, rest, &if msg.is_empty() { tr("Analysing") } else { msg }, k);
            }
            Some(Err(e)) => return error(ui, rest, &e.clone()),
            Some(Ok(j)) => j.clone(),
        };
        let before = res.get("before").cloned().unwrap_or(Json::Null);
        let after = res.get("after").cloned().unwrap_or(Json::Null);
        // The verdict band.
        let (band, rest) = rest.take_top(70.0);
        let band = band.pad(0.0, 0.0, 0.0, 10.0);
        ui.card(band);
        let (col, word) = match s(&res, "verdict") {
            "well" => (t.good, tr("Well calibrated")),
            "slightly" => (t.warning, tr("Slightly miscalibrated")),
            "fixable" => (t.warning, tr("Miscalibrated, fixed by temperature scaling")),
            _ => (t.critical, tr("Poorly calibrated")),
        };
        ui.canvas.fill_round_rect(ui.at(band, 0.0, 5.0, band.y + 10.0, band.h - 20.0), 2.5, col);
        let inner = band.pad(18.0, 8.0, 14.0, 6.0);
        ui.label(Rect::new(inner.x, inner.y, inner.w, 24.0), &word, 16.0, Font::Bold, col);
        ui.label(Rect::new(inner.x, inner.y + 26.0, inner.w, 18.0), &trf("{} rows, {} classes · {}", &[&crate::util::thousands(f(&res, "rows") as u64), &f(&res, "classes"), &std::path::Path::new(s(&res, "file")).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()]), 11.5, Font::Regular, t.ink2);
        let (tiles, rest) = rest.take_top(78.0);
        let ts = tiles.pad(0.0, 0.0, 0.0, 12.0).columns(5, 10.0);
        stat(ui, ts[0], &tr("Accuracy"), &format!("{:.1}%", f(&before, "accuracy") * 100.0));
        stat(ui, ts[1], &tr("Off by, on average (ECE)"), &format!("{:.1}%", f(&before, "ece") * 100.0));
        stat(ui, ts[2], &tr("Brier score"), &format!("{:.4}", f(&before, "brier")));
        stat(ui, ts[3], &tr("Log loss"), &format!("{:.4}", f(&before, "nll")));
        stat(ui, ts[4], &trf("After temperature {}", &[&format!("{:.2}", f(&res, "temperature"))]), &format!("{:.1}%", f(&after, "ece") * 100.0));
        let (tabs_r, rest) = rest.take_top(40.0);
        if let Some(k) = super::segmented(ui, ui.at(tabs_r, 0.0, 460.0_f32.min(tabs_r.w), tabs_r.y, 30.0), &TABS, self.tab) {
            self.tab = k;
        }
        if self.tab == 0 && tabs_r.w > 720.0 {
            let lab = if self.after { tr("Before scaling") } else { tr("After scaling") };
            let w = ui.button_width(&lab).max(140.0);
            if ui.button(ui.at(tabs_r, tabs_r.w - w, w, tabs_r.y, 30.0), &lab, ButtonKind::Normal) {
                self.after = !self.after;
            }
        }
        use crate::components::table::{Column, Value};
        match self.tab {
            0 => self.reliability(ui, rest, &res),
            1 => {
                let groups: Vec<Json> = arr(&res, "groups").to_vec();
                if groups.is_empty() {
                    return empty(ui, rest, &tr("No slices"), &tr("Add a group column (for example language, source or device) to compare accuracy and calibration across slices."));
                }
                ui.card(rest);
                let cols = [Column::new(mark("Group"), 0.32), Column::new(mark("Rows"), 0.12), Column::new(mark("Accuracy"), 0.16), Column::new(mark("ECE"), 0.14), Column::new(mark("Brier score"), 0.13), Column::new(mark("Log loss"), 0.13)];
                let cell = |r: usize, c: usize| {
                    let g = &groups[r];
                    let n = |k: &str, pct: bool| {
                        let v = f(g, k);
                        Value::Num(v, if pct { format!("{:.2}%", v * 100.0) } else { format!("{v:.4}") })
                    };
                    match c {
                        0 => Value::Text(s(g, "group").to_string()),
                        1 => Value::Num(f(g, "rows"), crate::util::thousands(f(g, "rows") as u64)),
                        2 => n("accuracy", true),
                        3 => n("ece", true),
                        4 => n("brier", false),
                        _ => n("nll", false),
                    }
                };
                self.slices.draw(ui, ctx, "calib-slices", rest.inset(6.0), &cols, groups.len(), 28.0, &cell, None);
            }
            _ => {
                let ms: Vec<Json> = arr(&res, "mistakes").to_vec();
                if ms.is_empty() {
                    return empty(ui, rest, &tr("No mistakes"), &tr("Every row's most likely class is the true one."));
                }
                ui.card(rest);
                let cols = [Column::new(mark("Row"), 0.12), Column::new(mark("True label"), 0.22), Column::new(mark("Predicted"), 0.22), Column::new(mark("Confidence"), 0.18), Column::new(mark("Group"), 0.26)];
                let cell = |r: usize, c: usize| {
                    let m = &ms[r];
                    match c {
                        0 => Value::Num(f(m, "row"), format!("{}", f(m, "row"))),
                        1 => Value::Text(s(m, "label").to_string()),
                        2 => Value::Text(s(m, "predicted").to_string()),
                        3 => Value::Num(f(m, "confidence"), format!("{:.1}%", f(m, "confidence") * 100.0)),
                        _ => Value::Text(s(m, "group").to_string()),
                    }
                };
                self.mistakes.draw(ui, ctx, "calib-mistakes", rest.inset(6.0), &cols, ms.len(), 28.0, &cell, None);
            }
        }
    }
}
