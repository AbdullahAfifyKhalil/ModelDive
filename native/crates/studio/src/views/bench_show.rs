//! The result pages of the Benchmark view: one run read in a sentence and charted, two runs side
//! by side, the questions one by one, and every run kept.

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{id, id2, ButtonKind, Font, Ui};

use super::bench::{Benchmark, TABS};
use super::depth_parts::{grow, say, short, wall, warn};
use crate::bench::{Metric, Run, Sample};
use crate::bench_read::{self as read, Tone};
use crate::components::table::{Column, Value};
use crate::components::stagecraft;
use crate::components::{act, segmented_strip};
use crate::lang::{mark, tr, trf};
use crate::Ctx;

/// A number with its unit, as a person would write it.
fn value(m: &Metric) -> String {
    match m.unit.as_str() {
        "tok/s" | "/s" => trf("{} a second", &[&read::few_or_whole(if m.value >= 100.0 { m.value.round() } else { m.value })]),
        _ => read::amount(m),
    }
}

/// A chart whose rows are runs: a dot with its likely range on a scale, and marks for guessing
/// and for people. Returns the height drawn.
fn stand(ui: &mut Ui, r: Rect, rows: &[(String, f64, Option<(f64, f64)>, bool)], chance: Option<f64>, people: Option<f64>, tall: f32, grown: f32) -> f32 {
    let t = ui.theme.clone();
    let name_w = (r.w * 0.32).clamp(90.0, 220.0);
    let val_w = 52.0;
    let track = ui.at(r, name_w + 10.0, (r.w - name_w - val_w - 24.0).max(60.0), r.y, 0.0);
    let x = |v: f64| (v / 100.0).clamp(0.0, 1.0) as f32 * track.w;
    let top = r.y + 20.0;
    let bottom = top + rows.len() as f32 * tall;
    for v in [0.0, 25.0, 50.0, 75.0, 100.0] {
        ui.canvas.fill_rect(ui.at(track, x(v), 1.0, top, bottom - top), t.grid);
        ui.label_center(ui.at(track, x(v) - 20.0, 40.0, bottom + 3.0, 14.0), &format!("{v:.0}%"), 10.5, Font::Regular, t.muted);
    }
    for (v, word, color) in [(chance, tr("Guessing"), t.warning), (people, tr("People"), t.good)] {
        let Some(v) = v.filter(|v| *v > 0.0) else { continue };
        ui.canvas.fill_rect(ui.at(track, x(v) - 0.75, 1.5, top - 2.0, bottom - top + 2.0), color);
        let w = ui.text_width(&word, 11.0, Font::Medium) + 4.0;
        ui.label_center(ui.at(track, (x(v) - w / 2.0).clamp(-6.0, (track.w - w + 6.0).max(0.0)), w, r.y, 16.0), &word, 11.0, Font::Medium, color);
    }
    for (i, (name, v, range, on)) in rows.iter().enumerate() {
        let y = top + i as f32 * tall;
        let c = if *on { t.series } else { t.muted };
        ui.label(ui.at(r, 0.0, name_w, y, tall), name, 12.5, if *on { Font::Medium } else { Font::Regular }, if *on { t.ink } else { t.ink2 });
        if let Some((lo, hi)) = range {
            // The range opens from the score outwards.
            let (a, b) = (x(*v) + (x(*lo) - x(*v)) * grown, x(*v) + (x(*hi) - x(*v)) * grown);
            let thick = (tall * 0.42).clamp(8.0, 22.0);
            ui.canvas.fill_round_rect(ui.at(track, a, (b - a).max(2.0), y + (tall - thick) / 2.0, thick), thick / 2.0, c.with_alpha(0.32));
        }
        let dot = ui.at(track, x(*v), 0.0, y + tall / 2.0, 0.0);
        ui.canvas.fill_circle(dot.x, dot.y, (tall * 0.2).clamp(5.0, 10.0), c);
        ui.label_right(ui.at(r, r.w - val_w, val_w, y, tall), &crate::util::ltr(format!("{v:.0}%")), 12.5, Font::Medium, t.ink);
        let tip = range.map(|(lo, hi)| trf("{}: {}, likely between {} and {}", &[name, &format!("{v:.1}%"), &format!("{lo:.0}%"), &format!("{hi:.0}%")])).unwrap_or_else(|| name.clone());
        ui.tooltip(Rect::new(r.x, y, r.w, tall), tip);
    }
    bottom + 24.0 - r.y
}

fn heading(ui: &mut Ui, r: Rect, text: &str) -> f32 {
    let c = ui.theme.ink;
    ui.label(ui.at(r, 0.0, r.w, r.y, 22.0), text, 13.5, Font::Bold, c);
    26.0
}

/// How often each class was taken for each other one: (names, counts by row of truth).
fn mix_ups(samples: &[Sample]) -> Option<(Vec<String>, Vec<f32>)> {
    let mut names: Vec<String> = samples.iter().flat_map(|s| [s.expected.clone(), s.got.clone()]).collect();
    names.sort();
    names.dedup();
    let n = names.len();
    if !(2..=12).contains(&n) {
        return None;
    }
    let at = |s: &str| names.iter().position(|x| x == s).unwrap_or(0);
    let mut v = vec![0.0; n * n];
    for s in samples {
        v[at(&s.expected) * n + at(&s.got)] += 1.0;
    }
    Some((names, v))
}

impl Benchmark {
    /// A run with the questions read for it.
    fn whole(&self, i: usize) -> Run {
        let mut run = self.history[i].clone();
        if run.samples.is_empty() {
            if let Some(q) = self.questions.get(&i) {
                run.samples = q.to_vec();
            }
        }
        run
    }

    /// The two runs to compare: the ticked ones, else the run on show and the one before it.
    fn pair(&self, ctx: &Ctx) -> Option<(usize, usize)> {
        let ok = |a: usize, b: usize| a != b && matches!((self.history.get(a), self.history.get(b)), (Some(x), Some(y)) if read::comparable(x, y));
        if let [a, b] = self.picked[..] {
            return ok(a, b).then_some((a, b));
        }
        let b = self.current(ctx)?;
        (0..self.history.len()).rev().filter(|a| ok(*a, b)).max_by_key(|a| (self.history[*a].model != self.history[b].model, *a < b, *a)).map(|a| (a, b))
    }

    fn run_name(&self, i: usize) -> String {
        let r = &self.history[i];
        let m = read::main_metric(r).map(value).unwrap_or_default();
        let when = r.when.trim_end_matches(" UTC");
        format!("{} · {m} · {}", short(&r.model, 26), when.get(5..).unwrap_or(when))
    }

    /// The comparison for the assistant and the API.
    pub(super) fn compared_json(&self, ctx: &Ctx) -> Json {
        let Some((a, b)) = self.pair(ctx) else { return Json::Null };
        let (ra, rb) = (self.whole(a), self.whole(b));
        let Some(v) = read::versus(&ra, &rb) else { return Json::Null };
        let metric = read::main_metric(&ra).map(|m| m.name.clone()).unwrap_or_default();
        obj! {
            "a" => a, "b" => b, "metric" => metric.clone(), "a_value" => v.a, "b_value" => v.b,
            "reading" => read::versus_sentence(&v, &self.run_name(a), &self.run_name(b), &metric).0,
            "luck" => v.p.map_or(Json::Null, Json::from),
            "real_difference" => v.real().map_or(Json::Null, Json::from),
            "same_questions" => v.pairs.map_or(Json::Null, |p| obj! { "both_right" => p[0], "only_a" => p[1], "only_b" => p[2], "neither" => p[3] })
        }
    }

    pub(super) fn draw_results(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        ui.canvas.fill_rect(Rect::new(r.x, r.y, r.w, 1.0), t.border.with_alpha(0.5));
        modeldive_ui::audit::bind("show");
        if let Some(i) = segmented_strip(ui, "bench-tabs", Rect::new(r.x, r.y + 10.0, r.w, 28.0), &TABS, self.tab) {
            self.tab = i;
        }
        let body = r.pad(0.0, 48.0, 0.0, 0.0);
        if self.tab == 3 {
            return self.draw_runs(ui, ctx, body);
        }
        if self.tab == 2 {
            return self.draw_questions(ui, ctx, body);
        }
        if self.job.is_some() && self.tab == 0 {
            return self.draw_live(ui, body);
        }
        ui.scroll(id2("bench-body", self.tab), body, |ui, area| {
            let area = ui.at(area, 0.0, area.w - 8.0, area.y, area.h);
            if self.tab == 0 { self.draw_reading(ui, ctx, area, body.h - 2.0) } else { self.draw_compare(ui, ctx, area) }
        });
    }

    /// While questions come in: the wall fills, a tile for each answer.
    fn draw_live(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        stagecraft::ground(ui, r);
        if self.live.is_empty() {
            for k in 0..5 {
                let up = (ui.input.time as f32 * 3.0 - k as f32 * 0.7).sin().max(0.0);
                ui.canvas.fill_circle(r.x + r.w / 2.0 + (k as f32 - 2.0) * 22.0, r.y + r.h / 2.0 - 10.0 * up, 6.0, t.series.with_alpha(0.35 + 0.6 * up));
            }
            ui.state.animating = true;
            stagecraft::caption(ui, r, &tr("The result comes here."), "", 14.0);
            return;
        }
        let k = self.live.iter().filter(|s| s.correct).count();
        let live = &self.live;
        let total = self.expected.max(live.len());
        let room = r.pad(16.0, 16.0, 16.0, 66.0);
        wall(ui, room, total, 1.0, &|i| live.get(i).map(|s| if s.correct { t.good } else { t.critical }), &|i| live.get(i).map(|s| short(&s.prompt, 160)).unwrap_or_default());
        stagecraft::caption(ui, r, &trf("{} of {} right so far", &[&k, &live.len()]), "", 14.0);
    }

    fn draw_reading(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, room_h: f32) -> f32 {
        let t = ui.theme.clone();
        let Some(i) = self.current(ctx) else {
            let other = self.history.iter().any(|x| read::test_of(x) == self.test_key());
            let text = if other { tr("This model has not taken this test yet. Press Run, or look at other models under All runs.") } else { tr("No result yet. Press Run.") };
            // The shape of the result to come, pale: tiles for questions, lanes for figures.
            let stage = Rect::new(r.x, r.y, r.w, room_h.max(200.0));
            stagecraft::ground(ui, stage);
            let foot = stagecraft::caption(ui, stage, &text, "", 14.0).y;
            let room = Rect::new(stage.x + 16.0, stage.y + 20.0, stage.w - 32.0, foot - stage.y - 36.0);
            if ["Perplexity", "Speed", "Speed by length", "Endpoint latency"].contains(&self.suite.as_str()) {
                let lane = room.h / 4.0;
                for k in 0..4 {
                    let bar = Rect::new(room.x + 24.0, room.y + (k as f32 + 0.5) * lane - 7.0, room.w - 48.0, 14.0);
                    ui.canvas.fill_round_rect(bar, 7.0, t.track.with_alpha(0.6));
                }
            } else {
                wall(ui, room, 40, 1.0, &|_| None, &|_| String::new());
            }
            return stage.h;
        };
        self.samples_at(i);
        let run = self.whole(i);
        let (text, tone) = read::sentence(&run);
        let color = match tone {
            Tone::Good => t.good,
            Tone::Warn => t.warning,
            Tone::Plain => t.series,
        };
        let stage = Rect::new(r.x, r.y, r.w, room_h.max(340.0));
        stagecraft::ground(ui, stage);
        let grown = grow(ui, id("bench-grow"), id2(&run.signature(), i), 1.1);
        let lively = grown < 1.0 || ui.hover(stage);
        // The score, the numbers beside it and when it was, as chips; what they say when pointed at.
        let main = read::main_metric(&run).cloned();
        let share = read::right_of(&run);
        let mut said: Vec<(String, Option<Color>, String)> = Vec::new();
        let when = trf("{}, {}. The run took {}.", &[&run.model, &run.when, &read::duration(run.seconds)]);
        let curve = run.suite == "Speed by length" || run.suite == "Noise";
        if let Some(m) = main.as_ref().filter(|_| share.is_some()) {
            said.push((format!("{} {}", read::plain(&m.name), value(m)), Some(color), text.clone()));
        }
        // What a lane or a curve shows is left to it.
        let lanes: Vec<Metric> = if share.is_some() || curve { Vec::new() } else { run.metrics.iter().filter(|m| m.name != "chance" && m.value > 0.0 && m.value.is_finite()).take(((stage.h - 110.0) / 74.0).max(1.0) as usize).cloned().collect() };
        if !curve {
            let left = run.metrics.iter().filter(|m| m.name != "chance" && !lanes.iter().any(|l| l.name == m.name) && !(share.is_some() && main.as_ref().is_some_and(|x| x.name == m.name)));
            said.extend(left.map(|m| (format!("{} {}", read::plain(&m.name), value(m)), None, String::new())));
        }
        said.push((run.when.trim_end_matches(" UTC").to_string(), None, format!("{when}\n{}", run.signature())));
        stagecraft::chips(ui, stage, 12.0, &said);
        let cap = stagecraft::caption(ui, stage, &text, "", 12.0);
        let inside = Rect::new(stage.x + 18.0, stage.y + 46.0, stage.w - 36.0, (cap.y - stage.y - 58.0).max(80.0));
        if curve {
            self.draw_curves(ui, inside, &run);
        } else if let Some((right, asked)) = share {
            // Where the score stands beside guessing and other models, under the wall of answers.
            let field = self.field(i, &run);
            let row = if field.len() == 1 { 44.0 } else { (inside.h * 0.5 / field.len() as f32).clamp(20.0, 30.0) };
            let need = 44.0 + row * field.len() as f32;
            let (top, low) = inside.take_top((inside.h - need).max(60.0));
            let known = !run.samples.is_empty();
            let samples = &run.samples;
            let tile = |k: usize| Some(if if known { samples[k].correct } else { k < right } { t.good } else { t.critical });
            let tip = |k: usize| if known { format!("{} · {}", k + 1, short(&samples[k].prompt, 160)) } else { trf("{} of {} right", &[&right, &asked]) };
            let hit = wall(ui, top.pad(0.0, 0.0, 0.0, 12.0), if known { samples.len() } else { asked }, grown, &tile, &tip);
            if hit.is_some() && known {
                self.tab = 2;
                self.filter = 0;
            }
            let rows: Vec<_> = field.iter().map(|&j| (self.history[j].model.clone(), self.main_value(j), read::interval(&self.history[j]), j == i)).collect();
            stand(ui, low, &rows, read::chance(&run), read::people(read::test_of(&run)), row, grown);
            ui.tooltip(ui.at(low, 0.0, low.w, low.y, 18.0), if read::people(read::test_of(&run)).is_some() { tr("The band is where the true score lies 95 times in 100. The mark for people is from the paper of the test.") } else { tr("The band is where the true score lies 95 times in 100. More questions make it narrower.") });
        } else if !lanes.is_empty() {
            let field = self.field(i, &run);
            let each = inside.h / lanes.len() as f32;
            for (k, m) in lanes.iter().enumerate() {
                let others: Vec<(String, f64)> = field.iter().filter(|j| **j != i).filter_map(|&j| Some((self.history[j].model.clone(), self.history[j].metrics.iter().find(|x| x.name == m.name)?.value))).collect();
                let c = if k == 0 { t.series } else { t.palette[k % t.palette.len()] };
                super::depth_parts::scale_lane(ui, Rect::new(inside.x, inside.y + k as f32 * each, inside.w, each), &read::plain(&m.name), &value(m), m.value, &others, c, grown, lively);
            }
        }
        let mut y = stage.bottom() + 12.0;
        let chart_w = r.w.min(820.0);
        if run.suite == "Labelled table" || run.suite == crate::bench_image::FOLDER {
            if let Some((names, v)) = mix_ups(&run.samples).filter(|_| read::right_of(&run).is_some()) {
                y += 8.0 + heading(ui, Rect::new(r.x, y + 8.0, chart_w, 22.0), &tr("What was taken for what"));
                let n = names.len();
                let lw = names.iter().map(|s| ui.text_width(s, 12.0, Font::Regular)).fold(40.0, f32::max).min(140.0) + 10.0;
                let cell = ((chart_w - lw) / n as f32).clamp(34.0, 84.0);
                let most = v.iter().copied().fold(1.0, f32::max);
                for (c, s) in names.iter().enumerate() {
                    ui.label_center(ui.at(r, lw + c as f32 * cell, cell, y, 18.0), s, 11.5, Font::Regular, t.ink2);
                }
                y += 20.0;
                for (a, s) in names.iter().enumerate() {
                    ui.label(ui.at(r, 0.0, lw - 6.0, y, 28.0), s, 12.0, Font::Regular, t.ink2);
                    for (b, got) in names.iter().enumerate() {
                        let k = v[a * n + b];
                        let q = ui.at(r, lw + b as f32 * cell + 1.0, cell - 2.0, y + 1.0, 26.0);
                        let c = if a == b { t.good } else { t.critical };
                        ui.canvas.fill_round_rect(q, 4.0, if k > 0.0 { c.with_alpha(0.15 + 0.5 * k / most) } else { t.wash });
                        ui.label_center(q, &format!("{k:.0}"), 12.0, Font::Medium, if k > 0.0 { t.ink } else { t.muted });
                        ui.tooltip(q, trf("{} rows are {} and were called {}", &[&(k as usize), s, got]));
                    }
                    y += 28.0;
                }
                y += 6.0 + say(ui, Rect::new(r.x, y + 6.0, r.w, 20.0), &tr("Rows: what it is. Columns: what the model said."), t.muted);
                return y - r.y;
            }
        }
        stage.h
    }

    /// The runs that are one curve or two, filling `r`.
    fn draw_curves(&self, ui: &mut Ui, r: Rect, run: &Run) {
        let t = ui.theme.clone();
        if run.suite == "Speed by length" {
            let two = r.w >= 640.0;
            for (k, (prefix, title)) in [("write at ", tr("Tokens written a second, by tokens already in the context")), ("read at ", tr("Tokens read a second, by tokens already in the context"))].into_iter().enumerate() {
                let c = if two { ui.at(r, k as f32 * (r.w / 2.0 + 10.0), r.w / 2.0 - 10.0, r.y, r.h) } else { Rect::new(r.x, r.y + k as f32 * r.h / 2.0, r.w, r.h / 2.0 - 8.0) };
                let pts = read::curve(run, prefix);
                heading(ui, c, &title);
                let v: Vec<f32> = pts.iter().map(|p| p.1 as f32).collect();
                let name = tr("Tokens a second");
                charts::line_chart(ui, c.pad(0.0, 26.0, 0.0, 0.0), &[Series { name: &name, values: &v, color: if k == 0 { t.series } else { t.palette[1] } }], &|i| crate::util::thousands(pts[i].0 as u64));
            }
            return;
        }
        let pts = read::noise(run);
        let v: Vec<f32> = pts.iter().map(|p| p.1 as f32).collect();
        let c = vec![read::chance(run).unwrap_or(0.0) as f32; v.len()];
        let (a, b) = (tr("Right, %"), tr("Always the commonest class, %"));
        heading(ui, r, &tr("Right answers, by the size of the errors added to the inputs"));
        ui.tooltip(Rect::new(r.x, r.y, r.w, 22.0), tr("The scale below counts in spreads: 1 means errors as large as the usual differences between rows."));
        charts::line_chart(ui, r.pad(0.0, 26.0, 0.0, 26.0), &[Series { name: &a, values: &v, color: t.series }, Series { name: &b, values: &c, color: t.warning }], &|i| pts[i].0.to_string());
        crate::components::legend(ui, Rect::new(r.x, r.bottom() - 20.0, r.w, 20.0), &[(a, t.series), (b, t.warning)]);
    }

    fn main_value(&self, j: usize) -> f64 {
        read::main_metric(&self.history[j]).map_or(0.0, |m| m.value)
    }

    /// This run among the newest run of every model on the same test, the best first.
    fn field(&self, i: usize, run: &Run) -> Vec<usize> {
        let mut rows: Vec<usize> = vec![i];
        let Some(main) = read::main_metric(run) else { return rows };
        for (j, other) in self.history.iter().enumerate().rev() {
            if j != i && read::comparable(run, other) && !rows.iter().any(|&k| self.history[k].model == other.model) {
                rows.push(j);
            }
        }
        let better = read::more_is_better(&main.name).unwrap_or(true);
        rows.sort_by(|a, b| if better { self.main_value(*b).total_cmp(&self.main_value(*a)) } else { self.main_value(*a).total_cmp(&self.main_value(*b)) });
        rows.truncate(8);
        if !rows.contains(&i) {
            rows.push(i);
        }
        rows
    }

    fn draw_compare(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> f32 {
        let t = ui.theme.clone();
        let mut y = r.y;
        match self.pair(ctx) {
            None => {
                let text = if self.picked.len() == 2 { tr("These two runs are of different tests, so their numbers cannot be compared.") } else { tr("Two runs of the same test are needed. Run it again, or open another model and run it there.") };
                y += say(ui, Rect::new(r.x, y + 4.0, r.w, 20.0), &text, t.muted) + 10.0;
            }
            Some((a, b)) => {
                // The two runs, chosen from every run of this test.
                let all: Vec<usize> = (0..self.history.len()).rev().filter(|&j| read::comparable(&self.history[j], &self.history[b])).take(60).collect();
                let names: Vec<String> = all.iter().map(|&j| self.run_name(j)).collect();
                let two = r.w >= 560.0;
                let w = if two { ((r.w - 16.0) / 2.0).min(400.0) } else { r.w };
                for (k, (now, color)) in [(a, t.palette[0]), (b, t.palette[1])].into_iter().enumerate() {
                    let c = if two { ui.at(r, k as f32 * (w + 16.0), w, y, 28.0) } else { ui.at(r, 0.0, w, y + k as f32 * 34.0, 28.0) };
                    ui.canvas.fill_round_rect(ui.at(c, 0.0, 10.0, c.y + 9.0, 10.0), 3.0, color);
                    let at = all.iter().position(|j| *j == now).unwrap_or(0);
                    if let Some(j) = act::dropdown(ui, "compare", id2("bench-pair", k), ui.at(c, 18.0, w - 18.0, c.y, 28.0), &names, at) {
                        self.picked = if k == 0 { vec![all[j], b] } else { vec![a, all[j]] };
                    }
                }
                y += if two { 40.0 } else { 74.0 };
                self.samples_at(a);
                self.samples_at(b);
                let (ra, rb) = (self.whole(a), self.whole(b));
                if let Some(v) = read::versus(&ra, &rb) {
                    let metric = read::main_metric(&ra).map(|m| m.name.clone()).unwrap_or_default();
                    // Two runs of one model are told apart by their time.
                    let (na, nb) = if ra.model == rb.model { (tr("The first run"), tr("The second run")) } else { (ra.model.clone(), rb.model.clone()) };
                    let (mut text, tone) = read::versus_sentence(&v, &na, &nb, &metric);
                    if ra.model == rb.model && matches!(v.pairs, Some([_, 0, 0, _])) {
                        text = tr("The same model gave the same answers both times, so there is nothing to tell apart. Choose a run of another model, or open one and run this test.");
                    }
                    let w = (r.w - 14.0).min(780.0);
                    let h = ui.paragraph_height(w, &text, 14.0, Font::Medium);
                    ui.canvas.fill_round_rect(ui.at(r, 0.0, 3.0, y + 1.0, h), 1.5, match tone { Tone::Good => t.good, Tone::Warn => t.warning, Tone::Plain => t.series });
                    ui.paragraph(ui.at(r, 14.0, w, y, 20.0), &text, 14.0, Font::Medium, t.ink);
                    y += h + 14.0;
                    y += self.draw_two(ui, Rect::new(r.x, y, r.w.min(820.0), 30.0), &ra, &rb);
                    if let Some([both, one, two, none]) = v.pairs {
                        y += 8.0 + heading(ui, Rect::new(r.x, y + 8.0, r.w, 22.0), &tr("On the same questions"));
                        let n = |k: usize| k.to_string();
                        // Every question both were asked, a tile each, coloured by who had it right.
                        let other: std::collections::HashMap<&str, &Sample> = rb.samples.iter().map(|s| (s.prompt.as_str(), s)).collect();
                        let both_asked: Vec<&Sample> = ra.samples.iter().filter(|s| other.contains_key(s.prompt.as_str())).collect();
                        let hues = [t.good, t.palette[0], t.palette[1], t.muted];
                        let board = Rect::new(r.x, y, r.w, 230.0);
                        stagecraft::ground(ui, board);
                        let said: Vec<(String, Option<Color>, String)> = [(tr("Both right"), both), (tr("Only the first right"), one), (tr("Only the second right"), two), (tr("Neither right"), none)].into_iter().zip(hues).map(|((w, k), c)| (format!("{w} {}", n(k)), Some(c), tr("Only the questions where they differ can tell which is better, so those are what is tested."))).collect();
                        stagecraft::chips(ui, board, 12.0, &said);
                        let of = |k: usize| both_asked.get(k).map(|s| match (s.correct, other[s.prompt.as_str()].correct) { (true, true) => hues[0], (true, false) => hues[1], (false, true) => hues[2], _ => hues[3] });
                        let grown = grow(ui, id("bench-pair-grow"), (a * 100_003 + b) as u64, 1.0);
                        wall(ui, board.pad(16.0, 46.0, 16.0, 16.0), both_asked.len(), grown, &of, &|k| both_asked.get(k).map(|s| short(&s.prompt, 160)).unwrap_or_default());
                        y += board.h + 10.0;
                        // The questions they disagree on.
                        for s in ra.samples.iter().filter(|s| other.get(s.prompt.as_str()).is_some_and(|o| o.correct != s.correct)).take(20) {
                            let who = if s.correct { t.palette[0] } else { t.palette[1] };
                            ui.canvas.fill_round_rect(ui.at(r, 0.0, 8.0, y + 8.0, 8.0), 2.0, who);
                            let line = ui.at(r, 16.0, r.w - 16.0, y, 24.0);
                            ui.label(line, &super::depth_parts::own(ui, &s.prompt.replace('\n', " ")), 12.0, Font::Regular, t.ink);
                            ui.tooltip(line, trf("{}\nRight answer: {}\nFirst: {}\nSecond: {}", &[&s.prompt, &s.expected, &s.got, &other[s.prompt.as_str()].got]));
                            y += 24.0;
                        }
                    }
                }
            }
        }
        // What others have published about this model.
        y += 10.0;
        y += heading(ui, Rect::new(r.x, y, r.w, 22.0), &tr("Published scores"));
        if let Some(j) = self.board.as_mut() {
            let done = j.done().cloned();
            match done {
                None => ui.state.animating = true,
                Some(res) => {
                    self.board = None;
                    match res {
                        Ok(rows) if rows.is_empty() => self.error = Some(tr("The leaderboard has no entry with that name.")),
                        Ok(rows) => self.board_rows = rows,
                        Err(e) => self.error = Some(e),
                    }
                }
            }
        }
        let busy = self.board.is_some();
        let label = if busy { tr("Looking up…") } else { tr("Look up on Hugging Face") };
        let bw = ui.button_width(&label);
        if act::button_enabled(ui, "leaderboard", ui.at(r, 0.0, bw, y, 28.0), &label, ButtonKind::Normal, !busy) {
            self.look_up(ctx);
        }
        y += 38.0;
        for b in self.board_rows.iter().take(10) {
            ui.label(ui.at(r, 0.0, r.w, y, 20.0), &super::depth_parts::own(ui, &b.model), 12.5, Font::Medium, t.ink);
            let scores = b.scores.iter().map(|(n, v)| format!("{n} {v:.1}")).collect::<Vec<_>>().join("   ");
            y += 20.0 + ui.paragraph(ui.at(r, 0.0, r.w, y + 20.0, 18.0), &scores, 12.0, Font::Regular, t.ink2) + 8.0;
        }
        y - r.y
    }

    /// Every number both runs have, side by side with the difference.
    fn draw_two(&self, ui: &mut Ui, r: Rect, a: &Run, b: &Run) -> f32 {
        let t = ui.theme.clone();
        let rows: Vec<(&Metric, &Metric)> = a.metrics.iter().filter_map(|m| Some((m, b.metrics.iter().find(|x| x.name == m.name)?))).take(16).collect();
        let w = [0.40, 0.20, 0.20, 0.20];
        let at = |ui: &Ui, c: usize, y: f32| ui.at(r, r.w * w[..c].iter().sum::<f32>(), r.w * w[c] - 8.0, y, 26.0);
        for (c, h) in [(1, tr("First")), (2, tr("Second")), (3, tr("Difference"))] {
            ui.label(at(ui, c, r.y), &h, 12.0, Font::Medium, t.muted);
        }
        let mut y = r.y + 26.0;
        for (x, z) in rows {
            ui.canvas.fill_rect(Rect::new(r.x, y, r.w, 1.0), t.grid);
            ui.label(at(ui, 0, y), &read::plain(&x.name), 12.5, Font::Regular, t.ink2);
            ui.label(at(ui, 1, y), &value(x), 12.5, Font::Medium, t.ink);
            ui.label(at(ui, 2, y), &value(z), 12.5, Font::Medium, t.ink);
            let d = z.value - x.value;
            let color: Color = match read::more_is_better(&x.name) {
                Some(up) if d.abs() > 1e-9 => if (d > 0.0) == up { t.good } else { t.critical },
                _ => t.muted,
            };
            ui.label(at(ui, 3, y), &crate::util::ltr(format!("{}{}", if d > 0.0 { "+" } else if d < 0.0 { "-" } else { "" }, read::few(d.abs()))), 12.5, Font::Medium, color);
            y += 26.0;
        }
        y - r.y + 6.0
    }

    fn draw_questions(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let samples = if self.job.is_some() {
            std::sync::Arc::new(self.live.clone())
        } else {
            match self.current(ctx) {
                Some(i) => self.samples_at(i),
                None => Default::default(),
            }
        };
        if samples.is_empty() {
            let text = match self.current(ctx) {
                Some(_) if self.job.is_none() => tr("This run kept no questions: it measured something else, or it is from an older version."),
                _ => tr("No questions yet. They are listed here as they are answered."),
            };
            ui.paragraph(ui.at(r, 0.0, r.w.min(700.0), r.y, 20.0), &text, 13.0, Font::Regular, t.muted);
            return;
        }
        let right = samples.iter().filter(|s| s.correct).count();
        let opts = [trf("All {}", &[&samples.len()]), trf("Wrong {}", &[&(samples.len() - right)]), trf("Right {}", &[&right])];
        let words: Vec<&str> = opts.iter().map(String::as_str).collect();
        let w = words.iter().map(|w| ui.text_width(w, 12.5, Font::Medium) + 24.0).sum::<f32>().min(r.w);
        if let Some(i) = act::tabs(ui, "show", ui.at(r, 0.0, w, r.y, 26.0), &words, self.filter) {
            self.filter = i;
        }
        let rows: Vec<&Sample> = samples.iter().filter(|s| self.filter == 0 || s.correct == (self.filter == 2)).collect();
        ui.scroll(id("bench-samples"), r.pad(0.0, 34.0, 0.0, 0.0), |ui, area| {
            let w = area.w - 10.0;
            let ow = crate::components::open_in_width(ui);
            let mut y = area.y;
            for (i, s) in rows.iter().enumerate() {
                let q = super::depth_parts::own(ui, s.prompt.trim());
                let q = short(&q, 400);
                let tw = w - 26.0 - ow - 12.0;
                let qh = ui.paragraph_height(tw, &q, 12.5, Font::Regular);
                let said = if s.correct { trf("It said: {}", &[&s.got]) } else { trf("It said: {}. Right answer: {}", &[&s.got, &s.expected]) };
                let said = short(&said, 300);
                let sh = ui.paragraph_height(tw, &said, 12.0, Font::Regular);
                let row = ui.at(area, 0.0, w, y, qh + sh + 12.0);
                if ui.canvas.clip_rect().y < row.bottom() && row.y < ui.canvas.clip_rect().bottom() {
                    ui.canvas.fill_rect(Rect::new(row.x, row.bottom(), row.w, 1.0), t.grid);
                    let c = if s.correct { t.good } else { t.critical };
                    ui.label(ui.at(row, 2.0, 20.0, y + 4.0, 19.0), if s.correct { "✓" } else { "✗" }, 13.0, Font::Bold, c);
                    ui.paragraph(ui.at(row, 26.0, tw, y + 4.0, qh), &q, 12.5, Font::Regular, t.ink);
                    ui.paragraph(ui.at(row, 26.0, tw, y + 4.0 + qh, sh), &said, 12.0, Font::Regular, if s.correct { t.muted } else { c });
                    // A wrong answer can be looked at closely in the views that run one prompt.
                    if !s.correct {
                        let target = crate::workspace::Target::new().prompt(&s.prompt).about(&format!("A wrong benchmark answer.\nQuestion: {}\nExpected: {}\nThe model answered: {}", s.prompt, s.expected, s.got));
                        let choices: Vec<crate::components::OpenIn> = [mark("Live"), mark("Chat"), mark("Text to text"), mark("Attribution"), mark("Logit lens")].into_iter().map(|v| (v, target.clone())).collect();
                        crate::components::open_in_menu(ui, ctx, ui.at(row, row.w - ow, ow, y + 5.0, 20.0), Some(row), id2("bench-open", i), &choices);
                    }
                }
                y += qh + sh + 13.0;
            }
            y - area.y
        });
    }

    /// Every run kept: a click shows one, ticks choose two to compare.
    fn draw_runs(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        if self.history.is_empty() {
            ui.label(ui.at(r, 0.0, r.w, r.y, 22.0), &tr("No result yet. Press Run."), 13.0, Font::Regular, t.muted);
            return;
        }
        let compare = tr("Compare the two ticked");
        let cw = ui.button_width(&compare);
        let export = tr("Export…");
        let ew = ui.button_width(&export);
        if act::button_enabled(ui, "compare", ui.at(r, 0.0, cw, r.y, 26.0), &compare, ButtonKind::Normal, self.picked.len() == 2) {
            self.tab = 1;
        }
        // On a narrow page the export goes under the button.
        let seg = 200.0;
        let one = r.w >= cw + seg + ew + 30.0;
        let (ex, ey) = if one { (r.w - seg - ew - 8.0, r.y) } else { (0.0, r.y + 32.0) };
        if let Some(k) = ui.segmented(ui.at(r, ex, seg, ey, 26.0), &["CSV", "Markdown", "JSON"], self.export_kind) {
            self.export_kind = k;
        }
        if ui.button(ui.at(r, ex + seg + 8.0, ew, ey, 26.0), &export, ButtonKind::Normal) {
            modeldive_ui::request_save(&format!("modeldive-benchmarks.{}", ["csv", "md", "json"][self.export_kind]));
        }
        let mut body = r.pad(0.0, ey + 34.0 - r.y, 0.0, 0.0);
        if self.picked.len() == 2 && self.pair(ctx).is_none() {
            let h = warn(ui, body, &tr("These two runs are of different tests, so their numbers cannot be compared."));
            body = body.pad(0.0, h, 0.0, 0.0);
        }
        let wide = r.w >= 620.0;
        let mut cols = vec![Column::new("", 0.05), Column::new(mark("Model"), 0.27), Column::new(mark("Test"), 0.24), Column::new(mark("Result"), 0.22)];
        if wide {
            cols.push(Column::new(mark("When"), 0.22));
        }
        // Newest first.
        let order: Vec<usize> = (0..self.history.len()).rev().collect();
        let (history, picked) = (&self.history, &self.picked);
        let cell = |row: usize, c: usize| {
            let run = &history[order[row]];
            match c {
                0 => Value::Check(picked.contains(&order[row])),
                1 => Value::Text(run.model.clone()),
                2 => Value::Text(read::title(read::test_of(run))),
                3 => read::main_metric(run).map_or(Value::Text(String::new()), |m| Value::Num(m.value, value(m))),
                _ => Value::Text(run.when.trim_end_matches(" UTC").to_string()),
            }
        };
        let ev = self.table.draw(ui, ctx, "bench-history", body, &cols, order.len(), 28.0, &cell, None);
        if let Some(&i) = ev.toggled.and_then(|(row, _)| order.get(row)) {
            if self.picked.contains(&i) {
                self.picked.retain(|p| *p != i);
            } else {
                // Two at a time: a third tick replaces the older one.
                if self.picked.len() == 2 {
                    self.picked.remove(0);
                }
                self.picked.push(i);
            }
        } else if let Some(&i) = ev.clicked.and_then(|row| order.get(row)) {
            if self.show_run(ctx, i).is_some() {
                self.tab = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mix_ups_are_counted_by_truth_and_answer() {
        let s = |e: &str, g: &str| Sample { prompt: String::new(), expected: e.into(), got: g.into(), correct: e == g, score: 0.0 };
        let (names, v) = mix_ups(&[s("a", "a"), s("a", "b"), s("a", "b"), s("b", "b")]).unwrap();
        assert_eq!(names, ["a", "b"]);
        assert_eq!(v, [1.0, 2.0, 0.0, 1.0]);
        assert!(mix_ups(&[s("a", "a")]).is_none());
    }
}
