//! Recordings (App): every run recorded while it formed (ROADMAP 6p) — jobs of any view, and the
//! curves views push (Train loss, Benchmark running score, Convert per-block error…) — listed
//! newest first, live ones on top. The chosen one replays in the shared panel
//! (`components::recorder`), tied to the app clock, exports CSV / JSON / GIF and is the view's
//! headset scene.

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Cursor, Font, Key, Ui};

use super::{ActionSpec, View};
use crate::components::recorder::{self, Replay};
use crate::lang::{mark, tr, tr_dyn, trf};
use crate::recordings::{self, Recording};
use crate::Ctx;

#[derive(Default)]
pub struct Recordings {
    list: Vec<Recording>,
    loaded: bool,
    loaded_at: f64,
    chosen: Option<String>,
    /// Only this view's recordings (English name), or all.
    source: Option<String>,
    replay: Replay,
    scroll: f32,
}

impl Recordings {
    fn refresh(&mut self, now: f64, force: bool) {
        let interval = if self.list.iter().any(|r| r.live) { 0.5 } else { 2.0 };
        if force || !self.loaded || (now - self.loaded_at).abs() >= interval {
            self.list = recordings::all();
            self.loaded = true;
            self.loaded_at = now;
        }
    }

    fn visible(&self) -> Vec<&Recording> {
        self.list.iter().filter(|r| self.source.as_deref().is_none_or(|s| r.source == s)).collect()
    }

    fn current(&self) -> Option<&Recording> {
        let v = self.visible();
        self.chosen.as_ref().and_then(|c| v.iter().find(|r| &r.id == c).copied()).or_else(|| v.first().copied())
    }
}

impl View for Recordings {
    fn name(&self) -> &'static str {
        mark("Recordings")
    }
    fn group(&self) -> &'static str {
        mark("App")
    }
    fn hint(&self) -> &'static str {
        mark("Every run recorded as it formed: replay, scrub with the shared clock, export, view in the headset")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        self.refresh(ui.input.time, false);
        let body = crate::components::header(ui, r, &tr("Recordings"), &tr("Runs that formed over time — conversions, training, benchmarks, edits, scans, downloads — recorded while they ran. Replay them with the playback bar (it moves the shared clock, so other views follow), export the frames, or open the headset to see the curves in 3-D."));
        let visible: Vec<Recording> = self.visible().into_iter().cloned().collect();
        if self.list.is_empty() {
            let labels = [tr("Open Train"), tr("Open Convert"), tr("Open Benchmark")];
            let names: Vec<&str> = labels.iter().map(String::as_str).collect();
            let (pressed, _) = crate::components::showcase::draw(
                ui,
                body,
                "Recordings",
                &tr("Nothing has been recorded yet"),
                &tr("Anything that takes time records itself: a training run, a conversion, a benchmark, a scan. Come back here to play it again step by step, set two runs beside each other, or save it as a film, a web page or a table."),
                &names,
            );
            if let Some(k) = pressed {
                ctx.open_in(["Train", "Convert", "Benchmark"][k], crate::workspace::Target::new());
            }
            return;
        }

        let (list_r, main) = ui.lead(body, 300.0_f32.min(body.w * 0.4));
        let main = main.pad(12.0, 0.0, 0.0, 0.0);
        // Framed left rail card with single-line scrollable source filter strip.
        ui.canvas.fill_round_rect(list_r, 10.0, t.surface);
        ui.canvas.stroke_round_rect(list_r, 10.0, 1.0, t.border);
        let lp = list_r.inset(10.0);
        let mut sources: Vec<String> = self.list.iter().map(|r| r.source.clone()).collect();
        sources.sort();
        sources.dedup();
        let mut chips: Vec<(Option<String>, String)> = vec![(None, tr("All"))];
        chips.extend(sources.iter().map(|s| (Some(s.clone()), tr_dyn(s))));
        let cwidths: Vec<f32> = chips.iter().map(|(_, l)| ui.text_width(l, 11.0, Font::Medium) + 18.0).collect();
        let ctotal: f32 = cwidths.iter().sum::<f32>() + (chips.len().saturating_sub(1)) as f32 * 6.0;
        crate::components::hstrip(ui, id("rec-source-strip"), Rect::new(lp.x, lp.y, lp.w, 24.0), ctotal, t.surface, |ui, sr, sx| {
            let mut ox = 0.0f32;
            for ((s, label), &w) in chips.iter().zip(&cwidths) {
                let cr = ui.at(sr, ox - sx, w, sr.y + 1.0, 22.0);
                let on = &self.source == s;
                let hov = ui.hover(cr);
                ui.canvas.fill_round_rect(cr, 11.0, if on { t.series.with_alpha(0.18) } else if hov { t.wash } else { t.chrome });
                ui.canvas.stroke_round_rect(cr, 11.0, 1.0, if on { t.series.with_alpha(0.45) } else { t.border.with_alpha(0.6) });
                if hov {
                    ui.set_cursor(Cursor::Hand);
                }
                ui.label_center(cr, label, 11.0, Font::Medium, if on { t.series_strong } else { t.ink2 });
                if ui.clicked(cr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, cr, label, on) {
                    self.source = s.clone();
                    self.chosen = None;
                }
                ox += w + 6.0;
            }
        });
        let rows_r = Rect::new(lp.x, lp.y + 32.0, lp.w, (lp.bottom() - (lp.y + 32.0)).max(40.0));
        if visible.is_empty() {
            crate::components::empty(ui, main, &tr("No recordings match this filter"), &tr("Choose All on the left to see every recording."));
            return;
        }
        let chosen_id = self.current().map(|r| r.id.clone()).unwrap_or_default();
        let ci = visible.iter().position(|r| r.id == chosen_id).unwrap_or(0);
        if ui.state.focus.is_none() {
            if ui.input.key(Key::Down) && ci + 1 < visible.len() {
                self.chosen = Some(visible[ci + 1].id.clone());
            } else if ui.input.key(Key::Up) && ci > 0 {
                self.chosen = Some(visible[ci - 1].id.clone());
            }
        }
        let row_h = 48.0;
        if ui.hover(rows_r) {
            self.scroll = (self.scroll - ui.input.scroll.1).clamp(0.0, (visible.len() as f32 * row_h - rows_r.h).max(0.0));
        }
        ui.canvas.push_clip(rows_r);
        for (i, rec) in visible.iter().enumerate() {
            let ry = rows_r.y + i as f32 * row_h - self.scroll;
            if ry + row_h < rows_r.y || ry > rows_r.bottom() {
                continue;
            }
            let rr = Rect::new(rows_r.x, ry, rows_r.w, row_h - 4.0);
            let on = rec.id == chosen_id;
            let hover = ui.hover(rr);
            ui.canvas.fill_round_rect(rr, 8.0, if on { t.series.with_alpha(0.14) } else if hover { t.wash } else { t.chrome });
            ui.canvas.stroke_round_rect(rr, 8.0, 1.0, if on { t.series.with_alpha(0.45) } else { t.border.with_alpha(0.55) });
            if hover {
                ui.set_cursor(Cursor::Hand);
            }
            let mut x = 10.0;
            if rec.live {
                ui.canvas.fill_circle(if ui.state.rtl { rr.right() - 14.0 } else { rr.x + 14.0 }, ry + 13.0, 4.0, t.critical);
                x += 14.0;
            }
            // The shape of what was recorded, small, at the row's end: its first curve, or dots
            // for its few moments.
            let mini = ui.at(rr, rr.w - 64.0, 54.0, ry + 8.0, 28.0);
            let curve = rec.frames.first().and_then(|f| f.values.first()).map(|v| rec.series(&v.0)).unwrap_or_default();
            let curve: Vec<f64> = curve.into_iter().filter(|v| v.is_finite()).collect();
            let tint = if on { t.series_strong } else { t.series };
            if curve.len() >= 3 {
                let (lo, hi) = curve.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, &v| (a.0.min(v), a.1.max(v)));
                let span = (hi - lo).max(1e-12);
                let take = curve.len().div_ceil(48);
                let pts: Vec<(f32, f32)> = curve.iter().step_by(take).enumerate().map(|(k, &v)| {
                    let u = k as f32 * take as f32 / (curve.len() - 1) as f32;
                    (if ui.state.rtl { mini.right() - u.min(1.0) * mini.w } else { mini.x + u.min(1.0) * mini.w }, mini.bottom() - ((v - lo) / span) as f32 * mini.h)
                }).collect();
                ui.canvas.polyline(&pts, 1.6, tint.with_alpha(if on || hover { 1.0 } else { 0.7 }));
                if let Some(&(x, y)) = pts.last() {
                    ui.canvas.fill_circle(x, y, 2.6, tint);
                }
            } else {
                for k in 0..rec.frames.len().clamp(1, 5) {
                    ui.canvas.fill_circle(mini.x + 8.0 + k as f32 * 10.0, mini.y + mini.h / 2.0, 2.6, tint.with_alpha(0.6));
                }
            }
            ui.label(ui.at(rr, x, rr.w - x - 74.0, ry + 4.0, 18.0), &rec.title, 12.5, Font::Bold, t.ink);
            let sub = format!("{} · {} · {}", tr_dyn(&rec.source), trf("{} frames", &[&rec.frames.len().to_string()]), rec.when);
            ui.label(ui.at(rr, 10.0, rr.w - 84.0, ry + 23.0, 16.0), &sub, 10.5, Font::Regular, t.muted);
            if ui.clicked(rr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, rr, &rec.title, on) {
                self.chosen = Some(rec.id.clone());
            }
        }
        ui.canvas.pop_clip();
        let rec = visible[ci.min(visible.len() - 1)].clone();
        // What to do with the recording has a row of its own under it.
        let foot = Rect::new(main.x, main.bottom() - 30.0, main.w, 30.0);
        let main = Rect::new(main.x, main.y, main.w, (main.h - 38.0).max(120.0));
        recorder::panel(ui, ctx, main, id("recordings-panel"), &rec, &mut self.replay);
        // Open the view it came from.
        let back = trf("Open {}", &[&tr_dyn(&rec.source)]);
        let elsewhere = rec.source != "Recordings" && ctx.views_here.contains(&rec.source.as_str());
        let bw = if elsewhere { ui.button_width(&back) } else { 0.0 };
        if elsewhere && ctx.views_here.contains(&rec.source.as_str()) && ui.button(ui.at(foot, foot.w - bw, bw, foot.y, 28.0), &back, ButtonKind::Ghost) {
            let src = rec.source.clone();
            ctx.open_in(&src, crate::workspace::Target::new());
        }
        // A shareable replay: one HTML file with the data and its own player.
        let share = tr("Share as a web page");
        let sw = ui.button_width(&share);
        let sr = ui.at(foot, foot.w - bw - sw - if bw > 0.0 { 8.0 } else { 0.0 }, sw, foot.y, 28.0);
        if ui.button(sr, &share, ButtonKind::Ghost) {
            match recordings::export(&rec, "html") {
                Ok(p) => ctx.notify(modeldive_ui::NoticeKind::Success, trf("Saved to {}", &[&p.display().to_string()])),
                Err(e) => ctx.notify(modeldive_ui::NoticeKind::Error, e),
            }
        }
        ui.tooltip(sr, tr("One HTML file with the curves and a 3-D player; opens offline in any browser"));
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let v = self.visible();
        let mut s = format!("Recordings view: {} recordings", v.len());
        if let Some(r) = self.current() {
            s += &format!("; showing {} · {} ({} frames, {:.1}s, at frame {})", r.source, r.title, r.frames.len(), r.seconds(), self.replay.at(r));
        }
        s
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let list = Json::Array(self.visible().iter().take(100).map(|r| r.summary()).collect());
        let mut j = obj! { "recordings" => list, "source" => self.source.clone().map_or(Json::Null, Json::from) };
        if let Some(r) = self.current() {
            j.insert("chosen", r.id.clone());
            j.insert("frame", self.replay.at(r));
        }
        j
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("list", mark("List recordings"), "Every recording (live first, then stored newest first): id, source view, title, frames, seconds, value names. Optional `source` narrows to one view (English name).").str("source", "Only recordings of this view.").read_only(),
            A::new("open", mark("Open a recording"), "Show a recording in the view: by `id`, or the newest of view `source` (English name). With neither, the newest of all.").str("id", "Recording id.").str("source", "View whose newest recording to open."),
            A::new("frames", mark("Read a recording's frames"), "All frames of a recording (t seconds, step, fraction, note, values), by `id` or the chosen one.").str("id", "Recording id.").read_only().returns("recording", crate::catalog::spec::t("object", "The recording with its frames.")),
            A::new("seek", mark("Move the playhead"), "Move the replay to frame `frame` (0-based) or to the frame showing producer step `step`; ticks the shared clock so other views follow.").int("frame", "Frame index.").int("step", "Producer step."),
            A::new("play", mark("Play or pause the replay"), "Start (true) or pause (false) the replay of the chosen recording.").bool("on", "Play when true."),
            A::new("export", mark("Export a recording"), "Write the chosen (or `id`) recording as csv, json, gif (the curves forming) or html (a shareable replay: one self-contained page with its own chart and 3-D player, light/dark, works offline) into the recordings folder; returns the path.").choice("format", "File format.", &["csv", "json", "gif", "html"]).str("id", "Recording id."),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        self.refresh(0.0, true);
        let arg = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        let pick = |me: &Self| arg("id").and_then(|i| me.list.iter().find(|r| r.id == i).cloned()).or_else(|| me.current().cloned());
        match action {
            "list" => {
                let src = arg("source");
                let v: Vec<Json> = self.list.iter().filter(|r| src.as_deref().is_none_or(|s| r.source == s)).map(|r| r.summary()).collect();
                Some(Json::Array(v).to_compact())
            }
            "open" => {
                if let Some(i) = arg("id") {
                    if !self.list.iter().any(|r| r.id == i) {
                        return Some(format!("no recording {i}"));
                    }
                    self.source = None;
                    self.chosen = Some(i);
                } else if let Some(s) = arg("source") {
                    self.source = Some(s.clone());
                    self.chosen = self.list.iter().find(|r| r.source == s).map(|r| r.id.clone());
                    if self.chosen.is_none() {
                        return Some(format!("no recording of {s} yet"));
                    }
                } else {
                    self.source = None;
                    self.chosen = self.list.first().map(|r| r.id.clone());
                }
                Some(self.current().map_or("no recordings".into(), |r| format!("showing {} · {} ({} frames)", r.source, r.title, r.frames.len())))
            }
            "frames" => pick(self).map(|r| r.to_json().to_compact()).or(Some("no recording".into())),
            "seek" => {
                let Some(r) = self.current().cloned() else { return Some("no recording".into()) };
                self.replay.show(&r);
                let f = match (args.get("frame").and_then(Json::as_i64), args.get("step").and_then(Json::as_i64)) {
                    (Some(f), _) => f.max(0) as usize,
                    (None, Some(s)) => r.index_of_step(s.max(0) as usize),
                    _ => return Some("give frame or step".into()),
                };
                self.replay.seek(ctx, &r, f as f32);
                Some(format!("at frame {} of {}", self.replay.at(&r), r.frames.len()))
            }
            "play" => {
                let on = args.get("on").and_then(Json::as_bool).unwrap_or(!self.replay.playing);
                self.replay.playing = on;
                self.replay.follow = false;
                Some(if on { "playing".into() } else { "paused".into() })
            }
            "export" => {
                let Some(r) = pick(self) else { return Some("no recording".into()) };
                let fmt = arg("format").unwrap_or_else(|| "csv".into());
                Some(match recordings::export(&r, &fmt) {
                    Ok(p) => format!("saved {}", p.display()),
                    Err(e) => e,
                })
            }
            _ => None,
        }
    }
    fn scene(&self, _ctx: &Ctx) -> Option<crate::xr::scene::Scene> {
        self.current().map(|r| recordings::scene(r, self.replay.at(r)))
    }
}
