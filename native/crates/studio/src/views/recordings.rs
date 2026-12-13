//! Recordings (App): every run recorded while it formed (ROADMAP 6p) — jobs of any view, and the
//! curves views push (Train loss, Benchmark running score, Convert per-block error…) — listed
//! newest first, live ones on top. The chosen one replays in the shared panel
//! (`components::recorder`), tied to the app clock, exports CSV / JSON / GIF and is the view's
//! headset scene.

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Key, Ui};

use super::{ActionSpec, View};
use crate::components::motion_previews::{self, PreviewKind};
use crate::components::recorder::{self, Replay};
use crate::lang::{mark, tr, tr_dyn, tr_s, trf};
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
            let guide = motion_previews::guide_for("Recordings");
            let accent = Color::hex(guide.accent_hex);
            let mut open_view: Option<&'static str> = None;
            let mut open_demo = false;
            ui.scroll(id("recordings-empty-scroll"), body, |ui, a| {
                let col_w = 960.0f32.min(a.w).max(240.0);
                let stacked = col_w < 680.0;
                let cpad = 18.0;
                let inner_w = (col_w - cpad * 2.0).max(200.0);
                let stage_w = if stacked { inner_w } else { (inner_w * 0.44).clamp(240.0, 380.0) };
                let info_w = if stacked { inner_w } else { (inner_w - stage_w - 22.0).max(220.0) };
                let head = tr_s(guide.headline);
                let sum = tr_s(guide.summary);
                let hlines = ui.text.wrap(head, info_w, 16.5, Font::Bold, ui.canvas.scale);
                let hh = hlines.len().max(1) as f32 * 22.0;
                let slines = ui.text.wrap(sum, info_w, 12.5, Font::Regular, ui.canvas.scale);
                let sh = slines.len().max(1) as f32 * 18.5;
                let bh: f32 = guide.bullets.iter().map(|b| ui.text.wrap(tr_s(b), (info_w - 22.0).max(120.0), 12.0, Font::Regular, ui.canvas.scale).len().max(1) as f32 * 17.5 + 4.0).sum();
                let info_h = 26.0 + hh + 6.0 + sh + 10.0 + bh;
                let stage_h = if stacked { 172.0 } else { info_h.max(204.0) };
                let top_h = if stacked { stage_h + 16.0 + info_h } else { stage_h.max(info_h) };
                let hero_h = cpad + top_h + 18.0 + 34.0 + cpad;
                let hero = Rect::new(a.x, a.y + 4.0, col_w, hero_h);
                ui.canvas.fill_round_rect(hero, 14.0, t.surface);
                ui.canvas.stroke_round_rect(hero, 14.0, 1.0, accent.with_alpha(if t.dark { 0.34 } else { 0.24 }));

                let inner = Rect::new(hero.x + cpad, hero.y + cpad, inner_w, hero_h - cpad * 2.0);
                let (stage_r, info_r) = if stacked {
                    (Rect::new(inner.x, inner.y, stage_w, stage_h), Rect::new(inner.x, inner.y + stage_h + 16.0, info_w, info_h))
                } else {
                    (ui.at(inner, 0.0, stage_w, inner.y, stage_h), ui.at(inner, stage_w + 22.0, info_w, inner.y, top_h))
                };
                motion_previews::draw_preview(ui, stage_r, PreviewKind::Recordings, accent, guide.badge);

                let mut iy = info_r.y;
                let tag = tr("No recordings yet");
                let tw = (ui.text_width(&tag, 10.5, Font::Bold) + 18.0).min(info_r.w);
                let pill_r = ui.at(info_r, 0.0, tw, iy, 20.0);
                ui.canvas.fill_round_rect(pill_r, 10.0, accent.with_alpha(if t.dark { 0.20 } else { 0.11 }));
                ui.canvas.stroke_round_rect(pill_r, 10.0, 1.0, accent.with_alpha(0.32));
                ui.label_center(pill_r, &tag, 10.5, Font::Bold, if t.dark { accent.mix(Color::WHITE, 0.25) } else { accent });
                iy += 26.0;
                for l in &hlines {
                    ui.label(Rect::new(info_r.x, iy, info_r.w, 22.0), l, 16.5, Font::Bold, t.ink);
                    iy += 22.0;
                }
                iy += 4.0;
                for l in &slines {
                    ui.label(Rect::new(info_r.x, iy, info_r.w, 18.5), l, 12.5, Font::Regular, t.ink2);
                    iy += 18.5;
                }
                iy += 10.0;
                for b in &guide.bullets {
                    let bt = tr_s(b);
                    let blines = ui.text.wrap(bt, (info_r.w - 22.0).max(120.0), 12.0, Font::Regular, ui.canvas.scale);
                    let dot = ui.at(info_r, 0.0, 14.0, iy + 2.0, 14.0);
                    ui.canvas.fill_circle(dot.x + 7.0, dot.y + 7.0, 6.5, accent.with_alpha(if t.dark { 0.22 } else { 0.13 }));
                    let ck = if t.dark { accent.mix(Color::WHITE, 0.28) } else { accent };
                    ui.canvas.line(dot.x + 4.4, dot.y + 7.1, dot.x + 6.4, dot.y + 9.2, 1.4, ck);
                    ui.canvas.line(dot.x + 6.4, dot.y + 9.2, dot.x + 10.0, dot.y + 5.0, 1.4, ck);
                    for (li, bl) in blines.iter().enumerate() {
                        ui.label(ui.at(info_r, 20.0, (info_r.w - 20.0).max(80.0), iy + li as f32 * 17.5, 17.5), bl, 12.0, Font::Regular, t.ink);
                    }
                    iy += blines.len().max(1) as f32 * 17.5 + 4.0;
                }

                // Single-line quick-start action bar to generate a live recording.
                let by = inner.y + top_h + 18.0;
                ui.canvas.fill_rect(Rect::new(inner.x, by - 10.0, inner.w, 1.0), t.border.with_alpha(0.55));
                let actions = [
                    (tr("Open Fine-Tune & Train"), Some("Train"), true),
                    (tr("Open Quantise & Convert"), Some("Convert"), false),
                    (tr("Try Demo Model (Instant)"), None, false),
                    (tr("Open Datasets 3-D"), Some("Datasets 3-D"), false),
                ];
                let aw: Vec<f32> = actions.iter().map(|(l, _, _)| ui.button_width(l) + 6.0).collect();
                let atot = aw.iter().sum::<f32>() + (actions.len() - 1) as f32 * 8.0;
                crate::components::hstrip(ui, id("rec-empty-btns"), Rect::new(inner.x, by, inner.w, 32.0), atot, t.surface, |ui, sr, sx| {
                    let mut ox = 0.0f32;
                    for ((lbl, target, prim), &w) in actions.iter().zip(&aw) {
                        let br = ui.at(sr, ox - sx, w, sr.y, 32.0);
                        if ui.button(br, lbl, if *prim { ButtonKind::Primary } else { ButtonKind::Normal }) {
                            if let Some(v) = target {
                                open_view = Some(v);
                            } else {
                                open_demo = true;
                            }
                        }
                        ox += w + 8.0;
                    }
                });

                // 3-card row explaining what gets captured automatically.
                let mut y = hero.bottom() + 16.0;
                ui.label(Rect::new(a.x, y, col_w, 18.0), &tr("Recorded automatically when you run").to_uppercase(), 10.5, Font::Bold, t.muted);
                y += 22.0;
                let cards = [
                    (tr("Training & LoRA curves"), tr("Step-by-step loss, learning rate, and validation metrics saved every step."), Color::hex(0xF59E0B), "Train"),
                    (tr("Quantisation & Benchmarks"), tr("Per-block compression error, speed (tok/s), and perplexity traces."), Color::hex(0x10B981), "Convert"),
                    (tr("3-D Scans & Headset Sync"), tr("Export standalone HTML replays or inspect live 3-D curves inside VR / AR."), Color::hex(0x06B6D4), "Headset"),
                ];
                let cols = if col_w >= 640.0 { 3 } else { 1 };
                let ch = if cols == 3 { 98.0 } else { 80.0 };
                let gap = 10.0;
                let cw = (col_w - gap * (cols - 1) as f32) / cols as f32;
                for (i, (title, desc, col, dest)) in cards.iter().enumerate() {
                    let cr = if cols == 3 {
                        ui.at(Rect::new(a.x, y, col_w, ch), i as f32 * (cw + gap), cw, y, ch)
                    } else {
                        Rect::new(a.x, y + i as f32 * (ch + gap), col_w, ch)
                    };
                    let hov = ui.hover(cr);
                    ui.canvas.fill_round_rect(cr, 10.0, if hov { t.wash } else { t.surface });
                    ui.canvas.stroke_round_rect(cr, 10.0, 1.0, if hov { col.with_alpha(0.55) } else { t.border });
                    if hov {
                        ui.set_cursor(Cursor::Hand);
                    }
                    let icon_r = ui.at(cr, 12.0, 26.0, cr.y + 12.0, 26.0);
                    ui.canvas.fill_round_rect(icon_r, 7.0, col.with_alpha(if t.dark { 0.22 } else { 0.12 }));
                    let cx = icon_r.x + 13.0;
                    let cy = icon_r.y + 13.0;
                    match i {
                        0 => {
                            ui.canvas.polyline(&[(cx - 6.0, cy + 4.0), (cx - 2.0, cy - 1.0), (cx + 2.0, cy + 1.0), (cx + 6.0, cy - 5.0)], 1.6, *col);
                        }
                        1 => {
                            ui.canvas.fill_round_rect(Rect::new(cx - 5.5, cy, 3.0, 5.5), 1.0, *col);
                            ui.canvas.fill_round_rect(Rect::new(cx - 1.5, cy - 3.0, 3.0, 8.5), 1.0, *col);
                            ui.canvas.fill_round_rect(Rect::new(cx + 2.5, cy - 5.5, 3.0, 11.0), 1.0, *col);
                        }
                        _ => {
                            ui.canvas.stroke_round_rect(Rect::new(cx - 6.5, cy - 4.0, 13.0, 8.0), 3.0, 1.4, *col);
                            ui.canvas.fill_circle(cx - 2.5, cy, 1.6, *col);
                            ui.canvas.fill_circle(cx + 2.5, cy, 1.6, *col);
                        }
                    }
                    ui.label(ui.at(cr, 46.0, (cr.w - 58.0).max(40.0), cr.y + 15.0, 18.0), title, 12.5, Font::Bold, t.ink);
                    ui.paragraph(ui.at(cr, 12.0, (cr.w - 24.0).max(60.0), cr.y + 44.0, cr.h - 50.0), desc, 11.5, Font::Regular, t.ink2);
                    if ui.clicked(cr) {
                        open_view = Some(dest);
                    }
                }
                let cards_h = if cols == 3 { ch } else { 3.0 * ch + 2.0 * gap };
                (y + cards_h) - a.y + 18.0
            });
            if open_demo {
                if let Ok(dir) = crate::demo_model::ensure() {
                    ctx.opening = Some(crate::open(dir));
                }
            } else if let Some(v) = open_view {
                ctx.open_in(v, crate::workspace::Target::new());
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
            ui.label(ui.at(rr, x, rr.w - x - 10.0, ry + 4.0, 18.0), &rec.title, 12.5, Font::Bold, t.ink);
            let sub = format!("{} · {} · {}", tr_dyn(&rec.source), trf("{} frames", &[&rec.frames.len().to_string()]), rec.when);
            ui.label(ui.at(rr, 10.0, rr.w - 20.0, ry + 23.0, 16.0), &sub, 10.5, Font::Regular, t.muted);
            if ui.clicked(rr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, rr, &rec.title, on) {
                self.chosen = Some(rec.id.clone());
            }
        }
        ui.canvas.pop_clip();
        let rec = visible[ci.min(visible.len() - 1)].clone();
        recorder::panel(ui, ctx, main, id("recordings-panel"), &rec, &mut self.replay);
        // Open the view it came from.
        let back = trf("Open {}", &[&tr_dyn(&rec.source)]);
        let bw = ui.button_width(&back);
        if ctx.views_here.contains(&rec.source.as_str()) && ui.button(Rect::new(main.right() - bw - 12.0, main.bottom() - 24.0, bw, 20.0), &back, ButtonKind::Ghost) {
            let src = rec.source.clone();
            ctx.open_in(&src, crate::workspace::Target::new());
        }
        // A shareable replay: one HTML file with the data and its own player.
        let share = tr("Share as a web page");
        let sw = ui.button_width(&share);
        let sr = Rect::new(main.right() - bw - sw - 20.0, main.bottom() - 24.0, sw, 20.0);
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
