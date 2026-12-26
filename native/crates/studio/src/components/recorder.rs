//! The live / record / replay panel every view shares (ROADMAP 6p): the curves of a recording
//! drawn up to the playhead, what was happening at that frame, the playback bar (`playback`) to
//! replay or scrub, and export buttons (CSV, JSON, GIF). The playhead is tied to the app clock:
//! scrubbing ticks `ws.clock` (source "recording", step = the frame's step), and a tick from any
//! other source moves the playhead to that step. While the recording is live the playhead
//! follows the newest frame until the person scrubs.

use modeldive_ui::canvas::Rect;
use modeldive_ui::{ButtonKind, Font, Key, Ui};

use super::playback::{self, Event, Transport};
use crate::lang::{tr, tr_dyn, trf};
use crate::recordings::{self, Recording};
use crate::Ctx;

/// Where a panel's playhead is.
#[derive(Debug, Clone, Default)]
pub struct Replay {
    /// Frame index (fractions while playing).
    pub pos: f32,
    pub playing: bool,
    pub speed: usize,
    /// Playhead stuck to the newest frame (live); scrubbing clears it.
    pub follow: bool,
    /// The recording shown (a different one resets the playhead).
    pub id: String,
    seen_rev: u64,
    last_time: f64,
    /// The last export ("Saved to …").
    pub notice: Option<String>,
    /// Background export result slot so MP4/GIF encoding never blocks the UI thread.
    export_slot: Option<std::sync::Arc<std::sync::Mutex<Option<String>>>>,
    /// The panel has the keyboard (clicked into; a click elsewhere gives it back), so Space and
    /// the arrows only drive the replay when the person is working with it.
    pub focused: bool,
}

pub const SPEEDS: [f32; 4] = [0.5, 1.0, 4.0, 16.0];

impl Replay {
    pub fn at(&self, r: &Recording) -> usize {
        (self.pos.floor() as usize).min(r.frames.len().saturating_sub(1))
    }

    /// Point the panel at a recording (live ones are followed).
    pub fn show(&mut self, r: &Recording) {
        if self.id != r.id {
            self.id = r.id.clone();
            self.follow = r.live;
            self.playing = false;
            // Whole run shown at first; Play starts again from the beginning.
            self.pos = r.frames.len().saturating_sub(1) as f32;
        }
    }

    /// Move to a frame, ticking the shared clock.
    pub fn seek(&mut self, ctx: &mut Ctx, r: &Recording, frame: f32) {
        let n = r.frames.len();
        self.pos = frame.clamp(0.0, n.saturating_sub(1) as f32);
        self.follow = false;
        self.tick(ctx, r);
    }

    fn tick(&mut self, ctx: &mut Ctx, r: &Recording) {
        if let Some(f) = r.frames.get(self.at(r)) {
            ctx.ws.tick("recording", None, Some(f.step), self.playing);
            self.seen_rev = ctx.ws.clock.rev;
        }
    }
}

/// Draw the panel for `rec` in `r`. Keyboard: Space plays/pauses, ← → step, Home / End.
pub fn panel(ui: &mut Ui, ctx: &mut Ctx, r: Rect, wid: u64, rec: &Recording, st: &mut Replay) {
    let t = ui.theme.clone();
    st.show(rec);
    let n = rec.frames.len();
    let now = ui.input.time;
    let dt = if st.last_time > 0.0 { (now - st.last_time).clamp(0.0, 0.25) } else { 0.0 };
    st.last_time = now;
    // Follow ticks from other views (a Train step, the Math clock).
    if ctx.ws.clock.rev != st.seen_rev {
        st.seen_rev = ctx.ws.clock.rev;
        if ctx.ws.clock.source != "recording" {
            if let Some(step) = ctx.ws.clock.step {
                st.pos = rec.index_of_step(step) as f32;
                st.follow = false;
            }
        }
    }
    if st.follow && n > 0 {
        st.pos = (n - 1) as f32;
    }
    if st.playing && n > 0 {
        st.pos += dt as f32 * 10.0 * SPEEDS[st.speed.min(SPEEDS.len() - 1)];
        if st.pos >= (n - 1) as f32 {
            st.pos = (n - 1) as f32;
            st.playing = false;
        }
        st.tick(ctx, rec);
        ui.state.animating = true;
    }
    if rec.live {
        ui.state.animating = true;
    }
    let at = st.at(rec);
    // Focus: a click inside takes the keyboard, a click anywhere else gives it back.
    if ui.input.pressed {
        st.focused = ui.hover(r);
    }
    // Keys, only while the panel has focus and nothing is typing.
    if st.focused && ui.state.focus.is_none() && n > 0 {
        if ui.input.text == " " {
            st.playing = !st.playing;
            st.follow = false;
        } else if ui.input.key(if ui.state.rtl { Key::Left } else { Key::Right }) {
            st.seek(ctx, rec, at as f32 + 1.0);
        } else if ui.input.key(if ui.state.rtl { Key::Right } else { Key::Left }) {
            st.seek(ctx, rec, at as f32 - 1.0);
        } else if ui.input.key(Key::Home) {
            st.seek(ctx, rec, 0.0);
        } else if ui.input.key(Key::End) {
            st.seek(ctx, rec, n as f32);
        }
    }
    ui.canvas.fill_round_rect(r, 10.0, t.surface);
    ui.canvas.stroke_round_rect(r, 10.0, 1.0, t.border);
    let inner = r.inset(12.0);
    // Title line: live dot, title, source, frames · seconds.
    let head = Rect::new(inner.x, inner.y, inner.w, 20.0);
    let mut x = 0.0;
    if rec.live {
        let pulse = 0.55 + 0.45 * ((now * 4.0).sin() as f32).abs();
        let dot = ui.at(head, x, 10.0, head.y + 5.0, 10.0);
        ui.canvas.fill_round_rect(dot, 5.0, t.critical.with_alpha(pulse));
        x += 16.0;
        let w = ui.text_width(&tr("Recording"), 11.0, Font::Medium) + 10.0;
        ui.label(ui.at(head, x, w, head.y, 20.0), &tr("Recording"), 11.0, Font::Medium, t.critical);
        x += w;
    }
    let title = format!("{} · {}", tr_dyn(&rec.source), rec.title);
    let tw = (inner.w - x - 200.0).max(60.0);
    ui.label(ui.at(head, x, tw, head.y, 20.0), &title, 13.0, Font::Medium, t.ink);
    let count = trf("{} frames · {}s", &[&n.to_string(), &format!("{:.1}", rec.seconds())]);
    let cw = ui.text_width(&count, 11.0, Font::Regular) + 4.0;
    ui.label(ui.at(head, inner.w - cw, cw, head.y, 20.0), &count, 11.0, Font::Regular, t.muted);
    // Note at the playhead.
    let note_r = Rect::new(inner.x, head.bottom() + 2.0, inner.w, 18.0);
    if let Some(f) = rec.frames.get(at) {
        let pct = if f.fraction >= 0.0 { format!(" · {:.0}%", f.fraction * 100.0) } else { String::new() };
        let vals: Vec<String> = f.values.iter().filter(|(k, _)| k != "progress").take(4).map(|(k, v)| format!("{} {}", tr_dyn(k), fmt(*v))).collect();
        let s = format!("{} {} · {:.1}s{pct}  {}  {}", tr("step"), f.step, f.t, f.note, vals.join("  "));
        ui.label(note_r, &s, 11.0, Font::Regular, t.ink2);
    }
    // Curves up to the playhead: small multiples, each value on its own scale (a learning rate
    // of 1e-4 and a loss of 3 are both readable).
    let bar_h = 40.0;
    // A short panel gives up the curves first, then the row for saving: nothing lies over the bar.
    let room = inner.bottom() - note_r.bottom() - bar_h - 10.0;
    let saving = room >= 32.0;
    let chart_r = Rect::new(inner.x, note_r.bottom() + 4.0, inner.w, if saving { room - 32.0 } else { room.max(0.0) });
    if st.focused {
        ui.canvas.stroke_round_rect(r, 10.0, 2.0, t.series.with_alpha(0.6));
    }
    if chart_r.h < 16.0 {
        // No room for curves.
    } else if n == 0 {
        ui.label_center(chart_r, &tr("Nothing recorded yet"), 12.0, Font::Regular, t.muted);
    } else if n == 1 {
        // One moment is not a curve: say so and give its numbers.
        let h = ui.paragraph(Rect::new(chart_r.x, chart_r.y + 6.0, chart_r.w, 40.0), &tr("Only one moment was recorded, so there is no curve to draw. Its values:"), 12.5, Font::Regular, t.ink2);
        let items: Vec<(String, String)> = shown_names(rec).iter().filter_map(|k| rec.series(k).first().copied().filter(|v| v.is_finite()).map(|v| (tr_dyn(k), fmt(v)))).collect();
        crate::components::stats::chips(ui, Rect::new(chart_r.x, chart_r.y + 14.0 + h, chart_r.w, 40.0), &items);
    } else {
        multiples(ui, chart_r, rec, at);
    }
    // Playback bar + export.
    let bar = Rect::new(inner.x, chart_r.bottom() + 6.0, inner.w, bar_h);
    let speeds: Vec<String> = SPEEDS.iter().map(|s| format!("{s}×")).collect();
    let exports = [tr("CSV"), tr("JSON"), tr("GIF"), tr("Video")];
    let tp = Transport {
        playing: st.playing,
        position: st.pos,
        len: n.max(1),
        speeds: &speeds,
        speed: st.speed,
        start: true,
        ticks: None,
        segments: None,
        tip: Some(&|i| rec.frames.get(i).map(|f| format!("{} {} · {}", tr("step"), f.step, f.note)).unwrap_or_default()),
        count: format!("{} / {}", at + 1, n),
        extra_w: 0.0,
        ink: t.ink,
        accent: t.series,
    };
    let (events, _) = playback::transport(ui, bar, wid, &tp);
    // Saving has a row of its own under the playback bar.
    let extra = Rect::new(inner.x, inner.bottom() - 28.0, inner.w, 28.0);
    for e in events {
        match e {
            Event::Start => st.seek(ctx, rec, 0.0),
            Event::Back => st.seek(ctx, rec, at as f32 - 1.0),
            Event::Next => st.seek(ctx, rec, at as f32 + 1.0),
            Event::Toggle => {
                if !st.playing && at + 1 >= n {
                    st.pos = 0.0;
                }
                st.playing = !st.playing;
                st.follow = false;
            }
            Event::Speed(k) => st.speed = k,
            Event::Seek(p) => st.seek(ctx, rec, p),
        }
    }
    if !saving {
        return;
    }
    let mut ex = 0.0;
    let word = tr("Export");
    let ww = ui.text_width(&word, 11.0, Font::Regular) + 10.0;
    ui.label(ui.at(extra, ex, ww, extra.y, extra.h), &word, 11.0, Font::Regular, t.muted);
    ex += ww;
    if let Some(msg) = st.export_slot.as_ref().and_then(|s| s.lock().ok().and_then(|mut g| g.take())) {
        st.notice = Some(msg);
        st.export_slot = None;
    } else if st.export_slot.is_some() {
        ui.state.animating = true;
    }
    let exporting = st.export_slot.is_some();
    for (i, e) in exports.iter().enumerate() {
        let w = ui.button_width(e);
        let br = ui.at(extra, ex, w, extra.y + (extra.h - 26.0) / 2.0, 26.0);
        if ui.button_enabled(br, e, ButtonKind::Ghost, !exporting) {
            let fmt = ["csv", "json", "gif", "mp4"][i];
            let rec_owned = rec.clone();
            let slot = std::sync::Arc::new(std::sync::Mutex::new(None));
            st.export_slot = Some(slot.clone());
            st.notice = Some(tr("Exporting…"));
            std::thread::spawn(move || {
                let msg = match recordings::export(&rec_owned, fmt) {
                    Ok(p) => trf("Saved to {}", &[&p.display().to_string()]),
                    Err(e) => e,
                };
                if let Ok(mut g) = slot.lock() {
                    *g = Some(msg);
                }
            });
            ui.state.animating = true;
        }
        ex += w + 6.0;
    }
    if let Some(s) = &st.notice {
        ui.label(ui.at(extra, ex + 6.0, (extra.w - ex - 6.0).max(0.0), extra.y, extra.h), s, 11.0, Font::Regular, t.muted);
    }
}

/// The values shown as panels (progress only when it is the one value), at most six.
pub fn shown_names(rec: &Recording) -> Vec<String> {
    let names = rec.value_names();
    let names: Vec<String> = if names.len() > 1 { names.into_iter().filter(|k| k != "progress").collect() } else { names };
    names.into_iter().take(6).collect()
}

/// One strip per value, each scaled to its own range over the whole run, drawn up to the
/// playhead; the name, the value at the playhead and the range sit on the reading side.
fn multiples(ui: &mut Ui, r: Rect, rec: &Recording, at: usize) {
    let t = ui.theme.clone();
    let names = shown_names(rec);
    let k = names.len().max(1);
    let colors = [t.series, t.warning, t.good, t.critical, t.palette[4 % t.palette.len()], t.muted];
    let n = rec.frames.len();
    // Two columns when the rows would get too thin.
    let cols = if k > 2 && r.h / (k as f32) < 34.0 { 2 } else { 1 };
    let rows = k.div_ceil(cols);
    let gap = 6.0;
    let cw = (r.w - gap * (cols - 1) as f32) / cols as f32;
    let rh = (r.h - gap * (rows - 1) as f32) / rows as f32;
    let label_w = (cw * 0.28).clamp(90.0, 150.0);
    for (i, name) in names.iter().enumerate() {
        let (c, row) = (i / rows, i % rows);
        let cell = Rect::new(r.x + c as f32 * (cw + gap), r.y + row as f32 * (rh + gap), cw, rh);
        let (lab, plot) = ui.lead(cell, label_w);
        let plot = plot.pad(6.0, 2.0, 2.0, 2.0);
        let col = colors[i % colors.len()];
        let s = rec.series(name);
        let (lo, hi) = s.iter().filter(|v| v.is_finite()).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)));
        let (lo, hi) = if !lo.is_finite() { (0.0, 1.0) } else if hi > lo { (lo, hi) } else { (lo - 0.5 * lo.abs().max(1e-9), hi + 0.5 * hi.abs().max(1e-9)) };
        ui.canvas.fill_round_rect(plot, 4.0, t.wash);
        // Time runs in the reading direction, as the playback bar under it does.
        let rtl = ui.state.rtl;
        let x_of = |j: usize| {
            let k = if n > 1 { j as f32 / (n - 1) as f32 } else { 0.5 };
            if rtl { plot.right() - k * plot.w } else { plot.x + k * plot.w }
        };
        let y_of = |v: f64| plot.bottom() - 3.0 - ((v - lo) / (hi - lo)) as f32 * (plot.h - 6.0);
        let pts: Vec<(f32, f32)> = s.iter().enumerate().take(at + 1).filter(|(_, v)| v.is_finite()).map(|(j, v)| (x_of(j), y_of(*v))).collect();
        ui.canvas.polyline(&pts, 1.6, col);
        if let Some(&(x, y)) = pts.last() {
            ui.canvas.fill_circle(x, y, 2.6, col);
        }
        let hx = x_of(at);
        ui.canvas.fill_rect(Rect::new(hx, plot.y, 1.0, plot.h), t.axis);
        // Name · value at the playhead · range.
        // The latest value at or before the playhead (frames without this value carry it on).
        let now = s.iter().take(at + 1).rev().copied().find(|v| v.is_finite());
        ui.canvas.fill_round_rect(ui.at(lab, 0.0, 8.0, lab.y + 5.0, 8.0), 2.0, col);
        ui.label(ui.at(lab, 12.0, label_w - 12.0, lab.y, 16.0), &tr_dyn(name), 11.0, Font::Medium, t.ink);
        if rh >= 30.0 {
            ui.label(ui.at(lab, 12.0, label_w - 12.0, lab.y + 15.0, 15.0), &now.map(fmt).unwrap_or_else(|| "—".into()), 11.0, Font::Regular, t.ink2);
        }
        if rh >= 46.0 {
            ui.label(ui.at(lab, 12.0, label_w - 12.0, lab.y + 30.0, 14.0), &format!("{} … {}", fmt(lo), fmt(hi)), 9.5, Font::Regular, t.muted);
        }
        if ui.hover(plot) && n > 0 {
            let k = (ui.input.mouse.0 - plot.x) / plot.w.max(1.0);
            let k = if rtl { 1.0 - k } else { k };
            let j = (k * (n - 1).max(1) as f32).round().clamp(0.0, (n - 1) as f32) as usize;
            let v = s.get(j).copied().unwrap_or(f64::NAN);
            let step = rec.frames.get(j).map_or(0, |f| f.step);
            ui.tip(format!("{} {step}\n{}: {}", tr("step"), tr_dyn(name), fmt(v)), Rect::new(x_of(j) - 4.0, plot.y, 8.0, plot.h));
        }
    }
}

/// A view's own recorder strip (Train, Convert, Benchmark, Compare, Edit, Data prep…): the live
/// recording of `source`, else its last one this session, else the newest saved one. Draws
/// nothing (returns false) when the view has never recorded.
pub fn inline(ui: &mut Ui, ctx: &mut Ctx, r: Rect, wid: u64, source: &str, st: &mut Replay) -> bool {
    let Some(rec) = recordings::live_for(source).or_else(|| recordings::latest_for(source)) else { return false };
    panel(ui, ctx, r, wid, &rec, st);
    true
}

fn fmt(v: f64) -> String {
    if v != 0.0 && v.abs() < 0.01 {
        format!("{v:.2e}")
    } else if v.abs() >= 1000.0 || v == v.trunc() {
        format!("{v:.0}")
    } else if v.abs() >= 1.0 {
        format!("{v:.3}")
    } else {
        format!("{v:.4}")
    }
}

/// The small "● Recording · Replay" chip a view can put in a corner: shows while the view has a
/// live recording (or one finished this session) and opens it in Recordings.
pub fn chip(ui: &mut Ui, ctx: &mut Ctx, r: Rect, source: &str) -> bool {
    let t = ui.theme.clone();
    let live = recordings::live_summary_for(source);
    let label = match &live {
        Some(l) => trf("● Recording · {} frames", &[&l.frames.to_string()]),
        None => tr("Replay last run"),
    };
    let hover = ui.hover(r);
    ui.canvas.fill_round_rect(r, 5.0, if live.is_some() { t.critical.with_alpha(if hover { 0.18 } else { 0.10 }) } else { t.wash });
    ui.label_center(r, &label, 11.0, Font::Medium, if live.is_some() { t.critical } else { t.ink2 });
    if hover {
        ui.set_cursor(modeldive_ui::Cursor::Hand);
    }
    ui.tooltip(r, tr("Replay, scrub and export this view's runs in Recordings"));
    if ui.clicked(r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, r, &label, live.is_some()) {
        let mut tg = crate::workspace::Target::new();
        tg.action = Some(("open".into(), modeldive_core::obj! { "source" => source }));
        ctx.open_in("Recordings", tg);
        return true;
    }
    false
}

/// Views that carry their own recorder strip along the bottom (English names).
pub const INLINE: [&str; 6] = ["Train", "Convert", "Benchmark", "Compare", "Edit", "Data prep"];

/// The strip along the bottom of a view's area: a bar (open / close, "Open in Recordings") and,
/// when open, the replay panel of the view's run. `open` None = open while recording. Returns the
/// area left for the view itself (all of it when the view has never recorded).
pub fn strip(ui: &mut Ui, ctx: &mut Ctx, area: Rect, source: &str, st: &mut Replay, open: &mut Option<bool>) -> Rect {
    let Some(sum) = recordings::latest_summary_for(source) else { return area };
    let t = ui.theme.clone();
    // `MODELDIVE_REC_STRIP=1` opens every strip (snapshots of a finished run).
    static ALWAYS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let is_open = open.unwrap_or(sum.live || *ALWAYS.get_or_init(|| std::env::var_os("MODELDIVE_REC_STRIP").is_some_and(|v| v == "1")));
    let bar_h = 26.0;
    let panel_h = if is_open { (area.h * 0.38).clamp(150.0, 250.0) } else { 0.0 };
    if area.h < panel_h + bar_h + 160.0 {
        return area;
    }
    let bar = Rect::new(area.x, area.bottom() - bar_h, area.w, bar_h);
    let hover = ui.hover(bar);
    ui.canvas.fill_round_rect(bar, 6.0, if hover { t.wash } else { t.surface });
    ui.canvas.stroke_round_rect(bar, 6.0, 1.0, t.border);
    let mut x = 10.0;
    if sum.live {
        let pulse = 0.55 + 0.45 * ((ui.input.time * 4.0).sin() as f32).abs();
        ui.canvas.fill_round_rect(ui.at(bar, x, 8.0, bar.y + 9.0, 8.0), 4.0, t.critical.with_alpha(pulse));
        x += 14.0;
        ui.state.animating = true;
    }
    let arrow = if is_open { "▾" } else if ui.state.rtl { "◂" } else { "▸" };
    let label = format!("{arrow}  {} · {} · {}", if sum.live { tr("Recording") } else { tr("Last run") }, sum.title, trf("{} frames", &[&sum.frames.to_string()]));
    let go = tr("Open in Recordings");
    let gw = ui.text_width(&go, 11.0, Font::Regular) + 16.0;
    ui.label(ui.at(bar, x, bar.w - x - gw - 12.0, bar.y, bar_h), &label, 11.5, Font::Medium, if sum.live { t.critical } else { t.ink2 });
    let gr = ui.at(bar, bar.w - gw - 6.0, gw, bar.y + 3.0, bar_h - 6.0);
    let go_hover = ui.hover(gr);
    ui.label_center(gr, &go, 11.0, Font::Regular, if go_hover { t.series_strong } else { t.series });
    if ui.clicked(gr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, gr, &go, false) {
        let mut tg = crate::workspace::Target::new();
        tg.action = Some(("open".into(), modeldive_core::obj! { "id" => sum.id.clone() }));
        ctx.open_in("Recordings", tg);
    } else if (ui.clicked(bar) && !go_hover) | ui.a11y_control(modeldive_ui::a11y::Role::Button, ui.at(bar, 0.0, bar.w - gw - 12.0, bar.y, bar.h), &label, is_open) {
        *open = Some(!is_open);
    }
    if hover {
        ui.set_cursor(modeldive_ui::Cursor::Hand);
    }
    if is_open {
        if let Some(rec) = recordings::latest_for(source) {
            let pr = Rect::new(area.x, bar.y - panel_h - 4.0, area.w, panel_h);
            panel(ui, ctx, pr, modeldive_ui::id(&format!("rec-inline-{source}")), &rec, st);
            return Rect::new(area.x, area.y, area.w, (pr.y - 8.0 - area.y).max(0.0));
        }
    }
    Rect::new(area.x, area.y, area.w, (bar.y - 8.0 - area.y).max(0.0))
}
