//! The playback bar of every view that replays something step by step (Live, Live network, the
//! Tutorial): back to the start, one step back, play / pause, one step on, speed, and a rail to
//! scrub. The rail shows plain progress, a tick per step (coloured by the caller) or segments of
//! different lengths (scenes). Arrows and the rail follow the reading direction.

use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{Cursor, Font, Ui};

use crate::lang::tr;

/// What the bar shows.
pub struct Transport<'a> {
    pub playing: bool,
    /// Where playback is, from 0 to `len` (fractions inside a step allowed).
    pub position: f32,
    pub len: usize,
    /// Named speeds (shown as chips) and the chosen one.
    pub speeds: &'a [String],
    pub speed: usize,
    /// Show the back-to-start button.
    pub start: bool,
    /// A colour per step: the rail becomes a row of ticks.
    pub ticks: Option<&'a dyn Fn(usize) -> Color>,
    /// Relative lengths of the steps: the rail becomes segments (scenes of a lesson).
    pub segments: Option<&'a [f32]>,
    /// What hovering the rail at a step says.
    pub tip: Option<&'a dyn Fn(usize) -> String>,
    /// Text at the end ("12 / 40").
    pub count: String,
    /// Room kept free after the speeds for the caller's own control.
    pub extra_w: f32,
    /// Ink and accent of the stage the bar sits on.
    pub ink: Color,
    pub accent: Color,
}

/// What the person did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Event {
    Start,
    Back,
    Toggle,
    Next,
    Speed(usize),
    /// Scrubbed to this position (0..=len).
    Seek(f32),
}

#[derive(Clone, Copy, PartialEq)]
enum Icon {
    Start,
    Back,
    Play,
    Pause,
    Next,
}

fn icon_button(ui: &mut Ui, r: Rect, icon: Icon, ink: Color, accent: Color) -> bool {
    let hover = ui.hover(r);
    let primary = matches!(icon, Icon::Play | Icon::Pause);
    let bg = if primary { accent.with_alpha(if hover { 0.35 } else { 0.22 }) } else { ink.with_alpha(if hover { 0.10 } else { 0.04 }) };
    ui.canvas.fill_round_rect(r, 6.0, bg);
    ui.canvas.stroke_round_rect(r, 6.0, 1.0, if primary { accent.with_alpha(0.7) } else { ink.with_alpha(0.12) });
    let (cx, cy) = (r.x + r.w / 2.0, r.y + r.h / 2.0);
    // Arrows point the reading way.
    let s = if ui.state.rtl { -1.0 } else { 1.0 };
    let tri = |ui: &mut Ui, x: f32, dir: f32, size: f32| ui.canvas.fill_triangle([(x - dir * size * 0.5, cy - size * 0.6), (x - dir * size * 0.5, cy + size * 0.6), (x + dir * size * 0.6, cy)], ink);
    match icon {
        Icon::Play => tri(ui, cx + s, s, 10.0),
        Icon::Pause => {
            ui.canvas.fill_rect(Rect::new(cx - 4.5, cy - 6.0, 3.0, 12.0), ink);
            ui.canvas.fill_rect(Rect::new(cx + 1.5, cy - 6.0, 3.0, 12.0), ink);
        }
        Icon::Next => {
            tri(ui, cx - s, s, 8.0);
            ui.canvas.fill_rect(Rect::new(cx + 4.0 * s - if s < 0.0 { 2.0 } else { 0.0 }, cy - 5.0, 2.0, 10.0), ink);
        }
        Icon::Back => {
            tri(ui, cx + s, -s, 8.0);
            ui.canvas.fill_rect(Rect::new(cx - 6.0 * s - if s < 0.0 { 2.0 } else { 0.0 }, cy - 5.0, 2.0, 10.0), ink);
        }
        Icon::Start => {
            tri(ui, cx + 3.0 * s, -s, 7.0);
            tri(ui, cx - 2.0 * s, -s, 7.0);
            ui.canvas.fill_rect(Rect::new(cx - 7.5 * s - if s < 0.0 { 2.0 } else { 0.0 }, cy - 5.0, 2.0, 10.0), ink);
        }
    }
    if hover {
        ui.set_cursor(Cursor::Hand);
    }
    let name = match icon {
        Icon::Play => tr("Play"),
        Icon::Pause => tr("Pause"),
        Icon::Next => tr("Next step"),
        Icon::Back => tr("Step back"),
        Icon::Start => tr("Back to the start"),
    };
    ui.clicked(r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, r, &name, false)
}

fn chip(ui: &mut Ui, r: Rect, label: &str, on: bool, ink: Color, accent: Color) -> bool {
    let hover = ui.hover(r);
    ui.canvas.fill_round_rect(r, 5.0, if on { accent.with_alpha(0.3) } else { ink.with_alpha(if hover { 0.10 } else { 0.04 }) });
    ui.label_center(r, label, 10.0, Font::Mono, ink);
    if hover {
        ui.set_cursor(Cursor::Hand);
    }
    ui.clicked(r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, r, label, on)
}

/// Draw the bar in `r` (`wid` keeps the scrub). Returns what was done and the room kept for the
/// caller (`extra_w` wide, after the speeds).
pub fn transport(ui: &mut Ui, r: Rect, wid: u64, t: &Transport) -> (Vec<Event>, Rect) {
    let mut out = Vec::new();
    let b = 28.0;
    let y = r.y + (r.h - b) / 2.0;
    let mut x = 0.0;
    let mut icons = Vec::new();
    if t.start {
        icons.push(Icon::Start);
    }
    icons.extend([Icon::Back, if t.playing { Icon::Pause } else { Icon::Play }, Icon::Next]);
    for icon in icons {
        let w = if matches!(icon, Icon::Play | Icon::Pause) { 36.0 } else { b };
        let rect = ui.at(r, x, w, y, b);
        let tip = match icon {
            Icon::Start => tr("Back to the start"),
            Icon::Back => tr("One step back"),
            Icon::Play => tr("Play"),
            Icon::Pause => tr("Pause"),
            Icon::Next => tr("One step"),
        };
        ui.tooltip(rect, tip);
        if icon_button(ui, rect, icon, t.ink, t.accent) {
            out.push(match icon {
                Icon::Start => Event::Start,
                Icon::Back => Event::Back,
                Icon::Play | Icon::Pause => Event::Toggle,
                Icon::Next => Event::Next,
            });
        }
        x += w + 4.0;
    }
    x += 8.0;
    let count_w = (ui.text_width(&t.count, 11.0, Font::Mono) + 12.0).max(56.0);
    let extra_space = t.extra_w + if t.extra_w > 0.0 { 14.0 } else { 0.0 };
    if !t.speeds.is_empty() {
        let word = tr("speed");
        let ww = ui.text_width(&word, 9.5, Font::Mono) + 8.0;
        let full_speeds_w: f32 = ww + t.speeds.iter().map(|n| ui.text_width(n, 10.0, Font::Mono) + 17.0).sum::<f32>() + 10.0;
        if x + full_speeds_w + extra_space + count_w + 60.0 <= r.w {
            ui.label(ui.at(r, x, ww, r.y, r.h), &word, 9.5, Font::Mono, t.ink.with_alpha(0.6));
            x += ww;
            for (k, name) in t.speeds.iter().enumerate() {
                let w = ui.text_width(name, 10.0, Font::Mono) + 14.0;
                if chip(ui, ui.at(r, x, w, y + 3.0, b - 6.0), name, t.speed == k, t.ink, t.accent) {
                    out.push(Event::Speed(k));
                }
                x += w + 3.0;
            }
            x += 10.0;
        } else {
            // Narrow layout: collapse speed chips into one cycling chip so REC, rail and count never overflow.
            let cur = t.speeds.get(t.speed).or_else(|| t.speeds.first()).map(String::as_str).unwrap_or("");
            let lbl = format!("{cur} ▾");
            let w = (ui.text_width(&lbl, 10.0, Font::Mono) + 14.0).min((r.w - x - extra_space - count_w - 40.0).max(40.0));
            let cr = ui.at(r, x, w, y + 3.0, b - 6.0);
            ui.tooltip(cr, t.speeds.join(" · "));
            if chip(ui, cr, &lbl, true, t.ink, t.accent) {
                out.push(Event::Speed((t.speed + 1) % t.speeds.len()));
            }
            x += w + 8.0;
        }
    }
    let extra = ui.at(r, x, t.extra_w.min((r.w - x - count_w).max(0.0)), r.y, r.h);
    x += extra.w + if extra.w > 0.0 { 10.0 } else { 0.0 };
    // The rail.
    let rail_w = (r.w - x - count_w).max(24.0);
    let rail = ui.at(r, x, rail_w, r.y + 6.0, r.h - 12.0);
    ui.canvas.fill_round_rect(rail, 4.0, t.ink.with_alpha(0.04));
    let len = t.len.max(1);
    // Step boundaries along the rail, in reading order: (start, width) per step.
    let widths: Vec<f32> = match t.segments {
        Some(seg) if !seg.is_empty() && seg.len() == t.len => {
            let total: f32 = seg.iter().sum::<f32>().max(1e-6);
            seg.iter().map(|s| s / total * rail.w).collect()
        }
        _ => vec![rail.w / len as f32; len],
    };
    let starts: Vec<f32> = widths.iter().scan(0.0, |acc, w| {
        let s = *acc;
        *acc += w;
        Some(s)
    }).collect();
    let place = |ui: &Ui, from: f32, w: f32| if ui.state.rtl { Rect::new(rail.right() - from - w, rail.y, w, rail.h) } else { Rect::new(rail.x + from, rail.y, w, rail.h) };
    let along = |pos: f32| -> f32 {
        let i = (pos.floor() as usize).min(len - 1);
        starts.get(i).copied().unwrap_or(0.0) + widths.get(i).copied().unwrap_or(0.0) * (pos - i as f32).clamp(0.0, 1.0)
    };
    if let Some(colour) = t.ticks {
        for i in 0..t.len {
            let cell = place(ui, starts[i], widths[i]);
            let alpha = if (i as f32) < t.position { 0.85 } else { 0.25 };
            ui.canvas.fill_rect(Rect::new(cell.x, cell.y + 3.0, (cell.w - 0.5).max(0.5), cell.h - 6.0), colour(i).with_alpha(alpha));
        }
    } else if t.segments.is_some() {
        for i in 0..t.len {
            let seg = place(ui, starts[i], (widths[i] - 4.0).max(1.0));
            let seg = Rect::new(seg.x, seg.y + seg.h / 2.0 - 3.0, seg.w, 6.0);
            ui.canvas.fill_round_rect(seg, 3.0, t.ink.with_alpha(0.1));
            let k = (t.position - i as f32).clamp(0.0, 1.0);
            if k > 0.0 {
                let fill = place(ui, starts[i], (widths[i] - 4.0).max(1.0) * k);
                ui.canvas.fill_round_rect(Rect::new(fill.x, seg.y, fill.w, 6.0), 3.0, t.accent);
            }
        }
    } else {
        let done = place(ui, 0.0, along(t.position));
        ui.canvas.fill_round_rect(Rect::new(done.x, rail.y + rail.h / 2.0 - 3.0, done.w, 6.0), 3.0, t.accent);
    }
    let head = place(ui, along(t.position), 0.0).x;
    ui.canvas.fill_rect(Rect::new(head - 1.0, rail.y - 2.0, 2.0, rail.h + 4.0), t.ink);
    // Scrubbing.
    let to_pos = |ui: &Ui, mx: f32| -> f32 {
        let d = if ui.state.rtl { rail.right() - mx } else { mx - rail.x }.clamp(0.0, rail.w);
        for i in 0..len {
            if d <= starts[i] + widths[i] || i + 1 == len {
                return i as f32 + ((d - starts[i]) / widths[i].max(1e-6)).clamp(0.0, 1.0);
            }
        }
        len as f32
    };
    if ui.hover(rail) {
        ui.set_cursor(Cursor::Hand);
        let p = to_pos(ui, ui.input.mouse.0);
        if let Some(tip) = t.tip {
            let i = (p.floor() as usize).min(len - 1);
            ui.tip_here(tip(i));
        }
        if ui.input.pressed {
            ui.state.active = Some(wid);
        }
    }
    if ui.state.active == Some(wid) {
        if ui.input.down {
            out.push(Event::Seek(to_pos(ui, ui.input.mouse.0)));
        } else {
            ui.state.active = None;
        }
    }
    ui.label_right(ui.at(r, r.w - count_w, count_w, r.y, r.h), &t.count, 11.0, Font::Mono, t.ink);
    (out, extra)
}
