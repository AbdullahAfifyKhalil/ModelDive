//! Models (Run → Models): several models running at once, side by side. Each one is a model
//! session (`crate::sessions`) with its own engine and run thread; memory is checked before it
//! loads (refused or queued with the reason), and each card shows its memory, tokens per second,
//! status and text. One prompt for all (comparison) or a prompt per model. The open model and
//! every other view are unchanged: these are extra models. The headset shows each as a live tower
//! it can place, run, pause and unload.

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::{ActionSpec, View};
use crate::components::act;
use crate::lang::{mark, tr, trf};
use crate::sessions::Status;
use crate::{util, Ctx};

#[derive(Default)]
pub struct Models {
    path: String,
    prompt: String,
    /// Per-session prompts typed in their cards.
    own: Vec<(u64, String)>,
    busy: bool,
    said: Option<String>,
    choosing: bool,
    /// The memory ring as drawn (it eases to the real share).
    gauge: f32,
}

fn num(args: &Json, k: &str) -> Option<f64> {
    args.get(k).and_then(Json::as_f64)
}

impl Models {
    fn ids(ctx: &Ctx, args: &Json) -> Vec<u64> {
        match (args.get("id").and_then(Json::as_i64), args.get("path").and_then(Json::as_str)) {
            (Some(i), _) => vec![i as u64],
            // A room's restore names sessions by file: the newest session of that file.
            (None, Some(p)) => ctx.sessions.list.iter().rev().find(|s| s.path == std::path::Path::new(p)).map(|s| vec![s.id]).unwrap_or_default(),
            (None, None) => ctx.sessions.list.iter().map(|s| s.id).collect(),
        }
    }
}

impl View for Models {
    fn name(&self) -> &'static str {
        mark("Models")
    }
    fn group(&self) -> &'static str {
        mark("Run")
    }
    fn hint(&self) -> &'static str {
        mark("Run several models at once, side by side: memory checked first, each with its own prompt or the same one, memory and speed per model")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.busy
    }
    fn wants_path(&self) -> bool {
        self.choosing
    }
    fn path_chosen(&mut self, ctx: &mut Ctx, path: &str) {
        self.choosing = false;
        let s = path.to_string();
        self.path = s.clone();
        self.act(ctx, "add", &obj! { "path" => s });
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn context(&self, ctx: &Ctx) -> String {
        let s = &ctx.sessions;
        let mut out = format!("Models view: {} model session(s); {} of {} budget committed. ", s.list.len(), util::bytes(s.committed() as f64), util::bytes(crate::sessions::budget() as f64));
        for m in &s.list {
            let l = m.snapshot();
            out.push_str(&format!("[{}] {}: {}{}, memory {} (estimate {}), {:.1} tok/s, {} tokens: {:?}. ", m.id, m.name, l.status.name(), if l.reason.is_empty() { String::new() } else { format!(" ({})", l.reason) }, util::bytes((l.loaded_bytes + l.cache_bytes) as f64), util::bytes(m.need as f64), l.tokens_per_second, l.written, l.text.chars().take(200).collect::<String>()));
        }
        out
    }
    fn data(&self, ctx: &Ctx) -> Json {
        ctx.sessions.to_json()
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("add", mark("Add a model"), "Add a model session beside the open model: its memory need is estimated first (weights + 2,048-token KV cache); it loads at once when it fits, waits in a queue when the models already loaded leave too little, or is refused with the reason when it can never fit.").path("path", "Model file or folder.").bool("current", "Add the model open in the app instead of a path."),
            A::new("run", mark("Run models"), "Run a prompt on one model session (id) or on every one (no id: the same prompt for side-by-side comparison). Runs once loaded if still loading or queued.").int("id", "Session id (from the data); none = all.").path("path", "Or the session of this model file (the newest one).").str("prompt", "The prompt (plain completion).").int("max_tokens", "Tokens to write (default 48).").range(1.0, 2048.0).num("temperature", "Sampling temperature (default 0 = greedy)."),
            A::new("pause", mark("Pause or resume a model"), "Pause (or resume with on=false) a running model session between tokens; its cache stays.").int("id", "Session id; none = all.").bool("on", "Pause (true, default) or resume (false)."),
            A::new("stop", mark("Stop a model's run"), "Stop the run of a model session (it stays loaded).").int("id", "Session id; none = all."),
            A::new("unload", mark("Unload a model"), "Unload a model session and free its memory; queued models that now fit start loading.").int("id", "Session id; none = all."),
            A::new("place", mark("Place a model in the room"), "Where a model session's live tower stands in the headset scene, relative to the open model (metres), and its scale.").int("id", "Session id.").path("path", "Or the session of this model file (the newest one).").list("at", "[x, y, z] in metres.").num("scale", "Scale (0.1–10)."),
            A::new("status", mark("Models status"), "Every model session: status, reason, memory (estimate, measured at load, KV cache in use), tokens per second, tokens written, prompt and text.").read_only(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let ids = Self::ids(ctx, args);
        let each = |ctx: &mut Ctx, f: &dyn Fn(&mut crate::sessions::Sessions, u64) -> Result<String, String>| -> String {
            if ids.is_empty() {
                return "no model sessions".into();
            }
            ids.iter().map(|i| f(&mut ctx.sessions, *i).unwrap_or_else(|e| format!("error: {e}"))).collect::<Vec<_>>().join("; ")
        };
        let r = match action {
            "add" => {
                let path = if args.get("current").and_then(Json::as_bool) == Some(true) { ctx.model.as_ref().map(|m| m.path.display().to_string()) } else { args.get("path").and_then(Json::as_str).map(String::from) };
                let Some(p) = path.filter(|p| !p.is_empty()) else { return Some("error: give a path (or current=true with a model open)".into()) };
                match ctx.sessions.add(std::path::Path::new(&p)) {
                    Ok((id, said)) => format!("session {id}: {said}"),
                    Err(e) => format!("error: {e}"),
                }
            }
            "run" => {
                let prompt = args.get("prompt").and_then(Json::as_str).map(String::from).unwrap_or_else(|| if ctx.ws.prompt.is_empty() { "The capital of France is".into() } else { ctx.ws.prompt.clone() });
                let n = num(args, "max_tokens").unwrap_or(48.0).clamp(1.0, 2048.0) as usize;
                let t = num(args, "temperature").unwrap_or(0.0) as f32;
                each(ctx, &|s, i| s.run(i, &prompt, n, t))
            }
            "pause" => {
                let on = args.get("on").and_then(Json::as_bool).unwrap_or(true);
                each(ctx, &|s, i| s.pause(i, on))
            }
            "stop" => each(ctx, &|s, i| s.stop(i)),
            "unload" => each(ctx, &|s, i| s.unload(i)),
            "place" => {
                let at = args.get("at").and_then(Json::as_array).filter(|a| a.len() == 3).map(|a| [0, 1, 2].map(|k| a[k].as_f64().unwrap_or(0.0) as f32));
                let scale = num(args, "scale").map(|v| v as f32);
                each(ctx, &|s, i| s.place(i, at, scale))
            }
            "status" => self.context(ctx),
            _ => return None,
        };
        self.said = Some(r.clone());
        Some(r)
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        ctx.sessions.tick();
        self.busy = ctx.sessions.list.iter().any(|s| matches!(s.status(), Status::Loading | Status::Running));
        let r = super::header(ui, r, &tr("Models"), &crate::components::stagecraft::one_sentence(&tr("Several models at once, side by side. Each one loads beside the open model with its own engine; its memory need is checked first, and it waits in a queue or is refused with the reason when there is not enough.")));
        let mut y = r.y;

        // The controls in two rows, and beside them the memory budget as a ring that fills.
        let ctrl_h = if self.said.is_some() { 112.0 } else { 92.0 };
        let ctrl_card = Rect::new(r.x, y, r.w, ctrl_h);
        ui.canvas.fill_round_rect(ctrl_card, 12.0, t.surface);
        ui.canvas.stroke_round_rect(ctrl_card, 12.0, 1.0, t.border);
        let whole = ctrl_card.pad(14.0, 12.0, 14.0, 12.0);
        let (ring_r, cp) = ui.trail(whole, 84.0);
        let cp = if ui.state.rtl { cp.pad(8.0, 0.0, 0.0, 0.0) } else { cp.pad(0.0, 0.0, 8.0, 0.0) };
        let mut cy = cp.y;

        // Row 1: Path + Browse + Add open model + Add
        let browse_l = tr("Browse…");
        let open_m_l = tr("Add open model");
        let add_l = tr("Add");
        let bw_br = ui.button_width(&browse_l).max(86.0);
        let bw_op = ui.button_width(&open_m_l).max(128.0);
        let bw_ad = ui.button_width(&add_l).max(76.0);
        let btns_w = bw_br + bw_op + bw_ad + 16.0;
        let field_w = (cp.w - btns_w - 8.0).max(120.0);
        let row1 = Rect::new(cp.x, cy, cp.w, 30.0);
        act::text_field(ui, "add", id("models-path"), ui.at(row1, 0.0, field_w, cy, 30.0), &mut self.path, &tr("Model file or folder…"));
        let bx0 = field_w + 8.0;
        if act::button(ui, "add", ui.at(row1, bx0, bw_br, cy, 30.0), &browse_l, ButtonKind::Normal) {
            self.choosing = true;
            modeldive_ui::request_open(true);
        }
        if act::button_enabled(ui, "add", ui.at(row1, bx0 + bw_br + 8.0, bw_op, cy, 30.0), &open_m_l, ButtonKind::Normal, ctx.model.is_some()) {
            self.act(ctx, "add", &obj! { "current" => true });
        }
        if act::button(ui, "add", ui.at(row1, bx0 + bw_br + bw_op + 16.0, bw_ad, cy, 30.0), &add_l, ButtonKind::Primary) && !self.path.trim().is_empty() {
            let p = self.path.trim().to_string();
            self.act(ctx, "add", &obj! { "path" => p });
        }
        cy += 38.0;

        // Row 2: Shared prompt + Stop all + Run all.
        if self.prompt.is_empty() {
            self.prompt = if ctx.ws.prompt.is_empty() { "The capital of France is".into() } else { ctx.ws.prompt.clone() };
        }
        let stop_l = tr("Stop all");
        let run_l = tr("Run all");
        let sw = ui.button_width(&stop_l).max(86.0);
        let rw_btn = ui.button_width(&run_l).max(96.0);
        let p_field_w = (cp.w - sw - rw_btn - 16.0).max(120.0);
        let row2 = Rect::new(cp.x, cy, cp.w, 30.0);
        let enter = act::text_field(ui, "run", id("models-prompt"), ui.at(row2, 0.0, p_field_w, cy, 30.0), &mut self.prompt, &tr("The same prompt for every model"));
        if act::button_enabled(ui, "stop", ui.at(row2, p_field_w + 8.0, sw, cy, 30.0), &stop_l, ButtonKind::Normal, !ctx.sessions.list.is_empty()) {
            self.act(ctx, "stop", &Json::object());
        }
        if act::button_enabled(ui, "run", ui.at(row2, p_field_w + sw + 16.0, rw_btn, cy, 30.0), &run_l, ButtonKind::Primary, !ctx.sessions.list.is_empty()) || enter {
            let p = self.prompt.clone();
            self.act(ctx, "run", &obj! { "prompt" => p });
        }
        cy += 38.0;

        // The memory budget: how much of it the loaded models have taken; the figures are
        // what pointing at the ring says.
        let budget = crate::sessions::budget().max(1);
        let committed = ctx.sessions.committed();
        let free = modeldive_ui::sys::memory_available().unwrap_or(0);
        let frac = (committed as f32 / budget as f32).clamp(0.0, 1.0);
        let mem_lbl = trf("Memory budget: {} / {} committed · {} free now", &[&util::bytes(committed as f64), &util::bytes(budget as f64), &util::bytes(free as f64)]);
        // It turns to its new value rather than jumping there.
        if ui.input.time <= 0.0 || (self.gauge - frac).abs() < 0.004 {
            self.gauge = frac;
        } else {
            self.gauge += (frac - self.gauge) * 0.18;
            ui.state.animating = true;
        }
        let (gx, gy, gr) = (ring_r.x + ring_r.w / 2.0, cp.y + 25.0, 22.0);
        ui.label_center(Rect::new(ring_r.x - 4.0, cp.y + 53.0, ring_r.w + 8.0, 16.0), &tr("Memory"), 11.0, Font::Medium, t.ink2);
        let colour = if frac > 0.85 { t.warning } else { Color::hex(0x8B5CF6) };
        ui.canvas.stroke_circle(gx, gy, gr, 5.0, t.track);
        if self.gauge > 0.003 {
            let steps = ((self.gauge * 60.0).ceil() as usize).max(1);
            let arc: Vec<(f32, f32)> = (0..=steps)
                .map(|k| {
                    let a = -std::f32::consts::FRAC_PI_2 + std::f32::consts::TAU * self.gauge * k as f32 / steps as f32;
                    (gx + a.cos() * gr, gy + a.sin() * gr)
                })
                .collect();
            ui.canvas.polyline(&arc, 5.0, colour);
        }
        ui.label_center(Rect::new(gx - gr, gy - 9.0, gr * 2.0, 18.0), &crate::lang::quantity(&format!("{:.0}%", frac * 100.0)), 11.5, Font::Bold, t.ink);
        ui.tooltip(Rect::new(gx - gr - 6.0, gy - gr - 6.0, gr * 2.0 + 12.0, gr * 2.0 + 12.0), mem_lbl.clone());
        ui.a11y_control(modeldive_ui::a11y::Role::Image, Rect::new(gx - gr, gy - gr, gr * 2.0, gr * 2.0), &mem_lbl, false);
        if let Some(s) = &self.said {
            ui.label(Rect::new(cp.x, cy, cp.w, 16.0), s, 11.5, Font::Medium, t.series_strong);
        }
        y = ctrl_card.bottom() + 12.0;

        if ctx.sessions.list.is_empty() {
            // Nothing beside the open model yet: the page's own moving picture, large, one
            // sentence and the three ways to add a model.
            let area = Rect::new(r.x, y, r.w, (r.bottom() - y).max(200.0));
            crate::components::stagecraft::ground(ui, area);
            let labels = [tr("Add the small demo model"), tr("Choose a model…"), tr("Open Model zoo")];
            let say = crate::components::stagecraft::one_sentence(&tr("Load a second one to run both on the same prompt, side by side: their answers, their speed and the memory each takes. A model is loaded only if it fits in the memory that is free. Arena, Eval and Compare use the models loaded here."));
            let text_w = (area.w - 40.0).min(760.0);
            let say_h = ui.paragraph_height(text_w, &say, 13.5, Font::Regular);
            let widths: Vec<f32> = labels.iter().map(|b| ui.button_width(b) + 6.0).collect();
            let row_w = widths.iter().sum::<f32>() + 16.0;
            let stacked = row_w > area.w - 28.0;
            let foot_h = 30.0 + say_h + 14.0 + if stacked { 3.0 * 40.0 } else { 34.0 } + 18.0;
            let room = Rect::new(area.x + 16.0, area.y + 16.0, area.w - 32.0, (area.h - foot_h - 28.0).max(0.0));
            if room.h >= 70.0 {
                // Three models side by side, each a stack of layers lit in turn at its own
                // speed, writing its own lines: what the page will show.
                let now = if ui.input.time > 0.0 { ui.input.time as f32 } else { 1.3 };
                let shown = if room.w >= 520.0 { 3 } else { 2 };
                let gap = 14.0;
                let pw = (room.w - gap * (shown as f32 - 1.0)) / shown as f32;
                for (k, (col, layers, pace)) in [(t.series, 6usize, 0.55f32), (t.good, 9, 0.8), (Color::hex(0x8B5CF6), 12, 0.4)].into_iter().take(shown).enumerate() {
                    let pr = ui.at(room, k as f32 * (pw + gap), pw, room.y, room.h);
                    ui.canvas.fill_round_rect(pr, 12.0, col.with_alpha(0.07));
                    ui.canvas.stroke_round_rect(pr, 12.0, 1.0, col.with_alpha(0.35));
                    let lines_h = (pr.h * 0.3).clamp(0.0, 90.0);
                    let stack = Rect::new(pr.x + pr.w * 0.18, pr.y + 16.0, pr.w * 0.64, pr.h - 32.0 - lines_h);
                    let sh = (stack.h / layers as f32).min(26.0);
                    let top = stack.y + (stack.h - sh * layers as f32) / 2.0;
                    let at = (now * pace).fract() * (layers as f32 + 1.0);
                    for j in 0..layers {
                        let near = (1.0 - (at - j as f32).abs() / 1.6).clamp(0.0, 1.0);
                        let w = stack.w * (0.8 + 0.2 * near);
                        ui.canvas.fill_round_rect(Rect::new(stack.x + (stack.w - w) / 2.0, top + (layers - 1 - j) as f32 * sh + 1.5, w, (sh - 3.0).max(2.0)), 5.0, col.with_alpha(0.2 + 0.8 * near));
                    }
                    // Its answer, being written.
                    let rows = ((lines_h - 8.0) / 14.0).floor().max(0.0) as usize;
                    let written = (now * pace * 0.5).fract() * rows as f32;
                    for j in 0..rows {
                        let full = (written - j as f32).clamp(0.0, 1.0);
                        let lr = ui.at(pr, 16.0, (pr.w - 32.0) * (0.55 + 0.4 * ((j * 7 + k * 3) % 5) as f32 / 5.0), pr.bottom() - lines_h + j as f32 * 14.0, 6.0);
                        ui.canvas.fill_round_rect(lr, 3.0, t.track);
                        if full > 0.0 {
                            ui.canvas.fill_round_rect(ui.at(lr, 0.0, lr.w * full, lr.y, lr.h), 3.0, col.with_alpha(0.75));
                        }
                    }
                }
                if ui.input.time > 0.0 {
                    ui.state.animating = true;
                }
            }
            let mut ty = area.bottom() - foot_h;
            let tx = area.x + (area.w - text_w) / 2.0;
            ui.label_center(Rect::new(tx, ty, text_w, 24.0), &tr("Only the open model is loaded"), 17.0, Font::Bold, t.ink);
            ty += 30.0;
            let lines = ui.text.wrap(&say, text_w, 13.5, Font::Regular, ui.canvas.scale);
            for (i, line) in lines.iter().enumerate() {
                ui.label_center(Rect::new(tx, ty + i as f32 * 20.0, text_w, 20.0), line, 13.5, Font::Regular, t.ink2);
            }
            ty += say_h + 14.0;
            let mut pressed = None;
            let mut bx = area.x + (area.w - row_w) / 2.0;
            for (i, b) in labels.iter().enumerate() {
                let br = if stacked { Rect::new(area.x + 14.0, ty + i as f32 * 40.0, area.w - 28.0, 34.0) } else { Rect::new(bx, ty, widths[i], 34.0) };
                bx += widths[i] + 8.0;
                if act::button(ui, "add", br, b, if i == 0 { ButtonKind::Primary } else { ButtonKind::Normal }) {
                    pressed = Some(i);
                }
            }
            let (add_demo, do_browse, open_zoo) = (pressed == Some(0), pressed == Some(1), pressed == Some(2));
            if add_demo {
                if let Ok(dir) = crate::demo_model::ensure() {
                    let p = dir.display().to_string();
                    self.path = p.clone();
                    self.act(ctx, "add", &obj! { "path" => p });
                }
            } else if do_browse {
                self.choosing = true;
                modeldive_ui::request_open(true);
            } else if open_zoo {
                ctx.open_in(mark("Model zoo"), crate::workspace::Target::new());
            }
            return;
        }
        // Cards side by side.
        let n = ctx.sessions.list.len();
        let gap = 14.0;
        let cols = n.min(((r.w + gap) / 300.0).floor().max(1.0) as usize);
        let cw = (r.w - gap * (cols as f32 - 1.0)) / cols as f32;
        let ch = ((r.bottom() - y) / n.div_ceil(cols) as f32 - gap).max(220.0);
        let list: Vec<(u64, String, u64, crate::sessions::Live)> = ctx.sessions.list.iter().map(|s| (s.id, s.name.clone(), s.need, s.snapshot())).collect();
        let mut todo: Vec<(&'static str, Json)> = Vec::new();
        for (k, (sid, name, need, l)) in list.iter().enumerate() {
            let (cx, cy) = (k % cols, k / cols);
            let x = if ui.state.rtl { r.right() - (cx as f32 + 1.0) * cw - cx as f32 * gap } else { r.x + cx as f32 * (cw + gap) };
            let c = Rect::new(x, y + cy as f32 * (ch + gap), cw, ch);
            ui.canvas.fill_round_rect(c, 10.0, t.surface);
            ui.canvas.stroke_round_rect(c, 10.0, 1.0, t.border);
            let p = c.pad(14.0, 12.0, 14.0, 12.0);
            let colour = match l.status {
                Status::Running => t.series,
                Status::Ready => t.good,
                Status::Paused | Status::Queued => t.warning,
                Status::Refused | Status::Failed => t.critical,
                _ => t.muted,
            };
            ui.label(Rect::new(p.x, p.y, p.w, 20.0), name, 14.0, Font::Medium, t.ink);
            // The state as a dot (it beats while the model loads or writes) and one word.
            let dot = ui.at(p, 5.0, 0.0, p.y + 31.0, 0.0);
            if matches!(l.status, Status::Running | Status::Loading) {
                let beat = 0.5 + 0.5 * (ui.input.time as f32 * 4.0).sin();
                ui.canvas.fill_circle(dot.x, dot.y, 5.0 + 3.0 * beat, colour.with_alpha(0.3 - 0.15 * beat));
            }
            ui.canvas.fill_circle(dot.x, dot.y, 4.0, colour);
            ui.label(ui.at(p, 16.0, p.w - 16.0, p.y + 22.0, 18.0), &format!("{}{}", l.status.title(), if l.model_type.is_empty() { String::new() } else { format!(" · {}", l.model_type) }), 12.5, Font::Medium, colour);
            // Three figures; the others are what pointing at them says.
            let figures = [
                (format!("{} · {}", tr("Memory"), util::bytes((l.loaded_bytes + l.cache_bytes) as f64)), None, format!("{} · {}: {}", trf("{} (estimate {})", &[&util::bytes((l.loaded_bytes + l.cache_bytes) as f64), &util::bytes(*need as f64)]), tr("KV cache in use"), util::bytes(l.cache_bytes as f64))),
                (trf("{} tok/s", &[&crate::lang::quantity(&format!("{:.1}", l.tokens_per_second))]), (l.status == Status::Running).then_some(t.series), format!("{}: {}", tr("Load time"), crate::lang::quantity(&format!("{:.1} s", l.load_seconds)))),
                (format!("{} · {}", tr("Tokens"), crate::lang::quantity(&format!("{}", l.written))), None, String::new()),
            ];
            crate::components::stagecraft::chips(ui, Rect::new(p.x, p.y + 38.0, p.w + 10.0, 40.0), 0.0, &figures);
            let mut yy = p.y + 82.0;
            if !l.reason.is_empty() {
                yy += ui.paragraph(Rect::new(p.x, yy, p.w, 60.0), &l.reason, 12.0, Font::Regular, colour) + 4.0;
            }
            // Own prompt + controls.
            let own = match self.own.iter().position(|(i, _)| i == sid) {
                Some(i) => i,
                None => {
                    self.own.push((*sid, self.prompt.clone()));
                    self.own.len() - 1
                }
            };
            // The bottom of the card: this model's prompt and its four buttons at their own
            // width, on one row where they fit and on two where they do not.
            let paused = l.status == Status::Paused;
            let labels = [tr("Run"), if paused { tr("Resume") } else { tr("Pause") }, tr("Stop"), tr("Unload")];
            let widths: Vec<f32> = labels.iter().map(|s| ui.button_width(s).max(72.0)).collect();
            let buttons_w = widths.iter().sum::<f32>() + 18.0;
            let one_row = p.w >= buttons_w + 190.0;
            let foot_h = if one_row { 30.0 } else { 66.0 };
            let foot_y = c.bottom() - 12.0 - foot_h;
            let wid = id(&format!("models-own-{sid}"));
            let field = if one_row { ui.at(p, 0.0, p.w - buttons_w - 10.0, foot_y, 30.0) } else { Rect::new(p.x, foot_y, p.w, 30.0) };
            let enter = act::text_field(ui, "run", wid, field, &mut self.own[own].1, &tr("This model's prompt"));
            let by = if one_row { foot_y + 1.0 } else { foot_y + 38.0 };
            let mut bx = if one_row { p.w - buttons_w } else { 0.0 };
            let mut place = |ui: &Ui, i: usize| {
                let w = if one_row { widths[i] } else { (p.w - 18.0) / 4.0 };
                let b = ui.at(p, bx, w, by, 28.0);
                bx += w + 6.0;
                b
            };
            let (b0, b1, b2, b3) = (place(ui, 0), place(ui, 1), place(ui, 2), place(ui, 3));
            let can_run = matches!(l.status, Status::Ready | Status::Running | Status::Paused | Status::Loading | Status::Queued);
            if act::button_enabled(ui, "run", b0, &labels[0], ButtonKind::Primary, can_run) || enter {
                todo.push(("run", obj! { "id" => *sid as i64, "prompt" => self.own[own].1.clone() }));
            }
            if act::button_enabled(ui, "pause", b1, &labels[1], ButtonKind::Normal, matches!(l.status, Status::Running | Status::Paused)) {
                todo.push(("pause", obj! { "id" => *sid as i64, "on" => !paused }));
            }
            if act::button_enabled(ui, "stop", b2, &labels[2], ButtonKind::Normal, matches!(l.status, Status::Running | Status::Paused)) {
                todo.push(("stop", obj! { "id" => *sid as i64 }));
            }
            if act::button(ui, "unload", b3, &labels[3], ButtonKind::Ghost) {
                todo.push(("unload", obj! { "id" => *sid as i64 }));
            }
            // Between the figures and the controls: the model as a stack of its layers, lit one
            // after the other while it writes (as fast as it writes), and beside it what it wrote.
            let body = Rect::new(p.x, yy, p.w, (foot_y - 10.0 - yy).max(0.0));
            let beside = body.w >= 420.0;
            let (pic, words) = if body.h < 70.0 {
                (Rect::new(body.x, body.y, 0.0, 0.0), body)
            } else if beside {
                let pw = (body.w * 0.36).clamp(150.0, 320.0);
                (ui.at(body, 0.0, pw, body.y, body.h), ui.at(body, pw + 16.0, body.w - pw - 16.0, body.y, body.h))
            } else {
                let ph = (body.h * 0.45).min(130.0);
                (Rect::new(body.x, body.y, body.w, ph), Rect::new(body.x, body.y + ph + 8.0, body.w, body.h - ph - 8.0))
            };
            if pic.w > 0.0 && l.layers > 0 {
                ui.canvas.fill_round_rect(pic, 10.0, t.inset.with_alpha(0.6));
                let running = l.status == Status::Running;
                let now = ui.input.time as f32;
                // Every layer is a slab while they can be told apart; a deeper model shows 32.
                let slabs = l.layers.min(32);
                let room = Rect::new(pic.x + 14.0, pic.y + 30.0, pic.w - 28.0, pic.h - 44.0);
                let sh = (room.h / slabs as f32).min(46.0);
                let top = room.y + (room.h - sh * slabs as f32) / 2.0;
                // How far up the stack the token being written has come.
                let passes = (l.tokens_per_second as f32).clamp(0.5, 5.0);
                let at = if running && now > 0.0 { (now * passes).fract() * (slabs as f32 + 1.0) } else { -9.0 };
                let sw = room.w;
                for k in 0..slabs {
                    // The first layer is at the bottom.
                    let y = top + (slabs - 1 - k) as f32 * sh;
                    let near = (1.0 - (at - k as f32).abs() / 1.6).clamp(0.0, 1.0);
                    let grow = sw * (0.82 + 0.18 * near);
                    let slab = Rect::new(room.x + (room.w - grow) / 2.0, y + 1.5, grow, (sh - 3.0).max(2.0));
                    ui.canvas.fill_round_rect(slab, (slab.h / 2.0).min(5.0), colour.with_alpha(0.22 + 0.78 * near));
                }
                // The newest token leaves at the top.
                if let Some((piece, prob)) = l.tokens.last() {
                    let piece: String = piece.trim().chars().take(14).collect();
                    if !piece.is_empty() {
                        let w = crate::components::stagecraft::chip_width(ui, &piece).min(pic.w - 12.0);
                        crate::components::stagecraft::chip(ui, Rect::new(pic.x + (pic.w - w) / 2.0, pic.y + 5.0, w, 22.0), &piece, Some(colour));
                        ui.tooltip(Rect::new(pic.x, pic.y, pic.w, 30.0), crate::lang::quantity(&format!("{:.0}%", prob * 100.0)));
                    }
                }
                ui.tooltip(Rect::new(pic.x, pic.y + 30.0, pic.w, pic.h - 30.0), format!("{} · {}", tr("Layers"), crate::lang::digits(&l.layers.to_string())));
                if running {
                    ui.state.animating = true;
                }
            }
            let mut wy = words.y;
            if !l.prompt.is_empty() {
                ui.label(Rect::new(words.x, wy, words.w, 16.0), &trf("Prompt: {}", &[&l.prompt]), 12.0, Font::Regular, t.muted);
                wy += 22.0;
            }
            let text = if l.text.is_empty() && l.status == Status::Running { tr("Writing…") } else { l.text.clone() };
            let text_r = Rect::new(words.x, wy, words.w, (words.bottom() - wy).max(16.0));
            ui.canvas.push_clip(text_r);
            let text_h = ui.paragraph(text_r, &text, 15.0, Font::Regular, t.ink);
            // Under the text, the tokens it was written in: the surer the model was of one,
            // the fuller its colour.
            let (mut tx, mut ty) = (0.0f32, text_r.y + text_h + 14.0);
            for (piece, prob) in l.tokens.iter().rev().take(160).rev() {
                let piece: String = if piece.trim().is_empty() { "␣".into() } else { piece.trim().chars().take(16).collect() };
                let w = ui.text_width(&piece, 11.5, Font::Mono) + 12.0;
                if tx + w > text_r.w {
                    tx = 0.0;
                    ty += 26.0;
                }
                if ty + 22.0 > text_r.bottom() {
                    break;
                }
                let tr_ = ui.at(text_r, tx, w, ty, 22.0);
                ui.canvas.fill_round_rect(tr_, 5.0, colour.with_alpha(0.08 + 0.5 * prob.clamp(0.0, 1.0)));
                ui.label_center(tr_, &piece, 11.5, Font::Mono, t.ink);
                ui.tooltip(tr_, crate::lang::quantity(&format!("{:.0}%", prob * 100.0)));
                tx += w + 4.0;
            }
            ui.canvas.pop_clip();
        }
        for (a, args) in todo {
            self.act(ctx, a, &args);
        }
        if self.busy {
            ui.state.animating = true;
        }
    }
}
