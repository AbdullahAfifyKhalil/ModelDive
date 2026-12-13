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
use crate::components::motion_previews::{self, PreviewKind};
use crate::lang::{mark, tr, tr_s, trf};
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
        let r = super::header(ui, r, &tr("Models"), &tr("Several models at once, side by side. Each one loads beside the open model with its own engine; its memory need is checked first, and it waits in a queue or is refused with the reason when there is not enough."));
        let mut y = r.y;

        // Framed Control & Memory Budget Card.
        let ctrl_h = if self.said.is_some() { 150.0 } else { 130.0 };
        let ctrl_card = Rect::new(r.x, y, r.w, ctrl_h);
        ui.canvas.fill_round_rect(ctrl_card, 12.0, t.surface);
        ui.canvas.stroke_round_rect(ctrl_card, 12.0, 1.0, t.border);
        let cp = ctrl_card.pad(14.0, 12.0, 14.0, 12.0);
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

        // Row 3: Visual Segmented RAM / VRAM Commitment Gauge Bar.
        let budget = crate::sessions::budget().max(1);
        let committed = ctx.sessions.committed();
        let free = modeldive_ui::sys::memory_available().unwrap_or(0);
        let frac = (committed as f32 / budget as f32).clamp(0.0, 1.0);
        let mem_lbl = trf("Memory budget: {} / {} committed · {} free now", &[&util::bytes(committed as f64), &util::bytes(budget as f64), &util::bytes(free as f64)]);
        ui.label(Rect::new(cp.x, cy, cp.w, 16.0), &mem_lbl, 11.5, Font::Regular, t.ink2);
        let bar_r = Rect::new(cp.x, cy + 20.0, cp.w, 6.0);
        ui.canvas.fill_round_rect(bar_r, 3.0, t.track);
        if frac > 0.005 {
            ui.canvas.fill_round_rect(ui.at(bar_r, 0.0, (bar_r.w * frac).max(6.0), bar_r.y, bar_r.h), 3.0, if frac > 0.85 { t.warning } else { Color::hex(0x8B5CF6) });
        }
        if let Some(s) = &self.said {
            ui.label(Rect::new(cp.x, cy + 30.0, cp.w, 16.0), s, 11.5, Font::Medium, t.series_strong);
        }
        y = ctrl_card.bottom() + 12.0;

        if ctx.sessions.list.is_empty() {
            let area = Rect::new(r.x, y, r.w, (r.bottom() - y).max(160.0));
            let guide = motion_previews::guide_for("Models");
            let accent = Color::hex(guide.accent_hex);
            let mut add_demo = false;
            let mut open_zoo = false;
            let mut do_browse = false;
            ui.scroll(id("models-empty-scroll"), area, |ui, a| {
                let col_w = a.w.max(240.0);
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
                let stage_h = if stacked { 172.0 } else { info_h.max(200.0) };
                let top_h = if stacked { stage_h + 16.0 + info_h } else { stage_h.max(info_h) };
                let hero_h = cpad + top_h + 18.0 + 34.0 + cpad;
                let hero = Rect::new(a.x, a.y, col_w, hero_h);
                ui.canvas.fill_round_rect(hero, 14.0, t.surface);
                ui.canvas.stroke_round_rect(hero, 14.0, 1.0, accent.with_alpha(if t.dark { 0.34 } else { 0.24 }));

                let inner = Rect::new(hero.x + cpad, hero.y + cpad, inner_w, hero_h - cpad * 2.0);
                let (stage_r, info_r) = if stacked {
                    (Rect::new(inner.x, inner.y, stage_w, stage_h), Rect::new(inner.x, inner.y + stage_h + 16.0, info_w, info_h))
                } else {
                    (ui.at(inner, 0.0, stage_w, inner.y, stage_h), ui.at(inner, stage_w + 22.0, info_w, inner.y, top_h))
                };
                motion_previews::draw_preview(ui, stage_r, PreviewKind::MultiModels, accent, guide.badge);

                let mut iy = info_r.y;
                let tag = tr("No extra models loaded yet");
                let tw = (ui.text_width(&tag, 10.5, Font::Bold) + 18.0).min(info_r.w);
                let pr = ui.at(info_r, 0.0, tw, iy, 20.0);
                ui.canvas.fill_round_rect(pr, 10.0, accent.with_alpha(if t.dark { 0.20 } else { 0.11 }));
                ui.canvas.stroke_round_rect(pr, 10.0, 1.0, accent.with_alpha(0.32));
                ui.label_center(pr, &tag, 10.5, Font::Bold, if t.dark { accent.mix(Color::WHITE, 0.25) } else { accent });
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

                let by = inner.y + top_h + 18.0;
                ui.canvas.fill_rect(Rect::new(inner.x, by - 10.0, inner.w, 1.0), t.border.with_alpha(0.55));
                let b0 = tr("Add Built-in Demo Model");
                let b1 = tr("Browse model file…");
                let b2 = tr("Open Model Zoo");
                let ws = [ui.button_width(&b0) + 6.0, ui.button_width(&b1) + 6.0, ui.button_width(&b2) + 6.0];
                let tot = ws.iter().sum::<f32>() + 16.0;
                crate::components::hstrip(ui, id("models-empty-btns"), Rect::new(inner.x, by, inner.w, 32.0), tot, t.surface, |ui, sr, sx| {
                    let mut ox = 0.0f32;
                    if ui.button(ui.at(sr, ox - sx, ws[0], sr.y, 32.0), &b0, ButtonKind::Primary) {
                        add_demo = true;
                    }
                    ox += ws[0] + 8.0;
                    if ui.button(ui.at(sr, ox - sx, ws[1], sr.y, 32.0), &b1, ButtonKind::Normal) {
                        do_browse = true;
                    }
                    ox += ws[1] + 8.0;
                    if ui.button(ui.at(sr, ox - sx, ws[2], sr.y, 32.0), &b2, ButtonKind::Normal) {
                        open_zoo = true;
                    }
                });
                hero.bottom() - a.y + 16.0
            });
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
            ui.label(Rect::new(p.x, p.y + 22.0, p.w, 18.0), &format!("● {}{}", l.status.title(), if l.model_type.is_empty() { String::new() } else { format!(" · {}", l.model_type) }), 12.5, Font::Medium, colour);
            let mut yy = p.y + 46.0;
            let rows = [
                (tr("Memory"), trf("{} (estimate {})", &[&util::bytes((l.loaded_bytes + l.cache_bytes) as f64), &util::bytes(*need as f64)])),
                (tr("KV cache in use"), util::bytes(l.cache_bytes as f64)),
                (tr("Speed"), trf("{} tok/s", &[&format!("{:.1}", l.tokens_per_second)])),
                (tr("Tokens"), format!("{}", l.written)),
                (tr("Load time"), format!("{:.1} s", l.load_seconds)),
            ];
            for (a, b) in rows {
                let (lx, vx) = if ui.state.rtl { (p.x + p.w * 0.55, p.x) } else { (p.x, p.x + p.w * 0.45) };
                ui.label(Rect::new(lx, yy, p.w * 0.45, 16.0), &a, 12.0, Font::Regular, t.muted);
                ui.label(Rect::new(vx, yy, p.w * 0.55, 16.0), &b, 12.0, Font::Mono, t.ink);
                yy += 18.0;
            }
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
            let wid = id(&format!("models-own-{sid}"));
            let enter = act::text_field(ui, "run", wid, Rect::new(p.x, yy + 2.0, p.w, 28.0), &mut self.own[own].1, &tr("This model's prompt"));
            yy += 36.0;
            let bw = (p.w - 18.0) / 4.0;
            let b = |i: f32| Rect::new(if ui.state.rtl { p.right() - (i + 1.0) * bw - i * 6.0 } else { p.x + i * (bw + 6.0) }, yy, bw, 28.0);
            let (b0, b1, b2, b3) = (b(0.0), b(1.0), b(2.0), b(3.0));
            let can_run = matches!(l.status, Status::Ready | Status::Running | Status::Paused | Status::Loading | Status::Queued);
            if act::button_enabled(ui, "run", b0, &tr("Run"), ButtonKind::Primary, can_run) || enter {
                todo.push(("run", obj! { "id" => *sid as i64, "prompt" => self.own[own].1.clone() }));
            }
            let paused = l.status == Status::Paused;
            if act::button_enabled(ui, "pause", b1, &if paused { tr("Resume") } else { tr("Pause") }, ButtonKind::Normal, matches!(l.status, Status::Running | Status::Paused)) {
                todo.push(("pause", obj! { "id" => *sid as i64, "on" => !paused }));
            }
            if act::button_enabled(ui, "stop", b2, &tr("Stop"), ButtonKind::Normal, matches!(l.status, Status::Running | Status::Paused)) {
                todo.push(("stop", obj! { "id" => *sid as i64 }));
            }
            if act::button(ui, "unload", b3, &tr("Unload"), ButtonKind::Ghost) {
                todo.push(("unload", obj! { "id" => *sid as i64 }));
            }
            yy += 38.0;
            if !l.prompt.is_empty() {
                ui.label(Rect::new(p.x, yy, p.w, 16.0), &trf("Prompt: {}", &[&l.prompt]), 12.0, Font::Regular, t.muted);
                yy += 20.0;
            }
            let text = if l.text.is_empty() && l.status == Status::Running { tr("Writing…") } else { l.text.clone() };
            ui.paragraph(Rect::new(p.x, yy, p.w, (c.bottom() - yy - 12.0).max(16.0)), &text, 13.0, Font::Regular, t.ink);
        }
        for (a, args) in todo {
            self.act(ctx, a, &args);
        }
        if self.busy {
            ui.state.animating = true;
        }
    }
}
