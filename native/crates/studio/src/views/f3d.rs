//! The 3-D creative items (ROADMAP F29–F32 and the 3-D loss landscape) share one stage: the
//! desktop 3-D scene of Live (`live_scene3d::Scene3d`, Metal on macOS through a `CAMetalLayer`,
//! CPU canvas elsewhere) fed with a scene in the shared protocol types (`xr::scene`), so the
//! same scene is the view's headset scene (`View::scene`). The stage adds what these views need
//! on top: a camera path (fly-through), recording that path to a video (MP4 on macOS), the
//! `scene` action (select / isolate / colour / walk / orbit… on the parts) and scripted ops for
//! snapshots (`MODELDIVE_SCENE_OPS`).

use modeldive_core::Json;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::Ui;

use super::live_scene3d::Scene3d;
use super::ActionSpec;
use crate::lang::mark;
use crate::xr::scene::Scene;
use crate::Ctx;

/// A camera path: first person from `from` to `to` (looking down −z) over `secs`.
struct Fly {
    from: [f32; 3],
    to: [f32; 3],
    start: Option<f64>,
    secs: f64,
    record: bool,
}

#[derive(Default)]
pub struct Stage {
    pub s3: Scene3d,
    last: f64,
    /// Wall-clock fallback when the renderer passes `ui.input.time == 0` (offscreen snapshots).
    wall: Option<std::time::Instant>,
    fly: Option<Fly>,
    #[cfg(target_os = "macos")]
    video: Option<modeldive_ui::mac::video::Recorder>,
    /// Where the last fly-through video was saved.
    pub video_path: Option<String>,
    pub video_error: Option<String>,
    scripted: bool,
    /// Find / focus / pin board (on in the 3-D world).
    pub nav: super::f3d_focus::Nav,
}

/// A theme colour as the scene's RGB bytes.
pub fn rgb(c: Color) -> [u8; 3] {
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    [q(c.r), q(c.g), q(c.b)]
}

/// Mix two theme colours (t = 0 → a, 1 → b).
pub fn mix(a: Color, b: Color, t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    rgb(Color { r: a.r + (b.r - a.r) * t, g: a.g + (b.g - a.g) * t, b: a.b + (b.b - a.b) * t, a: 1.0 })
}

/// The `scene` action every 3-D creative view offers (the same ops as Live's scene).
pub fn scene_spec(what: &'static str) -> ActionSpec {
    ActionSpec::new("scene", mark("Edit the 3-D scene"), what)
        .choice("op", "What to do. find/focus/step_in/step_out/back/view_save/view_go navigate (find flies to the first match; focus isolates a part and what is under it, or dims the rest after focus_mode {mode: dim}; pin also adds to the pin board).", &["select", "isolate", "hide", "show_all", "pin", "colour", "undo", "redo", "walk", "orbit", "reset", "spin", "stats", "where", "find", "focus", "focus_mode", "labels", "step_in", "step_out", "back", "view_save", "view_go"])
        .req()
        .str("rule", "Rule-based selection (all terms hold): kind=, layer>=, unit=, token<, value>, label~text, id=.")
        .str("id", "One part's id.")
        .choice("mode", "focus_mode: isolate (hide the rest) or dim (keep the rest, dimmed). labels: all, hover (only the hovered part and the selected / pinned / focused ones) or off.", &["isolate", "dim", "all", "hover", "off"])
        .bool("legend", "labels: show the room legend.")
        .bool("add", "select: add to the selection.")
        .str("by", "colour: scene, kind, value or layer.")
        .num("yaw", "orbit.")
        .num("pitch", "orbit.")
        .num("dist", "orbit distance.")
        .num("x", "walk.")
        .num("y", "walk.")
        .num("z", "walk.")
        .num("rate", "spin: radians per second (0 stops).")
        .str("query", "find: text in a part's label, id or details.")
        .str("name", "view_save / view_go: viewpoint name.")
}

impl Stage {
    /// True if `set(key, ...)` would actually rebuild/upload the scene (lets callers skip
    /// expensive scene construction every frame when nothing changed).
    pub fn needs_key(&self, key: &str) -> bool {
        key != self.s3.key || self.s3.scene.is_none()
    }

    /// Take a new scene when its key changed (parts morph from where they were).
    pub fn set(&mut self, key: String, scene: Scene, now: f64) {
        if self.needs_key(&key) {
            self.s3.set_scene(key, scene, now);
        }
    }

    /// Finalize/abort any active recording and clear scene/flight state on model switch or reset.
    pub fn reset(&mut self) {
        #[cfg(target_os = "macos")]
        if let Some(v) = self.video.take() {
            let _ = v.finish();
        }
        self.fly = None;
        self.video_path = None;
        self.video_error = None;
        self.s3.scene = None;
        self.s3.key.clear();
        self.scripted = false;
    }

    pub fn scene(&self) -> Option<Scene> {
        self.s3.scene.as_ref().map(|s| (**s).clone())
    }

    pub fn undo_depth(&self) -> usize {
        self.s3.undo_depth()
    }

    pub fn redo_depth(&self) -> usize {
        self.s3.redo_depth()
    }

    pub fn undo(&mut self) -> bool {
        self.s3.undo()
    }

    pub fn redo(&mut self) -> bool {
        self.s3.redo()
    }

    /// Fly first person from `from` to `to` over `secs` seconds; `record` saves it as a video.
    pub fn fly(&mut self, from: [f32; 3], to: [f32; 3], secs: f64, record: bool) {
        self.video_path = None;
        self.video_error = None;
        self.fly = Some(Fly { from, to, start: None, secs: secs.max(0.5), record });
    }

    pub fn flying(&self) -> bool {
        self.fly.is_some()
    }

    /// The `scene` action.
    pub fn op(&mut self, args: &Json) -> Option<String> {
        let op = args.get("op").and_then(Json::as_str).unwrap_or("stats").to_string();
        if self.s3.scene.is_none() {
            return Some("no scene yet: run the view first".into());
        }
        if op == "labels" {
            use super::f3d_labels as fl;
            let m = args.get("mode").and_then(Json::as_str);
            if let Some(m) = m {
                match fl::parse_mode(m) {
                    Some(v) => fl::set_mode(v),
                    None => return Some(format!("unknown label mode {m:?}: all, hover or off")),
                }
            }
            if let Some(l) = args.get("legend").and_then(|v| v.as_bool().or_else(|| v.as_str().map(|s| s == "on" || s == "true"))) {
                fl::set_legend(l);
            }
            return Some(format!("labels {}, legend {}", fl::MODES[fl::mode() as usize], if fl::legend() { "on" } else { "off" }));
        }
        if let Some(r) = self.nav_op(&op, args) {
            return Some(r);
        }
        Some(match self.s3.op(&op, args) {
            Ok(s) | Err(s) => s,
        })
    }

    /// Draw the stage in `r` (`controls`: overlay rects the pointer does not steer through).
    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, controls: &[Rect], busy: bool) {
        let now = if ui.input.time > 0.0 {
            ui.input.time
        } else {
            let t0 = *self.wall.get_or_insert_with(std::time::Instant::now);
            t0.elapsed().as_secs_f64() + 1e-3
        };
        let dt = if self.last > 0.0 { (now - self.last).clamp(0.0, 0.1) as f32 } else { 1.0 / 60.0 };
        self.last = now;
        if !busy && self.s3.scene.is_some() && !self.scripted {
            self.scripted = true;
            if let Ok(script) = std::env::var("MODELDIVE_SCENE_OPS") {
                for cmd in script.split(';').map(str::trim).filter(|c| !c.is_empty()) {
                    let (op, rest) = cmd.split_once(' ').unwrap_or((cmd, ""));
                    let out = self.s3.op(op, &super::live_scene3d::parse_args(rest));
                    eprintln!("scene op {cmd:?}: {out:?}");
                }
            }
        }
        let mut done = false;
        if let Some(f) = self.fly.as_mut() {
            let start = *f.start.get_or_insert(now);
            let k = ((now - start) / f.secs).clamp(0.0, 1.0) as f32;
            // Ease in and out.
            let e = k * k * (3.0 - 2.0 * k);
            let p = [0, 1, 2].map(|i| f.from[i] + (f.to[i] - f.from[i]) * e);
            let mut a = Json::object();
            a.insert("x", p[0] as f64);
            a.insert("y", p[1] as f64);
            a.insert("z", p[2] as f64);
            a.insert("ids", Json::Array(Vec::new()));
            let _ = self.s3.op("walk", &a);
            done = k >= 1.0;
            ui.state.animating = true;
        }
        self.nav_input(ui);
        // Labels: all / hover & selection / off, shared by every 3-D view, saved in settings.
        {
            use super::f3d_labels as fl;
            use std::sync::atomic::Ordering;
            if !fl::LOADED.swap(true, Ordering::Relaxed) {
                fl::load(ctx.settings.legend_shown);
            }
            if ui.state.focus.is_none() && (ui.input.text == "l" || ui.input.text == "L") && ui.hover(r) {
                fl::set_mode((fl::mode() + 1) % 3);
            }
        }
        let lb = self.labels_button(ui, r);
        let mut controls = controls.to_vec();
        controls.push(lb);
        self.s3.guided = self.nav.enabled;
        self.s3.draw(ui, r, &controls, dt);
        {
            use super::f3d_labels as fl;
            use std::sync::atomic::Ordering;
            let text = crate::lang::tr(fl::MODE_LABELS[fl::mode() as usize]);
            ui.canvas.fill_round_rect(lb, 5.0, if ui.hover(lb) { ui.theme.series.with_alpha(0.25) } else { ui.theme.surface.with_alpha(0.94) });
            ui.canvas.stroke_round_rect(lb, 5.0, 1.0, ui.theme.border);
            ui.label(lb.pad(8.0, 0.0, 8.0, 0.0), &text, 11.0, modeldive_ui::Font::Medium, ui.theme.ink);
            if ui.clicked(lb) | ui.a11y_control(modeldive_ui::a11y::Role::Button, lb, &text, false) {
                fl::set_mode((fl::mode() + 1) % 3);
            }
            if fl::CHANGED.swap(false, Ordering::Relaxed) {
                ctx.settings.legend_shown = fl::legend();
                ctx.settings.save_async();
            }
        }
        #[cfg(target_os = "macos")]
        {
            let record = self.fly.as_ref().is_some_and(|f| f.record);
            if record && self.video.is_none() && self.video_error.is_none() {
                let s = ui.canvas.scale;
                let (w, h) = (((r.w * s) as usize) & !1, ((r.h * s) as usize) & !1);
                let name = format!("ModelDive 3-D {}.mp4", crate::bench::now_string().replace(':', ".").replace(" UTC", ""));
                let path = match std::env::var("MODELDIVE_RECORD") {
                    Ok(p) if !p.is_empty() => std::path::PathBuf::from(p),
                    _ => std::path::PathBuf::from(&ctx.settings.record_folder).join(name),
                };
                if let Some(d) = path.parent() {
                    let _ = std::fs::create_dir_all(d);
                }
                let _ = std::fs::remove_file(&path);
                match modeldive_ui::mac::video::Recorder::start(&path, w, h, ctx.settings.record_fps.max(1), false) {
                    Ok(v) => self.video = Some(v),
                    Err(e) => {
                        ctx.notify(modeldive_ui::NoticeKind::Error, e.clone());
                        self.video_error = Some(e);
                    }
                }
            }
            if let Some(v) = self.video.as_mut() {
                v.frame(ui.canvas, r, now);
            }
            if done {
                if let Some(v) = self.video.take() {
                    match v.finish() {
                        Ok(p) => {
                            self.video_path = Some(p.display().to_string());
                            ctx.notify(modeldive_ui::NoticeKind::Success, crate::lang::trf("Recording saved to {}", &[&p.display()]));
                        }
                        Err(e) => {
                            ctx.notify(modeldive_ui::NoticeKind::Error, e.clone());
                            self.video_error = Some(e);
                        }
                    }
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            if done && self.fly.as_ref().is_some_and(|f| f.record) {
                let msg = crate::lang::tr("Video recording needs macOS; the fly-through played without saving.");
                ctx.notify(modeldive_ui::NoticeKind::Warning, msg.clone());
                self.video_error = Some(msg);
            }
        }
        if done {
            self.fly = None;
        }
    }

    /// The "Labels" toggle's place: bottom far corner of the stage (right in LTR, left in RTL).
    fn labels_button(&self, ui: &mut Ui, r: Rect) -> Rect {
        let text = crate::lang::tr(super::f3d_labels::MODE_LABELS[super::f3d_labels::mode() as usize]);
        let w = ui.text_width(&text, 11.0, modeldive_ui::Font::Medium).ceil() + 20.0;
        let rtl = ui.state.rtl || crate::lang::rtl();
        let x = if rtl { r.x + 10.0 } else { r.right() - w - 10.0 };
        Rect::new(x, r.bottom() - 26.0, w, 20.0)
    }

    /// Frame time and parts drawn, for `context` and the status line.
    pub fn stats(&self) -> String {
        self.s3.stats()
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if let Some(v) = self.video.take() {
            let _ = v.finish();
        }
    }
}

/// Text cut to `n` characters on one line.
pub fn short(s: &str, n: usize) -> String {
    let s = s.trim().replace('\n', " ");
    if s.chars().count() > n {
        s.chars().take(n).collect::<String>() + "…"
    } else {
        s
    }
}

pub fn model_name(ctx: &Ctx) -> String {
    ctx.model.as_ref().map(|m| modeldive_core::source::display_name(&m.path)).unwrap_or_default()
}

/// Mean NLL (nats/token) of a text from one forward pass: the loss surfaces and checks use it.
pub fn text_nll(model: &modeldive_engine::model::Model, ids: &[u32]) -> Result<f64, String> {
    use modeldive_engine::model::{Controls, Record, Trace};
    if ids.len() < 2 {
        return Err(crate::lang::tr("The text is too short."));
    }
    let mut cache = model.new_cache();
    let mut tr = Trace::default();
    let logits = model.forward(ids, &mut cache, &Controls::default(), Record::default(), &mut tr).map_err(|e| e.to_string())?;
    let v = model.vocab;
    let mut s = 0.0f64;
    for t in 0..ids.len() - 1 {
        let row = &logits[t * v..(t + 1) * v];
        let m = row.iter().copied().fold(f32::MIN, f32::max) as f64;
        let z: f64 = row.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() + m;
        s += z - row[ids[t + 1] as usize] as f64;
    }
    Ok(s / (ids.len() - 1) as f64)
}
