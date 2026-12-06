//! The app's own pages: Settings and About.

use crate::lang::{mark, tr, trf};
use modeldive_core::Json;
use modeldive_ui::canvas::Rect;
use modeldive_ui::vector::Shape;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::View;
use crate::jobs::Job;
use crate::settings::{self, ApiKind, Provider};
use crate::Ctx;

// ---------------------------------------------------------------------------------------------
// Settings

#[derive(Default)]
pub struct Settings {
    section: usize,
    key_draft: String,
    models: Option<Job<Vec<String>>>,
    model_list: Vec<String>,
    message: Option<(String, bool)>,
    test: Option<Job<String>>,
    choosing_folder: bool,
    tokens: crate::components::client_tokens::Form,
    /// Cached provider key-existence (avoid Keychain IPC every frame): (keychain_mode, (name, has_key)).
    key_cache: Option<(bool, Vec<(String, bool)>)>,
}


const SECTION_NAMES: [&str; 6] = ["general", "engine", "live", "assistant", "clients", "privacy"];
const SECTIONS: [&str; 6] = [mark("General"), mark("Engine"), mark("Live & recording"), mark("Assistant"), mark("API clients"), mark("Privacy & data")];

/// A row: a label on the left, the control on the right; returns the control's rectangle.
fn row(ui: &mut Ui, y: &mut f32, r: Rect, label: &str, note: &str, h: f32) -> Rect {
    let t = ui.theme.clone();
    let col = (r.w * 0.42).clamp(130.0, 250.0);
    let lw = (col - 16.0).max(110.0);
    ui.label(ui.at(r, 0.0, lw, *y, 22.0), label, 13.5, Font::Medium, t.ink);
    if !note.is_empty() {
        ui.paragraph(ui.at(r, 0.0, lw, *y + 22.0, 60.0), note, 11.5, Font::Regular, t.muted);
    }
    let control = ui.at(r, col, (r.w - col).clamp(80.0, 460.0), *y, h);
    let used = if note.is_empty() { h.max(24.0) } else { h.max(22.0 + ui.paragraph_height(lw, note, 11.5, Font::Regular)) };
    *y += used + 18.0;
    control
}

impl View for Settings {
    fn name(&self) -> &'static str {
        mark("Settings")
    }
    fn group(&self) -> &'static str {
        mark("App")
    }
    fn hint(&self) -> &'static str {
        mark("Appearance, the engine, live view and recording, the assistant's providers and keys")
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn wants_path(&self) -> bool {
        self.choosing_folder
    }
    fn cancel_path(&mut self) {
        self.choosing_folder = false;
    }
    fn path_chosen(&mut self, ctx: &mut Ctx, path: &str) {
        self.choosing_folder = false;
        let p = std::path::Path::new(path);
        let dir = if p.is_file() { p.parent().unwrap_or(p) } else { p };
        ctx.settings.record_folder = dir.display().to_string();
    }
    fn context(&self, ctx: &Ctx) -> String {
        format!("Settings page, section {}. Current settings: {}", SECTIONS[self.section], ctx.settings.to_json().to_compact())
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("section", mark("Show a settings section"), "Show one section of Settings: general, engine, live, assistant, clients (API client tokens) or privacy.").choice("section", "The section.", &SECTION_NAMES).req(),
            A::new("keyless", mark("Model routes without a key"), "Allow (or stop allowing) the OpenAI-compatible model routes to answer from this computer without a client token. Off by default.").bool("on", "Allow without a key.").req(),
            A::new("server", mark("Turn the local API on or off"), "Turn the local API and MCP server on or off (as Settings → Privacy & data does).").bool("on", "On or off.").req(),
            A::new("reset", mark("Reset settings"), "Put every setting back to its default (keys, tokens and client tokens are not touched)."),
            A::new("read", mark("Read the settings"), "Every setting shown (not keys or tokens), as data.").read_only().returns("data", crate::catalog::spec::t("object", "The settings object, as settings.get returns it.")),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "section" => {
                let k = args.get("section").and_then(Json::as_str)?;
                self.section = SECTION_NAMES.iter().position(|x| *x == k)?;
                self.message = None;
                Some(format!("showing {k}"))
            }
            "keyless" => {
                ctx.settings.api_open_model_routes = args.get("on").and_then(Json::as_bool)?;
                Some(format!("model routes without a key: {}", ctx.settings.api_open_model_routes))
            }
            "server" => {
                ctx.settings.api_enabled = args.get("on").and_then(Json::as_bool)?;
                Some(format!("server {}", if ctx.settings.api_enabled { "on" } else { "off" }))
            }
            "reset" => {
                ctx.settings = settings::Settings::default();
                crate::lang::set(&ctx.settings.language);
                crate::lang::set_western_digits(ctx.settings.western_digits);
                ctx.settings.apply_hub();
                self.key_cache = None;
                self.message = Some((tr("Settings reset."), false));
                Some("settings reset".into())
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn data(&self, ctx: &Ctx) -> Json {
        let mut j = ctx.settings.to_json();
        if let Json::Object(f) = &mut j {
            f.retain(|(k, _)| k != "providers");
        }
        j
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let r = super::header(ui, r, &tr("Settings"), &tr("Saved on this computer as you change them."));
        if let Some(i) = crate::components::segmented_fit(ui, ui.at(r, 0.0, r.w.min(640.0), r.y, 30.0), &SECTIONS, self.section) {
            self.section = i;
            self.message = None;
        }
        let body = r.pad(0.0, 48.0, 0.0, if self.message.is_some() { 42.0 } else { 0.0 });
        match self.section {
            0 => {
                let s = &mut ctx.settings;
                ui.scroll(id("settings-general"), body, |ui, area| {
                    let mut y = area.y;
                    let c = row(ui, &mut y, area, &tr("Language"), &tr("The interface's language. Right-to-left languages mirror the layout."), 30.0);
                    let names: Vec<String> = crate::lang::LANGUAGES.iter().map(|l| l.native.to_string()).collect();
                    let cur = crate::lang::LANGUAGES.iter().position(|l| l.code == crate::lang::code()).unwrap_or(0);
                    if let Some(i) = ui.dropdown(id("set-lang"), ui.at(c, 0.0, c.w.min(260.0), c.y, 30.0), &names, cur) {
                        s.language = crate::lang::LANGUAGES[i].code.to_string();
                        crate::lang::set(&s.language);
                    }
                    let c = row(ui, &mut y, area, &tr("Western digits"), &tr("Show numbers with 0–9 even in languages whose locale writes its own digits (Arabic, Persian, Bangla)."), 24.0);
                    if ui.checkbox(ui.at(c, 0.0, c.w.min(300.0), c.y, 24.0), &tr("Use 0–9"), &mut s.western_digits) {
                        crate::lang::set_western_digits(s.western_digits);
                    }
                    let c = row(ui, &mut y, area, &tr("Appearance"), &tr("Follow the system, or always light or dark."), 30.0);
                    if let Some(i) = crate::components::segmented_fit(ui, ui.at(c, 0.0, c.w.min(300.0), c.y, 30.0), &[mark("System"), mark("Light"), mark("Dark")], s.appearance) {
                        s.appearance = i;
                    }
                    let c = row(ui, &mut y, area, &tr("Recent models"), &tr("How many recently opened models the start page lists."), 24.0);
                    let mut v = s.recent_limit as f32;
                    let sw = (c.w - 70.0).clamp(60.0, 220.0);
                    ui.slider(id("set-recent"), ui.at(c, 0.0, sw, c.y, 24.0), &mut v, 1.0, 30.0);
                    s.recent_limit = v.round() as usize;
                    ui.label(ui.at(c, sw + 12.0, (c.w - sw - 12.0).max(36.0), c.y, 24.0), &s.recent_limit.to_string(), 13.0, Font::Mono, t.ink2);
                    let c = row(ui, &mut y, area, &tr("Automatic updates"), &tr("Check GitHub Releases once a day for newer desktop versions of ModelDive."), 24.0);
                    ui.checkbox(ui.at(c, 0.0, c.w.min(360.0), c.y, 24.0), &tr("Check for updates automatically"), &mut s.auto_update_check);
                    let c = row(ui, &mut y, area, &tr("Keyboard"), "", 24.0);
                    let kh = ui.paragraph(ui.at(c, 0.0, c.w, c.y + 3.0, 120.0), &tr("⌘O open a model · ⌘K search everything · ⌘\\ toggle split view · ⌘1–9 jump to a view · ⌘J show or hide the assistant"), 12.5, Font::Regular, t.ink2);
                    (y + kh) - area.y + 12.0
                });
            }
            1 => {
                let s = &mut ctx.settings;
                ui.scroll(id("settings-engine"), body, |ui, area| {
                    let mut y = area.y;
                    let cores = std::thread::available_parallelism().map_or(8, |n| n.get()).max(1);
                    let c = row(ui, &mut y, area, &tr("Threads"), &tr("How many cores the engine uses. Fewer leaves the computer more responsive. Applies the next time ModelDive starts."), 24.0);
                    let sw = (c.w - 86.0).clamp(60.0, 220.0);
                    if cores > 1 {
                        let mut v = if s.threads == 0 { cores as f32 } else { s.threads.min(cores) as f32 };
                        ui.slider(id("set-threads"), ui.at(c, 0.0, sw, c.y, 24.0), &mut v, 1.0, cores as f32);
                        let n = v.round() as usize;
                        s.threads = if n >= cores { 0 } else { n.max(1) };
                        ui.label(ui.at(c, sw + 12.0, (c.w - sw - 12.0).max(40.0), c.y, 24.0), &if s.threads == 0 { trf("all {}", &[&cores]) } else { s.threads.to_string() }, 13.0, Font::Mono, t.ink2);
                    } else {
                        s.threads = 0;
                        ui.label(ui.at(c, 0.0, c.w.min(160.0), c.y, 24.0), &trf("all {}", &[&cores]), 13.0, Font::Mono, t.ink2);
                    }
                    let c = row(ui, &mut y, area, &tr("Temperature"), &tr("Default randomness for writing (0 always picks the likeliest token)."), 24.0);
                    ui.slider(id("set-temp"), ui.at(c, 0.0, sw, c.y, 24.0), &mut s.temperature, 0.0, 1.5);
                    ui.label(ui.at(c, sw + 12.0, (c.w - sw - 12.0).max(40.0), c.y, 24.0), &format!("{:.2}", s.temperature), 13.0, Font::Mono, t.ink2);
                    let c = row(ui, &mut y, area, &tr("Longest answer"), &tr("The most tokens a single answer may run to."), 24.0);
                    let mut v = s.max_tokens as f32;
                    ui.slider(id("set-max"), ui.at(c, 0.0, sw, c.y, 24.0), &mut v, 16.0, 4096.0);
                    s.max_tokens = ((v / 16.0).round() as usize * 16).clamp(16, 4096);
                    ui.label(ui.at(c, sw + 12.0, (c.w - sw - 12.0).max(40.0), c.y, 24.0), &s.max_tokens.to_string(), 13.0, Font::Mono, t.ink2);
                    y - area.y + 12.0
                });
            }
            2 => {
                let s = &mut ctx.settings;
                let mut choose_dir = false;
                ui.scroll(id("settings-live"), body, |ui, area| {
                    let mut y = area.y;
                    let c = row(ui, &mut y, area, &tr("Default speed"), &tr("How fast Live plays tokens when it starts."), 30.0);
                    let paces = [mark("live"), "16/s", "8/s", "4/s", "2/s", "1/s", "½/s"];
                    if let Some(i) = crate::components::segmented_fit(ui, ui.at(c, 0.0, c.w, c.y, 30.0), &paces, s.live_pace.min(6)) {
                        s.live_pace = i;
                    }
                    let c = row(ui, &mut y, area, &tr("Layer guesses"), &tr("How many layers the logit lens reads at each step. More is slower."), 30.0);
                    if let Some(i) = crate::components::segmented_fit(ui, ui.at(c, 0.0, c.w.min(300.0), c.y, 30.0), &[mark("off"), mark("some"), mark("every layer")], s.live_guesses) {
                        s.live_guesses = i;
                    }
                    let c = row(ui, &mut y, area, &tr("Recording frame rate"), &tr("Frames per second of Live recordings."), 30.0);
                    let fps = [24usize, 30, 60];
                    let chosen = fps.iter().position(|&f| f == s.record_fps).unwrap_or(1);
                    if let Some(i) = crate::components::segmented_fit(ui, ui.at(c, 0.0, c.w.min(240.0), c.y, 30.0), &["24", "30", "60"], chosen) {
                        s.record_fps = fps[i];
                    }
                    let c = row(ui, &mut y, area, &tr("Recording size"), &tr("Full keeps every pixel of a Retina screen; half makes smaller files."), 30.0);
                    if let Some(i) = crate::components::segmented_fit(ui, ui.at(c, 0.0, c.w.min(240.0), c.y, 30.0), &[mark("Full"), mark("Half")], s.record_scale) {
                        s.record_scale = i;
                    }
                    let c = row(ui, &mut y, area, &tr("Save recordings to"), "", 30.0);
                    let choose_l = tr("Choose…");
                    let show_l = tr("Show");
                    let cw = ui.button_width(&choose_l).clamp(72.0, 96.0);
                    let sw = ui.button_width(&show_l).clamp(56.0, 80.0);
                    if c.w >= cw + sw + 80.0 {
                        ui.label(ui.at(c, 0.0, (c.w - cw - sw - 14.0).max(40.0), c.y, 30.0), &s.record_folder, 12.5, Font::Mono, t.ink2);
                        if ui.button(ui.at(c, c.w - sw - cw - 6.0, cw, c.y, 30.0), &choose_l, ButtonKind::Normal) {
                            choose_dir = true;
                        }
                        if ui.button(ui.at(c, c.w - sw, sw, c.y, 30.0), &show_l, ButtonKind::Ghost) {
                            let _ = std::fs::create_dir_all(&s.record_folder);
                            modeldive_ui::sys::reveal(&s.record_folder);
                        }
                    } else {
                        ui.label(ui.at(c, 0.0, c.w, c.y, 26.0), &s.record_folder, 12.5, Font::Mono, t.ink2);
                        let bw1 = cw.min(c.w);
                        if ui.button(ui.at(c, 0.0, bw1, c.y + 30.0, 28.0), &choose_l, ButtonKind::Normal) {
                            choose_dir = true;
                        }
                        let sx = (bw1 + 6.0).min((c.w - sw).max(0.0));
                        if ui.button(ui.at(c, sx, sw.min((c.w - sx).max(0.0)), c.y + 30.0, 28.0), &show_l, ButtonKind::Ghost) {
                            let _ = std::fs::create_dir_all(&s.record_folder);
                            modeldive_ui::sys::reveal(&s.record_folder);
                        }
                        y += 32.0;
                    }
                    y - area.y + 12.0
                });
                if choose_dir {
                    self.choosing_folder = true;
                    modeldive_ui::request_open_dir();
                }
            }
            3 => {
                let s = &mut ctx.settings;
                self.assistant(ui, body, s);
            }
            4 => {
                ctx.need_clients = true;
                if ctx.clients.is_none() {
                    ui.state.animating = true;
                }
                let tokens = &mut self.tokens;
                ui.scroll(id("settings-clients"), body, |ui, area| {
                    let mut y = area.y;
                    let c = row(ui, &mut y, area, &tr("Model routes without a key"), &tr("The OpenAI-compatible routes answer any program on this computer without a token. Off is safer."), 24.0);
                    ui.checkbox(ui.at(c, 0.0, c.w.min(420.0), c.y, 24.0), &tr("allow without a key on this computer"), &mut ctx.settings.api_open_model_routes);
                    y += 8.0;
                    let rest = Rect::new(area.x, y, area.w, (area.bottom() - y).max(200.0));
                    let h = crate::components::client_tokens::manage(ui, ctx, rest, tokens, "settings");
                    (y + h) - area.y + 12.0
                });
            }
            _ => {
                let s = &mut ctx.settings;
                let mut msg: Option<(String, bool)> = None;
                let mut reset_cache = false;
                ui.scroll(id("settings-privacy"), body, |ui, area| {
                    let mut y = area.y;
                    let c = row(ui, &mut y, area, &tr("Where keys are kept"), &tr("The Keychain is the safe choice. A private file (readable only by you) avoids Keychain prompts when ModelDive is rebuilt."), 30.0);
                    let chosen = if s.keys_in_keychain { 0 } else { 1 };
                    if let Some(i) = crate::components::segmented_fit(ui, ui.at(c, 0.0, c.w.min(300.0), c.y, 30.0), &[mark("Keychain"), mark("Private file")], chosen) {
                        s.keys_in_keychain = i == 0;
                        reset_cache = true;
                        msg = Some((tr("Keys already saved stay where they were; enter them again to move them."), false));
                    }
                    let c = row(ui, &mut y, area, &tr("Assistant sees the screen"), &tr("Send a description of the current view along with your question."), 24.0);
                    ui.checkbox(ui.at(c, 0.0, c.w.min(300.0), c.y, 24.0), &tr("include what is on screen"), &mut s.assistant_sees_view);
                    let c = row(ui, &mut y, area, &tr("Assistant uses tools"), &tr("Let the assistant open views and run the open model to answer."), 24.0);
                    ui.checkbox(ui.at(c, 0.0, c.w.min(300.0), c.y, 24.0), &tr("allow tools"), &mut s.assistant_tools);
                    let c = row(ui, &mut y, area, &tr("Local API and MCP"), &tr("Lets other apps and agents use ModelDive on this computer (the Serve view has the details); they need a client token (API clients)."), 30.0);
                    let on = s.api_enabled;
                    let bw = ui.button_width(&tr("Turn off")).max(ui.button_width(&tr("Turn on"))).clamp(80.0, c.w);
                    if ui.button(ui.at(c, 0.0, bw, c.y, 30.0), &if on { tr("Turn off") } else { tr("Turn on") }, if on { ButtonKind::Normal } else { ButtonKind::Primary }) {
                        s.api_enabled = !on;
                    }
                    let port = format!("{} {}", tr("Port"), s.api_port);
                    let pw = (ui.text_width(&port, 12.5, Font::Regular) + 12.0).min((c.w - bw - 8.0).max(0.0));
                    if pw > 24.0 {
                        ui.label(ui.at(c, bw + 8.0, pw, c.y, 30.0), &port, 12.5, Font::Regular, t.ink2);
                    }
                    let copy = format!("{} · {}", tr("App token"), tr("Copy"));
                    let cw = ui.button_width(&copy).max(90.0).min(c.w);
                    if bw + pw + 14.0 + cw <= c.w {
                        if ui.button(ui.at(c, bw + pw + 14.0, cw, c.y, 30.0), &copy, ButtonKind::Ghost) {
                            ui.state.clipboard_out = Some(s.api_token());
                            msg = Some((tr("Copied"), false));
                        }
                    } else {
                        y += 34.0;
                        if ui.button(ui.at(c, 0.0, cw, c.y + 34.0, 28.0), &copy, ButtonKind::Ghost) {
                            ui.state.clipboard_out = Some(s.api_token());
                            msg = Some((tr("Copied"), false));
                        }
                    }
                    let c = row(ui, &mut y, area, &tr("Settings folder"), "", 30.0);
                    let dir = settings::dir().display().to_string();
                    let show_l = tr("Show");
                    let sw = ui.button_width(&show_l).clamp(56.0, 80.0).min(c.w);
                    let path_w = (c.w - sw - 8.0).max(0.0);
                    if path_w > 24.0 {
                        ui.label(ui.at(c, 0.0, path_w, c.y, 30.0), &dir, 12.5, Font::Mono, t.ink2);
                    }
                    if ui.button(ui.at(c, (c.w - sw).max(0.0), sw, c.y, 30.0), &show_l, ButtonKind::Ghost) {
                        let _ = std::fs::create_dir_all(&dir);
                        modeldive_ui::sys::reveal(&dir);
                    }
                    let c = row(ui, &mut y, area, &tr("Start over"), &tr("Put every setting back to its default (keys are not touched)."), 30.0);
                    if ui.button(ui.at(c, 0.0, 160.0f32.min(c.w), c.y, 30.0), &tr("Reset settings"), ButtonKind::Normal) {
                        *s = settings::Settings::default();
                        crate::lang::set(&s.language);
                        crate::lang::set_western_digits(s.western_digits);
                        s.apply_hub();
                        reset_cache = true;
                        msg = Some((tr("Settings reset."), false));
                    }
                    let ph = ui.paragraph(Rect::new(area.x, y, area.w.min(700.0), 80.0), &tr("ModelDive sends nothing anywhere on its own. The assistant talks only to the provider you pick, and only when you ask it something."), 12.5, Font::Regular, t.muted);
                    (y + ph) - area.y + 12.0
                });
                if reset_cache {
                    self.key_cache = None;
                }
                if let Some(m) = msg {
                    self.message = Some(m);
                }
            }
        }
        if let Some((m, bad)) = &self.message {
            ui.paragraph(Rect::new(r.x, r.bottom() - 36.0, r.w, 36.0), m, 12.5, Font::Regular, if *bad { t.critical } else { t.good });
        }
    }
}

impl Settings {
    fn refresh_key_cache(&mut self, s: &settings::Settings) {
        let valid = self.key_cache.as_ref().is_some_and(|(kc, rows)| {
            *kc == s.keys_in_keychain && rows.len() == s.providers.len() && rows.iter().zip(s.providers.iter()).all(|((n, _), p)| n == &p.name)
        });
        if !valid {
            let rows = s.providers.iter().map(|p| (p.name.clone(), p.needs_key && !p.key(s).is_empty())).collect();
            self.key_cache = Some((s.keys_in_keychain, rows));
        }
    }

    fn assistant(&mut self, ui: &mut Ui, body: Rect, s: &mut settings::Settings) {
        if s.providers.is_empty() {
            s.providers = settings::presets();
            s.provider = 0;
        }
        s.provider = s.provider.min(s.providers.len() - 1);
        self.refresh_key_cache(s);
        let key_flags: Vec<bool> = self.key_cache.as_ref().map(|(_, r)| r.iter().map(|x| x.1).collect()).unwrap_or_default();
        let t = ui.theme.clone();
        // Scrollable provider list on the left (or stacked on narrow windows), scrollable details beside/below.
        let stacked = body.w < 540.0;
        let (list, detail) = if stacked {
            let (top, bot) = body.take_top((body.h * 0.36).clamp(110.0, 160.0));
            (top.pad(0.0, 0.0, 0.0, 8.0), bot.pad(0.0, 8.0, 0.0, 0.0))
        } else {
            let list_w = (body.w * 0.34).clamp(160.0, 250.0);
            let (l, d) = ui.lead(body, list_w);
            let l = if ui.state.rtl { l.pad(16.0, 0.0, 0.0, 0.0) } else { l.pad(0.0, 0.0, 16.0, 0.0) };
            let d = if ui.state.rtl { d.pad(0.0, 0.0, 16.0, 0.0) } else { d.pad(16.0, 0.0, 0.0, 0.0) };
            (l, d)
        };
        let (add_r, list_area) = list.take_bottom(38.0);
        let mut chosen = None;
        ui.scroll(id("settings-providers"), list_area, |ui, area| {
            let mut y = area.y;
            let rw = (area.w - 6.0).max(80.0);
            for (i, p) in s.providers.iter().enumerate() {
                let rr = Rect::new(area.x, y, rw, 30.0);
                let on = i == s.provider;
                if on {
                    ui.canvas.fill_round_rect(rr, 6.0, t.series.with_alpha(0.16));
                } else if ui.hover(rr) {
                    ui.canvas.fill_round_rect(rr, 6.0, t.wash);
                }
                let has_key = key_flags.get(i).copied().unwrap_or(false);
                let right_pad = if has_key { 52.0 } else { 8.0 };
                ui.label(rr.pad(10.0, 0.0, right_pad, 0.0), &crate::lang::tr_dyn(&p.name), 13.0, if on { Font::Medium } else { Font::Regular }, t.ink);
                if has_key {
                    ui.label_right(rr.pad(0.0, 0.0, 10.0, 0.0), &tr("key ✓"), 11.0, Font::Regular, t.good);
                }
                if ui.clicked(rr) {
                    chosen = Some(i);
                }
                y += 32.0;
            }
            y - area.y + 4.0
        });
        if let Some(i) = chosen {
            if i != s.provider {
                s.provider = i;
                self.key_draft.clear();
                self.model_list.clear();
                self.models = None;
                self.test = None;
                self.message = None;
            }
        }
        if ui.button(Rect::new(add_r.x, add_r.y + 6.0, add_r.w, 30.0), &tr("+ Add an endpoint"), ButtonKind::Normal) {
            let mut n = 1usize;
            while s.providers.iter().any(|p| p.name == format!("Custom {n}")) {
                n += 1;
            }
            s.providers.push(Provider { name: format!("Custom {n}"), kind: ApiKind::OpenAi, base_url: "http://localhost:8000/v1".into(), model: String::new(), needs_key: false });
            s.provider = s.providers.len() - 1;
            self.key_draft.clear();
            self.model_list.clear();
            self.models = None;
            self.test = None;
            self.key_cache = None;
        }

        let d = detail;
        let idx = s.provider;
        let p = s.providers[idx].clone();
        let custom = !settings::is_preset_provider(&p.name);
        let has_saved_key = key_flags.get(idx).copied().unwrap_or(false);
        let mut name = p.name.clone();
        let mut kind = p.kind;
        let mut base = p.base_url.clone();
        let mut model = p.model.clone();
        let mut needs_key = p.needs_key;
        let mut do_list_models = false;
        let mut do_save_key = false;
        let mut do_forget_key = false;
        let mut do_test = false;
        let mut do_remove = false;
        let fetching = self.models.as_mut().is_some_and(|j| j.running());
        let testing = self.test.as_mut().is_some_and(|j| j.running());
        let model_list = self.model_list.clone();
        let mut key_draft = std::mem::take(&mut self.key_draft);
        ui.scroll(id("settings-provider-detail"), d, |ui, area| {
            let mut y = area.y;
            let lw = (area.w * 0.28).clamp(84.0, 142.0);
            let field = |ui: &mut Ui, y: &mut f32, label: &str| -> Rect {
                ui.label(ui.at(area, 0.0, lw, *y, 30.0), label, 13.0, Font::Medium, t.ink);
                let fw = (area.w - lw - 12.0).clamp(80.0, 440.0);
                let r = ui.at(area, lw + 8.0, fw, *y, 30.0);
                *y += 40.0;
                r
            };
            let rr = field(ui, &mut y, &tr("Name"));
            if custom {
                ui.text_field(id("prov-name"), rr, &mut name, &tr("a name"));
            } else {
                ui.label(rr, &crate::lang::tr_dyn(&name), 13.0, Font::Regular, t.ink2);
            }
            let rr = field(ui, &mut y, &tr("Speaks"));
            let kinds = [mark("OpenAI-compatible"), "Anthropic", mark("The open model")];
            let k = match kind {
                ApiKind::OpenAi => 0,
                ApiKind::Anthropic => 1,
                ApiKind::Local => 2,
            };
            if let Some(i) = crate::components::segmented_fit(ui, ui.at(rr, 0.0, rr.w, rr.y, 30.0), &kinds, k) {
                kind = [ApiKind::OpenAi, ApiKind::Anthropic, ApiKind::Local][i];
            }
            if kind != ApiKind::Local {
                let rr = field(ui, &mut y, &tr("Address"));
                ui.text_field(id("prov-url"), rr, &mut base, "https://…/v1");
                let rr = field(ui, &mut y, &tr("Model"));
                let bw = ui.button_width(&tr("List models")).max(92.0).min(rr.w * 0.45);
                ui.text_field(id("prov-model"), ui.at(rr, 0.0, (rr.w - bw - 8.0).max(60.0), rr.y, 30.0), &mut model, &tr("model name"));
                if ui.button_enabled(ui.at(rr, (rr.w - bw).max(0.0), bw, rr.y, 30.0), &if fetching { tr("Asking…") } else { tr("List models") }, ButtonKind::Normal, !fetching) {
                    do_list_models = true;
                }
                if !model_list.is_empty() {
                    let rr = field(ui, &mut y, &tr("Available"));
                    let current = model_list.iter().position(|m| *m == model).unwrap_or(0);
                    if let Some(i) = ui.dropdown(id("prov-models"), rr, &model_list, current) {
                        model = model_list[i].clone();
                    } else if !model_list.contains(&model) && model.is_empty() {
                        model = model_list[0].clone();
                    }
                }
                let rr = field(ui, &mut y, &tr("Needs a key"));
                ui.checkbox(ui.at(rr, 0.0, rr.w.min(260.0), rr.y + 3.0, 24.0), &tr("this service needs an API key"), &mut needs_key);
                if needs_key {
                    let rr = field(ui, &mut y, &tr("API key"));
                    let save_l = tr("Save");
                    let forget_l = tr("Forget");
                    let save_w = ui.button_width(&save_l).clamp(64.0, 82.0).min(rr.w);
                    let forget_w = if has_saved_key { ui.button_width(&forget_l).clamp(64.0, 82.0).min(rr.w) } else { 0.0 };
                    let btns_w = save_w + if has_saved_key { forget_w + 6.0 } else { 0.0 };
                    let placeholder = if has_saved_key { tr("saved — type to replace") } else { tr("paste your key") };
                    if rr.w >= btns_w + 110.0 {
                        let entered = ui.secret_field(id("prov-key"), ui.at(rr, 0.0, rr.w - btns_w - 8.0, rr.y, 30.0), &mut key_draft, &placeholder);
                        let save_x = rr.w - btns_w;
                        if (ui.button(ui.at(rr, save_x, save_w, rr.y, 30.0), &save_l, ButtonKind::Primary) || entered) && !key_draft.trim().is_empty() {
                            do_save_key = true;
                        }
                        if has_saved_key && ui.button(ui.at(rr, rr.w - forget_w, forget_w, rr.y, 30.0), &forget_l, ButtonKind::Ghost) {
                            do_forget_key = true;
                        }
                    } else {
                        let entered = ui.secret_field(id("prov-key"), ui.at(rr, 0.0, rr.w, rr.y, 30.0), &mut key_draft, &placeholder);
                        if (ui.button(ui.at(rr, 0.0, save_w, rr.y + 34.0, 28.0), &save_l, ButtonKind::Primary) || entered) && !key_draft.trim().is_empty() {
                            do_save_key = true;
                        }
                        if has_saved_key {
                            let fx = (save_w + 6.0).min((rr.w - forget_w).max(0.0));
                            if ui.button(ui.at(rr, fx, forget_w.min((rr.w - fx).max(0.0)), rr.y + 34.0, 28.0), &forget_l, ButtonKind::Ghost) {
                                do_forget_key = true;
                            }
                        }
                        y += 34.0;
                    }
                }
                let rr = field(ui, &mut y, "");
                let tw = ui.button_width(&tr("Test connection")).max(130.0).min(rr.w);
                if ui.button_enabled(ui.at(rr, 0.0, tw, rr.y, 30.0), &if testing { tr("Testing…") } else { tr("Test connection") }, ButtonKind::Normal, !testing) {
                    do_test = true;
                }
                if custom {
                    let rem_l = tr("Remove");
                    let rem_w = ui.button_width(&rem_l).max(80.0).min(rr.w);
                    if tw + 10.0 + rem_w <= rr.w {
                        if ui.button(ui.at(rr, tw + 10.0, rem_w, rr.y, 30.0), &rem_l, ButtonKind::Ghost) {
                            do_remove = true;
                        }
                    } else {
                        if ui.button(ui.at(rr, 0.0, rem_w, rr.y + 34.0, 28.0), &rem_l, ButtonKind::Ghost) {
                            do_remove = true;
                        }
                        y += 34.0;
                    }
                }
            } else {
                let ph = ui.paragraph(Rect::new(area.x, y, area.w.min(560.0), 80.0), &tr("The assistant runs on the model you have open, on this computer: private and free, but small models know less and cannot use the app's tools."), 12.5, Font::Regular, t.ink2);
                y += ph + 8.0;
                if custom && ui.button(ui.at(area, 0.0, 100.0f32.min(area.w), y, 30.0), &tr("Remove"), ButtonKind::Ghost) {
                    do_remove = true;
                }
                y += 36.0;
            }
            y - area.y + 12.0
        });
        self.key_draft = key_draft;
        if do_list_models {
            let prov = Provider { kind, base_url: base.clone(), ..p.clone() };
            let key = p.key(s);
            self.models = Some(Job::spawn(move |_| crate::assistant::list_models(&prov, &key)).named(&tr("Listing models")));
        }
        if let Some(job) = self.models.as_mut() {
            match job.done() {
                Some(Ok(list)) => {
                    self.model_list = list.clone();
                    self.models = None;
                    if self.model_list.is_empty() {
                        self.message = Some((tr("The provider listed no models."), true));
                    }
                }
                Some(Err(e)) => {
                    self.message = Some((e.clone(), true));
                    self.models = None;
                }
                None => {}
            }
        }
        if do_save_key {
            let ok = p.set_key(s, self.key_draft.trim());
            self.key_draft.clear();
            self.key_cache = None;
            self.message = Some((if ok { tr("Key saved.") } else { tr("Could not store the key.") }, !ok));
        }
        if do_forget_key {
            p.set_key(s, "");
            self.key_cache = None;
            self.message = Some((tr("Key removed."), false));
        }
        if do_test {
            let prov = Provider { kind, base_url: base.clone(), model: model.clone(), ..p.clone() };
            let key = p.key(s);
            self.test = Some(
                Job::spawn(move |_| {
                    let list = crate::assistant::list_models(&prov, &key)?;
                    Ok(if prov.model.is_empty() || list.contains(&prov.model) { trf("Connected. {} models available.", &[&list.len()]) } else { trf("Connected ({} models), but “{}” is not among them.", &[&list.len(), &prov.model]) })
                })
                .named(&tr("Testing the connection")),
            );
        }
        if let Some(job) = self.test.as_mut() {
            match job.done() {
                Some(Ok(m)) => {
                    self.message = Some((m.clone(), false));
                    self.test = None;
                }
                Some(Err(e)) => {
                    self.message = Some((e.clone(), true));
                    self.test = None;
                }
                None => {}
            }
        }
        if do_remove && custom {
            s.providers.remove(idx);
            s.provider = idx.min(s.providers.len().saturating_sub(1));
            self.models = None;
            self.test = None;
            self.model_list.clear();
            self.key_cache = None;
            return;
        }
        if let Some(np) = s.providers.get_mut(idx) {
            if custom && !settings::is_preset_provider(&name) {
                np.name = name;
            }
            np.kind = kind;
            np.base_url = base;
            np.model = model;
            np.needs_key = needs_key;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// About

pub struct About {
    logo: Shape,
    icon: Option<(Vec<u32>, usize)>,
    update_check: Option<Job<Option<crate::updater::ReleaseInfo>>>,
    update_download: Option<Job<crate::updater::InstallOutcome>>,
    update_info: Option<crate::updater::ReleaseInfo>,
    update_status: Option<String>,
    restart_at: Option<f64>,
}

impl Default for About {
    fn default() -> Self {
        About {
            logo: Shape::from_svg(include_str!("../../assets/afify_company.svg")),
            icon: None,
            update_check: None,
            update_download: None,
            update_info: None,
            update_status: None,
            restart_at: None,
        }
    }
}

impl View for About {
    fn name(&self) -> &'static str {
        mark("About")
    }
    fn group(&self) -> &'static str {
        mark("App")
    }
    fn hint(&self) -> &'static str {
        mark("What ModelDive is, its version, and who makes it")
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn context(&self, _ctx: &Ctx) -> String {
        format!("About page: ModelDive {} by Afify Enterprises (software · hardware · media). Website: https://afify.co/modeldive (https://afify.co).", env!("CARGO_PKG_VERSION"))
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        vec![super::ActionSpec::new("read", mark("About the app"), "The app's name, version, maker and website, as the About page shows them.").read_only().returns("data", crate::catalog::spec::t("object", "app, version, maker, website, company_website."))]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, _args: &Json) -> Option<String> {
        match action {
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        modeldive_core::obj! {
            "app" => "ModelDive",
            "version" => env!("CARGO_PKG_VERSION"),
            "maker" => "Afify Enterprises",
            "website" => "https://afify.co/modeldive",
            "company_website" => "https://afify.co",
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        if let Some(j) = self.update_check.as_mut() {
            if let Some(res) = j.done() {
                match res {
                    Ok(Some(info)) => {
                        self.update_status = Some(trf("ModelDive {} is available!", &[&info.version]));
                        self.update_info = Some(info.clone());
                    }
                    Ok(None) => {
                        self.update_status = Some(trf("You are on the latest version ({}).", &[&env!("CARGO_PKG_VERSION")]));
                    }
                    Err(e) => {
                        self.update_status = Some(trf("Update check failed: {}", &[e]));
                    }
                }
                self.update_check = None;
            } else {
                ui.state.animating = true;
            }
        }
        if let Some(at) = self.restart_at {
            if ui.input.time >= at {
                std::process::exit(0);
            }
            ui.state.animating = true;
        }
        if let Some(j) = self.update_download.as_mut() {
            if let Some(res) = j.done() {
                match res {
                    Ok(crate::updater::InstallOutcome::RestartNow) => {
                        let msg = tr("Update installed — restarting ModelDive…");
                        self.update_status = Some(msg.clone());
                        ctx.notify(modeldive_ui::NoticeKind::Success, msg);
                        self.restart_at = Some(ui.input.time + 0.20);
                        ui.state.animating = true;
                    }
                    Ok(crate::updater::InstallOutcome::OpenedInstaller(path)) => {
                        let fname = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                        let msg = trf("Downloaded & verified {}", &[&fname]);
                        self.update_status = Some(msg.clone());
                        ctx.notify(modeldive_ui::NoticeKind::Success, msg);
                        modeldive_ui::sys::reveal(&path.display().to_string());
                    }
                    Err(e) => {
                        let msg = trf("Update download failed: {}", &[e]);
                        self.update_status = Some(msg.clone());
                        ctx.notify(modeldive_ui::NoticeKind::Error, msg);
                    }
                }
                self.update_download = None;
            } else {
                ui.state.animating = true;
            }
        }
        let t = ui.theme.clone();
        crate::components::header::ask_chip(ui, Rect::new(r.x, r.y, r.w, 28.0));
        let size = 128.0;
        let px = (size * ui.canvas.scale) as usize;
        if self.icon.as_ref().map(|i| i.1) != Some(px) {
            self.icon = Some((crate::icon::render(px).px, px));
        }
        let icon = self.icon.as_ref();
        let logo = &self.logo;
        let checking = self.update_check.is_some();
        let downloading = self.update_download.is_some();
        let update_info = self.update_info.clone();
        let update_status = self.update_status.clone();
        let mut start_check = false;
        let mut start_download: Option<crate::updater::ReleaseInfo> = None;
        ui.scroll(id("about-scroll"), r.pad(0.0, 28.0, 0.0, 0.0), |ui, area| {
            let w = area.w.min(620.0);
            let x = area.x + (area.w - w) / 2.0;
            let mut y = area.y + 8.0;
            if let Some((img, n)) = icon {
                ui.canvas.draw_image(img, *n, *n, Rect::new(x + (w - size) / 2.0, y, size, size), true);
            }
            y += size + 14.0;
            ui.label_center(Rect::new(x, y, w, 34.0), "ModelDive", 28.0, Font::Bold, t.ink);
            y += 38.0;
            ui.label_center(Rect::new(x, y, w, 20.0), &trf("Version {}", &[&env!("CARGO_PKG_VERSION")]), 13.0, Font::Regular, t.muted);
            y += 32.0;
            let text = &tr("Open any AI model and look inside it: its files, architecture and weights, the tokenizer and embeddings, and what happens inside while it runs — attention, the logit lens, attribution, experts, patching, steering and a live view of every step. One native app with its own engine, reading models in place without loading them all into memory.");
            let h = ui.paragraph_height(w, text, 13.5, Font::Regular);
            ui.paragraph(Rect::new(x, y, w, h + 10.0), text, 13.5, Font::Regular, t.ink2);
            y += h + 16.0;
            let tour_lbl = format!("▶ {}", tr("Take the app tour"));
            let intro_lbl = format!("✦ {}", tr("Replay intro"));
            let imp_lbl = format!("↓ {}", tr("Import"));
            let exp_lbl = format!("↑ {}", tr("Export"));
            let tour_w = ui.button_width(&tour_lbl).max(148.0);
            let intro_w = ui.button_width(&intro_lbl).max(118.0);
            let imp_w = ui.button_width(&imp_lbl).max(94.0);
            let exp_w = ui.button_width(&exp_lbl).max(94.0);
            let gap = 10.0;
            let row_w = tour_w + intro_w + imp_w + exp_w + gap * 3.0;
            if row_w <= w {
                let bx = x + (w - row_w) * 0.5;
                if ui.button(Rect::new(bx, y, tour_w, 32.0), &tour_lbl, ButtonKind::Primary) {
                    crate::shell::tour::request_open();
                }
                let x1 = bx + tour_w + gap;
                if ui.button(Rect::new(x1, y, intro_w, 32.0), &intro_lbl, ButtonKind::Ghost) {
                    crate::shell::intro::request_play();
                }
                let x2 = x1 + intro_w + gap;
                if ui.button(Rect::new(x2, y, imp_w, 32.0), &imp_lbl, ButtonKind::Ghost) {
                    crate::shell::port::request_open(crate::shell::port::Tab::Import);
                }
                let x3 = x2 + imp_w + gap;
                if ui.button(Rect::new(x3, y, exp_w, 32.0), &exp_lbl, ButtonKind::Ghost) {
                    crate::shell::port::request_open(crate::shell::port::Tab::Export);
                }
                y += 48.0;
            } else {
                if ui.button(Rect::new(x + (w - tour_w) * 0.5, y, tour_w, 32.0), &tour_lbl, ButtonKind::Primary) {
                    crate::shell::tour::request_open();
                }
                y += 40.0;
                let sub_w = intro_w + imp_w + exp_w + gap * 2.0;
                if sub_w <= w {
                    let sx = x + (w - sub_w) * 0.5;
                    if ui.button(Rect::new(sx, y, intro_w, 32.0), &intro_lbl, ButtonKind::Ghost) {
                        crate::shell::intro::request_play();
                    }
                    if ui.button(Rect::new(sx + intro_w + gap, y, imp_w, 32.0), &imp_lbl, ButtonKind::Ghost) {
                        crate::shell::port::request_open(crate::shell::port::Tab::Import);
                    }
                    if ui.button(Rect::new(sx + intro_w + imp_w + gap * 2.0, y, exp_w, 32.0), &exp_lbl, ButtonKind::Ghost) {
                        crate::shell::port::request_open(crate::shell::port::Tab::Export);
                    }
                    y += 48.0;
                } else {
                    if ui.button(Rect::new(x + (w - intro_w) * 0.5, y, intro_w, 32.0), &intro_lbl, ButtonKind::Ghost) {
                        crate::shell::intro::request_play();
                    }
                    y += 40.0;
                    let pair_w = imp_w + exp_w + gap;
                    let px0 = x + (w - pair_w) * 0.5;
                    if ui.button(Rect::new(px0, y, imp_w, 32.0), &imp_lbl, ButtonKind::Ghost) {
                        crate::shell::port::request_open(crate::shell::port::Tab::Import);
                    }
                    if ui.button(Rect::new(px0 + imp_w + gap, y, exp_w, 32.0), &exp_lbl, ButtonKind::Ghost) {
                        crate::shell::port::request_open(crate::shell::port::Tab::Export);
                    }
                    y += 48.0;
                }
            }
            // Seamless Software Updates strip between clean hairline dividers (no heavy box).
            ui.divider_h(x, x + w, y);
            y += 14.0;
            let ucard_h = if update_info.is_some() { 84.0 } else { 48.0 };
            let ucard = Rect::new(x, y, w, ucard_h);
            let status_txt = if checking {
                tr("Checking GitHub Releases…")
            } else if downloading {
                tr("Downloading & verifying installer…")
            } else if let Some(s) = &update_status {
                s.clone()
            } else {
                trf("Installed: ModelDive v{}", &[&env!("CARGO_PKG_VERSION")])
            };
            let chk_lbl = tr("Check for updates");
            let chk_w = ui.button_width(&chk_lbl).clamp(124.0, 180.0);
            ui.label(Rect::new(ucard.x, ucard.y + 2.0, (ucard.w - chk_w - 16.0).max(80.0), 20.0), &tr("Software updates"), 13.0, Font::Bold, t.ink);
            ui.label(Rect::new(ucard.x, ucard.y + 24.0, (ucard.w - chk_w - 16.0).max(80.0), 18.0), &status_txt, 12.0, Font::Regular, if update_info.is_some() { t.good } else { t.muted });
            if ui.button_enabled(Rect::new(ucard.right() - chk_w, ucard.y + 8.0, chk_w, 30.0), &chk_lbl, ButtonKind::Ghost, !checking && !downloading) {
                start_check = true;
            }
            if let Some(rel) = &update_info {
                let dl_lbl = trf("Install & restart v{}", &[&rel.version]);
                let dl_w = ui.button_width(&dl_lbl).clamp(150.0, 260.0);
                if ui.button_enabled(Rect::new(ucard.x, ucard.y + 48.0, dl_w, 28.0), &dl_lbl, ButtonKind::Primary, !downloading) {
                    start_download = Some(rel.clone());
                }
                let notes_lbl = tr("Release notes");
                let nw = ui.button_width(&notes_lbl).clamp(96.0, 140.0);
                if ui.button(Rect::new(ucard.x + dl_w + 8.0, ucard.y + 48.0, nw, 28.0), &notes_lbl, ButtonKind::Ghost) {
                    modeldive_ui::sys::reveal(&rel.html_url);
                }
            }
            y += ucard_h + 14.0;
            ui.divider_h(x, x + w, y);
            y += 26.0;
            ui.label_center(Rect::new(x, y, w, 18.0), &trf("Made by Afify Enterprises · {}", &[&2026]), 11.0, Font::Medium, t.muted);
            y += 26.0;
            // The company's mark, drawn from its vector logo in the ink colour.
            let logo_h = 70.0;
            let logo_w = logo_h * logo.aspect();
            let ink = t.ink;
            logo.draw(ui.canvas, Rect::new(x + (w - logo_w) / 2.0, y, logo_w, logo_h), ink);
            y += logo_h + 18.0;
            // Clickable website links (ModelDive product page & Afify Enterprises).
            let site_lbl = "afify.co/modeldive";
            let home_lbl = "afify.co";
            let sw = ui.text_width(site_lbl, 13.0, Font::Medium) + 20.0;
            let hw = ui.text_width(home_lbl, 13.0, Font::Medium) + 20.0;
            let gap = 10.0;
            let lx = x + (w - (sw + gap + hw)) / 2.0;
            if ui.button(Rect::new(lx, y, sw, 28.0), site_lbl, ButtonKind::Link) {
                modeldive_ui::sys::reveal("https://afify.co/modeldive");
            }
            if ui.button(Rect::new(lx + sw + gap, y, hw, 28.0), home_lbl, ButtonKind::Link) {
                modeldive_ui::sys::reveal("https://afify.co");
            }
            y += 38.0;
            let foot = tr("Built in Rust, with no third-party code: its own engine, file readers, chat templates and interface.");
            for line in ui.text.wrap(&foot, w, 11.5, Font::Regular, ui.canvas.scale) {
                ui.label_center(Rect::new(x, y, w, 17.0), &line, 11.5, Font::Regular, t.muted);
                y += 17.0;
            }
            y += 6.0;
            ui.label_center(Rect::new(x, y, w, 18.0), &tr("Open source · MIT License"), 11.5, Font::Regular, t.muted);
            y - area.y + 30.0
        });
        if start_check {
            self.update_status = None;
            self.update_check = Some(Job::spawn(|_| crate::updater::check_latest()).named(&tr("Checking for updates")));
        }
        if let Some(rel) = start_download {
            self.update_download = Some(
                Job::spawn(move |p| {
                    let path = crate::updater::download_and_verify(&rel, p)?;
                    p.set(0.95, "Installing update…");
                    crate::updater::install_and_restart(&path)
                })
                .named(&tr("Installing ModelDive update")),
            );
        }
    }
}
