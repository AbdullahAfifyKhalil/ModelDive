//! The app's own pages: Settings and About.

use crate::lang::{mark, tr, trf};
use modeldive_core::Json;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::vector::Shape;
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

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

/// Full-width settings column aligned directly under the view header and `Explain this`,
/// leaving 14 px clearance for the vertical scrollbar and capping comfortably on ultrawide displays.
fn settings_form(ui: &Ui, area: Rect) -> Rect {
    let w = (area.w - 14.0).clamp(240.0, 1120.0);
    ui.at(area, 0.0, w, area.y, area.h)
}

/// Place a control of width `w` and height `h` flush against the trailing rail of `c`
/// (right edge in LTR, left edge in RTL), vertically centered.
fn trailing(ui: &Ui, c: Rect, w: f32, h: f32) -> Rect {
    let w = w.min(c.w);
    ui.at(c, (c.w - w).max(0.0), w, c.y + (c.h - h) * 0.5, h)
}

/// Crisp native pill toggle switch (`42x24`) aligned to the trailing Settings rail.
fn toggle_switch(ui: &mut Ui, r: Rect, label: &str, on: &mut bool) -> bool {
    let t = ui.theme.clone();
    let wid = ui.auto_id("toggle", label);
    let hover = ui.hover(r);
    let ht = ui.animate_hover(wid, hover);
    let anim_k = wid ^ 0x517cc1b7;
    let target = if *on { 1.0f32 } else { 0.0f32 };
    let cur = ui.state.floats.get(&anim_k).copied().unwrap_or(target);
    let pos = if ui.state.reduced_motion || ui.dt() <= 0.0 {
        target
    } else {
        let next = cur + (target - cur) * (1.0 - (-18.0 * ui.dt()).exp());
        if (target - next).abs() < 0.01 {
            target
        } else {
            ui.state.animating = true;
            next
        }
    };
    ui.state.floats.insert(anim_k, pos);

    let rad = r.h * 0.5;
    let off_bg = if t.dark { Color::hex(0x2b3446) } else { Color::hex(0xd3d8e2) };
    let on_bg = if t.dark { Color::hex(0x256abf) } else { t.series_strong };
    let mut track_bg = off_bg.mix(on_bg, pos);
    if ht > 0.0 {
        track_bg = track_bg.mix(Color::WHITE, if *on { 0.08 } else { 0.06 } * ht);
    }
    ui.canvas.fill_round_rect(r, rad, track_bg);
    if pos < 0.5 {
        ui.canvas.stroke_round_rect(r, rad, 1.0, t.border.with_alpha((1.0 - pos * 2.0) * 0.75));
    }

    let pad = 3.0;
    let kr = (r.h * 0.5 - pad).max(4.0);
    let travel = (r.w - 2.0 * (pad + kr)).max(0.0);
    let cx = if ui.state.rtl {
        r.right() - pad - kr - travel * pos
    } else {
        r.x + pad + kr + travel * pos
    };
    let cy = r.y + r.h * 0.5;
    ui.canvas.fill_circle(cx, cy + 0.6, kr + 0.4, Color::BLACK.with_alpha(if t.dark { 0.28 } else { 0.14 }));
    ui.canvas.fill_circle(cx, cy, kr, Color::WHITE);

    if hover {
        ui.set_cursor(Cursor::Hand);
    }
    let toggled = ui.clicked(r) | ui.a11y_control(modeldive_ui::a11y::Role::CheckBox, r, label, *on);
    if toggled {
        *on = !*on;
    }
    toggled
}

/// Trailing-aligned slider + monospace value readout sharing the exact 256px dropdown width.
fn trailing_slider(ui: &mut Ui, wid: u64, c: Rect, val: &mut f32, min: f32, max: f32, display: &str) -> bool {
    let t = ui.theme.clone();
    let total_w = 256.0f32.min(c.w);
    let val_w = 56.0f32.min(total_w * 0.35);
    let gap = 10.0;
    let sw = (total_w - val_w - gap).max(60.0);
    let box_r = trailing(ui, c, sw + gap + val_w, 24.0);
    let changed = ui.slider(wid, ui.at(box_r, 0.0, sw, box_r.y, 24.0), val, min, max);
    ui.label_right(ui.at(box_r, sw + gap, val_w, box_r.y, 24.0), display, 13.0, Font::Mono, t.ink2);
    changed
}

/// A settings row: crisp hairline divider, readable title & subtitle on the leading side, and a
/// vertically centered control zone on the trailing side so every control aligns on one rail.
fn row(ui: &mut Ui, y: &mut f32, form: Rect, label: &str, note: &str, h: f32) -> Rect {
    let t = ui.theme.clone();
    if *y > form.y + 2.0 {
        ui.canvas.fill_rect(Rect::new(form.x, *y, form.w, 1.0), t.border.with_alpha(if t.dark { 0.45 } else { 0.55 }));
        *y += 14.0;
    }
    let ctrl_w = (form.w * 0.54).clamp(160.0, 440.0).min((form.w - 140.0).max(110.0));
    let gap = 24.0f32.min((form.w - ctrl_w - 110.0).max(12.0));
    let lw = (form.w - ctrl_w - gap).max(110.0);
    let col = form.w - ctrl_w;

    let note_h = if note.is_empty() { 0.0 } else { ui.paragraph_height(lw, note, 11.5, Font::Regular) };
    let text_h = if note.is_empty() { 22.0 } else { 22.0 + note_h };
    let row_h = h.max(text_h);
    let ty = *y + ((row_h - text_h) * 0.5).max(0.0);

    ui.label(ui.at(form, 0.0, lw, ty, 22.0), label, 13.5, Font::Medium, t.ink);
    if !note.is_empty() {
        ui.paragraph(ui.at(form, 0.0, lw, ty + 22.0, note_h + 6.0), note, 11.5, Font::Regular, t.muted);
    }
    let cy = *y + ((row_h - h) * 0.5).max(0.0);
    let control = ui.at(form, col, ctrl_w, cy, h);
    *y += row_h + 14.0;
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
    fn busy(&self) -> bool {
        self.models.is_some() || self.test.is_some()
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
                ctx.settings.language = crate::lang::system().to_string();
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
        let advanced = ctx.settings.is_advanced();
        // Simple mode keeps Settings focused on the 3 everyday sections; Advanced exposes all 6.
        let simple_idx: [usize; 3] = [0, 3, 5];
        let simple_labels: [&str; 3] = [SECTIONS[0], SECTIONS[3], SECTIONS[5]];
        let show_simple_tabs = !advanced && simple_idx.contains(&self.section);
        let tab_slice: &[&str] = if show_simple_tabs { &simple_labels } else { &SECTIONS };
        let active_tab = if show_simple_tabs {
            simple_idx.iter().position(|&i| i == self.section).unwrap_or(0)
        } else {
            self.section
        };
        if let Some(i) = crate::components::segmented_fit(ui, ui.at(r, 0.0, r.w.min(if show_simple_tabs { 380.0 } else { 640.0 }), r.y, 30.0), tab_slice, active_tab) {
            self.section = if show_simple_tabs { simple_idx[i] } else { i };
            self.message = None;
        }
        let body = r.pad(0.0, 48.0, 0.0, if self.message.is_some() { 52.0 } else { 0.0 });
        match self.section {
            0 => {
                let s = &mut ctx.settings;
                let mut open_wizard = false;
                let mut check_updates_now = false;
                let checking_upd = ctx.update.check.is_some();
                let downloading_upd = ctx.update.download.is_some();
                let avail_upd = ctx.update.visible_update(s).map(|r| r.version.clone());
                ui.scroll(id("settings-general"), body, |ui, area| {
                    let form = settings_form(ui, area);
                    let mut y = form.y + 2.0;

                    let c = row(ui, &mut y, form, &tr("Workspace layout"), &tr("Simple keeps everyday tools calm and focused; Advanced unlocks all 96 pro views and controls."), 30.0);
                    let dw = crate::components::disclosure_width(ui).max(176.0).min(c.w);
                    crate::components::disclosure_toggle(ui, trailing(ui, c, dw, 30.0), &mut s.advanced_controls);

                    let c = row(ui, &mut y, form, &tr("Experience"), &tr("Tunes explanation depth, beginner guides, and live token speed."), 30.0);
                    let exp_names: Vec<String> = settings::Experience::ALL.iter().map(|e| tr(e.label())).collect();
                    if let Some(i) = ui.dropdown(id("set-exp"), trailing(ui, c, 256.0, 30.0), &exp_names, s.experience.index()) {
                        s.experience = settings::Experience::from_index(i);
                    }

                    let c = row(ui, &mut y, form, &tr("Goal"), &tr("Shapes your Simple sidebar, Learning Path, and Home workflows."), 30.0);
                    let goal_names: Vec<String> = settings::UserGoal::ALL.iter().map(|g| tr(g.label())).collect();
                    if let Some(i) = ui.dropdown(id("set-goal"), trailing(ui, c, 256.0, 30.0), &goal_names, s.goal.index()) {
                        s.goal = settings::UserGoal::from_index(i);
                    }

                    // Strict single-line horizontally scrollable Workspace modules pill strip, flush to trailing edge.
                    let c = row(ui, &mut y, form, &tr("Workspace modules"), &tr("Choose which toolkits stay visible in Simple mode and on Home."), 28.0);
                    let mod_ws: Vec<(String, f32)> = settings::WorkspaceModule::ALL
                        .iter()
                        .map(|m| {
                            let l = tr(m.short());
                            let w = crate::components::pill_width(ui, &l);
                            (l, w)
                        })
                        .collect();
                    let mod_tot: f32 = mod_ws.iter().map(|(_, w)| *w).sum::<f32>() + (mod_ws.len().saturating_sub(1)) as f32 * 6.0;
                    let strip_r = trailing(ui, c, mod_tot, 26.0);
                    crate::components::hstrip(ui, id("set-modules-strip"), strip_r, mod_tot, t.page, |ui, sr, sx| {
                        let mut mx = 0.0f32;
                        for (m, (lbl, pw)) in settings::WorkspaceModule::ALL.iter().zip(&mod_ws) {
                            let active = s.has_module(*m);
                            let tip = tr(m.subtitle());
                            if crate::components::small_pill(ui, ui.at(sr, mx - sx, *pw, sr.y + 1.0, 24.0), lbl, active, Some(&tip)) {
                                s.toggle_module(*m);
                            }
                            mx += *pw + 6.0;
                        }
                    });

                    let c = row(ui, &mut y, form, &tr("Start screen"), &tr("Where ModelDive opens when you launch it without a model file."), 30.0);
                    let mut starts: Vec<&'static str> = settings::START_VIEWS.to_vec();
                    if settings::beginner_start() == settings::START_HERE && !starts.contains(&settings::START_HERE) {
                        starts.insert(1, settings::START_HERE);
                    }
                    let start_names: Vec<String> = starts
                        .iter()
                        .map(|v| crate::lang::tr_dyn(crate::shell::sidebar::display_name(v)))
                        .collect();
                    let start_cur = starts.iter().position(|v| *v == s.effective_start_view()).unwrap_or(0);
                    if let Some(i) = ui.dropdown(id("set-start-view"), trailing(ui, c, 256.0, 30.0), &start_names, start_cur) {
                        s.start_view = starts[i].to_string();
                    }

                    let c = row(ui, &mut y, form, &tr("Beginner guides"), &tr("Show a calm plain-English explanation strip at the top of key views in Simple mode."), 24.0);
                    toggle_switch(ui, trailing(ui, c, 42.0, 24.0), &tr("Show plain-English beginner guides inside views"), &mut s.learning_hints);

                    let c = row(ui, &mut y, form, &tr("Show me on first visit"), &tr("The first time you open a page, a pointer acts out the most important things to do there."), 30.0);
                    toggle_switch(ui, trailing(ui, c, 42.0, 24.0), &tr("Show what to do the first time a page is opened"), &mut s.page_guides);
                    if s.page_guides && !s.guides_seen.is_empty() {
                        let again = tr("Show them all again");
                        let w = ui.button_width(&again).clamp(120.0, 220.0);
                        if ui.button(ui.at(c, (c.w - 42.0 - 14.0 - w).max(0.0), w, c.y - 2.0, 28.0), &again, ButtonKind::Normal) {
                            s.guides_seen.clear();
                        }
                    }

                    let c = row(ui, &mut y, form, &tr("Hover explanations"), &tr("Show floating tooltips, ⓘ help cards, and glossary popups when hovering controls or terms."), 24.0);
                    toggle_switch(ui, trailing(ui, c, 42.0, 24.0), &tr("Show hover explanations and tooltips"), &mut s.hover_explanations);

                    let c = row(ui, &mut y, form, &tr("Onboarding"), &tr("Re-run the customisation wizard to tune modules, theme, language, and layout."), 30.0);
                    let wiz_l = tr("Personalise workspace");
                    let wiz_w = ui.button_width(&wiz_l).clamp(150.0, c.w);
                    if ui.button(trailing(ui, c, wiz_w, 30.0), &wiz_l, ButtonKind::Normal) {
                        open_wizard = true;
                    }

                    let c = row(ui, &mut y, form, &tr("Language"), &tr("The interface's language. Right-to-left languages mirror the layout."), 30.0);
                    let names: Vec<String> = crate::lang::languages().iter().map(|l| l.native.to_string()).collect();
                    let cur = crate::lang::languages().iter().position(|l| l.code == crate::lang::code()).unwrap_or(0);
                    if let Some(i) = ui.dropdown(id("set-lang"), trailing(ui, c, 256.0, 30.0), &names, cur) {
                        s.language = crate::lang::languages()[i].code.to_string();
                        crate::lang::set(&s.language);
                    }

                    let c = row(ui, &mut y, form, &tr("Western digits"), &tr("Show numbers with 0–9 even in languages whose locale writes its own digits (Arabic, Persian, Bangla)."), 24.0);
                    if toggle_switch(ui, trailing(ui, c, 42.0, 24.0), &tr("Use 0–9"), &mut s.western_digits) {
                        crate::lang::set_western_digits(s.western_digits);
                    }

                    let c = row(ui, &mut y, form, &tr("Appearance"), &tr("Follow the system, or always light or dark."), 30.0);
                    if let Some(i) = crate::components::segmented_fit(ui, trailing(ui, c, 256.0, 30.0), &[mark("System"), mark("Light"), mark("Dark")], s.appearance) {
                        s.appearance = i;
                    }

                    let c = row(ui, &mut y, form, &tr("Recent models"), &tr("How many recently opened models the start page lists."), 24.0);
                    let mut v = s.recent_limit as f32;
                    let rec_disp = s.recent_limit.to_string();
                    if trailing_slider(ui, id("set-recent"), c, &mut v, 1.0, 30.0, &rec_disp) {
                        s.recent_limit = v.round() as usize;
                    }

                    let btn_lbl = if checking_upd {
                        tr("Checking GitHub Releases…")
                    } else if let Some(ver) = &avail_upd {
                        trf("Update v{}", &[ver])
                    } else {
                        tr("Check for updates")
                    };
                    let bw = ui.button_width(&btn_lbl).clamp(124.0, 200.0);
                    let c = row(ui, &mut y, form, &tr("Automatic updates"), &tr("Monitor GitHub Releases on launch and in the background for newer desktop versions of ModelDive."), 30.0);
                    let sw_r = trailing(ui, c, 42.0, 24.0);
                    toggle_switch(ui, sw_r, &tr("Check for updates automatically"), &mut s.auto_update_check);
                    let avail = (c.w - 42.0 - 12.0).max(0.0);
                    if avail >= 64.0 {
                        let btn_w = bw.min(avail);
                        let btn_r = ui.at(c, c.w - 42.0 - 12.0 - btn_w, btn_w, c.y + (c.h - 28.0) * 0.5, 28.0);
                        if ui.button_enabled(
                            btn_r,
                            &btn_lbl,
                            if avail_upd.is_some() { ButtonKind::Primary } else { ButtonKind::Normal },
                            !checking_upd && !downloading_upd,
                        ) {
                            check_updates_now = true;
                        }
                    }

                    let kb_text = crate::lang::shortcuts(&tr("⌘O open a model · ⌘K search everything · ⇧⌘A Simple/Advanced · ⌘\\ toggle split view · ⌘1–9 jump to a view · ⌘J show or hide the assistant"));
                    let kb_w = (form.w * 0.54).clamp(160.0, 440.0).min((form.w - 140.0).max(110.0));
                    let kh = ui.paragraph_height(kb_w, &kb_text, 12.0, Font::Regular).max(24.0);
                    let c = row(ui, &mut y, form, &tr("Keyboard"), "", kh);
                    ui.paragraph(trailing(ui, c, kb_w, kh), &kb_text, 12.0, Font::Regular, t.ink2);
                    y - area.y + 28.0
                });
                if open_wizard {
                    crate::shell::onboarding::request_open();
                }
                if check_updates_now {
                    if ctx.update.visible_update(&ctx.settings).is_some() {
                        ctx.update.modal_open = true;
                        ctx.update.modal_just_opened = true;
                    } else {
                        ctx.update.request_check = true;
                    }
                }
            }
            1 => {
                let s = &mut ctx.settings;
                ui.scroll(id("settings-engine"), body, |ui, area| {
                    let form = settings_form(ui, area);
                    let mut y = form.y + 2.0;
                    let cores = std::thread::available_parallelism().map_or(8, |n| n.get()).max(1);
                    let c = row(ui, &mut y, form, &tr("Threads"), &tr("How many cores the engine uses. Fewer leaves the computer more responsive. Applies the next time ModelDive starts."), 24.0);
                    if cores > 1 {
                        let mut v = if s.threads == 0 { cores as f32 } else { s.threads.min(cores) as f32 };
                        let disp = if s.threads == 0 { trf("all {}", &[&cores]) } else { s.threads.to_string() };
                        if trailing_slider(ui, id("set-threads"), c, &mut v, 1.0, cores as f32, &disp) {
                            let n = v.round() as usize;
                            s.threads = if n >= cores { 0 } else { n.max(1) };
                        }
                    } else {
                        s.threads = 0;
                        ui.label_right(trailing(ui, c, 140.0, 24.0), &trf("all {}", &[&cores]), 13.0, Font::Mono, t.ink2);
                    }
                    let c = row(ui, &mut y, form, &tr("Temperature"), &tr("Default randomness for writing (0 always picks the likeliest token)."), 24.0);
                    let temp_s = format!("{:.2}", s.temperature);
                    trailing_slider(ui, id("set-temp"), c, &mut s.temperature, 0.0, 2.0, &temp_s);
                    let c = row(ui, &mut y, form, &tr("Longest answer"), &tr("The most tokens a single answer may run to."), 24.0);
                    let mut v = s.max_tokens as f32;
                    let tok_s = s.max_tokens.to_string();
                    if trailing_slider(ui, id("set-max"), c, &mut v, 16.0, 4096.0, &tok_s) {
                        s.max_tokens = ((v / 16.0).round() as usize * 16).clamp(16, 4096);
                    }
                    y - area.y + 28.0
                });
            }
            2 => {
                let s = &mut ctx.settings;
                let mut choose_dir = false;
                ui.scroll(id("settings-live"), body, |ui, area| {
                    let form = settings_form(ui, area);
                    let mut y = form.y + 2.0;
                    let c = row(ui, &mut y, form, &tr("Default speed"), &tr("How fast Live plays tokens when it starts."), 30.0);
                    let paces = [mark("live"), "16/s", "8/s", "4/s", "2/s", "1/s", "½/s"];
                    if let Some(i) = crate::components::segmented_fit(ui, trailing(ui, c, 360.0, 30.0), &paces, s.live_pace.min(6)) {
                        s.live_pace = i;
                    }
                    let c = row(ui, &mut y, form, &tr("Layer guesses"), &tr("How many layers the logit lens reads at each step. More is slower."), 30.0);
                    if let Some(i) = crate::components::segmented_fit(ui, trailing(ui, c, 280.0, 30.0), &[mark("off"), mark("some"), mark("every layer")], s.live_guesses) {
                        s.live_guesses = i;
                    }
                    let c = row(ui, &mut y, form, &tr("Recording frame rate"), &tr("Frames per second of Live recordings."), 30.0);
                    let fps = [24usize, 30, 60];
                    let chosen = fps.iter().position(|&f| f == s.record_fps).unwrap_or(1);
                    if let Some(i) = crate::components::segmented_fit(ui, trailing(ui, c, 256.0, 30.0), &["24", "30", "60"], chosen) {
                        s.record_fps = fps[i];
                    }
                    let c = row(ui, &mut y, form, &tr("Recording size"), &tr("Full keeps every pixel of a Retina screen; half makes smaller files."), 30.0);
                    if let Some(i) = crate::components::segmented_fit(ui, trailing(ui, c, 256.0, 30.0), &[mark("Full"), mark("Half")], s.record_scale) {
                        s.record_scale = i;
                    }
                    let c = row(ui, &mut y, form, &tr("Save recordings to"), &s.record_folder, 30.0);
                    let choose_l = tr("Choose…");
                    let show_l = tr("Show");
                    let cw = ui.button_width(&choose_l).clamp(76.0, 108.0);
                    let sw = ui.button_width(&show_l).clamp(60.0, 86.0).min(c.w);
                    if ui.button(trailing(ui, c, sw, 30.0), &show_l, ButtonKind::Normal) {
                        let _ = std::fs::create_dir_all(&s.record_folder);
                        modeldive_ui::sys::reveal(&s.record_folder);
                    }
                    let ch_avail = (c.w - sw - 8.0).max(0.0);
                    if ch_avail >= 56.0 {
                        let ch_w = cw.min(ch_avail);
                        if ui.button(ui.at(c, c.w - sw - 8.0 - ch_w, ch_w, c.y, 30.0), &choose_l, ButtonKind::Normal) {
                            choose_dir = true;
                        }
                    }
                    y - area.y + 28.0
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
                    let form = settings_form(ui, area);
                    let mut y = form.y + 2.0;
                    let c = row(ui, &mut y, form, &tr("Model routes without a key"), &tr("The OpenAI-compatible routes answer any program on this computer without a token. Off is safer."), 24.0);
                    toggle_switch(ui, trailing(ui, c, 42.0, 24.0), &tr("allow without a key on this computer"), &mut ctx.settings.api_open_model_routes);
                    y += 8.0;
                    let rest = Rect::new(form.x, y, form.w, (area.bottom() - y).max(200.0));
                    let h = crate::components::client_tokens::manage(ui, ctx, rest, tokens, "settings");
                    (y + h) - area.y + 28.0
                });
            }
            _ => {
                let s = &mut ctx.settings;
                let mut msg: Option<(String, bool)> = None;
                let mut reset_cache = false;
                ui.scroll(id("settings-privacy"), body, |ui, area| {
                    let form = settings_form(ui, area);
                    let mut y = form.y + 2.0;
                    let c = row(ui, &mut y, form, &tr("Where keys are kept"), &tr("The Keychain is the safe choice. A private file (readable only by you) avoids Keychain prompts when ModelDive is rebuilt."), 30.0);
                    let chosen = if s.keys_in_keychain { 0 } else { 1 };
                    if let Some(i) = crate::components::segmented_fit(ui, trailing(ui, c, 256.0, 30.0), &[mark("Keychain"), mark("Private file")], chosen) {
                        s.keys_in_keychain = i == 0;
                        reset_cache = true;
                        msg = Some((tr("Keys already saved stay where they were; enter them again to move them."), false));
                    }
                    let c = row(ui, &mut y, form, &tr("Assistant sees the screen"), &tr("Send a description of the current view along with your question."), 24.0);
                    toggle_switch(ui, trailing(ui, c, 42.0, 24.0), &tr("include what is on screen"), &mut s.assistant_sees_view);
                    let c = row(ui, &mut y, form, &tr("Assistant uses tools"), &tr("Let the assistant open views and run the open model to answer."), 24.0);
                    toggle_switch(ui, trailing(ui, c, 42.0, 24.0), &tr("allow tools"), &mut s.assistant_tools);
                    let port_note = format!("{} · {} {}", tr("Lets other apps and agents use ModelDive on this computer (the Serve view has the details); they need a client token (API clients)."), tr("Port"), s.api_port);
                    let c = row(ui, &mut y, form, &tr("Local API and MCP"), &port_note, 30.0);
                    let on = s.api_enabled;
                    let sw_r = trailing(ui, c, 42.0, 24.0);
                    let mut api_on = on;
                    if toggle_switch(ui, sw_r, &tr("Local API and MCP"), &mut api_on) {
                        s.api_enabled = api_on;
                    }
                    let copy = format!("{} · {}", tr("App token"), tr("Copy"));
                    let copy_avail = (c.w - 42.0 - 12.0).max(0.0);
                    if copy_avail >= 64.0 {
                        let cw = ui.button_width(&copy).clamp(96.0, 180.0).min(copy_avail);
                        if ui.button(ui.at(c, c.w - 42.0 - 12.0 - cw, cw, c.y + (c.h - 28.0) * 0.5, 28.0), &copy, ButtonKind::Normal) {
                            ui.state.clipboard_out = Some(s.api_token());
                            msg = Some((tr("Copied"), false));
                        }
                    }
                    let c = row(ui, &mut y, form, &tr("Hub cache"), &tr("Maximum local disk space used to cache streamed Hugging Face weights."), 24.0);
                    let mut cache_mb = (s.hub_cache_mb as f32).clamp(256.0, 32768.0);
                    let cache_lbl = if s.hub_cache_mb >= 1024 {
                        format!("{:.1} GB", s.hub_cache_mb as f64 / 1024.0)
                    } else {
                        format!("{} MB", s.hub_cache_mb)
                    };
                    if trailing_slider(ui, id("set-hub-cache"), c, &mut cache_mb, 256.0, 32768.0, &cache_lbl) {
                        s.hub_cache_mb = ((cache_mb / 256.0).round() as usize * 256).clamp(256, 32768);
                        s.apply_hub();
                    }
                    let dir = settings::dir().display().to_string();
                    let c = row(ui, &mut y, form, &tr("Settings folder"), &dir, 30.0);
                    let show_l = tr("Show");
                    let sw = ui.button_width(&show_l).clamp(64.0, 96.0).min(c.w);
                    if ui.button(trailing(ui, c, sw, 30.0), &show_l, ButtonKind::Normal) {
                        let _ = std::fs::create_dir_all(&dir);
                        modeldive_ui::sys::reveal(&dir);
                    }
                    let c = row(ui, &mut y, form, &tr("Start over"), &tr("Put every setting back to its default (keys are not touched)."), 30.0);
                    let reset_l = tr("Reset settings");
                    let reset_w = ui.button_width(&reset_l).clamp(124.0, c.w);
                    if ui.button(trailing(ui, c, reset_w, 30.0), &reset_l, ButtonKind::Normal) {
                        *s = settings::Settings::default();
                        s.language = crate::lang::system().to_string();
                        crate::lang::set(&s.language);
                        crate::lang::set_western_digits(s.western_digits);
                        s.apply_hub();
                        reset_cache = true;
                        msg = Some((tr("Settings reset."), false));
                    }
                    y += 8.0;
                    let ph = ui.paragraph(ui.at(form, 0.0, form.w, y, 80.0), &tr("ModelDive sends nothing anywhere on its own. The assistant talks only to the provider you pick, and only when you ask it something."), 12.5, Font::Regular, t.muted);
                    (y + ph) - area.y + 28.0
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
            ui.paragraph(Rect::new(r.x, r.bottom() - 44.0, r.w, 36.0), m, 12.5, Font::Regular, if *bad { t.critical } else { t.good });
        }
    }
}

impl Settings {
    fn refresh_key_cache(&mut self, s: &mut settings::Settings) {
        s.ensure_provider_ids();
        let valid = self.key_cache.as_ref().is_some_and(|(kc, rows)| {
            *kc == s.keys_in_keychain
                && rows.len() == s.providers.len()
                && rows.iter().enumerate().all(|(i, (sid, _))| *sid == s.provider_stable_id(i))
        });
        if !valid {
            let rows = s
                .providers
                .iter()
                .enumerate()
                .map(|(i, p)| (s.provider_stable_id(i), p.needs_key && !p.key(s).is_empty()))
                .collect();
            self.key_cache = Some((s.keys_in_keychain, rows));
        }
    }

    fn assistant(&mut self, ui: &mut Ui, body: Rect, s: &mut settings::Settings) {
        let body = body.pad(0.0, 0.0, 0.0, 16.0);
        if s.providers.is_empty() {
            s.providers = settings::presets();
            s.provider_key_ids = vec![String::new(); s.providers.len()];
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
                let tool = crate::assistant::cli::tool_of(p).is_some();
                let has_key = key_flags.get(i).copied().unwrap_or(false);
                // A tool found on this computer.
                let here = tool && crate::assistant::cli::ready(p) == Some(true);
                let here_l = tr("found");
                let here_w = if here { ui.text_width(&here_l, 11.0, Font::Regular) + 4.0 } else { 0.0 };
                let right_pad = if has_key { 54.0 } else if here { here_w + 14.0 } else { 10.0 };
                ui.label(ui.at(rr, 10.0, (rr.w - 10.0 - right_pad).max(20.0), rr.y, rr.h), &crate::lang::tr_dyn(&p.name), 13.0, if on { Font::Medium } else { Font::Regular }, if tool && !here { t.muted } else { t.ink });
                if has_key {
                    ui.label_right(ui.at(rr, (rr.w - 50.0).max(0.0), 42.0f32.min(rr.w), rr.y, rr.h), &tr("key ✓"), 11.0, Font::Regular, t.good);
                }
                if here {
                    ui.label_right(ui.at(rr, (rr.w - here_w - 8.0).max(0.0), here_w, rr.y, rr.h), &here_l, 11.0, Font::Regular, t.good);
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
            let new_idx = s.add_custom_provider(Provider { name: format!("Custom {n}"), kind: ApiKind::OpenAi, base_url: "http://localhost:8000/v1".into(), model: String::new(), needs_key: false });
            s.provider = new_idx;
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
        let url_locked = !custom && settings::canonical_preset_url(&p.name).is_some();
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
            let kinds = [mark("OpenAI-compatible"), "Anthropic", mark("The open model"), mark("Command-line tool")];
            let k = match kind {
                ApiKind::OpenAi => 0,
                ApiKind::Anthropic => 1,
                ApiKind::Local => 2,
                ApiKind::Cli => 3,
            };
            if custom {
                if let Some(i) = crate::components::segmented_fit(ui, ui.at(rr, 0.0, rr.w, rr.y, 30.0), &kinds, k) {
                    kind = [ApiKind::OpenAi, ApiKind::Anthropic, ApiKind::Local, ApiKind::Cli][i];
                }
            } else {
                ui.label(rr, &crate::lang::tr_dyn(kinds[k]), 13.0, Font::Regular, t.ink2);
            }
            if kind == ApiKind::Cli {
                let tool = crate::assistant::cli::tool_of(&p);
                let say = |ui: &mut Ui, y: &mut f32, s: &str, ink| {
                    *y += ui.paragraph(ui.at(area, 0.0, area.w.min(560.0), *y, 200.0), s, 12.5, Font::Regular, ink) + 8.0;
                };
                if let Some(tl) = tool {
                    match crate::assistant::cli::found() {
                        None => {
                            say(ui, &mut y, &tr("Looking for AI tools on this computer…"), t.muted);
                            ui.wake_in(0.2);
                        }
                        Some(f) => match f.tools.iter().find(|x| x.0 == tl.id) {
                            Some((_, path)) => {
                                let rr = field(ui, &mut y, &tr("Found at"));
                                let s = ui.text.fit(&path.display().to_string(), rr.w, 12.0, Font::Mono, ui.canvas.scale);
                                ui.label(rr, &s, 12.0, Font::Mono, t.ink2);
                            }
                            None => say(ui, &mut y, &tr("Not found on this computer. Install it, then look again."), t.ink),
                        },
                    }
                } else {
                    let rr = field(ui, &mut y, &tr("Command"));
                    ui.text_field(id("prov-command"), rr, &mut base, "my-tool --print {prompt}");
                    say(ui, &mut y, &tr("The question goes where you write {prompt}. Without it, the command reads the question from its standard input. It is run directly, not through a shell. Choose options that keep the tool from changing files."), t.muted);
                }
                if tool.is_some() {
                    let rr = field(ui, &mut y, &tr("Model"));
                    ui.text_field(id("prov-model"), rr, &mut model, &tr("the tool's own choice"));
                }
                say(ui, &mut y, &trf("ModelDive asks this tool to write the answers, with your own sign-in and plan. Your question and what is on screen go to {}. ModelDive's Allow and Deny still apply to anything that changes files or settings.", &[&crate::assistant::cli::destination(&p)]), t.ink2);
                if let Some(tl) = tool {
                    say(ui, &mut y, &trf("To sign in, open a terminal once and run “{}”.", &[&tl.sign_in]), t.ink2);
                }
                let rr = field(ui, &mut y, "");
                let mut bx = 0.0;
                for (what, label) in [(0, if testing { tr("Testing…") } else { tr("Test") }), (1, tr("Look again")), (2, tr("Remove"))] {
                    if (what == 1 && tool.is_none()) || (what == 2 && !custom) {
                        continue;
                    }
                    let bw = ui.button_width(&label).max(80.0).min(rr.w);
                    if bx > 0.0 && bx + bw > rr.w {
                        bx = 0.0;
                        y += 34.0;
                    }
                    if ui.button_enabled(ui.at(rr, bx, bw, y - 40.0, 30.0), &label, if what == 0 { ButtonKind::Normal } else { ButtonKind::Ghost }, what != 0 || !testing) {
                        match what {
                            0 => do_test = true,
                            1 => crate::assistant::cli::look_again(),
                            _ => do_remove = true,
                        }
                    }
                    bx += bw + 8.0;
                }
            } else if kind != ApiKind::Local {
                let rr = field(ui, &mut y, &tr("Address"));
                if url_locked {
                    ui.label(rr, &base, 12.5, Font::Mono, t.ink2);
                } else {
                    ui.text_field(id("prov-url"), rr, &mut base, "https://…/v1");
                }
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
                let ph = ui.paragraph(ui.at(area, 0.0, area.w.min(560.0), y, 80.0), &tr("The assistant runs on the model you have open, on this computer: private and free, but small models know less and cannot use the app's tools."), 12.5, Font::Regular, t.ink2);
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
                Job::spawn(move |progress| {
                    if prov.kind == ApiKind::Cli {
                        let said = crate::assistant::cli::test(&prov, &|| progress.cancelled()).map_err(|f| crate::assistant::cli::explain(&prov, &f))?;
                        return Ok(trf("It works. It answered: {}", &[&said]));
                    }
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
            s.remove_provider(idx);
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
            if kind != np.kind && (kind == ApiKind::Cli || np.kind == ApiKind::Cli) {
                // An address is not a command, nor the other way round.
                base.clear();
                needs_key = false;
            }
            np.kind = kind;
            if !url_locked {
                np.base_url = base;
            }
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
}

impl Default for About {
    fn default() -> Self {
        About {
            logo: Shape::from_svg(include_str!("../../assets/afify_company.svg")),
            icon: None,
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
        let t = ui.theme.clone();
        crate::components::header::ask_chip(ui, Rect::new(r.x, r.y, r.w, 28.0));
        let size = 128.0;
        let px = (size * ui.canvas.scale) as usize;
        if self.icon.as_ref().map(|i| i.1) != Some(px) {
            self.icon = Some((crate::icon::render(px).px, px));
        }
        let icon = self.icon.as_ref();
        let logo = &self.logo;
        let checking = ctx.update.check.is_some();
        let downloading = ctx.update.download.is_some();
        let restarting = ctx.update.restart_at.is_some();
        let dl_prog = ctx.update.download.as_ref().map(|j| j.progress.get());
        let update_info = ctx.update.visible_update(&ctx.settings).cloned();
        let update_status = ctx.update.status.clone();
        let mut start_check = false;
        let mut start_download: Option<crate::updater::ReleaseInfo> = None;
        let mut open_update_modal = false;
        let mut cancel_download = false;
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
            // One sentence, centred; the rest of it on hover.
            let full = tr("Open any AI model and look inside it: its files, architecture and weights, the tokenizer and embeddings, and what happens inside while it runs — attention, the logit lens, attribution, experts, patching, steering and a live view of every step. One native app with its own engine, reading models in place without loading them all into memory.");
            let say = crate::components::waiting::first_sentence(&full);
            let lines = ui.text.wrap(&say, w.min(560.0), 14.0, Font::Regular, ui.canvas.scale);
            let h = lines.len() as f32 * 21.0;
            for (k, line) in lines.iter().enumerate() {
                ui.label_center(Rect::new(x, y + k as f32 * 21.0, w, 21.0), line, 14.0, Font::Regular, t.ink2);
            }
            if say.len() < full.len() {
                ui.tooltip(Rect::new(x, y, w, h), full);
            }
            y += h + 16.0;
            let tour_lbl = format!("▶ {}", tr("Take the app tour"));
            let setup_lbl = tr("Personalise workspace");
            let intro_lbl = format!("✦ {}", tr("Replay intro"));
            let film_lbl = format!("▶ {}", tr("Watch the film"));
            let film_w = ui.button_width(&film_lbl).max(118.0);
            let imp_lbl = format!("↓ {}", tr("Import"));
            let exp_lbl = format!("↑ {}", tr("Export"));
            let tour_w = ui.button_width(&tour_lbl).max(148.0);
            let setup_w = ui.button_width(&setup_lbl).max(148.0);
            let intro_w = ui.button_width(&intro_lbl).max(118.0);
            let imp_w = ui.button_width(&imp_lbl).max(94.0);
            let exp_w = ui.button_width(&exp_lbl).max(94.0);
            let gap = 10.0;
            let top_pair_w = tour_w + setup_w + gap;
            if top_pair_w <= w {
                let bx = x + (w - top_pair_w) * 0.5;
                if ui.button(Rect::new(bx, y, tour_w, 32.0), &tour_lbl, ButtonKind::Primary) {
                    crate::shell::tour::request_open();
                }
                if ui.button(Rect::new(bx + tour_w + gap, y, setup_w, 32.0), &setup_lbl, ButtonKind::Normal) {
                    crate::shell::onboarding::request_open();
                }
                y += 40.0;
            } else {
                if ui.button(Rect::new(x + (w - tour_w) * 0.5, y, tour_w, 32.0), &tour_lbl, ButtonKind::Primary) {
                    crate::shell::tour::request_open();
                }
                y += 38.0;
                if ui.button(Rect::new(x + (w - setup_w) * 0.5, y, setup_w, 32.0), &setup_lbl, ButtonKind::Normal) {
                    crate::shell::onboarding::request_open();
                }
                y += 40.0;
            }
            let sub_w = film_w + intro_w + imp_w + exp_w + gap * 3.0;
            if sub_w <= w {
                let sx = x + (w - sub_w) * 0.5;
                if ui.button(Rect::new(sx, y, film_w, 32.0), &film_lbl, ButtonKind::Ghost) {
                    crate::shell::film::request_play();
                }
                let sx = sx + film_w + gap;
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
                let fx = x + (w - film_w - gap - intro_w) * 0.5;
                if ui.button(Rect::new(fx, y, film_w, 32.0), &film_lbl, ButtonKind::Ghost) {
                    crate::shell::film::request_play();
                }
                if ui.button(Rect::new(fx + film_w + gap, y, intro_w, 32.0), &intro_lbl, ButtonKind::Ghost) {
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
            // Seamless Software Updates strip between clean hairline dividers (no heavy box).
            ui.divider_h(x, x + w, y);
            y += 14.0;
            let ucard_h = if downloading { 96.0 } else if update_info.is_some() { 84.0 } else { 48.0 };
            let ucard = Rect::new(x, y, w, ucard_h);
            let status_txt = if checking {
                tr("Checking GitHub Releases…")
            } else if let Some((_, ref note)) = dl_prog {
                if note.is_empty() { tr("Downloading & verifying installer…") } else { note.clone() }
            } else if let Some(s) = &update_status {
                s.clone()
            } else {
                trf("Installed: ModelDive v{}", &[&env!("CARGO_PKG_VERSION")])
            };
            let chk_lbl = tr("Check for updates");
            let chk_w = ui.button_width(&chk_lbl).clamp(124.0, 180.0);
            let info_w = (ucard.w - chk_w - 16.0).max(80.0);
            ui.label(ui.at(ucard, 0.0, info_w, ucard.y + 2.0, 20.0), &tr("Software updates"), 13.0, Font::Bold, t.ink);
            ui.label(ui.at(ucard, 0.0, info_w, ucard.y + 24.0, 18.0), &status_txt, 12.0, Font::Regular, if update_info.is_some() { t.good } else { t.muted });
            if ui.button_enabled(ui.at(ucard, ucard.w - chk_w, chk_w, ucard.y + 8.0, 30.0), &chk_lbl, ButtonKind::Ghost, !checking && !downloading && !restarting) {
                start_check = true;
            }
            if let Some((frac, _)) = &dl_prog {
                let bar_w = (ucard.w - 96.0).max(120.0);
                ui.progress(ui.at(ucard, 0.0, bar_w, ucard.y + 56.0, 6.0), *frac);
                let c_lbl = tr("Cancel");
                let cw = ui.button_width(&c_lbl).clamp(72.0, 96.0);
                if ui.button(ui.at(ucard, ucard.w - cw, cw, ucard.y + 46.0, 28.0), &c_lbl, ButtonKind::Ghost) {
                    cancel_download = true;
                }
            } else if let Some(rel) = &update_info {
                let can_auto = rel.can_auto_install();
                let dl_lbl = if can_auto {
                    trf("Install & restart v{}", &[&rel.version])
                } else {
                    tr("Download on GitHub")
                };
                let dl_w = ui.button_width(&dl_lbl).clamp(150.0, 260.0);
                if ui.button_enabled(ui.at(ucard, 0.0, dl_w, ucard.y + 48.0, 28.0), &dl_lbl, ButtonKind::Primary, !downloading && !restarting) {
                    if can_auto {
                        start_download = Some(rel.clone());
                    } else {
                        modeldive_ui::sys::reveal(&rel.html_url);
                    }
                }
                let notes_lbl = tr("Release notes");
                let nw = ui.button_width(&notes_lbl).clamp(96.0, 140.0);
                if ui.button(ui.at(ucard, dl_w + 8.0, nw, ucard.y + 48.0, 28.0), &notes_lbl, ButtonKind::Ghost) {
                    open_update_modal = true;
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
            // Clickable website & repository links (ModelDive product page, Afify Enterprises, GitHub).
            let site_lbl = "afify.co/modeldive";
            let home_lbl = "afify.co";
            let gh_lbl = "GitHub";
            let sw = ui.text_width(site_lbl, 13.0, Font::Medium) + 20.0;
            let hw = ui.text_width(home_lbl, 13.0, Font::Medium) + 20.0;
            let gw = ui.text_width(gh_lbl, 13.0, Font::Medium) + 20.0;
            let gap = 10.0;
            let total_links_w = sw + gap + hw + gap + gw;
            if total_links_w <= w {
                let lx = x + (w - total_links_w) / 2.0;
                if ui.button(Rect::new(lx, y, sw, 28.0), site_lbl, ButtonKind::Link) {
                    modeldive_ui::sys::reveal("https://afify.co/modeldive");
                }
                if ui.button(Rect::new(lx + sw + gap, y, hw, 28.0), home_lbl, ButtonKind::Link) {
                    modeldive_ui::sys::reveal("https://afify.co");
                }
                if ui.button(Rect::new(lx + sw + gap + hw + gap, y, gw, 28.0), gh_lbl, ButtonKind::Link) {
                    modeldive_ui::sys::reveal("https://github.com/AbdullahAfifyKhalil/ModelDive");
                }
                y += 38.0;
            } else {
                let pair_w = sw + gap + hw;
                let lx = x + (w - pair_w) / 2.0;
                if ui.button(Rect::new(lx, y, sw, 28.0), site_lbl, ButtonKind::Link) {
                    modeldive_ui::sys::reveal("https://afify.co/modeldive");
                }
                if ui.button(Rect::new(lx + sw + gap, y, hw, 28.0), home_lbl, ButtonKind::Link) {
                    modeldive_ui::sys::reveal("https://afify.co");
                }
                y += 32.0;
                if ui.button(Rect::new(x + (w - gw) / 2.0, y, gw, 28.0), gh_lbl, ButtonKind::Link) {
                    modeldive_ui::sys::reveal("https://github.com/AbdullahAfifyKhalil/ModelDive");
                }
                y += 36.0;
            }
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
            ctx.update.request_check = true;
        }
        if open_update_modal {
            ctx.update.modal_open = true;
            ctx.update.modal_just_opened = true;
        }
        if let Some(rel) = start_download {
            ctx.update.request_download = Some(rel);
        }
        if cancel_download {
            if let Some(job) = &ctx.update.download {
                job.cancel();
            }
            ctx.update.download = None;
            ctx.update.status = Some(tr("Update cancelled."));
        }
    }
}
