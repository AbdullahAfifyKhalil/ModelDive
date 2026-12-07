//! Serve: the local server — the open model behind the OpenAI API, and the whole app behind the
//! capability API and MCP — with its token, the capability list (each one's schema and a
//! "Try it" form), the audit log of calls, and client configuration snippets.

use std::sync::{Arc, Mutex};

use crate::lang::{mark, tr, trf};
use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::{ActionSpec, View};
use crate::catalog::Capability;
use crate::components::{disclosure_toggle, disclosure_width, pill_width, segmented_fit, small_pill};
use crate::Ctx;

const TABS: [&str; 5] = [mark("Capabilities"), mark("Calls"), mark("Clients"), mark("Tokens"), mark("OpenAI")];
const TAB_NAMES: [&str; 5] = ["capabilities", "calls", "clients", "tokens", "openai"];

pub struct Serve {
    port: String,
    /// The port setting as last shown (another change to it, from the API, refreshes the field).
    port_shown: u16,
    tab: usize,
    filter: String,
    chosen: String,
    args: String,
    result: Arc<Mutex<Option<String>>>,
    running: Arc<Mutex<bool>>,
    show_token: bool,
    token: Option<String>,
    copied: Option<(String, f64)>,
    /// A call asked for through `act` (snapshots, flows), run on the next frame.
    try_next: bool,
    tokens: crate::components::client_tokens::Form,
    advanced: bool,
}

impl Default for Serve {
    fn default() -> Self {
        Serve { port: String::new(), port_shown: 0, tab: 0, filter: String::new(), chosen: "model.current".into(), args: "{}".into(), result: Default::default(), running: Default::default(), show_token: false, token: None, copied: None, try_next: false, tokens: Default::default(), advanced: false }
    }
}

/// Client configuration snippets: (title, text).
pub fn snippets(port: u16, token: &str, exe: &str) -> Vec<(&'static str, String)> {
    vec![
        (mark("Claude Desktop (stdio) — claude_desktop_config.json"), format!("{{\n  \"mcpServers\": {{\n    \"modeldive\": {{\n      \"command\": \"{exe}\",\n      \"args\": [\"mcp\"]\n    }}\n  }}\n}}")),
        (mark("Claude Code (stdio)"), format!("claude mcp add modeldive -- {exe} mcp")),
        (mark("Claude Code (HTTP, this window's session)"), format!("claude mcp add --transport http modeldive http://127.0.0.1:{port}/mcp --header \"Authorization: Bearer {token}\"")),
        (mark("Other MCP clients (Streamable HTTP)"), format!("{{\n  \"url\": \"http://127.0.0.1:{port}/mcp\",\n  \"headers\": {{ \"Authorization\": \"Bearer {token}\" }}\n}}")),
        (mark("OpenAI clients (Python)"), format!("from openai import OpenAI\nclient = OpenAI(base_url=\"http://127.0.0.1:{port}/v1\", api_key=\"{token}\")")),
        (mark("HTTP API (curl)"), format!("curl -s -X POST http://127.0.0.1:{port}/v1/call/model.current \\\n  -H \"Authorization: Bearer {token}\" -d '{{}}'")),
    ]
}

fn exe() -> String {
    std::env::current_exe().map(|p| p.display().to_string()).unwrap_or_else(|_| "modeldive".into())
}

impl Serve {
    fn token(&mut self, ctx: &Ctx) -> String {
        if self.token.is_none() {
            self.token = Some(ctx.settings.api_token());
        }
        self.token.clone().unwrap_or_default()
    }

    fn run_try(&mut self, ctx: &Ctx) {
        let Some(h) = ctx.api.clone() else { return };
        let args = match Json::parse(if self.args.trim().is_empty() { "{}" } else { &self.args }) {
            Ok(a) => a,
            Err(e) => {
                if let Ok(mut r) = self.result.lock() {
                    *r = Some(format!("{}: {e}", tr("The arguments are not valid JSON")));
                }
                return;
            }
        };
        let (name, result, running) = (self.chosen.clone(), self.result.clone(), self.running.clone());
        if let Ok(mut r) = running.lock() {
            *r = true;
        }
        std::thread::spawn(move || {
            let out = match h.call_wait(&name, args, "serve view", std::time::Duration::from_secs(1800), &mut |_, _| true) {
                Ok(v) => {
                    let mut j = v.json.clone();
                    if let Some(p) = &v.png {
                        j.insert("image", format!("<PNG, {} bytes>", p.len()));
                    }
                    j.to_pretty()
                }
                Err(e) => e.to_json().to_pretty(),
            };
            if let Ok(mut r) = result.lock() {
                *r = Some(out);
            }
            if let Ok(mut r) = running.lock() {
                *r = false;
            }
        });
    }

    fn copy(&mut self, ui: &mut Ui, what: &str, text: String) {
        ui.state.clipboard_out = Some(text);
        self.copied = Some((what.to_string(), ui.input.time));
    }

    fn copy_button(&mut self, ui: &mut Ui, r: Rect, what: &str, text: String) {
        let label = if self.copied.as_ref().is_some_and(|(w, t)| w == what && ui.input.time - t < 1.5) { tr("Copied") } else { tr("Copy") };
        if ui.button(r, &label, ButtonKind::Ghost) {
            self.copy(ui, what, text);
        }
    }
}

impl View for Serve {
    fn name(&self) -> &'static str {
        mark("Serve")
    }
    fn group(&self) -> &'static str {
        mark("Run")
    }
    fn hint(&self) -> &'static str {
        mark("Serve the open model (OpenAI API) and the whole app (HTTP API and MCP) on this computer, for other apps, scripts and agents")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.running.lock().map(|r| *r).unwrap_or(false)
    }
    fn context(&self, ctx: &Ctx) -> String {
        match &ctx.server {
            Some(s) => format!("Serve view: the local server runs on port {} (OpenAI routes {}; capability API at /v1; MCP at /mcp with {} session(s)); {} OpenAI requests so far.", s.port, if s.has_engine { "ready" } else { "waiting for a language model's engine" }, s.sessions, s.served),
            None => "Serve view: the local server is off.".into(),
        }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("tab", mark("Show a Serve tab"), "Show one Serve tab: capabilities, calls (the audit log), clients (configuration snippets), tokens (client tokens) or openai.").choice("tab", "The tab.", &TAB_NAMES).req(),
            A::new("keyless", mark("Model routes without a key"), "Allow (or stop allowing) the OpenAI-compatible model routes to answer from this computer without a client token. Off by default.").bool("on", "Allow without a key.").req(),
            A::new("show_token", mark("Show or hide the app token"), "Show or hide the app's own token in the Serve view.").bool("on", "Show it.").req(),
            A::new("filter", mark("Filter capabilities"), "Filter the Serve view's capability list by words.").str("text", "Words to look for (empty: all).").req(),
            A::new("try", mark("Try a capability"), "Fill the Serve view's Try it form with a capability and its arguments, and run it there (the result shows in the view).").str("capability", "The capability name.").req().any("arguments", "Its arguments (a JSON object).").str("filter", "Filter the capability list."),
            A::new("switch", mark("Turn the server on or off"), "Turn the local server (OpenAI routes, HTTP API, MCP) on or off, optionally on another port.").bool("on", "On or off.").req().int("port", "The port.").range(1024.0, 65535.0),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "tab" => {
                let t = args.get("tab").and_then(Json::as_str)?;
                self.tab = TAB_NAMES.iter().position(|x| *x == t)?;
                Some(format!("showing {t}"))
            }
            "try" => {
                self.chosen = args.get("capability").and_then(Json::as_str)?.to_string();
                self.args = args.get("arguments").map(Json::to_compact).unwrap_or_else(|| "{}".into());
                if let Some(f) = args.get("filter").and_then(Json::as_str) {
                    self.filter = f.to_string();
                }
                self.tab = 0;
                self.try_next = true;
                Some(format!("trying {}", self.chosen))
            }
            "keyless" => {
                ctx.settings.api_open_model_routes = args.get("on").and_then(Json::as_bool)?;
                Some(if ctx.settings.api_open_model_routes { "the model routes answer without a key on this computer".into() } else { "the model routes need a client token (scope run)".into() })
            }
            "show_token" => {
                self.show_token = args.get("on").and_then(Json::as_bool)?;
                Some(if self.show_token { "token shown".into() } else { "token hidden".into() })
            }
            "filter" => {
                self.filter = args.get("text").and_then(Json::as_str)?.to_string();
                self.tab = 0;
                Some(format!("filtered by \"{}\"", self.filter))
            }
            "switch" => {
                ctx.settings.api_enabled = args.get("on").and_then(Json::as_bool)?;
                if let Some(p) = args.get("port").and_then(Json::as_f64) {
                    ctx.settings.api_port = p as u16;
                }
                Some(if ctx.settings.api_enabled { format!("server on, port {}", ctx.settings.api_port) } else { "server off".into() })
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let r = super::header(ui, r, &tr("Serve"), &tr("Other apps and agents can use ModelDive from this computer: the open model through the OpenAI API, and every feature of the app through the HTTP API and MCP (Model Context Protocol). It listens on this computer only; every route needs a client token with the right scopes (Tokens tab), and the window asks you before a client changes anything."));
        if std::mem::take(&mut self.try_next) {
            self.run_try(ctx);
        }
        // A language model's engine loads for the OpenAI routes while the server is on.
        if ctx.settings.api_enabled {
            if let Some(m) = ctx.model.as_mut().filter(|m| m.kind == crate::ModelKind::TextGeneration) {
                let _ = m.engine();
            }
        }
        if ctx.settings.api_port != self.port_shown {
            self.port = ctx.settings.api_port.to_string();
            self.port_shown = ctx.settings.api_port;
        }
        let port_now = ctx.server.as_ref().map(|s| s.port).unwrap_or(ctx.settings.api_port);
        let mut y = r.y;
        // The switch, the port, the status.
        let on = ctx.settings.api_enabled;
        let sw = ui.button_width(&tr("Turn off")).max(ui.button_width(&tr("Turn on"))).max(96.0);
        if ui.button(ui.at(r, 0.0, sw, y, 30.0), &if on { tr("Turn off") } else { tr("Turn on") }, if on { ButtonKind::Normal } else { ButtonKind::Primary }) {
            ctx.settings.api_enabled = !on;
        }
        let pl = tr("Port");
        let pw = ui.text_width(&pl, 13.0, Font::Medium) + 12.0;
        ui.label(ui.at(r, sw + 16.0, pw, y, 30.0), &pl, 13.0, Font::Medium, t.ink);
        if ui.text_field(id("serve-port"), ui.at(r, sw + 16.0 + pw, 80.0, y, 30.0), &mut self.port, "8765") {
            if let Ok(p) = self.port.trim().parse::<u16>() {
                if p >= 1024 {
                    ctx.settings.api_port = p;
                    self.port_shown = p;
                }
            }
        }
        let status = match (&ctx.server, &ctx.server_error) {
            (Some(s), _) => (trf("● Running on {} · {} MCP session(s)", &[&format!("127.0.0.1:{}", s.port), &s.sessions]), t.good),
            (None, Some(e)) if on => (format!("⚠ {e}"), t.critical),
            _ => (tr("○ Off"), t.muted),
        };
        let sx = sw + pw + 112.0;
        let dw = disclosure_width(ui).min(r.w * 0.35);
        let status_w = (r.w - sx - dw - 10.0).max(40.0);
        ui.label(ui.at(r, sx, status_w, y, 30.0), &status.0, 13.0, Font::Medium, status.1);
        self.advanced = ctx.settings.advanced_controls;
        if disclosure_toggle(ui, ui.at(r, r.w - dw, dw, y + 1.0, 28.0), &mut self.advanced) {
            ctx.settings.advanced_controls = self.advanced;
        }
        y += 40.0;
        // Endpoints (and the token row in Advanced), grouped in a clean card.
        let card_h = if self.advanced { 138.0 } else { 108.0 };
        let card = Rect::new(r.x, y, r.w, card_h);
        ui.card(card);
        let ci = card.pad(16.0, 12.0, 16.0, 10.0);
        let mut cy = ci.y;
        let token = self.token(ctx);
        let base = format!("http://127.0.0.1:{port_now}");
        let engine = ctx.server.as_ref().is_some_and(|s| s.has_engine);
        let rows = [
            (tr("OpenAI API"), format!("{base}/v1"), format!("{} · {}", if engine { tr("ready") } else { tr("needs a language model") }, if ctx.settings.api_open_model_routes { tr("no key needed on this computer") } else { tr("token (scope run)") })),
            (tr("HTTP API"), format!("{base}/v1/call/<capability>"), tr("token")),
            (tr("MCP"), format!("{base}/mcp"), tr("token · Streamable HTTP; stdio: modeldive mcp")),
        ];
        let shown = if self.show_token { token.clone() } else { format!("{}…{}", token.chars().take(6).collect::<String>(), "•".repeat(12)) };
        let app_tok = tr("App token");
        let lw_base = ui.text_width(&app_tok, 12.5, Font::Medium).max(86.0);
        let lw = rows.iter().map(|r| ui.text_width(&r.0, 12.5, Font::Medium)).fold(lw_base, f32::max) + 16.0;
        let val_base = ui.text_width(&shown, 12.0, Font::Mono);
        let val_w = rows.iter().map(|r| ui.text_width(&r.1, 12.0, Font::Mono)).fold(val_base, f32::max).min((ci.w - lw - 220.0).max(160.0)) + 16.0;
        let cw = ui.button_width(&tr("Copied")).max(ui.button_width(&tr("Copy"))).max(64.0);
        for (i, (label, url, note)) in rows.iter().enumerate() {
            ui.label(ui.at(ci, 0.0, lw, cy, 24.0), label, 12.5, Font::Medium, t.ink2);
            ui.label(ui.at(ci, lw, val_w - 6.0, cy, 24.0), url, 12.0, Font::Mono, t.ink);
            self.copy_button(ui, ui.at(ci, lw + val_w, cw, cy - 1.0, 24.0), &format!("url{i}"), url.clone());
            ui.label(ui.at(ci, lw + val_w + cw + 14.0, (ci.w - lw - val_w - cw - 14.0).max(40.0), cy, 24.0), note, 12.0, Font::Regular, t.muted);
            cy += 29.0;
        }
        if self.advanced {
            ui.label(ui.at(ci, 0.0, lw, cy, 24.0), &tr("App token"), 12.5, Font::Medium, t.ink2);
            ui.label(ui.at(ci, lw, val_w - 6.0, cy, 24.0), &shown, 12.0, Font::Mono, t.ink);
            let mut x = lw + val_w;
            let show = if self.show_token { tr("Hide") } else { tr("Show") };
            let bw = ui.button_width(&show).max(60.0);
            if ui.button(ui.at(ci, x, bw, cy - 1.0, 24.0), &show, ButtonKind::Ghost) {
                self.show_token = !self.show_token;
            }
            x += bw + 6.0;
            self.copy_button(ui, ui.at(ci, x, cw, cy - 1.0, 24.0), "token", token.clone());
            x += cw + 6.0;
            let nw = ui.button_width(&tr("New token")).max(90.0);
            if x + nw <= ci.w && ui.button(ui.at(ci, x, nw, cy - 1.0, 24.0), &tr("New token"), ButtonKind::Ghost) {
                let fresh = ctx.settings.new_api_token();
                self.token = Some(fresh.clone());
                ctx.token_rotated = Some(fresh);
                ctx.notify(modeldive_ui::NoticeKind::Info, tr("A new token was made; restart the server for it to take effect and give clients the new one."));
            }
        }
        y = card.bottom() + 14.0;
        if !self.advanced {
            let body = Rect::new(r.x, y, r.w, (r.bottom() - y).max(60.0));
            self.draw_basic(ui, ctx, body, port_now, &base, &token);
            return;
        }
        if let Some(i) = segmented_fit(ui, ui.at(r, 0.0, r.w.min(540.0), y, 30.0), &TABS, self.tab) {
            self.tab = i;
        }
        y += 42.0;
        let body = Rect::new(r.x, y, r.w, (r.bottom() - y).max(40.0));
        match self.tab {
            0 => self.capabilities(ui, ctx, body),
            1 => calls(ui, ctx, body),
            2 => self.clients(ui, body, port_now, &token),
            3 => {
                crate::components::client_tokens::manage(ui, ctx, body, &mut self.tokens, "serve");
            }
            _ => openai(ui, ctx, body, &base, &token, self.show_token),
        }
    }
}

impl Serve {
    fn draw_basic(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, port: u16, base: &str, token: &str) {
        let t = ui.theme.clone();
        let name = ctx.model.as_ref().map(|m| m.name()).unwrap_or_else(|| "model".into());
        let curl_full = format!(
            "curl -s {base}/v1/chat/completions \\\n  -H \"Authorization: Bearer {token}\" \\\n  -H \"Content-Type: application/json\" \\\n  -d '{}'",
            obj! { "model" => name.as_str(), "messages" => Json::Array(vec![obj! { "role" => "user", "content" => "Hello!" }]) }.to_compact()
        );
        let curl_preview = curl_full.replace(token, "<token>");
        let mcp_full = format!(
            "{{\n  \"mcpServers\": {{\n    \"modeldive\": {{\n      \"url\": \"http://127.0.0.1:{port}/mcp\",\n      \"headers\": {{ \"Authorization\": \"Bearer {token}\" }}\n    }}\n  }}\n}}"
        );

        let mut y = r.y;
        let mut bx = 0.0f32;
        let curl_lbl = if self.copied.as_ref().is_some_and(|(w, tm)| w == "quick_curl" && ui.input.time - tm < 1.5) {
            tr("Copied cURL")
        } else {
            tr("Copy cURL")
        };
        let cw1 = pill_width(ui, &curl_lbl).max(96.0);
        if small_pill(ui, ui.at(r, bx, cw1, y, 28.0), &curl_lbl, false, Some(&tr("Copy a ready OpenAI chat completion cURL command with your local token"))) {
            self.copy(ui, "quick_curl", curl_full);
        }
        bx += cw1 + 8.0;

        let mcp_lbl = if self.copied.as_ref().is_some_and(|(w, tm)| w == "quick_mcp" && ui.input.time - tm < 1.5) {
            tr("Copied MCP config")
        } else {
            tr("Copy MCP config")
        };
        let cw2 = pill_width(ui, &mcp_lbl).max(120.0);
        if bx + cw2 <= r.w && small_pill(ui, ui.at(r, bx, cw2, y, 28.0), &mcp_lbl, false, Some(&tr("Copy the MCP client JSON configuration for Claude or agents"))) {
            self.copy(ui, "quick_mcp", mcp_full);
        }
        bx += cw2 + 8.0;

        let test_lbl = tr("Quick test");
        let tw = ui.button_width(&test_lbl).max(96.0);
        let running = self.busy();
        if bx + tw <= r.w && ui.button_enabled(ui.at(r, bx, tw, y, 28.0), &test_lbl, ButtonKind::Primary, !running) {
            self.chosen = "model.current".into();
            self.args = "{}".into();
            self.run_try(ctx);
        }
        y += 38.0;

        // Ready cURL snippet box.
        let lines = curl_preview.lines().count() as f32;
        let snip_h = (lines * 18.0 + 16.0).min((r.bottom() - y - 90.0).max(56.0));
        if snip_h >= 50.0 {
            let b = Rect::new(r.x, y, r.w.min(860.0), snip_h);
            ui.canvas.fill_round_rect(b, 6.0, t.wash);
            let rtl = ui.state.rtl;
            ui.state.rtl = false;
            for (k, l) in curl_preview.lines().enumerate() {
                if b.y + 8.0 + (k as f32 + 1.0) * 18.0 <= b.bottom() {
                    ui.label(Rect::new(b.x + 12.0, b.y + 8.0 + k as f32 * 18.0, b.w - 24.0, 18.0), l, 11.5, Font::Mono, t.ink);
                }
            }
            ui.state.rtl = rtl;
            y += snip_h + 12.0;
        }

        // Quick test output panel.
        let res_h = (r.bottom() - y - 24.0).max(48.0);
        if res_h >= 48.0 {
            let box_r = Rect::new(r.x, y, r.w.min(860.0), res_h);
            ui.canvas.fill_round_rect(box_r, 6.0, t.wash);
            if running {
                ui.spinner(box_r.x + 20.0, box_r.y + 20.0, 8.0);
                ui.state.animating = true;
            }
            let out = self.result.lock().ok().and_then(|res| res.clone());
            let text = out.unwrap_or_else(|| if running { String::new() } else { tr("Press Quick test to call model.current and verify the local API responds.") });
            let inner = box_r.inset(10.0);
            let rtl = ui.state.rtl;
            ui.state.rtl = false;
            ui.scroll(id("serve-basic-result"), inner, |ui, at| {
                let mut yy = at.y;
                for l in text.lines().take(500) {
                    if yy + 18.0 > inner.y - 20.0 && yy < inner.bottom() + 20.0 {
                        let l: String = l.chars().take(400).collect();
                        ui.label(Rect::new(at.x, yy, at.w, 18.0), &l, 11.5, Font::Mono, t.ink);
                    }
                    yy += 17.0;
                }
                yy - at.y
            });
            ui.state.rtl = rtl;
            y = box_r.bottom() + 6.0;
        }
        if y + 16.0 <= r.bottom() {
            ui.label(Rect::new(r.x, y, r.w, 18.0), &tr("Switch to Advanced for client tokens, keyless OpenAI routes, call logs, and full capability schemas."), 11.5, Font::Regular, t.muted);
        }
    }
    fn capabilities(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let Some(h) = ctx.api.clone() else { return };
        let meta = h.meta();
        let (list_r, detail) = ui.lead(r, (r.w * 0.36).clamp(240.0, 380.0));
        let detail = detail.pad(16.0, 0.0, 0.0, 0.0);
        ui.text_field(id("serve-filter"), Rect::new(list_r.x, list_r.y, list_r.w, 30.0), &mut self.filter, &tr("Search capabilities"));
        let f = self.filter.to_lowercase();
        let shown: Vec<&Capability> = meta.caps.iter().filter(|c| f.is_empty() || c.name.to_lowercase().contains(&f) || c.description.to_lowercase().contains(&f)).collect();
        ui.label(Rect::new(list_r.x, list_r.y + 34.0, list_r.w, 20.0), &trf("{} of {} capabilities · {} apply to this model", &[&shown.len(), &meta.caps.len(), &meta.caps.iter().filter(|c| c.applies(meta.kind)).count()]), 11.5, Font::Regular, t.muted);
        let lr = Rect::new(list_r.x, list_r.y + 58.0, list_r.w, (list_r.h - 58.0).max(20.0));
        let mut picked = None;
        ui.scroll(id("serve-caps"), lr, |ui, at| {
            let mut yy = at.y;
            for c in &shown {
                let row = Rect::new(at.x, yy, at.w - 8.0, 24.0);
                if row.bottom() > lr.y - 30.0 && row.y < lr.bottom() + 30.0 {
                    let sel = c.name == self.chosen;
                    if sel {
                        ui.canvas.fill_round_rect(row, 5.0, t.wash);
                    }
                    let applies = c.applies(meta.kind);
                    ui.label(row.pad(8.0, 0.0, 4.0, 0.0), &c.name, 12.0, Font::Mono, if applies { t.ink } else { t.muted });
                    if c.long {
                        ui.badge(row.right() - 18.0, row.y + 4.0, "⏱", t.muted);
                    }
                    if ui.clicked(row) {
                        picked = Some(c.name.clone());
                    }
                }
                yy += 26.0;
            }
            yy - at.y
        });
        if let Some(p) = picked {
            if p != self.chosen {
                self.chosen = p;
                self.args = "{}".into();
                if let Ok(mut r) = self.result.lock() {
                    *r = None;
                }
            }
        }
        let Some(c) = meta.find(&self.chosen).cloned() else { return };
        let mut y = detail.y;
        ui.label(Rect::new(detail.x, y, detail.w, 24.0), &c.name, 15.0, Font::Bold, t.ink);
        y += 26.0;
        let mut flags = vec![format!("v{}", c.version)];
        if c.long {
            flags.push(tr("long-running"));
        }
        if c.read_only {
            flags.push(tr("read-only"));
        }
        if !c.kinds.is_empty() {
            flags.push(c.kinds.join(", "));
        }
        flags.push(format!("MCP: {}", c.tool_name()));
        ui.label(Rect::new(detail.x, y, detail.w, 20.0), &flags.join(" · "), 11.5, Font::Regular, t.muted);
        y += 22.0;
        y += ui.paragraph(Rect::new(detail.x, y, detail.w, 120.0), &c.description, 12.5, Font::Regular, t.ink2) + 8.0;
        for p in &c.params {
            let line = format!("{}{} — {}", p.name, if p.required { " *" } else { "" }, p.description);
            ui.label(Rect::new(detail.x, y, detail.w, 18.0), &line, 11.5, Font::Mono, t.ink2);
            y += 18.0;
            if y > detail.bottom() - 200.0 {
                break;
            }
        }
        y += 8.0;
        let go = tr("Try it");
        let gw = ui.button_width(&go).max(84.0);
        ui.text_field(id("serve-args"), Rect::new(detail.x, y, (detail.w - gw - 8.0).max(80.0), 30.0), &mut self.args, &tr("Arguments as JSON, e.g. {\"text\": \"hello\"}"));
        let running = self.busy();
        if ui.button_enabled(Rect::new(detail.right() - gw, y, gw, 30.0), &go, ButtonKind::Primary, !running) {
            self.run_try(ctx);
        }
        y += 38.0;
        let out = self.result.lock().ok().and_then(|r| r.clone());
        let box_r = Rect::new(detail.x, y, detail.w, (detail.bottom() - y).max(40.0));
        ui.canvas.fill_round_rect(box_r, 8.0, t.wash);
        if running {
            ui.spinner(box_r.x + 20.0, box_r.y + 20.0, 8.0);
            ui.state.animating = true;
        }
        let text = out.unwrap_or_else(|| if running { String::new() } else { tr("The result shows here.") });
        let inner = box_r.inset(10.0);
        // JSON reads left to right in every language.
        let rtl = ui.state.rtl;
        ui.state.rtl = false;
        ui.scroll(id("serve-result"), inner, |ui, at| {
            let mut yy = at.y;
            for l in text.lines().take(2000) {
                if yy + 18.0 > inner.y - 20.0 && yy < inner.bottom() + 20.0 {
                    let l: String = l.chars().take(400).collect();
                    ui.label(Rect::new(at.x, yy, at.w, 18.0), &l, 11.5, Font::Mono, t.ink);
                }
                yy += 17.0;
            }
            yy - at.y
        });
        ui.state.rtl = rtl;
    }

    fn clients(&mut self, ui: &mut Ui, r: Rect, port: u16, token: &str) {
        let t = ui.theme.clone();
        let cw = ui.button_width(&tr("Copied")).max(ui.button_width(&tr("Copy"))).max(64.0);
        let exe = exe();
        let shown_token = if self.show_token { token.to_string() } else { "<token>".to_string() };
        let mut y = r.y;
        for (i, (title, text)) in snippets(port, &shown_token, &exe).into_iter().enumerate() {
            let full = text.replace("<token>", token);
            let lines = text.lines().count() as f32;
            if y + 30.0 + lines * 18.0 > r.bottom() {
                break;
            }
            ui.label(Rect::new(r.x, y, r.w - cw, 22.0), &tr(title), 13.0, Font::Medium, t.ink);
            self.copy_button(ui, Rect::new(r.x + r.w.min(860.0) - cw, y - 2.0, cw, 24.0), &format!("snippet{i}"), full);
            y += 24.0;
            let b = Rect::new(r.x, y, r.w.min(860.0), lines * 18.0 + 14.0);
            ui.canvas.fill_round_rect(b, 8.0, t.wash);
            let rtl = ui.state.rtl;
            ui.state.rtl = false;
            for (k, l) in text.lines().enumerate() {
                ui.label(Rect::new(b.x + 10.0, b.y + 7.0 + k as f32 * 18.0, b.w - 20.0, 18.0), l, 11.5, Font::Mono, t.ink);
            }
            ui.state.rtl = rtl;
            y += b.h + 12.0;
        }
        if y + 40.0 < r.bottom() {
            ui.paragraph(Rect::new(r.x, y, r.w.min(860.0), 60.0), &tr("The stdio server runs its own copy of the app without a window; the HTTP endpoint acts on this window, so you and the agent share one session. Copy puts the real token in the snippet."), 12.0, Font::Regular, t.muted);
        }
    }
}

fn calls(ui: &mut Ui, ctx: &Ctx, r: Rect) {
    let t = ui.theme.clone();
    let Some(h) = ctx.api.as_ref() else { return };
    let log = h.log.lock().map(|l| l.iter().rev().cloned().collect::<Vec<_>>()).unwrap_or_default();
    if log.is_empty() {
        super::empty(ui, r, &tr("No calls yet"), &tr("Calls from the API, MCP clients, the assistant and Try it are listed here."));
        return;
    }
    ui.label(Rect::new(r.x, r.y, r.w, 20.0), &trf("Calls · {} (newest first; arguments shortened)", &[&log.len()]), 13.0, Font::Bold, t.ink);
    let lr = Rect::new(r.x, r.y + 26.0, r.w, (r.h - 26.0).max(20.0));
    let rtl = ui.state.rtl;
    ui.state.rtl = false;
    ui.scroll(id("serve-log"), lr, |ui, at| {
        let mut yy = at.y;
        for e in &log {
            if yy + 20.0 > lr.y - 20.0 && yy < lr.bottom() + 20.0 {
                let line = format!("{}  {:<10}  {:<28}  {:>8.1} ms  {:<16}  {}", e.when, e.status, e.name, e.ms, e.origin.chars().take(16).collect::<String>(), e.args);
                ui.label(Rect::new(at.x, yy, at.w, 20.0), &line, 11.5, Font::Mono, if e.status == "ok" || e.status == "running" { t.ink2 } else { t.critical });
            }
            yy += 20.0;
        }
        yy - at.y
    });
    ui.state.rtl = rtl;
}

fn openai(ui: &mut Ui, ctx: &mut Ctx, r: Rect, base: &str, token: &str, show: bool) {
    let t = ui.theme.clone();
    let name = ctx.model.as_ref().map(|m| m.name()).unwrap_or_else(|| "model".into());
    let mut y = r.y;
    y += ui.paragraph(Rect::new(r.x, y, r.w.min(760.0), 60.0), &tr("Routes: GET /v1/models · POST /v1/chat/completions · POST /v1/completions (streaming and logprobs) · POST /tokenize · POST /detokenize · GET /health. One request runs at a time; the rest wait their turn. They need a client token with the run scope, sent as OpenAI clients do (Authorization: Bearer, the API key setting)."), 12.5, Font::Regular, t.ink2) + 8.0;
    let mut open = ctx.settings.api_open_model_routes;
    if ui.checkbox(Rect::new(r.x, y, r.w.min(760.0), 24.0), &tr("Allow the model routes without a key on this computer (any program on this Mac can then use the model)"), &mut open) {
        ctx.settings.api_open_model_routes = open;
    }
    y += 32.0;
    let key = if open { String::new() } else if show { format!(" \\\n  -H 'Authorization: Bearer {token}'") } else { " \\\n  -H 'Authorization: Bearer <token>'".to_string() };
    let example = format!("curl {base}/v1/chat/completions{key} \\\n  -H 'Content-Type: application/json' \\\n  -d '{}'", obj! { "model" => name, "messages" => Json::Array(vec![obj! { "role" => "user", "content" => "Hello!" }]) }.to_compact());
    let full = example.replace("<token>", token);
    let box_r = Rect::new(r.x, y, r.w.min(860.0), 14.0 + example.lines().count() as f32 * 20.0);
    ui.canvas.fill_round_rect(box_r, 8.0, t.wash);
    for (i, l) in example.lines().enumerate() {
        ui.label(Rect::new(box_r.x + 12.0, box_r.y + 8.0 + i as f32 * 20.0, box_r.w - 90.0, 20.0), l, 12.0, Font::Mono, t.ink);
    }
    if ui.button(Rect::new(box_r.right() - 74.0, box_r.y + 8.0, 64.0, 26.0), &tr("Copy"), ButtonKind::Ghost) {
        ui.state.clipboard_out = Some(full);
    }
    y += box_r.h + 12.0;
    let Some(s) = &ctx.server else { return };
    ui.label(Rect::new(r.x, y, r.w, 22.0), &trf("Requests · {}", &[&s.served]), 13.5, Font::Bold, t.ink);
    y += 28.0;
    let log = s.log.lock().map(|l| l.clone()).unwrap_or_default();
    for line in log.iter().rev().take(((r.bottom() - y) / 22.0).max(0.0) as usize) {
        let tps = if line.seconds > 0.0 { line.tokens as f64 / line.seconds } else { 0.0 };
        ui.label(Rect::new(r.x, y, r.w, 22.0), &format!("{}  {}  {}  {} · {:.2}s · {:.1} tok/s", line.when, line.status, line.route, trf("prompt {} · wrote {}", &[&line.prompt_tokens, &line.tokens]), line.seconds, tps), 12.0, Font::Mono, if line.status == 200 { t.ink2 } else { t.critical });
        y += 22.0;
    }
}
