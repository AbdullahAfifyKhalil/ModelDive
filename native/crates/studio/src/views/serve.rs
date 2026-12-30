//! Serve: the local server — the open model behind the OpenAI API, and the whole app behind the
//! capability API and MCP — with its token, the capability list (each one's schema and a
//! "Try it" form), the audit log of calls, and client configuration snippets.

use std::sync::{Arc, Mutex};

use crate::lang::{mark, tr, trf};
use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

use super::{ActionSpec, View};
use crate::catalog::owner::Handle;
use crate::catalog::Capability;
use crate::components::{pill_width, small_pill};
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
    /// Whose call that is (`Handle::on_behalf_of`).
    try_as: Option<Handle>,
    tokens: crate::components::client_tokens::Form,
    advanced: bool,
}

impl Default for Serve {
    fn default() -> Self {
        Serve { port: String::new(), port_shown: 0, tab: 0, filter: String::new(), chosen: "model.current".into(), args: "{}".into(), result: Default::default(), running: Default::default(), show_token: false, token: None, copied: None, try_next: false, try_as: None, tokens: Default::default(), advanced: false }
    }
}

/// Client configuration snippets: (title, text).
pub fn snippets(port: u16, token: &str, exe: &str) -> Vec<(&'static str, String)> {
    vec![
        (
            "Cursor (MCP) — ~/.cursor/mcp.json",
            format!("{{\n  \"mcpServers\": {{\n    \"modeldive\": {{\n      \"command\": \"{exe}\",\n      \"args\": [\"mcp\"]\n    }}\n  }}\n}}"),
        ),
        (
            mark("Claude Code (stdio)"),
            format!("claude mcp add modeldive -- {exe} mcp"),
        ),
        (
            mark("Claude Code (HTTP, this window's session)"),
            format!("claude mcp add --transport http modeldive http://127.0.0.1:{port}/mcp --header \"Authorization: Bearer {token}\""),
        ),
        (
            "Antigravity (MCP) — ~/.gemini/antigravity/mcp_config.json",
            format!("{{\n  \"mcpServers\": {{\n    \"modeldive\": {{\n      \"command\": \"{exe}\",\n      \"args\": [\"mcp\"]\n    }}\n  }}\n}}"),
        ),
        (
            "Codex (MCP CLI)",
            format!("codex mcp add modeldive -- {exe} mcp"),
        ),
        (
            "OpenCode (MCP) — ~/.config/opencode/opencode.json",
            format!("{{\n  \"$schema\": \"https://opencode.ai/config.json\",\n  \"mcp\": {{\n    \"servers\": {{\n      \"modeldive\": {{\n        \"type\": \"local\",\n        \"command\": [\"{exe}\", \"mcp\"],\n        \"enabled\": true\n      }}\n    }}\n  }}\n}}"),
        ),
        (
            mark("Claude Desktop (stdio) — claude_desktop_config.json"),
            format!("{{\n  \"mcpServers\": {{\n    \"modeldive\": {{\n      \"command\": \"{exe}\",\n      \"args\": [\"mcp\"]\n    }}\n  }}\n}}"),
        ),
        (
            mark("Other MCP clients (Streamable HTTP)"),
            format!("{{\n  \"url\": \"http://127.0.0.1:{port}/mcp\",\n  \"headers\": {{ \"Authorization\": \"Bearer {token}\" }}\n}}"),
        ),
        (
            mark("OpenAI clients (Python)"),
            format!("from openai import OpenAI\nclient = OpenAI(base_url=\"http://127.0.0.1:{port}/v1\", api_key=\"{token}\")"),
        ),
        (
            mark("HTTP API (curl)"),
            format!("curl -s -X POST http://127.0.0.1:{port}/v1/call/model.current \\\n  -H \"Authorization: Bearer {token}\" -d '{{}}'"),
        ),
    ]
}

pub(crate) fn cursor_mcp_deeplink(exe: &str) -> String {
    let cfg = format!("{{\"command\":\"{}\",\"args\":[\"mcp\"]}}", exe.replace('\\', "\\\\").replace('"', "\\\""));
    let b64 = crate::catalog::util::base64(cfg.as_bytes());
    format!("cursor://anysphere.cursor-deeplink/mcp/install?name=modeldive&config={b64}")
}

pub(crate) fn open_external_url(url: &str) {
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(url).spawn();
    #[cfg(target_os = "windows")]
    let _ = std::process::Command::new("cmd").args(["/C", "start", "", url]).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = std::process::Command::new("xdg-open").arg(url).spawn();
}

/// Return a clean user-facing executable path for stdio MCP configs.
/// Never leaks local Cargo build paths (`.../target/release/modeldive` or `.../target/debug/...`);
/// uses the installed bundle path when running from `/Applications/ModelDive.app`, or `"modeldive"`.
pub(crate) fn exe() -> String {
    // Inside an AppImage the program's own path is gone when it closes; the image stays.
    #[cfg(target_os = "linux")]
    if let crate::updater::linux::Kind::AppImage(image) = crate::updater::linux::kind() {
        return image.display().to_string();
    }
    let Ok(p) = std::env::current_exe() else {
        return "modeldive".into();
    };
    let s = p.display().to_string();
    let lower = s.to_ascii_lowercase();
    if lower.contains("/target/release/")
        || lower.contains("/target/debug/")
        || lower.contains("\\target\\release\\")
        || lower.contains("\\target\\debug\\")
        || lower.contains("/deps/")
        || lower.contains("\\deps\\")
        || lower.contains("/tmp/")
        || lower.contains("/var/folders/")
    {
        return "modeldive".into();
    }
    s
}

fn draw_serve_icon(ui: &mut Ui, r: Rect, kind: usize, col: Color) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    match kind {
        0 => {
            // Server rack
            ui.canvas.stroke_round_rect(Rect::new(cx - 6.0, cy - 5.5, 12.0, 5.0), 1.5, 1.3, col);
            ui.canvas.stroke_round_rect(Rect::new(cx - 6.0, cy + 1.0, 12.0, 5.0), 1.5, 1.3, col);
            ui.canvas.fill_circle(cx - 3.0, cy - 3.0, 1.1, col);
            ui.canvas.fill_circle(cx - 3.0, cy + 3.5, 1.1, col);
        }
        1 => {
            // Plug / MCP
            ui.canvas.stroke_circle(cx, cy, 5.0, 1.35, col);
            ui.canvas.fill_circle(cx, cy, 2.0, col);
        }
        2 => {
            // Key / Token
            ui.canvas.stroke_circle(cx - 2.5, cy, 3.0, 1.35, col);
            ui.canvas.line(cx + 0.5, cy, cx + 6.0, cy, 1.35, col);
            ui.canvas.line(cx + 4.5, cy, cx + 4.5, cy + 2.5, 1.35, col);
        }
        3 => {
            // Terminal / Code
            ui.canvas.polyline(&[(cx - 4.5, cy - 3.0), (cx - 1.0, cy), (cx - 4.5, cy + 3.0)], 1.4, col);
            ui.canvas.line(cx + 0.5, cy + 3.0, cx + 5.0, cy + 3.0, 1.4, col);
        }
        4 => {
            // Activity / Calls
            ui.canvas.polyline(&[(cx - 6.0, cy + 1.0), (cx - 2.5, cy + 1.0), (cx - 0.5, cy - 4.5), (cx + 1.8, cy + 4.5), (cx + 3.5, cy + 1.0), (cx + 6.0, cy + 1.0)], 1.35, col);
        }
        _ => {
            // Spark / OpenAI
            ui.canvas.stroke_circle(cx, cy, 5.2, 1.3, col);
            ui.canvas.line(cx - 3.0, cy, cx + 3.0, cy, 1.3, col);
            ui.canvas.line(cx, cy - 3.0, cx, cy + 3.0, 1.3, col);
        }
    }
}

/// One POST to the server on this computer: the status and the body.
fn post(port: u16, token: &str, path: &str, body: &str) -> std::io::Result<(u16, String)> {
    use std::io::{Read, Write};
    let mut s = std::net::TcpStream::connect_timeout(&std::net::SocketAddr::from(([127, 0, 0, 1], port)), std::time::Duration::from_secs(5))?;
    s.set_read_timeout(Some(std::time::Duration::from_secs(300)))?;
    write!(s, "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())?;
    let mut all = Vec::new();
    s.read_to_end(&mut all)?;
    let text = String::from_utf8_lossy(&all);
    let (head, body) = text.split_once("\r\n\r\n").ok_or_else(|| std::io::Error::other("the answer was cut off"))?;
    let status = head.split_whitespace().nth(1).and_then(|s| s.parse().ok()).ok_or_else(|| std::io::Error::other("the answer was not HTTP"))?;
    Ok((status, body.to_string()))
}

impl Serve {
    fn token(&mut self, ctx: &Ctx) -> String {
        if self.token.is_none() {
            self.token = Some(ctx.settings.api_token());
        }
        self.token.clone().unwrap_or_default()
    }

    fn run_try(&mut self, ctx: &Ctx) {
        let Some(h) = self.try_as.take().or_else(|| ctx.api.clone()) else { return };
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

    /// A real request to the running server over HTTP, as any other program would send it: a chat
    /// question when a language model answers, else the open model's facts.
    fn quick_test(&mut self, ctx: &Ctx, token: &str) {
        let show = |text: String| {
            if let Ok(mut r) = self.result.lock() {
                *r = Some(text);
            }
        };
        let Some(s) = &ctx.server else {
            return show(tr("The server is off. Turn it on above, then press Quick test."));
        };
        if !s.has_engine && ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::TextGeneration) {
            return show(tr("The server is on, but the model is still loading. Try again in a moment."));
        }
        let (path, body) = if s.has_engine {
            let name = ctx.model.as_ref().map(|m| m.name()).unwrap_or_else(|| "model".into());
            ("/v1/chat/completions", obj! { "model" => name, "messages" => Json::Array(vec![obj! { "role" => "user", "content" => "Hello!" }]), "max_tokens" => 32 })
        } else {
            ("/v1/call/model.current", Json::object())
        };
        let (port, token, result, running) = (s.port, token.to_string(), self.result.clone(), self.running.clone());
        if let Ok(mut r) = running.lock() {
            *r = true;
        }
        std::thread::spawn(move || {
            let started = std::time::Instant::now();
            let out = match post(port, &token, path, &body.to_compact()) {
                Ok((status, answer)) => {
                    let j = Json::parse(&answer).ok();
                    let said = j.as_ref().and_then(|j| j.get("choices")).and_then(Json::as_array).and_then(|c| c.first()).and_then(|c| c.at(&["message", "content"])).and_then(Json::as_str).map(String::from);
                    let head = trf("POST http://127.0.0.1:{}{} answered {} in {} s", &[&port, &path, &status, &format!("{:.2}", started.elapsed().as_secs_f64())]);
                    format!("{head}\n\n{}", said.unwrap_or_else(|| j.map(|j| j.to_pretty()).unwrap_or(answer)))
                }
                Err(e) => trf("No answer from port {}: {}", &[&port, &e]),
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
                self.try_as = ctx.api.clone();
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
        let r = super::header(ui, r, &tr("Serve"), &crate::components::stagecraft::one_sentence(&tr("Other apps and agents can use ModelDive from this computer: the open model through the OpenAI API, and every feature of the app through the HTTP API and MCP (Model Context Protocol). It listens on this computer only; every route needs a client token with the right scopes (Tokens tab), and the window asks you before a client changes anything.")));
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
        let on = ctx.settings.api_enabled;
        self.advanced = ctx.settings.is_advanced();

        // One card: the switch, then the picture of who can reach this computer and how.
        let wide = r.w >= 720.0;
        // On the simple page the picture takes the height the request and its answer leave.
        let ep_h = if !wide { 34.0 } else if self.advanced { 46.0 } else { ((r.h - 60.0 - 28.0 - 24.0 - 210.0) / 3.0).clamp(46.0, 104.0) };
        let pic_h = 3.0 * ep_h + if wide { 16.0 } else { 2.0 };
        let card_h = 60.0 + pic_h + if self.advanced { 40.0 } else { 0.0 } + 12.0;
        let card = Rect::new(r.x, y, r.w, card_h);
        ui.canvas.fill_round_rect(card, 12.0, t.surface);
        ui.canvas.stroke_round_rect(card, 12.0, 1.0, if on { t.good.with_alpha(0.38) } else { t.border });

        // Top control header inside card: power toggle + port input + live status pill.
        let hdr = Rect::new(card.x + 14.0, card.y + 12.0, card.w - 28.0, 32.0);
        let sw = ui.button_width(&tr("Turn off")).max(ui.button_width(&tr("Turn on"))).max(96.0);
        if ui.button(ui.at(hdr, 0.0, sw, hdr.y, 30.0), &if on { tr("Turn off") } else { tr("Turn on") }, if on { ButtonKind::Normal } else { ButtonKind::Primary }) {
            ctx.settings.api_enabled = !on;
        }
        let pl = tr("Port");
        let pw = ui.text_width(&pl, 12.5, Font::Medium) + 10.0;
        ui.label(ui.at(hdr, sw + 14.0, pw, hdr.y, 30.0), &pl, 12.5, Font::Medium, t.ink2);
        if ui.text_field(id("serve-port"), ui.at(hdr, sw + 14.0 + pw, 78.0, hdr.y, 30.0), &mut self.port, "8765") {
            if let Ok(p) = self.port.trim().parse::<u16>() {
                if p >= 1024 {
                    ctx.settings.api_port = p;
                    self.port_shown = p;
                }
            }
        }
        let (status_txt, status_col, status_live) = match (&ctx.server, &ctx.server_error) {
            (Some(s), _) => (trf("Running on 127.0.0.1:{} · {} MCP session(s)", &[&s.port, &s.sessions]), t.good, true),
            (None, Some(e)) if on => (format!("⚠ {e}"), t.critical, false),
            _ => (tr("Server offline · Localhost only"), t.muted, false),
        };
        let sp_w = (ui.text_width(&status_txt, 11.5, Font::Medium) + 26.0).min((hdr.w - (sw + pw + 108.0)).max(80.0));
        let sp_r = ui.at(hdr, hdr.w - sp_w, sp_w, hdr.y + 3.0, 24.0);
        ui.canvas.fill_round_rect(sp_r, 12.0, status_col.with_alpha(if t.dark { 0.18 } else { 0.10 }));
        ui.canvas.stroke_round_rect(sp_r, 12.0, 1.0, status_col.with_alpha(0.30));
        let dot = ui.at(sp_r, 9.0, 7.0, sp_r.y + 8.5, 7.0);
        ui.canvas.fill_circle(dot.x + 3.5, dot.y + 3.5, 3.2, if status_live { status_col } else { status_col.with_alpha(0.55) });
        ui.label(ui.at(sp_r, 20.0, (sp_r.w - 26.0).max(20.0), sp_r.y, sp_r.h), &status_txt, 11.5, Font::Medium, status_col);

        ui.canvas.fill_rect(Rect::new(card.x + 14.0, card.y + 52.0, card.w - 28.0, 1.0), t.border.with_alpha(0.55));

        let ci = Rect::new(card.x + 14.0, card.y + 60.0, card.w - 28.0, card_h - 68.0);
        let mut cy = ci.y;
        let token = self.token(ctx);
        let base = format!("http://127.0.0.1:{port_now}");
        let engine = ctx.server.as_ref().is_some_and(|s| s.has_engine);
        let rows = [
            (5usize, Color::hex(0x10B981), tr("OpenAI API"), format!("{base}/v1"), format!("{} · {}", if engine { tr("ready") } else { tr("needs language model") }, if ctx.settings.api_open_model_routes { tr("no key needed locally") } else { tr("token (run)") })),
            (0usize, Color::hex(0x3B82F6), tr("HTTP API"), format!("{base}/v1/call/<capability>"), tr("REST · Bearer token")),
            (1usize, Color::hex(0x8B5CF6), tr("MCP"), format!("{base}/mcp"), tr("Streamable HTTP · stdio: modeldive mcp")),
        ];
        let show_token = self.show_token && !ctx.hide.tokens;
        let shown = if show_token { token.clone() } else { format!("{}…{}", token.chars().take(6).collect::<String>(), "•".repeat(12)) };
        let app_tok = tr("App token");
        let lw_base = ui.text_width(&app_tok, 12.0, Font::Bold).max(86.0);
        let lw = rows.iter().map(|r| ui.text_width(&r.2, 12.0, Font::Bold)).fold(lw_base, f32::max) + 34.0;
        let val_base = ui.text_width(&shown, 11.5, Font::Mono);
        let cw = ui.button_width(&tr("Copied")).max(ui.button_width(&tr("Copy"))).max(62.0);
        // The hub the three doors lead to: this computer, with the open model.
        let hub_w = if wide { (ci.w * 0.24).clamp(170.0, 290.0) } else { 0.0 };
        let link_w = if wide { (ci.w * 0.12).clamp(60.0, 150.0) } else { 0.0 };
        let doors_w = ci.w - hub_w - link_w;
        let val_w = rows.iter().map(|r| ui.text_width(&r.3, 11.5, Font::Mono)).fold(val_base, f32::max).min((doors_w - lw - cw - 30.0).max(120.0)) + 22.0;
        let hub_h = (3.0 * ep_h - 6.0).min(230.0);
        let hub = ui.at(ci, ci.w - hub_w, hub_w, cy + (3.0 * ep_h - 6.0 - hub_h) / 2.0, hub_h);
        let rtl = ui.state.rtl;
        let now = ui.input.time as f32;
        let mut alive = false;
        for (i, (ik, icol, label, url, note)) in rows.iter().enumerate() {
            let door_h = (ep_h - 6.0).min(60.0);
            let door = ui.at(ci, 0.0, doors_w, cy + (ep_h - 6.0 - door_h) / 2.0, door_h);
            // Only the doors that answer carry traffic: the OpenAI one needs a language model.
            let live = status_live && (i != 0 || engine);
            ui.canvas.fill_round_rect(door, 10.0, if live { icol.with_alpha(if t.dark { 0.12 } else { 0.06 }) } else { t.inset.with_alpha(0.5) });
            ui.canvas.stroke_round_rect(door, 10.0, 1.0, if live { icol.with_alpha(0.5) } else { t.border.with_alpha(0.6) });
            let mid = door.y + door.h / 2.0;
            let icon_box = ui.at(door, 9.0, 22.0, mid - 11.0, 22.0);
            ui.canvas.fill_round_rect(icon_box, 6.0, icol.with_alpha(if t.dark { 0.22 } else { 0.12 }));
            draw_serve_icon(ui, icon_box, *ik, *icol);
            ui.label(ui.at(door, 38.0, lw - 28.0, door.y, door.h), label, 12.0, Font::Bold, t.ink);
            let url_box = ui.at(door, lw + 10.0, val_w - 8.0, mid - 12.0, 24.0);
            ui.canvas.fill_round_rect(url_box, 6.0, t.inset);
            ui.label(Rect::new(url_box.x + 8.0, url_box.y, (url_box.w - 14.0).max(20.0), url_box.h), url, 11.5, Font::Mono, t.ink);
            self.copy_button(ui, ui.at(door, lw + 10.0 + val_w, cw, mid - 12.0, 24.0), &format!("url{i}"), url.clone());
            let note_x = lw + 10.0 + val_w + cw + 12.0;
            if door.w - note_x > 150.0 {
                ui.label(ui.at(door, note_x, door.w - note_x - 8.0, door.y, door.h), note, 11.5, Font::Regular, t.muted);
            } else {
                ui.tooltip(ui.at(door, 0.0, lw, door.y, door.h), note.clone());
            }
            if wide {
                // The way from this door to the hub; what travels along it shows that it is open.
                let (x0, x1) = if rtl { (door.x, hub.right()) } else { (door.right(), hub.x) };
                let (y0, y1) = (mid, hub.y + hub.h * (0.25 + 0.25 * i as f32));
                let way = |u: f32| {
                    let e = u * u * (3.0 - 2.0 * u);
                    (x0 + (x1 - x0) * u, y0 + (y1 - y0) * e)
                };
                let pts: Vec<(f32, f32)> = (0..=20).map(|k| way(k as f32 / 20.0)).collect();
                ui.canvas.polyline(&pts, if live { 3.0 } else { 2.0 }, if live { icol.with_alpha(0.6) } else { t.muted.with_alpha(0.4) });
                if live {
                    for k in 0..2 {
                        let u = (now * 0.45 + k as f32 * 0.5 + i as f32 * 0.21).fract();
                        let (px, py) = way(u);
                        ui.canvas.fill_circle(px, py, 4.5, *icol);
                    }
                    alive = true;
                }
            }
            cy += ep_h;
        }
        if wide {
            let c = if status_live { t.good } else { t.muted };
            ui.canvas.fill_round_rect(hub, 14.0, c.with_alpha(if t.dark { 0.16 } else { 0.08 }));
            ui.canvas.stroke_round_rect(hub, 14.0, if status_live { 2.2 } else { 1.5 }, c.with_alpha(if status_live { 0.8 } else { 0.55 }));
            let big = hub.h >= 150.0;
            let (hc, sz) = (hub.y + hub.h / 2.0, if big { 64.0 } else { 30.0 });
            crate::components::stagecraft::sign(ui, Rect::new(hub.x + hub.w / 2.0 - sz / 2.0, hc - sz / 2.0 - if big { 34.0 } else { 23.0 }, sz, sz), crate::components::stagecraft::Sign::Orbit, if status_live { now } else { 0.6 }, c);
            let name = ctx.model.as_ref().map(|m| m.name()).unwrap_or_else(|| "ModelDive".into());
            ui.label_center(Rect::new(hub.x + 6.0, hc + if big { 10.0 } else { -4.0 }, hub.w - 12.0, 22.0), &name, if big { 16.0 } else { 13.0 }, Font::Bold, t.ink);
            ui.label_center(Rect::new(hub.x + 6.0, hc + if big { 36.0 } else { 18.0 }, hub.w - 12.0, 18.0), &format!("127.0.0.1:{port_now}"), if big { 12.5 } else { 11.5 }, Font::Mono, t.ink2);
            ui.tooltip(hub, tr("Switch to Advanced for client tokens, keyless OpenAI routes, call logs, and full capability schemas."));
        }
        if alive {
            ui.state.animating = true;
        }
        cy += if wide { 10.0 } else { 0.0 };
        if self.advanced {
            let row_r = Rect::new(ci.x, cy, ci.w, 28.0);
            let kcol = Color::hex(0xF59E0B);
            let icon_box = ui.at(row_r, 0.0, 22.0, cy + 3.0, 22.0);
            ui.canvas.fill_round_rect(icon_box, 6.0, kcol.with_alpha(if t.dark { 0.22 } else { 0.12 }));
            draw_serve_icon(ui, icon_box, 2, kcol);
            ui.label(ui.at(row_r, 28.0, lw - 28.0, cy, 28.0), &app_tok, 12.0, Font::Bold, t.ink);
            let tok_box = ui.at(row_r, lw, val_w - 8.0, cy + 2.0, 24.0);
            ui.canvas.fill_round_rect(tok_box, 6.0, t.inset);
            ui.label(Rect::new(tok_box.x + 8.0, tok_box.y, (tok_box.w - 14.0).max(20.0), tok_box.h), &shown, 11.5, Font::Mono, t.ink);
            let mut x = lw + val_w;
            let show = if self.show_token { tr("Hide") } else { tr("Show") };
            let bw = ui.button_width(&show).max(58.0);
            if ui.button(ui.at(row_r, x, bw, cy + 2.0, 24.0), &show, ButtonKind::Normal) {
                self.show_token = !self.show_token;
            }
            x += bw + 6.0;
            self.copy_button(ui, ui.at(row_r, x, cw, cy + 2.0, 24.0), "token", token.clone());
            x += cw + 6.0;
            let nw = ui.button_width(&tr("New token")).max(88.0);
            if x + nw <= row_r.w && ui.button(ui.at(row_r, x, nw, cy + 2.0, 24.0), &tr("New token"), ButtonKind::Ghost) {
                let fresh = ctx.settings.new_api_token();
                self.token = Some(fresh.clone());
                ctx.token_rotated = Some(fresh);
                ctx.notify(modeldive_ui::NoticeKind::Info, tr("A new token was made; restart the server for it to take effect and give clients the new one."));
            }
        }
        y = card.bottom() + 12.0;
        if !self.advanced {
            let body = Rect::new(r.x, y, r.w, (r.bottom() - y).max(60.0));
            self.draw_basic(ui, ctx, body, port_now, &base, &token);
            return;
        }
        // Single-line icon mode switcher strip (`hstrip` — crisp icons, never wraps!).
        let tab_icons = [0usize, 4, 3, 2, 5];
        let tab_labels: Vec<String> = TABS.iter().map(|x| tr(x)).collect();
        let tab_ws: Vec<f32> = tab_labels.iter().map(|l| ui.text_width(l, 12.0, Font::Bold) + 42.0).collect();
        let tab_tot: f32 = tab_ws.iter().sum::<f32>() + (TABS.len() - 1) as f32 * 8.0;
        crate::components::hstrip(ui, id("serve-mode-tabs"), Rect::new(r.x, y, r.w, 34.0), tab_tot, t.page, |ui, sr, sx| {
            let mut ox = 0.0f32;
            for (i, (lbl, &w)) in tab_labels.iter().zip(&tab_ws).enumerate() {
                let tr_r = ui.at(sr, ox - sx, w, sr.y + 1.0, 32.0);
                let active = self.tab == i;
                let hov = ui.hover(tr_r);
                ui.canvas.fill_round_rect(tr_r, 8.0, if active { t.series.with_alpha(if t.dark { 0.22 } else { 0.11 }) } else if hov { t.wash } else { t.surface });
                ui.canvas.stroke_round_rect(tr_r, 8.0, 1.0, if active { t.series.with_alpha(0.55) } else { t.border });
                if hov {
                    ui.set_cursor(Cursor::Hand);
                }
                let col = if active { t.series_strong } else if hov { t.ink } else { t.ink2 };
                draw_serve_icon(ui, ui.at(tr_r, 10.0, 14.0, tr_r.y + 9.0, 14.0), tab_icons[i], col);
                ui.label(ui.at(tr_r, 29.0, (tr_r.w - 36.0).max(20.0), tr_r.y, tr_r.h), lbl, 12.0, if active { Font::Bold } else { Font::Medium }, col);
                if ui.clicked(tr_r) | ui.a11y_control(modeldive_ui::a11y::Role::Tab, tr_r, lbl, active) {
                    self.tab = i;
                }
                ox += w + 8.0;
            }
        });
        modeldive_ui::audit::bind("tab");
        y += 44.0;
        let body = Rect::new(r.x, y, r.w, (r.bottom() - y).max(40.0));
        match self.tab {
            0 => self.capabilities(ui, ctx, body),
            1 => calls(ui, ctx, body),
            2 => self.clients(ui, body, port_now, &token, show_token),
            3 => {
                crate::components::client_tokens::manage(ui, ctx, body, &mut self.tokens, "serve");
            }
            _ => openai(ui, ctx, body, &base, &token, show_token),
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
        if bx + tw > r.w {
            bx = 0.0;
            y += 36.0;
        }
        if ui.button_enabled(ui.at(r, bx, tw, y, 28.0), &test_lbl, ButtonKind::Primary, !running) {
            self.quick_test(ctx, token);
        }
        y += 38.0;

        // The request and what comes back, side by side where there is room; one under the
        // other in a narrow window.
        let room = Rect::new(r.x, y, r.w, (r.bottom() - y).max(60.0));
        let beside = room.w >= 760.0;
        let lines = curl_preview.lines().count() as f32;
        let (ask_box, answer) = if beside {
            let h = room.h.min(360.0);
            let aw = (room.w * 0.46).min(640.0);
            (ui.at(room, 0.0, aw, room.y, h), ui.at(room, aw + 44.0, room.w - aw - 44.0, room.y, h))
        } else {
            let h = (lines * 18.0 + 16.0).min((room.h - 60.0).max(50.0));
            (Rect::new(room.x, room.y, room.w, h), Rect::new(room.x, room.y + h + 10.0, room.w, (room.h - h - 10.0).max(48.0)))
        };
        let rtl = ui.state.rtl;
        crate::components::stagecraft::ground(ui, ask_box);
        ui.state.rtl = false;
        for (k, l) in curl_preview.lines().enumerate() {
            if ask_box.y + 10.0 + (k as f32 + 1.0) * 18.0 <= ask_box.bottom() {
                ui.label(Rect::new(ask_box.x + 14.0, ask_box.y + 10.0 + k as f32 * 18.0, ask_box.w - 28.0, 18.0), l, 11.5, Font::Mono, t.ink);
            }
        }
        ui.state.rtl = rtl;
        if beside {
            // The request goes over and the answer comes back: dots travel while one is on its way.
            let (x0, x1) = if rtl { (ask_box.x - 6.0, answer.right() + 6.0) } else { (ask_box.right() + 6.0, answer.x - 6.0) };
            let my = ask_box.y + ask_box.h.min(120.0) / 2.0;
            let col = if running { t.series } else { t.border };
            ui.canvas.line(x0, my, x1, my, 1.6, col);
            let dir = if x1 > x0 { 1.0 } else { -1.0 };
            ui.canvas.fill_triangle([(x1, my), (x1 - 7.0 * dir, my - 5.0), (x1 - 7.0 * dir, my + 5.0)], col);
            if running {
                let u = (ui.input.time as f32 * 1.2).fract();
                ui.canvas.fill_circle(x0 + (x1 - x0) * u, my, 3.5, t.series);
            }
        }
        crate::components::stagecraft::ground(ui, answer);
        if running {
            ui.spinner(if rtl { answer.right() - 20.0 } else { answer.x + 20.0 }, answer.y + 20.0, 8.0);
            ui.state.animating = true;
        }
        let out = self.result.lock().ok().and_then(|res| res.clone()).filter(|_| !ctx.hide.tokens);
        match out {
            Some(text) => {
                let inner = answer.inset(12.0);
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
            }
            None if !running => {
                // Nothing came back yet: one sentence where the answer will stand.
                let say = if ctx.server.is_some() { tr("Press Quick test: it sends a real request to the running server and shows what comes back.") } else { tr("The server is off. Turn it on above, then press Quick test.") };
                let h = ui.paragraph_height(answer.w - 40.0, &say, 13.0, Font::Regular);
                ui.paragraph(Rect::new(answer.x + 20.0, answer.y + ((answer.h - h) / 2.0).max(10.0), answer.w - 40.0, h + 6.0), &say, 13.0, Font::Regular, t.muted);
            }
            None => {}
        }
        if !beside || r.w < 720.0 {
            // No hub to carry it in a narrow window.
            ui.tooltip(ask_box, tr("Switch to Advanced for client tokens, keyless OpenAI routes, call logs, and full capability schemas."));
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
        let out = self.result.lock().ok().and_then(|r| r.clone()).filter(|_| !ctx.hide.tokens);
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

    fn clients(&mut self, ui: &mut Ui, r: Rect, port: u16, token: &str, show_token: bool) {
        let t = ui.theme.clone();
        let cw = ui.button_width(&tr("Copied")).max(ui.button_width(&tr("Copy"))).max(66.0);
        let exe = exe();
        let shown_token = if show_token { token.to_string() } else { "<token>".to_string() };
        let list = snippets(port, &shown_token, &exe);
        let badges: [(&str, Color, usize); 10] = [
            ("CURSOR", Color::hex(0x0EA5E9), 1),
            ("CLAUDE CODE", Color::hex(0xD97706), 3),
            ("CLAUDE HTTP", Color::hex(0x3B82F6), 1),
            ("ANTIGRAVITY", Color::hex(0x6366F1), 1),
            ("CODEX", Color::hex(0x10B981), 3),
            ("OPENCODE", Color::hex(0x14B8A6), 1),
            ("STDIO", Color::hex(0xD97706), 3),
            ("MCP HTTP", Color::hex(0x8B5CF6), 1),
            ("OPENAI SDK", Color::hex(0x10B981), 5),
            ("REST", Color::hex(0x06B6D4), 0),
        ];
        ui.scroll(id("serve-clients-scroll"), r, |ui, a| {
            let col_w = (a.w - 10.0).clamp(240.0, 920.0);
            let mut y = a.y;
            // Quick-launch banner for 1-click MCP setup (Cursor deeplink + copy guidance).
            let note_r = Rect::new(a.x, y, col_w, 44.0);
            ui.canvas.fill_round_rect(note_r, 8.0, t.series.with_alpha(if t.dark { 0.13 } else { 0.07 }));
            ui.canvas.stroke_round_rect(note_r, 8.0, 1.0, t.series.with_alpha(0.26));
            let cur_lbl = &tr("Install in Cursor");
            let cur_w = ui.button_width(cur_lbl).max(122.0);
            let cur_r = ui.at(note_r, note_r.w - cur_w - 10.0, cur_w, note_r.y + 8.0, 28.0);
            if ui.button(cur_r, cur_lbl, ButtonKind::Primary) {
                open_external_url(&cursor_mcp_deeplink(&exe));
            }
            ui.label(
                Rect::new(note_r.x + 12.0, note_r.y + 12.0, (note_r.w - cur_w - 32.0).max(60.0), 20.0),
                &tr("Stdio spawns a headless helper; HTTP connects directly to this open window. Copy injects your active token automatically."),
                11.5,
                Font::Regular,
                t.ink2,
            );
            y += 54.0;

            for (i, (title, text)) in list.iter().enumerate() {
                let full = text.replace("<token>", token);
                let lines = text.lines().count() as f32;
                let code_h = lines * 18.0 + 16.0;
                let card_h = 42.0 + code_h + 12.0;
                let card = Rect::new(a.x, y, col_w, card_h);
                ui.canvas.fill_round_rect(card, 10.0, t.surface);
                ui.canvas.stroke_round_rect(card, 10.0, 1.0, t.border);

                let (btxt, bcol, ik) = badges[i % badges.len()];
                let hdr = Rect::new(card.x + 12.0, card.y + 9.0, card.w - 24.0, 24.0);
                let ic = ui.at(hdr, 0.0, 22.0, hdr.y + 1.0, 22.0);
                ui.canvas.fill_round_rect(ic, 6.0, bcol.with_alpha(if t.dark { 0.22 } else { 0.12 }));
                draw_serve_icon(ui, ic, ik, bcol);

                let bw = ui.text_width(btxt, 9.5, Font::Bold) + 14.0;
                let copy_r = ui.at(hdr, hdr.w - cw, cw, hdr.y, 24.0);
                let pill_r = ui.at(hdr, hdr.w - cw - bw - 8.0, bw, hdr.y + 2.0, 20.0);
                ui.canvas.fill_round_rect(pill_r, 10.0, bcol.with_alpha(if t.dark { 0.20 } else { 0.11 }));
                ui.canvas.stroke_round_rect(pill_r, 10.0, 1.0, bcol.with_alpha(0.30));
                ui.label_center(pill_r, btxt, 9.5, Font::Bold, bcol);

                let title_text = if title.starts_with("Cursor (") || title.starts_with("Antigravity (") || title.starts_with("Codex (") || title.starts_with("OpenCode (") {
                    (*title).to_string()
                } else {
                    crate::lang::tr_dyn(title)
                };
                ui.label(ui.at(hdr, 28.0, (hdr.w - cw - bw - 42.0).max(40.0), hdr.y + 1.0, 22.0), &title_text, 12.5, Font::Bold, t.ink);
                self.copy_button(ui, copy_r, &format!("snippet{i}"), full);

                let code_r = Rect::new(card.x + 12.0, card.y + 40.0, card.w - 24.0, code_h);
                ui.canvas.fill_round_rect(code_r, 7.0, t.inset);
                ui.canvas.stroke_round_rect(code_r, 7.0, 1.0, t.border.with_alpha(0.65));
                let rtl = ui.state.rtl;
                ui.state.rtl = false;
                for (k, l) in text.lines().enumerate() {
                    ui.label(Rect::new(code_r.x + 10.0, code_r.y + 8.0 + k as f32 * 18.0, (code_r.w - 20.0).max(40.0), 18.0), l, 11.5, Font::Mono, t.ink);
                }
                ui.state.rtl = rtl;
                y += card_h + 10.0;
            }
            y - a.y + 8.0
        });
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

#[cfg(test)]
mod tests {
    #[test]
    fn the_quick_test_talks_to_the_server_over_http() {
        let owner = crate::catalog::owner::Owner::new();
        let server = crate::server::Server::start(owner.handle.clone(), "test-token".into(), 0, Default::default()).unwrap();
        // No engine: the model route answers, and says so.
        let (status, body) = super::post(server.port, "test-token", "/v1/chat/completions", "{}").unwrap();
        assert!(status == 503 && body.contains("unavailable"), "{status} {body}");
        assert_eq!(super::post(server.port, "wrong", "/v1/chat/completions", "{}").unwrap().0, 401);
        let port = server.port;
        drop(server);
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert!(super::post(port, "test-token", "/health", "").is_err());
    }
}
