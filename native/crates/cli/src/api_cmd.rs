//! The capability catalog from the command line: `call`, `capabilities`, `mcp`, `serve`, `token`, `xr`.

use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use modeldive_core::{obj, Error, Json, Result};
use modeldive_studio::catalog::headless;

static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

fn install_signal_handlers() {
    STOP_REQUESTED.store(false, Ordering::SeqCst);
    #[cfg(unix)]
    {
        extern "C" fn on_signal(_sig: i32) {
            STOP_REQUESTED.store(true, Ordering::SeqCst);
        }
        extern "C" {
            fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
        }
        const SIGINT: i32 = 2;
        const SIGTERM: i32 = 15;
        // SAFETY: async-signal-safe atomic store inside signal handler.
        unsafe {
            signal(SIGINT, on_signal);
            signal(SIGTERM, on_signal);
        }
    }
    #[cfg(windows)]
    {
        extern "system" fn on_ctrl(_ctrl_type: u32) -> i32 {
            STOP_REQUESTED.store(true, Ordering::SeqCst);
            1
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn SetConsoleCtrlHandler(handler: extern "system" fn(u32) -> i32, add: i32) -> i32;
        }
        // SAFETY: async-safe atomic store inside Windows console control handler.
        unsafe {
            let _ = SetConsoleCtrlHandler(on_ctrl, 1);
        }
    }
}

pub(crate) const CALL_USAGE: &str = "\
Usage: modeldive call CAPABILITY [--json '{...}'|-|@FILE] [--model PATH] [--out FILE.png] [--events]

Call one catalog capability (e.g. model.current, view.attention.select).
  --json VALUE   JSON arguments inline, '-' to read stdin, or '@FILE' to read a JSON file
  --model PATH   Open a model before running the capability
  --out FILE     Write PNG image output (e.g. snapshot.view) to FILE
  --events       Stream progress events to stderr as compact JSON
  -h, --help     Show this help
";

pub(crate) const CAPS_USAGE: &str = "\
Usage: modeldive capabilities [--json] [--markdown] [--model PATH]

List every capability of the app (API, MCP tools, assistant).
  --json         Emit structured JSON metadata
  --markdown     Emit plain Markdown reference
  --model PATH   Include capabilities for the given model
  -h, --help     Show this help
";

pub(crate) const MCP_USAGE: &str = "\
Usage: modeldive mcp [--model PATH] [--allow SCOPES]

Run an MCP server on stdin/stdout (for Claude Desktop/Code and other clients).
  --model PATH    Open a model on startup
  --allow SCOPES  Comma-separated scope ceiling (read,modify,run,files,network,admin)
  -h, --help      Show this help
";

pub(crate) const SERVE_USAGE: &str = "\
Usage: modeldive serve [MODEL] [PORT] [--show-token] [--allow SCOPES] [--open-model-routes]

Serve OpenAI-compatible routes (/v1), the HTTP API (/v1/call) and MCP (/mcp) on 127.0.0.1.
  --show-token         Print the app's bearer token on startup
  --allow SCOPES       Cap scopes any token may exercise (read,modify,run,files,network,admin)
  --open-model-routes  Allow OpenAI /v1/chat/completions & /v1/models without a bearer token
  -h, --help           Show this help
";

pub(crate) const TOKEN_USAGE: &str = "\
Usage:
  modeldive token [--new] [--json]
  modeldive token list
  modeldive token create NAME [--scopes read,run] [--expires DAYS] [--rate N]
  modeldive token rename ID NAME
  modeldive token scopes ID LIST
  modeldive token revoke ID
  modeldive token forget ID
";

pub(crate) const XR_USAGE: &str = "\
Usage: modeldive xr [MODEL] [--port N] [--local-port N] [--no-network] [--http]

Start headless WebXR headset mode (page, pairing QR code, live 3-D scene).
  --port N        LAN HTTPS/HTTP port (default 47800)
  --local-port N  Loopback HTTP port for this computer / USB (default 47801)
  --no-network    Listen on 127.0.0.1 only (no LAN listener)
  --http          Disable HTTPS on the LAN listener
  -h, --help      Show this help
";

/// True if `s` looks like a CLI flag (not `-` alone, not a negative number).
fn looks_like_flag(s: &str) -> bool {
    if s.starts_with("--") {
        return true;
    }
    let mut chars = s.chars();
    matches!((chars.next(), chars.next()), (Some('-'), Some(c)) if c.is_ascii_alphabetic() || c == '?')
}

/// Validate flags in `args[start..]`.
/// Returns `Ok(true)` if `-h`/`--help` was passed, `Ok(false)` if all flags are valid,
/// or `Err` on unknown flags or missing flag values.
fn check_flags(args: &[String], start: usize, value_flags: &[&str], bool_flags: &[&str]) -> Result<bool> {
    let mut i = start;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-h" || a == "--help" {
            return Ok(true);
        }
        if value_flags.contains(&a) {
            let next = args.get(i + 1).map(String::as_str);
            // Allow "-" (stdin) for `--json -`, but reject missing value or another `--flag`.
            let missing = match next {
                None => true,
                Some(v) if v.starts_with("--") => true,
                Some("-h") => true,
                _ => false,
            };
            if missing {
                return Err(Error::new(format!("{a} requires a value")));
            }
            i += 2;
            continue;
        }
        if bool_flags.contains(&a) {
            i += 1;
            continue;
        }
        if looks_like_flag(a) {
            return Err(Error::new(format!("unknown flag: {a}")));
        }
        i += 1;
    }
    Ok(false)
}

fn flag<'a>(args: &'a [String], name: &str) -> Result<Option<&'a str>> {
    let Some(i) = args.iter().position(|a| a == name) else {
        return Ok(None);
    };
    let val = args
        .get(i + 1)
        .filter(|v| !v.starts_with("--") && v.as_str() != "-h")
        .map(String::as_str)
        .ok_or_else(|| Error::new(format!("{name} requires a value")))?;
    Ok(Some(val))
}

fn has(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn parse_port(s: &str) -> Result<u16> {
    s.parse::<u16>()
        .ok()
        .filter(|&p| p >= 1)
        .ok_or_else(|| Error::new(format!("invalid port \"{s}\" (expected 1..=65535)")))
}

/// Collect positional arguments from `args[start..]`, skipping known flags and their values.
fn positionals<'a>(args: &'a [String], start: usize, value_flags: &[&str], bool_flags: &[&str]) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut i = start;
    while i < args.len() {
        let a = args[i].as_str();
        if value_flags.contains(&a) {
            i += 2;
        } else if bool_flags.contains(&a) {
            i += 1;
        } else {
            out.push(a);
            i += 1;
        }
    }
    out
}

/// A headless app with `model` opened through the catalog (`model.open`).
fn start(model: Option<&str>, load_engine: bool) -> Result<headless::Headless> {
    let h = headless::spawn(None, load_engine).map_err(Error::new)?;
    if let Some(m) = model {
        h.handle.call_wait("model.open", obj! { "path" => m }, "cli", Duration::from_secs(3600), &mut |_, _| true).map_err(|e| Error::new(format!("{}: {}", e.code, e.message)))?;
    }
    Ok(h)
}

/// Parse `--json` input: inline JSON, `-` (stdin), or `@PATH` (file).
fn parse_json_arg(raw: &str) -> Result<Json> {
    if raw == "-" {
        let mut buf = String::new();
        std::io::stdin().read_to_string(&mut buf)?;
        return Json::parse(&buf);
    }
    if let Some(path) = raw.strip_prefix('@') {
        if path.is_empty() {
            return Err(Error::new("usage: --json @FILE requires a file path"));
        }
        let text = std::fs::read_to_string(path)?;
        return Json::parse(&text);
    }
    Json::parse(raw)
}

/// `modeldive call CAPABILITY [--json '{…}'|-|@FILE] [--model PATH] [--out FILE.png] [--events]`
pub fn call(args: &[String]) -> Result<crate::CliOut> {
    const VALS: &[&str] = &["--json", "--model", "--out"];
    const BOOLS: &[&str] = &["--events"];
    if check_flags(args, 1, VALS, BOOLS)? {
        return Ok(crate::CliOut::Raw(CALL_USAGE.into()));
    }
    let pos = positionals(args, 1, VALS, BOOLS);
    let [name] = pos.as_slice() else {
        return Err(Error::new("usage: modeldive call CAPABILITY [--json '{...}'|-|@FILE] [--model PATH] [--out FILE.png] [--events]"));
    };
    let json = match flag(args, "--json")? {
        Some(t) => parse_json_arg(t)?,
        None => Json::object(),
    };
    let model = flag(args, "--model")?;
    let out_file = flag(args, "--out")?;
    let h = start(model, false)?;
    let events = has(args, "--events");
    let v = h
        .handle
        .call_wait(name, json, "cli", Duration::from_secs(7200), &mut |_, ev| {
            if events {
                eprintln!("{}", ev.to_compact());
            }
            true
        })
        .map_err(|e| Error::new(format!("{}: {}", e.code, e.message)))?;
    let mut out = v.json.clone();
    if let Some(png) = &v.png {
        match out_file {
            Some(f) => {
                std::fs::write(f, png)?;
                out.insert("written", f);
            }
            None => out.insert("image_bytes", png.len()),
        }
    }
    Ok(crate::CliOut::Json(out))
}

/// `modeldive capabilities [--json] [--markdown] [--model PATH]`
pub fn capabilities(args: &[String]) -> Result<crate::CliOut> {
    const VALS: &[&str] = &["--model"];
    const BOOLS: &[&str] = &["--json", "--markdown"];
    if check_flags(args, 1, VALS, BOOLS)? {
        return Ok(crate::CliOut::Raw(CAPS_USAGE.into()));
    }
    let pos = positionals(args, 1, VALS, BOOLS);
    if !pos.is_empty() {
        return Err(Error::new("usage: modeldive capabilities [--json] [--markdown] [--model PATH]"));
    }
    let (caps, kind) = match flag(args, "--model")? {
        Some(m) => {
            let h = start(Some(m), false)?;
            let meta = h.handle.meta();
            (meta.caps, meta.kind)
        }
        None => (modeldive_studio::Studio::new(None).capabilities(), None),
    };
    if has(args, "--markdown") {
        // Plain Markdown on stdout (not a JSON string), for docs/api.md.
        return Ok(crate::CliOut::Raw(modeldive_studio::catalog::docs::markdown(&caps)));
    }
    if has(args, "--json") {
        return Ok(crate::CliOut::Json(obj! { "version" => modeldive_studio::catalog::VERSION, "count" => caps.len(), "capabilities" => Json::Array(caps.iter().map(|c| c.to_json(kind)).collect()) }));
    }
    // Clean human-readable plain text table.
    let mut text = String::new();
    for c in &caps {
        text.push_str(&format!("{:<34} {}{}\n", c.name, if c.long { "[long] " } else { "" }, c.title));
    }
    Ok(crate::CliOut::Raw(text))
}

/// `modeldive mcp [--model PATH] [--allow SCOPES]`: an MCP server on stdin/stdout.
pub fn mcp(args: &[String]) -> Result<crate::CliOut> {
    const VALS: &[&str] = &["--model", "--allow"];
    const BOOLS: &[&str] = &[];
    if check_flags(args, 1, VALS, BOOLS)? {
        return Ok(crate::CliOut::Raw(MCP_USAGE.into()));
    }
    let pos = positionals(args, 1, VALS, BOOLS);
    if !pos.is_empty() {
        return Err(Error::new("usage: modeldive mcp [--model PATH] [--allow SCOPES]"));
    }
    let model = flag(args, "--model")?;
    let scopes = match flag(args, "--allow")? {
        Some(list) => Some(modeldive_studio::catalog::scopes::parse_list(list).map_err(|e| Error::new(format!("usage: --allow: {e}")))?),
        None => None,
    };
    let h = start(model, false)?;
    eprintln!("ModelDive MCP server (protocols {}) on stdio", modeldive_studio::mcp::SUPPORTED.join(", "));
    let mcp = modeldive_studio::mcp::Mcp::new(h.handle.clone());
    // stdio is the local user's own process: no token; `--allow` narrows what it may do.
    if let Some(sc) = scopes {
        mcp.set_local_scopes(sc);
    }
    let stdin = std::io::stdin();
    modeldive_studio::mcp::stdio::serve(mcp, stdin.lock(), std::io::stdout());
    Ok(crate::CliOut::Silent)
}

/// `modeldive serve [MODEL] [PORT] [--show-token] [--allow SCOPES] [--open-model-routes]`:
/// OpenAI routes, the HTTP API and MCP. Headless: no confirmation prompts; scopes decide, and
/// `--allow` caps what any token may do here.
pub fn serve(args: &[String]) -> Result<crate::CliOut> {
    const VALS: &[&str] = &["--allow"];
    const BOOLS: &[&str] = &["--show-token", "--open-model-routes"];
    if check_flags(args, 1, VALS, BOOLS)? {
        return Ok(crate::CliOut::Raw(SERVE_USAGE.into()));
    }
    let ceiling = match flag(args, "--allow")? {
        Some(l) => Some(modeldive_studio::catalog::scopes::parse_list(l).map_err(|e| Error::new(format!("usage: --allow: {e}")))?),
        None => None,
    };
    let rest = positionals(args, 1, VALS, BOOLS);
    let (model, port) = match rest.as_slice() {
        [] => (None, 8765u16),
        [one] if one.bytes().all(|b| b.is_ascii_digit()) && !std::path::Path::new(one).exists() => (None, parse_port(one)?),
        [one] => (Some(*one), 8765u16),
        [m, p] => (Some(*m), parse_port(p)?),
        _ => return Err(Error::new("usage: modeldive serve [MODEL] [PORT] [--show-token] [--allow SCOPES] [--open-model-routes]")),
    };
    let settings = modeldive_studio::settings::Settings::load();
    let token = settings.api_token();
    let h = start(model, true)?;
    let open = has(args, "--open-model-routes");
    let access = modeldive_studio::server::Access { clients: std::sync::Arc::new(modeldive_studio::catalog::clients::Clients::load(&token)), confirm: None, open_model_routes: open, ceiling: ceiling.clone() };
    let server = modeldive_studio::server::Server::start_slots(h.handle.clone(), access, port, h.engine.clone(), h.vlm.clone()).map_err(Error::new)?;
    eprintln!("ModelDive is serving on {}:", server.base());
    eprintln!("  OpenAI API   {}/v1 ({})", server.base(), if open { "no key needed from this computer" } else { "client token with scope run" });
    if let Some(c) = &ceiling {
        eprintln!("  Allowed      at most: {}", modeldive_studio::catalog::scopes::list_string(c));
    }
    eprintln!("  HTTP API     {}/v1/capabilities, POST {}/v1/call/<capability>", server.base(), server.base());
    eprintln!("  MCP          {}/mcp (Streamable HTTP, protocols {})", server.base(), modeldive_studio::mcp::SUPPORTED.join(", "));
    if has(args, "--show-token") {
        eprintln!("  Token        {token}");
    } else {
        eprintln!("  Tokens       `modeldive token create NAME --scopes read,run` (Authorization: Bearer <token>); `modeldive token` is the app's own");
    }
    eprintln!("Ctrl-C to stop.");
    install_signal_handlers();
    while !STOP_REQUESTED.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(100));
    }
    eprintln!("\nStopping server…");
    server.stop();
    drop(server);
    drop(h);
    Ok(crate::CliOut::Silent)
}

/// `modeldive token [--new] [--json]`: the app's own bearer token (every scope).
/// `token list` · `token create NAME [--scopes read,run] [--expires DAYS] [--rate N]` ·
/// `token rename ID NAME` · `token scopes ID LIST` · `token revoke ID` · `token forget ID`: client tokens.
pub fn token(args: &[String]) -> Result<crate::CliOut> {
    use modeldive_studio::catalog::{clients::Clients, scopes};
    if args[1..].iter().any(|a| a == "-h" || a == "--help") {
        return Ok(crate::CliOut::Raw(TOKEN_USAGE.into()));
    }
    let s = modeldive_studio::settings::Settings::load();
    if args[1..].iter().all(|a| matches!(a.as_str(), "--new" | "--json")) {
        let tok = if has(args, "--new") { s.new_api_token() } else { s.api_token() };
        return Ok(if has(args, "--json") {
            crate::CliOut::Json(Json::from(tok))
        } else {
            crate::CliOut::Raw(format!("{tok}\n"))
        });
    }
    let sub = args.get(1).map(String::as_str);
    if let Some(a) = sub.filter(|a| looks_like_flag(a)) {
        return Err(Error::new(format!("unknown flag: {a}")));
    }
    let cs = || Clients::load(&s.api_token());
    let json = match sub {
        Some("list") => {
            check_flags(args, 2, &[], &[])?;
            if !positionals(args, 2, &[], &[]).is_empty() {
                return Err(Error::new("usage: modeldive token list"));
            }
            Json::Array(cs().list().iter().map(|c| c.to_json()).collect())
        }
        Some("create") => {
            const VALS: &[&str] = &["--scopes", "--expires", "--rate"];
            check_flags(args, 2, VALS, &[])?;
            let pos = positionals(args, 2, VALS, &[]);
            let [name] = pos.as_slice() else {
                return Err(Error::new("usage: modeldive token create NAME [--scopes read,run] [--expires DAYS] [--rate N]"));
            };
            let sc = scopes::parse_list(flag(args, "--scopes")?.unwrap_or("read,run")).map_err(|e| Error::new(format!("usage: --scopes: {e}")))?;
            let days = flag(args, "--expires")?.map(|d| d.parse::<f64>().map_err(|_| Error::new("--expires takes a number of days"))).transpose()?;
            let rate = flag(args, "--rate")?.map(|d| d.parse::<u32>().map_err(|_| Error::new("--rate takes calls per minute"))).transpose()?;
            let (c, token) = cs().create(name, sc, days, rate).map_err(Error::new)?;
            obj! { "client" => c.to_json(), "token" => token, "note" => "shown once: only its hash is kept" }
        }
        Some("rename") => {
            check_flags(args, 2, &[], &[])?;
            let pos = positionals(args, 2, &[], &[]);
            let [id, name] = pos.as_slice() else {
                return Err(Error::new("usage: modeldive token rename ID NAME"));
            };
            cs().rename(id, name).map(|c| c.to_json()).map_err(Error::new)?
        }
        Some("scopes") => {
            check_flags(args, 2, &[], &[])?;
            let pos = positionals(args, 2, &[], &[]);
            let [id, list] = pos.as_slice() else {
                return Err(Error::new("usage: modeldive token scopes ID LIST"));
            };
            cs().set_scopes(id, scopes::parse_list(list).map_err(|e| Error::new(format!("usage: {e}")))?).map(|c| c.to_json()).map_err(Error::new)?
        }
        Some("revoke") => {
            check_flags(args, 2, &[], &[])?;
            let pos = positionals(args, 2, &[], &[]);
            let [id] = pos.as_slice() else {
                return Err(Error::new("usage: modeldive token revoke ID"));
            };
            cs().revoke(id).map(|c| c.to_json()).map_err(Error::new)?
        }
        Some("forget") => {
            check_flags(args, 2, &[], &[])?;
            let pos = positionals(args, 2, &[], &[]);
            let [id] = pos.as_slice() else {
                return Err(Error::new("usage: modeldive token forget ID"));
            };
            cs().forget(id).map_err(Error::new)?;
            obj! { "forgotten" => *id }
        }
        Some(other) => return Err(Error::new(format!("unknown: token {other} (list, create, rename, scopes, revoke, forget, --new)"))),
        None => unreachable!(),
    };
    Ok(crate::CliOut::Json(json))
}

/// `modeldive xr [MODEL] [--port N] [--local-port N] [--no-network] [--http]`: headset mode
/// without the window — the WebXR page, pairing (QR code in the terminal) and the live scene.
pub fn xr(args: &[String]) -> Result<crate::CliOut> {
    const VALS: &[&str] = &["--port", "--local-port"];
    const BOOLS: &[&str] = &["--no-network", "--http"];
    if check_flags(args, 1, VALS, BOOLS)? {
        return Ok(crate::CliOut::Raw(XR_USAGE.into()));
    }
    let port = flag(args, "--port")?.map(parse_port).transpose()?;
    let local_port = flag(args, "--local-port")?.map(parse_port).transpose()?;
    let pos = positionals(args, 1, VALS, BOOLS);
    let model = match pos.as_slice() {
        [] => None,
        [m] => Some(*m),
        _ => return Err(Error::new("usage: modeldive xr [MODEL] [--port N] [--local-port N] [--no-network] [--http]")),
    };
    std::env::set_var("MODELDIVE_XR", "1");
    if let Some(p) = port {
        std::env::set_var("MODELDIVE_XR_PORT", p.to_string());
    }
    if let Some(p) = local_port {
        std::env::set_var("MODELDIVE_XR_LOCAL_PORT", p.to_string());
    }
    if has(args, "--no-network") {
        std::env::set_var("MODELDIVE_XR_LAN", "0");
    }
    if has(args, "--http") {
        std::env::set_var("MODELDIVE_XR_HTTPS", "0");
    }
    let h = start(model, false)?;
    install_signal_handlers();
    let mut shown = String::new();
    while !STOP_REQUESTED.load(Ordering::SeqCst) {
        let r = h.handle.call_wait("view.headset.status", Json::object(), "cli", Duration::from_secs(60), &mut |_, _| true).map_err(|e| Error::new(e.message))?;
        if let Some(e) = r.json.at(&["data", "error"]).and_then(Json::as_str) {
            return Err(Error::new(e.to_string()));
        }
        if let Some(run) = r.json.at(&["data", "running"]) {
            let code = run.get("pair_code").and_then(Json::as_str).unwrap_or("").to_string();
            if code != shown {
                shown = code.clone();
                let urls: Vec<String> = run.get("urls").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|u| Some(format!("  {:<12} {}", u.get("link")?.as_str()?, u.get("url")?.as_str()?))).collect();
                eprintln!("\nModelDive headset mode:");
                for u in &urls {
                    eprintln!("{u}");
                }
                eprintln!("  {:<12} {} (USB: set MODELDIVE_ADB=1 for adb reverse, or this computer's browser)", "localhost", run.get("local_url").and_then(Json::as_str).unwrap_or(""));
                if let Some(first) = run.get("urls").and_then(Json::as_array).and_then(|a| a.first()).and_then(|u| u.get("url")).and_then(Json::as_str) {
                    // The pairing link itself is not in the status (it carries a secret); the code is.
                    if let Some(q) = modeldive_studio::xr::qr::Qr::encode(first.as_bytes()) {
                        eprintln!("\n{}", terminal_qr(&q));
                    }
                }
                eprintln!("  Pairing code {code} (open the link in the headset's browser and type it). Ctrl-C to stop.");
                for n in run.get("notes").and_then(Json::as_array).unwrap_or(&[]) {
                    eprintln!("  note: {}", n.as_str().unwrap_or(""));
                }
            }
        }
        for _ in 0..20 {
            if STOP_REQUESTED.load(Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    eprintln!("\nStopping headset mode…");
    drop(h);
    Ok(crate::CliOut::Silent)
}

/// A QR code with half-block characters (two rows per line), dark on light.
fn terminal_qr(q: &modeldive_studio::xr::qr::Qr) -> String {
    let n = q.size as i32;
    let dark = |x: i32, y: i32| x >= 0 && y >= 0 && x < n && y < n && q.dark(x as usize, y as usize);
    let mut s = String::new();
    let mut y = -2;
    while y < n + 2 {
        s.push_str("  ");
        for x in -2..n + 2 {
            s.push(match (dark(x, y), dark(x, y + 1)) {
                (false, false) => '█',
                (true, false) => '▄',
                (false, true) => '▀',
                (true, true) => ' ',
            });
        }
        s.push('\n');
        y += 2;
    }
    s
}
