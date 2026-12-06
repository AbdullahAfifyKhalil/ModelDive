//! The capability catalog from the command line: `call`, `capabilities`, `mcp`, `serve`, `token`.

use std::time::Duration;

use modeldive_core::{obj, Error, Json, Result};
use modeldive_studio::catalog::headless;

fn flag<'a>(args: &'a [String], name: &str) -> Result<Option<&'a str>> {
    let Some(i) = args.iter().position(|a| a == name) else {
        return Ok(None);
    };
    let val = args
        .get(i + 1)
        .filter(|v| !v.starts_with("--"))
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

/// A headless app with `model` opened through the catalog (`model.open`).
fn start(model: Option<&str>, load_engine: bool) -> Result<headless::Headless> {
    let h = headless::spawn(None, load_engine).map_err(Error::new)?;
    if let Some(m) = model {
        h.handle.call_wait("model.open", obj! { "path" => m }, "cli", Duration::from_secs(3600), &mut |_, _| true).map_err(|e| Error::new(format!("{}: {}", e.code, e.message)))?;
    }
    Ok(h)
}

/// `modeldive call CAPABILITY [--json '{…}'] [--model PATH] [--out FILE.png] [--events]`
pub fn call(args: &[String]) -> Result<Json> {
    let name = args.get(1).filter(|a| !a.starts_with("--")).ok_or_else(|| Error::new("usage: modeldive call CAPABILITY [--json '{...}'] [--model PATH] [--out FILE.png] [--events]"))?;
    let json = match flag(args, "--json")? {
        Some(t) => Json::parse(t)?,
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
    Ok(out)
}

/// `modeldive capabilities [--json] [--markdown] [--model PATH]`
pub fn capabilities(args: &[String]) -> Result<crate::CliOut> {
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
    let lines: Vec<Json> = caps.iter().map(|c| Json::from(format!("{:<34} {}{}", c.name, if c.long { "[long] " } else { "" }, c.title))).collect();
    Ok(crate::CliOut::Json(Json::Array(lines)))
}

/// `modeldive mcp [--model PATH] [--allow SCOPES]`: an MCP server on stdin/stdout. Never returns.
pub fn mcp(args: &[String]) -> ! {
    let model = match flag(args, "--model") {
        Ok(m) => m,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    let scopes = match flag(args, "--allow") {
        Ok(Some(list)) => match modeldive_studio::catalog::scopes::parse_list(list) {
            Ok(sc) => Some(sc),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(2);
            }
        },
        Ok(None) => None,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    let h = match start(model, false) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    eprintln!("ModelDive MCP server (protocols {}) on stdio", modeldive_studio::mcp::SUPPORTED.join(", "));
    let mcp = modeldive_studio::mcp::Mcp::new(h.handle.clone());
    // stdio is the local user's own process: no token; `--allow` narrows what it may do.
    if let Some(sc) = scopes {
        mcp.set_local_scopes(sc);
    }
    let stdin = std::io::stdin();
    modeldive_studio::mcp::stdio::serve(mcp, stdin.lock(), std::io::stdout());
    std::process::exit(0);
}

/// `modeldive serve [MODEL] [PORT] [--show-token] [--allow SCOPES] [--open-model-routes]`:
/// OpenAI routes, the HTTP API and MCP. Headless: no confirmation prompts; scopes decide, and
/// `--allow` caps what any token may do here.
pub fn serve(args: &[String]) -> Result<Json> {
    let ceiling = match flag(args, "--allow")? {
        Some(l) => Some(modeldive_studio::catalog::scopes::parse_list(l).map_err(Error::new)?),
        None => None,
    };
    let mut rest: Vec<&String> = Vec::new();
    let mut skip = false;
    for a in args.iter().skip(1) {
        if skip {
            skip = false;
        } else if a == "--allow" {
            skip = true;
        } else if !a.starts_with("--") {
            rest.push(a);
        }
    }
    let (model, port) = match rest.as_slice() {
        [] => (None, 8765u16),
        [one] if one.bytes().all(|b| b.is_ascii_digit()) && !std::path::Path::new(one).exists() => (None, parse_port(one)?),
        [one] => (Some(one.as_str()), 8765u16),
        [m, p] => (Some(m.as_str()), parse_port(p)?),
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
    loop {
        std::thread::sleep(Duration::from_secs(3600));
    }
}

/// `modeldive token [--new] [--json]`: the app's own bearer token (every scope).
/// `token list` · `token create NAME [--scopes read,run] [--expires DAYS] [--rate N]` ·
/// `token rename ID NAME` · `token scopes ID LIST` · `token revoke ID`: client tokens.
pub fn token(args: &[String]) -> Result<crate::CliOut> {
    use modeldive_studio::catalog::{clients::Clients, scopes};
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
    let need = |i: usize, what: &str| args.get(i).filter(|a| !a.starts_with("--")).cloned().ok_or_else(|| Error::new(format!("usage: modeldive token {what}")));
    let cs = || Clients::load(&s.api_token());
    let json = match sub {
        Some("list") => Json::Array(cs().list().iter().map(|c| c.to_json()).collect()),
        Some("create") => {
            let name = need(2, "create NAME [--scopes read,run] [--expires DAYS] [--rate N]")?;
            let sc = scopes::parse_list(flag(args, "--scopes")?.unwrap_or("read,run")).map_err(Error::new)?;
            let days = flag(args, "--expires")?.map(|d| d.parse::<f64>().map_err(|_| Error::new("--expires takes a number of days"))).transpose()?;
            let rate = flag(args, "--rate")?.map(|d| d.parse::<u32>().map_err(|_| Error::new("--rate takes calls per minute"))).transpose()?;
            let (c, token) = cs().create(&name, sc, days, rate).map_err(Error::new)?;
            obj! { "client" => c.to_json(), "token" => token, "note" => "shown once: only its hash is kept" }
        }
        Some("rename") => cs().rename(&need(2, "rename ID NAME")?, &need(3, "rename ID NAME")?).map(|c| c.to_json()).map_err(Error::new)?,
        Some("scopes") => cs().set_scopes(&need(2, "scopes ID LIST")?, scopes::parse_list(&need(3, "scopes ID LIST")?).map_err(Error::new)?).map(|c| c.to_json()).map_err(Error::new)?,
        Some("revoke") => cs().revoke(&need(2, "revoke ID")?).map(|c| c.to_json()).map_err(Error::new)?,
        Some(other) => return Err(Error::new(format!("unknown: token {other} (list, create, rename, scopes, revoke, --new)"))),
        None => unreachable!(),
    };
    Ok(crate::CliOut::Json(json))
}


/// `modeldive xr [MODEL] [--port N] [--local-port N] [--no-network] [--http]`: headset mode
/// without the window — the WebXR page, pairing (QR code in the terminal) and the live scene.
pub fn xr(args: &[String]) -> Result<Json> {
    let port = flag(args, "--port")?.map(parse_port).transpose()?;
    let local_port = flag(args, "--local-port")?.map(parse_port).transpose()?;
    let model = args.iter().skip(1).find(|a| !a.starts_with("--") && flag_value_of(args, a).is_none()).map(String::as_str);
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
    let mut shown = String::new();
    loop {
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
                eprintln!("  {:<12} {} (USB: adb reverse, or this computer's browser)", "localhost", run.get("local_url").and_then(Json::as_str).unwrap_or(""));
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
        std::thread::sleep(Duration::from_secs(2));
    }
}

fn flag_value_of(args: &[String], a: &String) -> Option<()> {
    let i = args.iter().position(|x| std::ptr::eq(x, a))?;
    let prev = args.get(i.checked_sub(1)?)?;
    matches!(prev.as_str(), "--port" | "--local-port").then_some(())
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
