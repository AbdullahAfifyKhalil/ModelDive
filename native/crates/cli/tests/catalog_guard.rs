//! Guard: every view action is a capability — in the catalog, the OpenAPI document, MCP
//! `tools/list` (for the model kinds it applies to) and `modeldive capabilities` — and every
//! capability has a description and schemas.

use std::collections::HashSet;
use std::time::Duration;

use modeldive_core::{obj, Json};
use modeldive_studio::catalog::{self, spec::KINDS};

fn settings_dir() {
    // Once per process: the tests run in parallel, and setting the environment while another
    // thread reads it is a data race.
    static ENV: std::sync::Once = std::sync::Once::new();
    ENV.call_once(|| {
        let dir = std::env::temp_dir().join(format!("modeldive-guard-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::env::set_var("MODELDIVE_SETTINGS_DIR", &dir);
    });
}

#[test]
fn every_view_action_is_everywhere() {
    settings_dir();
    let studio = modeldive_studio::Studio::new(None);
    let caps = studio.capabilities();
    let names: HashSet<String> = caps.iter().map(|c| c.name.clone()).collect();
    assert_eq!(names.len(), caps.len(), "capability names must be unique");
    let tools: HashSet<String> = caps.iter().map(|c| c.tool_name()).collect();
    assert_eq!(tools.len(), caps.len(), "tool names must be unique");

    // 1. The catalog has every view action, described and typed.
    let mut actions = Vec::new();
    for v in studio.view_infos() {
        let mut seen = HashSet::new();
        for a in &v.actions {
            assert!(seen.insert(a.name), "{} lists {} twice", v.name, a.name);
            let name = format!("view.{}.{}", catalog::slug(v.name), a.name);
            assert!(names.contains(&name), "{name} is missing from the catalog");
            assert!(a.description.len() > 20, "{name} needs a description written for an LLM");
            assert!(!a.label.is_empty(), "{name} needs a label");
            for p in &a.params {
                assert!(!p.description.is_empty(), "{name}: argument {} needs a description", p.name);
            }
            actions.push(name);
        }
    }
    assert!(actions.len() >= 40, "only {} view actions", actions.len());
    for c in &caps {
        assert!(c.description.len() > 20, "{} needs a description", c.name);
        assert!(!c.title.is_empty(), "{} needs a title", c.name);
        assert_eq!(c.input_schema().get("type").and_then(Json::as_str), Some("object"), "{}", c.name);
        assert_eq!(c.output.get("type").and_then(Json::as_str), Some("object"), "{} needs an output schema", c.name);
        assert!(c.tool_name().len() <= 64 && c.tool_name().chars().all(|ch| ch.is_ascii_alphanumeric() || ch == '_'), "{} is not a portable tool name", c.name);
    }

    // 2. The OpenAPI document.
    let doc = catalog::openapi::document(&caps, 8765);
    for c in &caps {
        assert!(doc.at(&["paths", &format!("/v1/call/{}", c.name), "post"]).is_some(), "{} is missing from openapi.json", c.name);
    }

    // 3. MCP tools/list, over every model kind.
    let h = catalog::headless::spawn(None, false).expect("owner");
    let mcp = modeldive_studio::mcp::Mcp::new(h.handle.clone());
    let session = modeldive_studio::mcp::Session::new("test");
    assert!(mcp.handle(&session, &obj! { "jsonrpc" => "2.0", "id" => 0, "method" => "initialize", "params" => obj! { "protocolVersion" => modeldive_studio::mcp::PROTOCOL } }, &mut |_| true).is_some());
    mcp.handle(&session, &obj! { "jsonrpc" => "2.0", "method" => "notifications/initialized" }, &mut |_| true);
    // Let the owner build the catalog once.
    h.handle.call_wait("app.info", Json::object(), "test", Duration::from_secs(30), &mut |_, _| true).expect("app.info");
    let mut listed = HashSet::new();
    for (_, kind) in KINDS {
        if let Ok(mut m) = h.handle.meta.write() {
            m.kind = Some(kind);
        }
        let r = mcp.handle(&session, &obj! { "jsonrpc" => "2.0", "id" => 1, "method" => "tools/list" }, &mut |_| true).expect("response");
        for t in r.at(&["result", "tools"]).and_then(Json::as_array).expect("tools") {
            listed.insert(t.get("name").and_then(Json::as_str).unwrap_or("").to_string());
        }
    }
    for c in &caps {
        assert!(listed.contains(&c.tool_name()), "{} is missing from MCP tools/list for every model kind", c.name);
    }

    // 4. `modeldive capabilities --json`.
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_modeldive")).args(["capabilities", "--json"]).output().expect("run modeldive");
    let j = Json::parse(&String::from_utf8_lossy(&out.stdout)).expect("JSON");
    let cli: HashSet<String> = j.get("capabilities").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|c| c.get("name").and_then(Json::as_str).map(String::from)).collect();
    for c in &caps {
        assert!(cli.contains(&c.name), "{} is missing from `modeldive capabilities`", c.name);
    }
    eprintln!("{} capabilities ({} view actions), all in the catalog, OpenAPI, MCP and the CLI", caps.len(), actions.len());
}

/// Every view has actions (nothing a user can do in it is out of reach of the API).
#[test]
fn no_view_without_actions() {
    settings_dir();
    let studio = modeldive_studio::Studio::new(None);
    let empty: Vec<&str> = studio.view_infos().iter().filter(|v| v.actions.is_empty()).map(|v| v.name).collect();
    assert!(empty.is_empty(), "views with no actions: {empty:?}");
}

/// Braces opened minus closed on a line, outside string and char literals and comments.
fn depth_change(line: &str) -> i32 {
    let mut d = 0;
    let mut in_str = false;
    let mut esc = false;
    let b: Vec<char> = line.chars().collect();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if in_str {
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == '"' {
                in_str = false;
            }
        } else if c == '/' && b.get(i + 1) == Some(&'/') {
            break;
        } else if c == '"' {
            in_str = true;
        } else if c == '\'' && b.get(i + 2) == Some(&'\'') {
            i += 2;
        } else if c == '{' {
            d += 1;
        } else if c == '}' {
            d -= 1;
        }
        i += 1;
    }
    d
}

/// The string-literal arms (`"name" =>`, `"a" | "b" =>`) of a line, if it is one.
fn arms(line: &str) -> Vec<String> {
    let t = line.trim();
    let Some(head) = t.split("=>").next().filter(|_| t.contains("=>")) else { return Vec::new() };
    let parts: Vec<&str> = head.split('|').map(str::trim).collect();
    if parts.iter().all(|p| p.len() > 2 && p.starts_with('"') && p.ends_with('"') && p[1..p.len() - 1].chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')) {
        parts.iter().map(|p| p[1..p.len() - 1].to_string()).collect()
    } else {
        Vec::new()
    }
}

/// Every action a view's `act` handles is declared in its `actions()`, so the two cannot drift:
/// the source of each `impl View for …` is read, the arms of `match action` collected, and
/// compared with the catalog's list for that view.
#[test]
fn act_handles_only_declared_actions() {
    settings_dir();
    let studio = modeldive_studio::Studio::new(None);
    let infos = studio.view_infos();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../studio/src/views");
    let mut checked = 0;
    let mut problems = Vec::new();
    for entry in std::fs::read_dir(&dir).expect("views folder").flatten() {
        let text = std::fs::read_to_string(entry.path()).unwrap_or_default();
        let lines: Vec<&str> = text.lines().collect();
        let mut i = 0;
        while i < lines.len() {
            if !lines[i].starts_with("impl View for ") {
                i += 1;
                continue;
            }
            // The impl block.
            let mut depth = depth_change(lines[i]);
            let start = i;
            i += 1;
            while i < lines.len() && depth > 0 {
                depth += depth_change(lines[i]);
                i += 1;
            }
            let block = &lines[start..i];
            let name = block.iter().position(|l| l.contains("fn name(&self)")).and_then(|k| block.get(k + 1)).and_then(|l| l.split("mark(\"").nth(1)).and_then(|r| r.split('"').next()).unwrap_or("");
            let Some(info) = infos.iter().find(|v| v.name == name) else { continue };
            let declared: HashSet<&str> = info.actions.iter().map(|a| a.name).collect();
            // `fn act` → its `match action {` → the arms one level inside.
            let Some(a) = block.iter().position(|l| l.trim_start().starts_with("fn act(")) else { continue };
            let mut d = 0;
            let mut match_depth: Option<i32> = None;
            for l in &block[a..] {
                if match_depth.is_none() && l.contains("match action") {
                    match_depth = Some(d + 1);
                }
                if match_depth == Some(d) {
                    for arm in arms(l) {
                        checked += 1;
                        if !declared.contains(arm.as_str()) {
                            problems.push(format!("{name}: act handles \"{arm}\" but actions() does not declare it"));
                        }
                    }
                }
                d += depth_change(l);
                if d <= 0 && l.contains('}') && match_depth.is_some() {
                    break;
                }
            }
        }
    }
    assert!(problems.is_empty(), "{problems:#?}");
    assert!(checked >= 60, "only {checked} act arms found: the scan is broken");
    eprintln!("{checked} act arms, all declared");
}
