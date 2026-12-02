//! Plugins (ROADMAP E28): external programs that drive the app through its capability catalog.
//!
//! A plugin is a folder in `<settings>/plugins/<id>/` with a `plugin.json` manifest:
//!
//! ```json
//! { "id": "hello", "name": "Hello", "version": "1", "description": "…",
//!   "command": ["python3", "main.py"],
//!   "scopes": ["read", "run"],
//!   "actions": [{ "name": "summary", "label": "Summarise the open model", "description": "…" }] }
//! ```
//!
//! Running an action starts `command` in the plugin's folder with a cleared environment (PATH,
//! HOME = the plugin folder, LANG, `MODELDIVE_PLUGIN_ACTION`, `MODELDIVE_PLUGIN_ARGS` as JSON)
//! and talks JSON lines over its stdin / stdout:
//!
//! - plugin → app `{"call": "<capability>", "args": {…}}`; app → plugin `{"result": …}` or
//!   `{"error": {"code", "message"}}`. Each call is checked against the manifest's scopes (the
//!   same scopes client tokens have) and goes through the window's queue, so it shows in the
//!   audit log as `plugin:<id>`. Plugins cannot run plugins.
//! - plugin → app `{"log": "text"}` (shown live), `{"done": <result>}` (its answer; ends the run).
//!
//! Sandbox: on macOS the process runs under `sandbox-exec` with a profile that denies network
//! access and file writes outside the plugin folder and the system temp folder; elsewhere only
//! the cleared environment, the scopes, a 10-minute limit and 4 MB of output apply.

use crate::catalog::owner::Handle;
use crate::catalog::scopes::{self, Scope};
use modeldive_core::{obj, Json};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct PluginAction {
    pub name: String,
    pub label: String,
    pub description: String,
}

#[derive(Debug, Clone)]
pub struct Plugin {
    pub id: String,
    pub name: String,
    pub version: String,
    pub description: String,
    pub dir: PathBuf,
    pub command: Vec<String>,
    pub scopes: Vec<Scope>,
    pub actions: Vec<PluginAction>,
    pub problem: Option<String>,
}

impl Plugin {
    pub fn to_json(&self) -> Json {
        obj! {
            "id" => self.id.as_str(), "name" => self.name.as_str(), "version" => self.version.as_str(), "description" => self.description.as_str(),
            "folder" => self.dir.display().to_string(), "command" => Json::Array(self.command.iter().map(|c| Json::from(c.as_str())).collect()),
            "scopes" => scopes::list_string(&self.scopes),
            "actions" => Json::Array(self.actions.iter().map(|a| obj! { "name" => a.name.as_str(), "label" => a.label.as_str(), "description" => a.description.as_str() }).collect()),
            "problem" => self.problem.clone().map(Json::from).unwrap_or(Json::Null),
        }
    }
}

pub fn folder() -> PathBuf {
    std::env::var_os("MODELDIVE_PLUGINS_DIR").map(PathBuf::from).unwrap_or_else(|| crate::settings::dir().join("plugins"))
}

/// Read one manifest.
pub fn manifest(dir: &Path) -> Plugin {
    let fallback = dir.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let mut p = Plugin { id: fallback.clone(), name: fallback, version: String::new(), description: String::new(), dir: dir.to_path_buf(), command: Vec::new(), scopes: vec![Scope::Read], actions: Vec::new(), problem: None };
    let j = match std::fs::read_to_string(dir.join("plugin.json")).map_err(|e| e.to_string()).and_then(|t| Json::parse(&t).map_err(|e| e.to_string())) {
        Ok(j) => j,
        Err(e) => {
            p.problem = Some(format!("plugin.json: {e}"));
            return p;
        }
    };
    let st = |k: &str| j.get(k).and_then(Json::as_str).map(String::from);
    if let Some(id) = st("id").filter(|i| !i.is_empty() && i.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')) {
        p.id = id;
    }
    p.name = st("name").unwrap_or_else(|| p.id.clone());
    p.version = st("version").unwrap_or_default();
    p.description = st("description").unwrap_or_default();
    p.command = match j.get("command") {
        Some(Json::Array(a)) => a.iter().filter_map(Json::as_str).map(String::from).collect(),
        Some(Json::Str(s)) => s.split_whitespace().map(String::from).collect(),
        _ => Vec::new(),
    };
    if p.command.is_empty() {
        p.problem = Some("plugin.json has no \"command\"".into());
    }
    if let Some(Json::Array(a)) = j.get("scopes") {
        let names: Vec<&str> = a.iter().filter_map(Json::as_str).collect();
        match scopes::parse_list(&names.join(",")) {
            Ok(s) => p.scopes = s.into_iter().filter(|s| *s != Scope::Admin).collect(),
            Err(e) => p.problem = Some(e),
        }
    }
    for a in j.get("actions").and_then(Json::as_array).unwrap_or(&[]) {
        let name = a.get("name").and_then(Json::as_str).unwrap_or("").to_string();
        if name.is_empty() {
            continue;
        }
        let label = a.get("label").and_then(Json::as_str).unwrap_or(&name).to_string();
        p.actions.push(PluginAction { name, label, description: a.get("description").and_then(Json::as_str).unwrap_or("").to_string() });
    }
    if p.actions.is_empty() {
        p.actions.push(PluginAction { name: "run".into(), label: p.name.clone(), description: p.description.clone() });
    }
    p
}

/// Every plugin in the plugins folder, by id.
pub fn list() -> Vec<Plugin> {
    let mut out: Vec<Plugin> = std::fs::read_dir(folder()).map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.join("plugin.json").is_file()).map(|d| manifest(&d)).collect()).unwrap_or_default();
    out.sort_by(|a, b| a.id.cmp(&b.id));
    out
}

/// What a run shows while it goes.
#[derive(Debug, Default, Clone)]
pub struct RunLog {
    pub lines: Vec<String>,
    pub calls: usize,
    pub refused: usize,
    pub done: Option<Result<Json, String>>,
    pub seconds: f64,
}

fn sandbox_profile(dir: &Path) -> String {
    let tmp = std::env::temp_dir();
    let q = |p: &Path| p.display().to_string().replace('\\', "\\\\").replace('"', "\\\"");
    format!(
        "(version 1)\n(allow default)\n(deny network*)\n(allow network* (remote unix-socket))\n(deny file-write*)\n(allow file-write* (subpath \"{}\") (subpath \"{}\") (subpath \"/private/var/folders\") (subpath \"/private/tmp\") (literal \"/dev/null\") (literal \"/dev/stdout\") (literal \"/dev/stderr\"))\n",
        q(dir),
        q(&tmp)
    )
}

/// Whether a capability may be called by a plugin with these scopes.
pub fn allowed(h: &Handle, name: &str, have: &[Scope]) -> Result<(), String> {
    if name.starts_with("view.plugins.") || name.starts_with("view_plugins_") || name.starts_with("tokens.") || name.starts_with("view.script_console.") {
        return Err("plugins cannot run plugins, scripts or manage tokens".into());
    }
    let meta = h.meta();
    let Some(cap) = meta.find(name) else { return Err(format!("no capability {name}")) };
    let miss = scopes::missing(&scopes::required(cap), have);
    if miss.is_empty() {
        Ok(())
    } else {
        Err(format!("the plugin's manifest lacks the scope(s) {}", scopes::list_string(&miss)))
    }
}

/// Run one action of a plugin on this thread (call from a worker thread), relaying its calls
/// through `h`. The log fills as it goes.
pub fn run(p: &Plugin, action: &str, args: &Json, h: Option<Handle>, log: Arc<Mutex<RunLog>>) {
    let t0 = Instant::now();
    let say = |s: String| {
        if let Ok(mut l) = log.lock() {
            l.lines.push(s);
            if l.lines.len() > 500 {
                l.lines.remove(0);
            }
        }
    };
    let finish = |r: Result<Json, String>| {
        if let Ok(mut l) = log.lock() {
            l.seconds = t0.elapsed().as_secs_f64();
            l.done = Some(r);
        }
    };
    if let Some(e) = &p.problem {
        return finish(Err(e.clone()));
    }
    let mut cmd: Command;
    let profile_file = p.dir.join(".sandbox.sb");
    let sandboxed = cfg!(target_os = "macos") && Path::new("/usr/bin/sandbox-exec").exists() && std::env::var_os("MODELDIVE_PLUGIN_NO_SANDBOX").is_none();
    if sandboxed {
        let _ = std::fs::write(&profile_file, sandbox_profile(&p.dir));
        cmd = Command::new("/usr/bin/sandbox-exec");
        cmd.arg("-f").arg(&profile_file).args(&p.command);
    } else {
        cmd = Command::new(&p.command[0]);
        cmd.args(&p.command[1..]);
    }
    cmd.current_dir(&p.dir).env_clear().stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    for k in ["PATH", "LANG", "TMPDIR", "SYSTEMROOT", "PYTHONPATH"] {
        if let Some(v) = std::env::var_os(k) {
            cmd.env(k, v);
        }
    }
    cmd.env("HOME", &p.dir).env("MODELDIVE_PLUGIN", &p.id).env("MODELDIVE_PLUGIN_ACTION", action).env("MODELDIVE_PLUGIN_ARGS", args.to_compact()).env("PYTHONDONTWRITEBYTECODE", "1");
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return finish(Err(format!("could not start {}: {e}", p.command.join(" ")))),
    };
    say(format!("▶ {} {}{}", p.id, action, if sandboxed { " (sandboxed)" } else { "" }));
    let mut stdin = child.stdin.take();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    // stderr → log lines.
    let elog = log.clone();
    let err_thread = stderr.map(|e| {
        std::thread::spawn(move || {
            for line in BufReader::new(e).lines().map_while(Result::ok).take(2000) {
                if let Ok(mut l) = elog.lock() {
                    l.lines.push(format!("stderr: {line}"));
                }
            }
        })
    });
    let deadline = t0 + Duration::from_secs(std::env::var("MODELDIVE_PLUGIN_SECONDS").ok().and_then(|v| v.parse().ok()).unwrap_or(600));
    // A watchdog kills the child at the deadline (reading stdout blocks).
    let pid = child.id();
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop2 = stop.clone();
    std::thread::spawn(move || {
        while Instant::now() < deadline {
            if stop2.load(std::sync::atomic::Ordering::SeqCst) {
                return;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        if !stop2.load(std::sync::atomic::Ordering::SeqCst) {
            kill(pid);
        }
    });
    let mut result: Option<Json> = None;
    let mut read = 0usize;
    if let Some(out) = stdout {
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            read += line.len();
            if read > 4 << 20 {
                say("output limit (4 MB) reached; stopped".into());
                kill(pid);
                break;
            }
            let Ok(msg) = Json::parse(&line) else {
                say(line);
                continue;
            };
            if let Some(text) = msg.get("log").and_then(Json::as_str) {
                say(text.to_string());
            }
            if let Some(d) = msg.get("done") {
                result = Some(d.clone());
                break;
            }
            if let Some(name) = msg.get("call").and_then(Json::as_str) {
                let a = msg.get("args").cloned().unwrap_or_else(Json::object);
                let reply = match &h {
                    None => obj! { "error" => obj! { "code" => "unavailable", "message" => "the app is not running" } },
                    Some(h) => match allowed(h, name, &p.scopes) {
                        Err(e) => {
                            if let Ok(mut l) = log.lock() {
                                l.refused += 1;
                            }
                            say(format!("✕ {name}: {e}"));
                            obj! { "error" => obj! { "code" => "forbidden", "message" => e } }
                        }
                        Ok(()) => {
                            if let Ok(mut l) = log.lock() {
                                l.calls += 1;
                            }
                            say(format!("→ {name}"));
                            match h.call_wait(name, a, &format!("plugin:{}", p.id), Duration::from_secs(600), &mut |_, _| true) {
                                Ok(v) => obj! { "result" => v.json },
                                Err(e) => obj! { "error" => obj! { "code" => e.code, "message" => e.message } },
                            }
                        }
                    },
                };
                let ok = stdin.as_mut().is_some_and(|s| writeln!(s, "{}", reply.to_compact()).and_then(|_| s.flush()).is_ok());
                if !ok {
                    break;
                }
            }
        }
    }
    drop(stdin.take());
    // After its answer a plugin gets two seconds to exit by itself.
    let grace = Instant::now() + Duration::from_secs(2);
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break Some(s),
            Ok(None) if result.is_none() => break child.wait().ok(),
            Ok(None) if Instant::now() < grace => std::thread::sleep(Duration::from_millis(20)),
            Ok(None) => {
                let _ = child.kill();
                break child.wait().ok();
            }
            Err(_) => break None,
        }
    };
    stop.store(true, std::sync::atomic::Ordering::SeqCst);
    if let Some(t) = err_thread {
        let _ = t.join();
    }
    let _ = std::fs::remove_file(&profile_file);
    match (result, status) {
        (Some(r), _) => finish(Ok(r)),
        (None, Some(s)) if s.success() => finish(Ok(Json::Null)),
        (None, s) => finish(Err(format!("the plugin ended without an answer ({})", s.map(|s| s.to_string()).unwrap_or_else(|| "killed".into())))),
    }
}

fn kill(pid: u32) {
    #[cfg(unix)]
    {
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        unsafe {
            kill(pid as i32, 9);
        }
    }
    #[cfg(not(unix))]
    {
        let _ = Command::new("taskkill").args(["/F", "/PID", &pid.to_string()]).status();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_manifest() {
        let dir = std::env::temp_dir().join(format!("md_plugin_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("plugin.json"), r#"{"id":"hello","name":"Hello","command":["python3","main.py"],"scopes":["read","admin"],"actions":[{"name":"a","label":"Do A"}]}"#).unwrap();
        let p = manifest(&dir);
        assert_eq!(p.id, "hello");
        assert_eq!(p.command, vec!["python3", "main.py"]);
        assert_eq!(p.scopes, vec![Scope::Read]); // admin is never granted
        assert_eq!(p.actions[0].label, "Do A");
        assert!(p.problem.is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn runs_a_plugin_without_the_app() {
        let dir = std::env::temp_dir().join(format!("md_plugin_run_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("plugin.json"), r#"{"id":"echo","command":["/bin/sh","run.sh"]}"#).unwrap();
        std::fs::write(dir.join("run.sh"), "echo '{\"log\":\"hi\"}'\necho \"{\\\"done\\\": \\\"$MODELDIVE_PLUGIN_ACTION\\\"}\"\n").unwrap();
        let log = Arc::new(Mutex::new(RunLog::default()));
        run(&manifest(&dir), "act1", &Json::object(), None, log.clone());
        let l = log.lock().unwrap();
        assert_eq!(l.done, Some(Ok(Json::from("act1"))), "{:?}", l.lines);
        assert!(l.lines.iter().any(|x| x == "hi"));
        std::fs::remove_dir_all(&dir).ok();
    }
}
