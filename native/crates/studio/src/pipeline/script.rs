//! A pipeline as a script of `modeldive call` lines, and running such a script.
//!
//! The export lists the calls a run made, in order, with their resolved arguments (For each
//! loops unrolled, If branches as taken, model switches as `model.open` lines). From a finished
//! run it is exactly what ran; without one, it is a dry run where values that come from results
//! are unknown (written as null, flagged in a comment).
//!
//! Each line also works alone (`modeldive call` starts a fresh app each time, so calls that build
//! on a view's state need the lines run together): `modeldive pipeline script FILE.sh` runs every
//! line in one app session.

use modeldive_core::{Json, Result as CoreResult};

use super::exec::{self, CallRecord, Caller, Opts, Shared};
use super::Pipeline;
use crate::catalog::{CallError, Capability, Value};

/// Quote a string for a POSIX shell (single quotes).
pub fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

/// A caller that runs nothing: every call answers `{"dry": true}`.
struct Dry;

impl Caller for Dry {
    fn call(&mut self, _name: &str, _args: Json, _p: &mut dyn FnMut(f32, &str)) -> Result<Value, CallError> {
        Ok(Value::json(modeldive_core::obj! { "dry" => true, "done" => true }))
    }
}

/// The calls a pipeline would make, by a dry run (values from results are null).
pub fn dry_calls(p: &Pipeline, caps: &[Capability], overrides: &[(String, Json)]) -> Vec<CallRecord> {
    let state: Shared = Default::default();
    let opts = Opts { overrides: overrides.to_vec(), ..Default::default() };
    exec::run(p, caps, &mut Dry, &opts, &state);
    let s = state.lock().map(|s| s.log.clone()).unwrap_or_default();
    s
}

/// The script text for these calls.
pub fn export(p: &Pipeline, calls: &[CallRecord], dry: bool) -> String {
    let clean = |s: &str| s.replace(['\r', '\n'], " ");
    let mut out = String::new();
    out.push_str("#!/bin/sh\n");
    out.push_str(&format!("# ModelDive pipeline: {}\n", if p.name.is_empty() { "untitled".into() } else { clean(&p.name) }));
    if !p.description.is_empty() {
        out.push_str(&format!("# {}\n", clean(&p.description)));
    }
    out.push_str("# Run every line in one app session: modeldive pipeline script THIS_FILE\n");
    out.push_str("# (a line also runs alone; `modeldive call` then starts a fresh app for it).\n");
    if dry {
        out.push_str("# Exported without a run: values that come from results are null.\n");
    }
    out.push_str("set -e\n");
    for c in calls {
        if dry && c.args.to_compact().contains("null") {
            out.push_str("# (a value here comes from a result at run time)\n");
        }
        out.push_str(&format!("modeldive call {} --json {}\n", shell_quote(&c.name), shell_quote(&c.args.to_compact())));
    }
    out
}

/// Undo `shell_quote` (and plain words) for one argument starting at `s`; returns it and the rest.
fn shell_word(s: &str) -> (String, &str) {
    let s = s.trim_start();
    let mut out = String::new();
    let mut chars = s.char_indices().peekable();
    while let Some(&(i, c)) = chars.peek() {
        match c {
            '\'' => {
                chars.next();
                for (_, c) in chars.by_ref() {
                    if c == '\'' {
                        break;
                    }
                    out.push(c);
                }
            }
            '\\' => {
                chars.next();
                if let Some((_, c)) = chars.next() {
                    out.push(c);
                }
            }
            c if c.is_whitespace() => return (out, &s[i..]),
            _ => {
                out.push(c);
                chars.next();
            }
        }
    }
    (out, "")
}

/// The calls in a script: (capability, arguments). `--model PATH` becomes a `model.open` first.
pub fn parse(text: &str) -> CoreResult<Vec<(String, Json)>> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        let Some(rest) = line.strip_prefix("modeldive call ") else { continue };
        let mut words = Vec::new();
        let mut r = rest;
        while !r.trim().is_empty() {
            let (w, next) = shell_word(r);
            words.push(w);
            r = next;
        }
        let Some(name) = words.first().cloned() else { continue };
        let mut args = Json::object();
        let mut i = 1;
        while i < words.len() {
            match words[i].as_str() {
                "--json" => {
                    args = Json::parse(words.get(i + 1).map(String::as_str).unwrap_or("{}")).map_err(|e| modeldive_core::Error::new(format!("line {}: {e}", n + 1)))?;
                    i += 2;
                }
                "--model" => {
                    out.push(("model.open".to_string(), modeldive_core::obj! { "path" => words.get(i + 1).cloned().unwrap_or_default() }));
                    i += 2;
                }
                _ => i += 1,
            }
        }
        out.push((name, args));
    }
    Ok(out)
}

/// Run a script's calls in order through one caller (one app session); stops at the first
/// failure. Returns each call with its result.
pub fn run(text: &str, caller: &mut dyn Caller, progress: &mut dyn FnMut(usize, usize, &str)) -> CoreResult<Vec<CallRecord>> {
    let calls = parse(text)?;
    let mut out = Vec::new();
    let total = calls.len();
    for (i, (name, args)) in calls.into_iter().enumerate() {
        progress(i, total, &name);
        let r = if exec::is_blocked_in_pipeline(&name) {
            Err(CallError::new("forbidden", format!("{name} cannot be invoked from inside a pipeline script")))
        } else {
            caller.call(&name, args.clone(), &mut |_, _| {})
        };
        let ok = r.is_ok();
        let result = match r {
            Ok(v) => v.json,
            Err(e) => e.to_json(),
        };
        out.push(CallRecord { node: i as u32, name, args, ok, result });
        if !ok {
            break;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::exec::tests::Fake;
    use crate::pipeline::templates;

    #[test]
    fn quoting_round_trips() {
        for s in ["plain", "it's", "a b 'c' \\ d", "{\"x\":\"y's\"}", ""] {
            let q = shell_quote(s);
            let (w, rest) = shell_word(&q);
            assert_eq!((w.as_str(), rest), (s, ""));
        }
    }

    /// The exported script, run in one session, makes the same calls with the same arguments and
    /// gets the same results as the canvas run it came from.
    #[test]
    fn exported_script_replays_the_run() {
        let caps = crate::catalog::standard();
        for (id, _, _) in templates::TEMPLATES {
            let p = templates::build(id).unwrap();
            let overrides = vec![("model".to_string(), Json::from("/models/it's here")), ("output".to_string(), Json::from("/out/x.gguf")), ("dataset".to_string(), Json::from("/data/d.csv"))];
            let state: Shared = Default::default();
            let mut canvas = Fake { calls: Vec::new(), fail: None, cancel_on: None, open: None };
            let r = exec::run(&p, &caps, &mut canvas, &Opts { overrides: overrides.clone(), ..Default::default() }, &state);
            assert!(r.ok(), "{id}: {r:?}");
            let log = state.lock().unwrap().log.clone();
            let text = export(&p, &log, false);
            let mut replay = Fake { calls: Vec::new(), fail: None, cancel_on: None, open: None };
            let got = run(&text, &mut replay, &mut |_, _, _| {}).unwrap();
            assert_eq!(replay.calls, canvas.calls, "{id}");
            let a: Vec<&Json> = log.iter().map(|c| &c.result).collect();
            let b: Vec<&Json> = got.iter().map(|c| &c.result).collect();
            assert_eq!(a, b, "{id}");
            // The dry export lists the same calls.
            let dry = dry_calls(&p, &caps, &overrides);
            assert_eq!(dry.iter().map(|c| &c.name).collect::<Vec<_>>(), log.iter().map(|c| &c.name).collect::<Vec<_>>(), "{id}");
        }
    }
}
