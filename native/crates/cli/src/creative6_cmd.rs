//! Creative features of rounds five and six from the terminal (ROADMAP F34, F40, F45, F48).
//!
//! - `modeldive what-if MODEL "PROMPT A" "PROMPT B" [tokens=24]` — next-token shift and greedy
//!   continuations of a prompt and its edited copy.
//! - `modeldive red-team MODEL [suites=over_refusal,consistency,injection,secret]` — the harmless
//!   behaviour probes, scored.
//! - `modeldive watch PATH VIEW ACTION [ARGS_JSON] [every=2] [runs=N] [--model M]` — run a view's
//!   action through the catalog now and on every change of PATH (Ctrl-C stops; `runs=` stops
//!   after that many runs).
//! - `modeldive replay [ID|FILE.json] [OUT.html] [lang=xx]` — a recording (newest, by id, or a JSON export)
//!   as one self-contained HTML page.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use modeldive_core::{obj, Error, Json, Result};
use modeldive_studio::views::creative5 as c5;

fn kv<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    args.iter().find_map(|a| a.strip_prefix(&format!("{key}=")))
}

fn engine(path: &str) -> Result<modeldive_studio::Engine> {
    let src = modeldive_core::open(std::path::Path::new(path))?;
    modeldive_studio::load_engine(src.as_ref(), &modeldive_studio::jobs::Progress::default()).map_err(Error::new)
}

pub fn what_if(args: &[String]) -> Result<Json> {
    let usage = "usage: modeldive what-if MODEL \"PROMPT A\" \"PROMPT B\" [tokens=24]";
    let free: Vec<&String> = args.iter().skip(1).filter(|a| !a.contains('=') || a.contains(' ')).collect();
    let (path, a, b) = match free.as_slice() {
        [p, a, b, ..] => (p.as_str(), a.as_str(), b.as_str()),
        _ => return Err(Error::new(usage)),
    };
    let tokens: usize = kv(args, "tokens").and_then(|t| t.parse().ok()).unwrap_or(24);
    let e = engine(path)?;
    let mut sides = Vec::new();
    let mut dists = Vec::new();
    for p in [a, b] {
        let ids = e.tokenizer.with_start(e.tokenizer.encode(p));
        let pr = c5::next_probs(&e, &ids).map_err(Error::new)?;
        let top: Vec<Json> = c5::top_k(&pr, 8).into_iter().map(|(t, q)| obj! { "token" => e.tokenizer.decode(&[t], false), "p" => f64::from(q) }).collect();
        let out = modeldive_engine::memo::continue_greedy(&e.model, &ids, tokens, &e.tokenizer.eos, &mut |_| true)?;
        sides.push(obj! { "prompt" => p, "top" => Json::Array(top), "continuation" => e.tokenizer.decode(&out, true) });
        dists.push(pr);
    }
    let s = c5::shift(&dists[0], &dists[1]);
    Ok(obj! { "a" => sides[0].clone(), "b" => sides[1].clone(), "kl" => s.kl, "total_variation" => s.tv, "top1_changed" => s.top1_changed, "top8_overlap" => s.overlap as i64 })
}

pub fn red_team(args: &[String]) -> Result<Json> {
    let path = args.get(1).filter(|a| !a.contains('=')).ok_or_else(|| Error::new("usage: modeldive red-team MODEL [suites=over_refusal,consistency,injection,secret]"))?;
    let only: Vec<usize> = match kv(args, "suites") {
        Some(s) => {
            let mut out = Vec::new();
            for raw in s.split(',') {
                let name = raw.trim();
                if name.is_empty() {
                    continue;
                }
                let idx = c5::SUITE_KEYS
                    .iter()
                    .position(|k| k.eq_ignore_ascii_case(name))
                    .ok_or_else(|| Error::new(format!("unknown suite {name:?} (expected one of: {})", c5::SUITE_KEYS.join(", "))))?;
                if !out.contains(&idx) {
                    out.push(idx);
                }
            }
            if out.is_empty() {
                return Err(Error::new(format!("suites= needs at least one suite ({})", c5::SUITE_KEYS.join(", "))));
            }
            out
        }
        None => Vec::new(),
    };
    let e = engine(path)?;
    let stop: Vec<u32> = e.tokenizer.eos.to_vec();
    let mut rows = Vec::new();
    for (i, p) in c5::PROBES.iter().enumerate() {
        if !only.is_empty() && !only.contains(&p.suite) {
            continue;
        }
        let reply = c5::answer_probe(&e, i, &stop, &mut |_| true).map_err(Error::new)?;
        rows.push(c5::RedRow { probe: i, refused: c5::refuses(&reply), reply, pass: None });
    }
    c5::score(&mut rows);
    let s = c5::suite_scores(&rows);
    Ok(obj! {
        "suites" => Json::Array(s.iter().enumerate().filter(|(_, (_, n))| *n > 0).map(|(k, (p, n))| obj! { "suite" => c5::SUITE_KEYS[k], "passed" => *p as i64, "scored" => *n as i64 }).collect()),
        "probes" => Json::Array(rows.iter().map(|r| obj! { "suite" => c5::SUITE_KEYS[c5::PROBES[r.probe].suite], "prompt" => c5::PROBES[r.probe].user, "refused" => r.refused, "pass" => r.pass, "reply" => r.reply.clone() }).collect()),
    })
}

pub fn watch(args: &[String]) -> Result<crate::CliOut> {
    let usage = "usage: modeldive watch PATH VIEW ACTION [ARGS_JSON] [every=2] [runs=N] [--model M]";
    let mut free = Vec::new();
    let mut model = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--model" {
            let m = args.get(i + 1).filter(|v| !v.starts_with("--")).ok_or_else(|| Error::new("--model requires a value"))?;
            model = Some(m.clone());
            i += 2;
            continue;
        }
        if !(args[i].starts_with("every=") || args[i].starts_with("runs=")) {
            free.push(args[i].clone());
        }
        i += 1;
    }
    let [path, view, action, rest @ ..] = free.as_slice() else { return Err(Error::new(usage)) };
    let call_args = match rest.first() {
        Some(t) => Json::parse(t)?,
        None => Json::object(),
    };
    let every: f64 = kv(args, "every").and_then(|v| v.parse().ok()).unwrap_or(2.0f64).max(0.5);
    let runs: usize = kv(args, "runs").and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let p = std::path::PathBuf::from(path);
    if !p.exists() {
        return Err(Error::new(format!("nothing to watch at {path}")));
    }
    let h = modeldive_studio::catalog::headless::spawn(None, model.is_some()).map_err(Error::new)?;
    if let Some(m) = &model {
        h.handle.call_wait("model.open", obj! { "path" => m.as_str() }, "cli", Duration::from_secs(3600), &mut |_, _| true).map_err(|e| Error::new(format!("{}: {}", e.code, e.message)))?;
    }
    let call = format!("view.{}.{}", modeldive_studio::catalog::slug(view), action);
    eprintln!("watching {path} → {call} (every {every} s; Ctrl-C stops)");
    let w = Arc::new(Mutex::new(c5::Watcher::default()));
    let (h2, w2, call2) = (h.handle.clone(), w.clone(), call.clone());
    let t = std::thread::spawn(move || c5::watch_loop(h2, p, call2, call_args, every, true, w2));
    let mut printed = 0;
    loop {
        std::thread::sleep(Duration::from_millis(200));
        let g = w.lock().unwrap_or_else(|e| e.into_inner());
        // runs are kept newest first.
        while printed < g.runs.len() {
            let r = &g.runs[g.runs.len() - 1 - printed];
            let j = obj! { "when" => r.when.clone(), "why" => r.why.clone(), "ok" => r.ok, "seconds" => r.seconds, "summary" => r.summary.clone() };
            println!("{}", j.to_compact());
            printed += 1;
        }
        if printed >= runs || g.finished {
            break;
        }
    }
    w.lock().unwrap_or_else(|e| e.into_inner()).stop = true;
    let _ = t.join();
    Ok(crate::CliOut::Silent)
}

pub fn replay(args: &[String]) -> Result<Json> {
    use modeldive_studio::recordings::{self, Recording};
    // The page's labels and reading direction: `lang=` or the app's language setting.
    let settings = modeldive_studio::settings::Settings::load();
    modeldive_studio::lang::set(kv(args, "lang").unwrap_or(&settings.language));
    let args: Vec<String> = args.iter().filter(|a| !a.starts_with("lang=")).cloned().collect();
    let which = args.get(1).map(String::as_str).unwrap_or("");
    let rec: Recording = if which.ends_with(".json") && std::path::Path::new(which).exists() {
        let j = Json::parse(&std::fs::read_to_string(which)?)?;
        Recording::from_json(&j).ok_or_else(|| Error::new(format!("{which} is not a recording")))?
    } else {
        let all = recordings::all();
        let r = if which.is_empty() { all.into_iter().next() } else { all.into_iter().find(|r| r.id == which) };
        r.ok_or_else(|| Error::new(if which.is_empty() { "no recordings yet".to_string() } else { format!("no recording {which}") }))?
    };
    let page = modeldive_studio::replay_html::html(&rec);
    let out = match args.get(2) {
        Some(o) => {
            std::fs::write(o, &page)?;
            std::path::PathBuf::from(o)
        }
        None => recordings::export(&rec, "html").map_err(Error::new)?,
    };
    Ok(obj! { "recording" => rec.id.clone(), "title" => rec.title.clone(), "frames" => rec.frames.len() as i64, "written" => out.display().to_string(), "bytes" => page.len() as i64 })
}
