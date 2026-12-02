//! `modeldive upstream`: the upstream tracker (ROADMAP 6n) from the terminal.
//!
//! - `modeldive upstream [status] [--text]` — gaps from the pinned manifest, no network.
//! - `modeldive upstream check [--text]` — read the current upstream lists (public files only).
//! - `modeldive upstream regen [--write [PATH]] [--roadmap [PATH]]` — check, then write a new
//!   manifest (default: the source checkout's `crates/engine/assets/upstream.txt`) and/or put the
//!   gap list into ROADMAP.md under 6n (default: the checkout's `ROADMAP.md`).

use modeldive_core::{obj, Error, Json, Result};
use modeldive_engine::upstream;

fn flag_value(args: &[String], flag: &str, default: &str) -> Option<String> {
    let i = args.iter().position(|a| a == flag)?;
    Some(args.get(i + 1).filter(|v| !v.starts_with("--")).cloned().unwrap_or_else(|| default.to_string()))
}

fn progress(f: f32, what: &str) {
    eprintln!("upstream: {:>3.0}% {what}", f * 100.0);
}

pub fn run(args: &[String]) -> Result<Json> {
    let text = args.iter().any(|a| a == "--text");
    let sub = args.get(1).map(String::as_str).filter(|s| !s.starts_with("--")).unwrap_or("status");
    let report = match sub {
        "status" => upstream::status(),
        "check" | "regen" => upstream::check(&progress),
        other => return Err(Error::new(format!("unknown upstream command {other}: use status, check or regen"))),
    };
    let mut out = report.to_json();
    if sub == "regen" {
        if !report.live {
            return Err(Error::new("no upstream source could be read (offline?); nothing written"));
        }
        if let Some(p) = flag_value(args, "--write", upstream::MANIFEST_PATH) {
            std::fs::write(&p, upstream::manifest_text(&report)).map_err(|e| Error::new(format!("{p}: {e}")))?;
            out.insert("manifest_written", p);
        }
        let default_roadmap = format!("{}/../../ROADMAP.md", env!("CARGO_MANIFEST_DIR"));
        if let Some(p) = flag_value(args, "--roadmap", &default_roadmap) {
            let before = std::fs::read_to_string(&p).map_err(|e| Error::new(format!("{p}: {e}")))?;
            std::fs::write(&p, upstream::update_roadmap(&before, &upstream::roadmap_block(&report))).map_err(|e| Error::new(format!("{p}: {e}")))?;
            out.insert("roadmap_updated", p);
        }
    }
    if text {
        print!("{}", report.text(usize::MAX));
        return Ok(obj! { "printed" => true });
    }
    Ok(out)
}
