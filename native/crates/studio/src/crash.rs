//! Crash reports and the app log, both local files under `<settings folder>/logs/`.
//!
//! - `install()` sets a panic hook that writes `crash-<unix seconds>-<pid>-<seq>.log` (message,
//!   place, thread, version, OS, backtrace — with home paths and secrets redacted) and then runs
//!   the default hook, so a terminal still shows the panic. Only the newest `KEEP` reports are
//!   kept. Nothing is ever sent anywhere.
//! - `log(level, text)` appends one line to `modeldive.log` when `level` is at or above the
//!   threshold set by `MODELDIVE_LOG` (`error`, `warn` (default), `info`, `debug`, `off`). The file
//!   rolls over to `modeldive.log.1` past `MAX_LOG` bytes. `install()` also routes
//!   `modeldive_core::log` (used by core, engine and the studio's diagnostics) here.
//! - `pending()`: the newest crash report not yet seen, for the "last session crashed" notice on
//!   the next launch (`shell::crash_notice`); `dismiss()` marks it seen (`logs/crash-seen`).

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

const KEEP: usize = 20;
const MAX_LOG: u64 = 1 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Debug,
    Info,
    Warn,
    Error,
}

impl Level {
    fn name(self) -> &'static str {
        match self {
            Level::Debug => "debug",
            Level::Info => "info",
            Level::Warn => "warn",
            Level::Error => "error",
        }
    }
}

/// The level below which lines are dropped (None: logging off).
pub fn threshold() -> Option<Level> {
    parse_level(&std::env::var("MODELDIVE_LOG").unwrap_or_default())
}

fn parse_level(s: &str) -> Option<Level> {
    match s.trim().to_ascii_lowercase().as_str() {
        "off" | "none" => None,
        "error" => Some(Level::Error),
        "info" => Some(Level::Info),
        "debug" | "trace" => Some(Level::Debug),
        _ => Some(Level::Warn),
    }
}

pub fn logs_dir() -> PathBuf {
    crate::settings::dir().join("logs")
}

static LOG_LOCK: Mutex<()> = Mutex::new(());
static REPORT_SEQ: AtomicU64 = AtomicU64::new(0);

fn is_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'+' | b'/' | b'=')
}

/// Redact the user's home directory path and token-like secrets (API keys, Bearer/Basic auth,
/// Hugging Face/GitHub/ModelDive tokens) before writing logs or crash reports.
pub fn redact(text: &str) -> String {
    let mut out = text.to_string();
    let home = crate::settings::home_dir();
    let home_str = home.to_string_lossy();
    if home_str.len() >= 3 {
        let trimmed = home_str.trim_end_matches(['/', '\\']);
        if trimmed.len() >= 3 {
            out = out.replace(trimmed, "~");
        }
    }
    // Redact known token prefixes (`sk-`, `hf_`, `md_`, `mdc_`, `ghp_`, `gho_`, `github_pat_`, `AIza`).
    const PREFIXES: &[&str] = &[
        "sk-ant-", "sk-proj-", "sk-", "hf_", "mdc_", "md_", "ghp_", "gho_", "github_pat_", "AIza", "xoxb-", "xoxp-",
    ];
    for pref in PREFIXES {
        let mut cur = String::with_capacity(out.len());
        let mut rest = out.as_str();
        while let Some(pos) = rest.find(pref) {
            cur.push_str(&rest[..pos]);
            let after = &rest[pos + pref.len()..];
            let len = after.bytes().take_while(|b| is_token_char(*b)).count();
            if len >= 12 {
                cur.push_str(pref);
                cur.push_str("[REDACTED]");
                rest = &after[len..];
            } else {
                cur.push_str(pref);
                rest = after;
            }
        }
        cur.push_str(rest);
        out = cur;
    }
    // Redact `Bearer <token>`, `Basic <token>`, `x-api-key: <token>`, `xi-api-key: <token>`.
    for hdr in ["Bearer ", "bearer ", "Basic ", "basic ", "x-api-key:", "X-Api-Key:", "xi-api-key:", "Authorization:", "authorization:"] {
        let mut cur = String::with_capacity(out.len());
        let mut rest = out.as_str();
        while let Some(pos) = rest.find(hdr) {
            cur.push_str(&rest[..pos + hdr.len()]);
            let mut after = &rest[pos + hdr.len()..];
            let ws_len = after.bytes().take_while(|b| *b == b' ' || *b == b'\t').count();
            cur.push_str(&after[..ws_len]);
            after = &after[ws_len..];
            // If header is Authorization: Bearer ..., keep the scheme word and redact the credential.
            if hdr.ends_with(':') {
                for sch in ["Bearer ", "bearer ", "Basic ", "basic "] {
                    if let Some(a2) = after.strip_prefix(sch) {
                        cur.push_str(sch);
                        after = a2;
                        break;
                    }
                }
            }
            let tok_len = after.bytes().take_while(|b| is_token_char(*b)).count();
            if tok_len >= 8 {
                cur.push_str("[REDACTED]");
                rest = &after[tok_len..];
            } else {
                rest = after;
            }
        }
        cur.push_str(rest);
        out = cur;
    }
    out
}

/// Appends a line to the app log if `level` passes the threshold.
/// Uses `try_lock()` so logging from a panic hook or re-entrant path can never deadlock.
pub fn log(level: Level, text: &str) {
    if threshold().is_none_or(|t| level < t) {
        return;
    }
    let _guard = match LOG_LOCK.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return,
    };
    let dir = logs_dir();
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let path = dir.join("modeldive.log");
    if std::fs::metadata(&path).map(|m| m.len() > MAX_LOG).unwrap_or(false) {
        let _ = modeldive_core::map::atomic_replace(&path, &dir.join("modeldive.log.1"));
    }
    let safe = redact(text).replace(['\n', '\r'], " | ");
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
        let _ = writeln!(f, "{} {} {}", unix_now(), level.name(), safe);
    }
}

fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// The text of one crash report (redacted; also used by tests).
pub fn report(message: &str, location: &str, thread: &str, backtrace: &str) -> String {
    let raw = format!(
        "ModelDive crash report\nversion: {}\nos: {} {}\ntime (unix): {}\nthread: {}\nlocation: {}\nmessage: {}\n\nbacktrace:\n{}\n",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
        unix_now(),
        thread,
        location,
        message,
        backtrace
    );
    redact(&raw)
}

/// Writes a report into `dir` and prunes old ones; returns the file written.
pub fn write_report(dir: &std::path::Path, text: &str) -> Option<PathBuf> {
    std::fs::create_dir_all(dir).ok()?;
    let seq = REPORT_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = dir.join(format!("crash-{}-{}-{seq}.log", unix_now(), std::process::id()));
    std::fs::write(&path, text).ok()?;
    let mut old: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("crash-") && n.ends_with(".log")))
        .collect();
    old.sort();
    let extra = old.len().saturating_sub(KEEP);
    for p in old.into_iter().take(extra) {
        let _ = std::fs::remove_file(p);
    }
    Some(path)
}

/// Installs the crash-report panic hook (once; later calls do nothing).
pub fn install() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        modeldive_core::log::set_sink(|level, text| {
            let level = match level {
                modeldive_core::log::Level::Debug => Level::Debug,
                modeldive_core::log::Level::Info => Level::Info,
                modeldive_core::log::Level::Warn => Level::Warn,
                modeldive_core::log::Level::Error => Level::Error,
            };
            log(level, text);
        });
        // Read before this session can write a report of its own.
        let _ = pending();
        let default = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let message = info.payload().downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| info.payload().downcast_ref::<String>().cloned()).unwrap_or_else(|| "(no message)".into());
            // `modeldive … | head`: the reader of a command's output went away. Not a crash.
            if message.starts_with("failed printing to std") {
                return;
            }
            let location = info.location().map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column())).unwrap_or_default();
            let thread = std::thread::current().name().unwrap_or("unnamed").to_string();
            let bt = std::backtrace::Backtrace::force_capture().to_string();
            if let Some(p) = write_report(&logs_dir(), &report(&message, &location, &thread, &bt)) {
                eprintln!("ModelDive: crash report written to {}", p.display());
            }
            log(Level::Error, &format!("panic at {location}: {message}"));
            default(info);
        }));
    });
}

/// When a report was written: the unix seconds in its name.
fn report_time(p: &std::path::Path) -> Option<u64> {
    p.file_name()?.to_str()?.strip_prefix("crash-")?.split('-').next()?.parse().ok()
}

/// The newest report in `dir` newer than the one last marked seen there.
pub fn unseen_in(dir: &std::path::Path) -> Option<PathBuf> {
    let seen: u64 = std::fs::read_to_string(dir.join("crash-seen")).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0);
    std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "log"))
        .filter_map(|p| Some((report_time(&p)?, p)))
        .filter(|(t, _)| *t > seen)
        .max()
        .map(|(_, p)| p)
}

/// Mark every report in `dir` up to `report` seen.
pub fn mark_seen_in(dir: &std::path::Path, report: &std::path::Path) {
    if let Some(t) = report_time(report) {
        let _ = modeldive_core::map::atomic_write(&dir.join("crash-seen"), t.to_string().as_bytes());
    }
}

static PENDING: Mutex<Option<Option<PathBuf>>> = Mutex::new(None);

/// The previous session's crash report, if it crashed and the notice was not dismissed yet.
/// Looked up once per run (at `install()`), so this session's own reports never show here.
pub fn pending() -> Option<PathBuf> {
    let mut g = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_with(|| unseen_in(&logs_dir())).clone()
}

/// The notice was read: do not show it again for this report.
pub fn dismiss() {
    let mut g = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(Some(p)) = g.as_ref() {
        mark_seen_in(&logs_dir(), p);
    }
    *g = Some(None);
}

/// Show a file in the system's file manager (Finder selects it).
pub fn reveal(path: &std::path::Path) {
    #[cfg(target_os = "macos")]
    let mut c = {
        let mut c = std::process::Command::new("open");
        c.arg("-R").arg(path);
        c
    };
    #[cfg(windows)]
    let mut c = {
        use std::os::windows::process::CommandExt;
        let mut c = std::process::Command::new("explorer");
        let clean = path.display().to_string().replace('"', "");
        c.raw_arg(format!("/select,\"{clean}\""));
        c
    };
    #[cfg(all(unix, not(target_os = "macos")))]
    let mut c = {
        let mut c = std::process::Command::new("xdg-open");
        c.arg(path.parent().unwrap_or(path));
        c
    };
    if let Err(e) = c.spawn() {
        log(Level::Warn, &format!("could not show {}: {e}", path.display()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_newest_unseen_report_is_pending_until_marked() {
        let dir = std::env::temp_dir().join(format!("modeldive-crash-seen-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(unseen_in(&dir).is_none());
        std::fs::write(dir.join("crash-100-1.log"), "a").unwrap();
        std::fs::write(dir.join("crash-200-2.log"), "b").unwrap();
        std::fs::write(dir.join("modeldive.log"), "not a report").unwrap();
        let p = unseen_in(&dir).unwrap();
        assert!(p.ends_with("crash-200-2.log"));
        mark_seen_in(&dir, &p);
        assert!(unseen_in(&dir).is_none());
        std::fs::write(dir.join("crash-300-3-0.log"), "c").unwrap();
        assert!(unseen_in(&dir).unwrap().ends_with("crash-300-3-0.log"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn levels_parse_with_warn_default() {
        assert_eq!(parse_level(""), Some(Level::Warn));
        assert_eq!(parse_level("DEBUG"), Some(Level::Debug));
        assert_eq!(parse_level("off"), None);
        assert!(Level::Error > Level::Warn && Level::Info > Level::Debug);
    }

    #[test]
    fn reports_are_written_unique_redacted_and_pruned() {
        let dir = std::env::temp_dir().join(format!("modeldive-crash-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for i in 0..KEEP + 3 {
            std::fs::write(dir.join(format!("crash-0000{i:04}-1.log")), "x").unwrap();
        }
        let r1 = report("boom sk-1234567890abcdef hf_abcdefghijklmnop Bearer secret_token_value", "a.rs:1:2", "main", "bt");
        assert!(!r1.contains("1234567890abcdef"), "{r1}");
        assert!(!r1.contains("abcdefghijklmnop"), "{r1}");
        assert!(!r1.contains("secret_token_value"), "{r1}");
        let p1 = write_report(&dir, &r1).unwrap();
        let p2 = write_report(&dir, &r1).unwrap();
        assert_ne!(p1, p2, "same-second reports must have unique filenames");
        let text = std::fs::read_to_string(&p1).unwrap();
        assert!(text.contains("location: a.rs:1:2"));
        let n = std::fs::read_dir(&dir).unwrap().count();
        assert_eq!(n, KEEP);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
