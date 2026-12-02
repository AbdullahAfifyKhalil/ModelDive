//! Crash reports and the app log, both local files under `<settings folder>/logs/`.
//!
//! - `install()` sets a panic hook that writes `crash-<unix seconds>-<pid>.log` (message, place,
//!   thread, version, OS, backtrace) and then runs the default hook, so a terminal still shows the
//!   panic. Only the newest `KEEP` reports are kept. Nothing is ever sent anywhere.
//! - `log(level, text)` appends one line to `modeldive.log` when `level` is at or above the
//!   threshold set by `MODELDIVE_LOG` (`error`, `warn` (default), `info`, `debug`, `off`). The file
//!   rolls over to `modeldive.log.1` past `MAX_LOG` bytes. `install()` also routes
//!   `modeldive_core::log` (used by core, engine and the studio's diagnostics) here.
//! - `pending()`: the newest crash report not yet seen, for the "last session crashed" notice on
//!   the next launch (`shell::crash_notice`); `dismiss()` marks it seen (`logs/crash-seen`).

use std::io::Write;
use std::path::PathBuf;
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

/// Appends a line to the app log if `level` passes the threshold.
pub fn log(level: Level, text: &str) {
    if threshold().is_none_or(|t| level < t) {
        return;
    }
    let _guard = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = logs_dir();
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let path = dir.join("modeldive.log");
    if std::fs::metadata(&path).map(|m| m.len() > MAX_LOG).unwrap_or(false) {
        let _ = std::fs::rename(&path, dir.join("modeldive.log.1"));
    }
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
        let _ = writeln!(f, "{} {} {}", unix_now(), level.name(), text.replace('\n', " | "));
    }
}

fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// The text of one crash report (also used by the test).
pub fn report(message: &str, location: &str, thread: &str, backtrace: &str) -> String {
    format!(
        "ModelDive crash report\nversion: {}\nos: {} {}\ntime (unix): {}\nthread: {}\nlocation: {}\nmessage: {}\n\nbacktrace:\n{}\n",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
        unix_now(),
        thread,
        location,
        message,
        backtrace
    )
}

/// Writes a report into `dir` and prunes old ones; returns the file written.
pub fn write_report(dir: &std::path::Path, text: &str) -> Option<PathBuf> {
    std::fs::create_dir_all(dir).ok()?;
    let path = dir.join(format!("crash-{}-{}.log", unix_now(), std::process::id()));
    std::fs::write(&path, text).ok()?;
    let mut old: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("crash-") && n.ends_with(".log"))).collect();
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
    std::fs::read_dir(dir).ok()?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e == "log")).filter_map(|p| Some((report_time(&p)?, p))).filter(|(t, _)| *t > seen).max().map(|(_, p)| p)
}

/// Mark every report in `dir` up to `report` seen.
pub fn mark_seen_in(dir: &std::path::Path, report: &std::path::Path) {
    if let Some(t) = report_time(report) {
        let _ = std::fs::write(dir.join("crash-seen"), t.to_string());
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
    let mut c = if cfg!(target_os = "macos") {
        let mut c = std::process::Command::new("open");
        c.arg("-R").arg(path);
        c
    } else if cfg!(windows) {
        let mut c = std::process::Command::new("explorer");
        c.arg(format!("/select,{}", path.display()));
        c
    } else {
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
        std::fs::write(dir.join("crash-300-3.log"), "c").unwrap();
        assert!(unseen_in(&dir).unwrap().ends_with("crash-300-3.log"));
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
    fn reports_are_written_and_pruned() {
        let dir = std::env::temp_dir().join(format!("modeldive-crash-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for i in 0..KEEP + 3 {
            std::fs::write(dir.join(format!("crash-0000{i:04}-1.log")), "x").unwrap();
        }
        let p = write_report(&dir, &report("boom", "a.rs:1:2", "main", "bt")).unwrap();
        let text = std::fs::read_to_string(&p).unwrap();
        assert!(text.contains("message: boom") && text.contains("location: a.rs:1:2"));
        let n = std::fs::read_dir(&dir).unwrap().count();
        assert_eq!(n, KEEP);
        assert!(p.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
