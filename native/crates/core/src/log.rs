//! The levelled log, for every crate: lines go to the sink the app installs (`studio::crash`
//! writes `<settings>/logs/modeldive.log`, filtered by `MODELDIVE_LOG`). With no sink (tools,
//! tests) warnings and errors go to standard error. Developer diagnostics that an env switch
//! asks for (`MODELDIVE_HTTP_LOG`, `MODELDIVE_BUSY_LOG`, …) go through `diag`, which also prints
//! them, as before.

use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Debug,
    Info,
    Warn,
    Error,
}

type Sink = fn(Level, &str);
static SINK: OnceLock<Sink> = OnceLock::new();

/// Install where log lines go (once; the first call wins).
pub fn set_sink(f: Sink) {
    let _ = SINK.set(f);
}

/// Log a line; `echo` also prints it to standard error.
pub fn emit(level: Level, text: &str, echo: bool) {
    match SINK.get() {
        Some(f) => f(level, text),
        None if level >= Level::Warn && !echo => eprintln!("{text}"),
        None => {}
    }
    if echo {
        eprintln!("{text}");
    }
}

pub fn warn(text: &str) {
    emit(Level::Warn, text, false);
}

pub fn info(text: &str) {
    emit(Level::Info, text, false);
}

/// A developer diagnostic switched on by an env variable: printed, and logged at debug level.
pub fn diag(text: &str) {
    emit(Level::Debug, text, true);
}
