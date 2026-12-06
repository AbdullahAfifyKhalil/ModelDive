//! Round nine: one setting for the text on parts in 3-D, shared by the desktop's 3-D views and
//! every headset or browser page — all labels (with collision culling), only the label of the
//! part being pointed at, chosen, pinned or in focus, or none. The app holds it (one small file
//! in its settings folder, written when it changes); the page reads it from the scene state
//! (`state.labels`) and changes it with a `labels` message or the Headset view's `labels`
//! action; the desktop's 3-D views read `mode()`.

use std::sync::atomic::{AtomicU8, Ordering};

use crate::lang::mark;

/// The modes, by their stored names.
pub const MODES: [&str; 3] = ["all", "hover", "off"];
/// What people read for each mode.
pub const TITLES: [&str; 3] = [mark("Labels: all"), mark("Labels: on hover and selection"), mark("Labels: off")];

/// 255 = not read from the settings folder yet.
static MODE: AtomicU8 = AtomicU8::new(255);

fn file() -> std::path::PathBuf {
    crate::settings::dir().join("xr_labels")
}

/// The mode in effect: index into `MODES` (0 = all, the default).
pub fn mode() -> usize {
    let m = MODE.load(Ordering::Relaxed);
    if m != 255 {
        return m as usize;
    }
    let stored = std::fs::read_to_string(file()).ok().and_then(|s| parse(s.trim())).unwrap_or(0);
    MODE.store(stored as u8, Ordering::Relaxed);
    stored
}

pub fn name() -> &'static str {
    MODES[mode().min(2)]
}

pub fn parse(s: &str) -> Option<usize> {
    MODES.iter().position(|m| *m == s)
}

/// Set the mode by name ("next" cycles); `None` when the name is not a mode. Saved at once.
pub fn set(to: &str) -> Option<usize> {
    let m = if to == "next" { (mode() + 1) % MODES.len() } else { parse(to)? };
    if MODE.swap(m as u8, Ordering::Relaxed) != m as u8 {
        let f = file();
        if let Some(d) = f.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let _ = std::fs::write(f, MODES[m]);
    }
    Some(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_parse_and_cycle() {
        assert_eq!(parse("all"), Some(0));
        assert_eq!(parse("hover"), Some(1));
        assert_eq!(parse("off"), Some(2));
        assert_eq!(parse("sometimes"), None);
        // In memory only here (the file is the app's; other tests share the process).
        MODE.store(0, Ordering::Relaxed);
        assert_eq!(mode(), 0);
        MODE.store(2, Ordering::Relaxed);
        assert_eq!((mode() + 1) % MODES.len(), 0, "off cycles back to all");
        MODE.store(0, Ordering::Relaxed);
    }
}
