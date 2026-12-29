//! The controls a frame drew, for the control–action audit: each widget records its kind and
//! label while recording is on, with the action it was bound to (`bind`, called by the app's
//! `act` helper just before the widget). Off by default, and then a widget only reads one cell.

use std::cell::{Cell, RefCell};

/// One control drawn.
#[derive(Debug, Clone)]
pub struct Control {
    pub kind: &'static str,
    pub label: String,
    /// The view action this control does (bound just before it was drawn), if any.
    pub action: Option<&'static str>,
}

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
    static LIST: RefCell<Vec<Control>> = const { RefCell::new(Vec::new()) };
    static NEXT: Cell<Option<&'static str>> = const { Cell::new(None) };
    static CUT: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static IN_VIEW: Cell<bool> = const { Cell::new(false) };
}

/// The app marks where a view draws (only its controls are recorded).
pub fn in_view(on: bool) {
    IN_VIEW.with(|v| v.set(on));
}

/// Start recording (clears what was recorded).
pub fn start() {
    ON.with(|o| o.set(true));
    LIST.with(|l| l.borrow_mut().clear());
    NEXT.with(|n| n.set(None));
}

/// Stop recording and hand back the controls.
pub fn stop() -> Vec<Control> {
    ON.with(|o| o.set(false));
    LIST.with(|l| std::mem::take(&mut *l.borrow_mut()))
}

/// Is recording on?
pub fn on() -> bool {
    ON.with(|o| o.get())
}

/// The next control drawn does this action.
pub fn bind(action: &'static str) {
    NEXT.with(|n| n.set(Some(action)));
}

/// The words of this button do not fit it, also a little smaller.
pub fn cut(label: &str) {
    if on() {
        CUT.with(|l| l.borrow_mut().push(label.to_string()));
    }
}

/// The buttons whose words were cut since the last call.
pub fn take_cut() -> Vec<String> {
    CUT.with(|l| std::mem::take(&mut *l.borrow_mut()))
}

/// A widget was drawn (widgets call this).
pub fn record(kind: &'static str, label: &str) {
    let action = NEXT.with(|n| n.take());
    if on() && IN_VIEW.with(|v| v.get()) {
        LIST.with(|l| l.borrow_mut().push(Control { kind, label: label.to_string(), action }));
    }
}
