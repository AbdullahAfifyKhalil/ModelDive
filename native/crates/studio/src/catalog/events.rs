//! "Something the API can see changed": the owner bumps a counter when a call ran, a task
//! ended, the open model or the Workspace changed; MCP resource watchers wait on it instead of
//! polling (with a slow fallback for changes made elsewhere, such as a view finishing work).

use std::sync::{Condvar, Mutex};
use std::time::Duration;

static STATE: Mutex<u64> = Mutex::new(0);
static READY: Condvar = Condvar::new();

pub fn bump() {
    if let Ok(mut n) = STATE.lock() {
        *n = n.wrapping_add(1);
    }
    READY.notify_all();
}

pub fn now() -> u64 {
    STATE.lock().map(|n| *n).unwrap_or(0)
}

/// Wait until the counter moves past `seen` (or `timeout`); returns the counter.
pub fn wait(seen: u64, timeout: Duration) -> u64 {
    let Ok(g) = STATE.lock() else { return seen };
    match READY.wait_timeout_while(g, timeout, |n| *n == seen) {
        Ok((g, _)) => *g,
        Err(_) => seen,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn wakes_on_bump() {
        let s = super::now();
        let t = std::thread::spawn(move || super::wait(s, std::time::Duration::from_secs(5)));
        std::thread::sleep(std::time::Duration::from_millis(20));
        super::bump();
        assert_ne!(t.join().unwrap_or(s), s);
    }
}
