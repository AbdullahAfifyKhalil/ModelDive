//! Stopping long engine calls. A caller that can be cancelled installs its flag on the thread that
//! runs the call (`install`); the engine's long loops (every layer of a forward pass, every node of
//! a network, every decoding step) call `check`, which fails with "Cancelled" once the flag is set.
//! Calls made without a flag never stop early.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

thread_local! {
    static FLAG: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

/// Removes the flag again when dropped.
pub struct Installed(Option<Arc<AtomicBool>>);

impl Drop for Installed {
    fn drop(&mut self) {
        let old = self.0.take();
        FLAG.with(|f| *f.borrow_mut() = old);
    }
}

/// Make `flag` stop engine calls on this thread until the guard is dropped.
pub fn install(flag: Arc<AtomicBool>) -> Installed {
    Installed(FLAG.with(|f| f.borrow_mut().replace(flag)))
}

/// This thread's flag, to install on helper threads working for the same call.
pub fn current() -> Option<Arc<AtomicBool>> {
    FLAG.with(|f| f.borrow().clone())
}

/// Whether the call running on this thread was asked to stop.
pub fn requested() -> bool {
    FLAG.with(|f| f.borrow().as_ref().is_some_and(|a| a.load(Ordering::Relaxed)))
}

/// `Err("Cancelled")` once the call running on this thread was asked to stop.
pub fn check() -> crate::Result<()> {
    if requested() {
        Err(crate::Error::new("Cancelled"))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_set_flag_stops_only_its_own_thread() {
        let flag = Arc::new(AtomicBool::new(false));
        let guard = install(flag.clone());
        assert!(check().is_ok());
        flag.store(true, Ordering::Relaxed);
        assert!(check().is_err());
        assert!(std::thread::spawn(|| check().is_ok()).join().unwrap_or(false));
        drop(guard);
        assert!(check().is_ok());
    }
}
