//! Reporting progress from long analyses, and noticing when the user cancels.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use modeldive_core::{Error, Json, Result};

#[derive(Clone, Default)]
pub struct Progress {
    cancelled: Arc<AtomicBool>,
    state: Arc<Mutex<(f64, String, Option<Json>)>>,
}

impl Progress {
    pub fn new() -> Progress {
        Progress::default()
    }

    /// Record how far along the work is. Fails once the user has cancelled, which stops the work.
    pub fn update(&self, fraction: f64, message: impl Into<String>) -> Result<()> {
        if self.cancelled.load(Ordering::Relaxed) {
            return Err(Error::new("Cancelled"));
        }
        let mut state = self.state.lock().unwrap();
        state.0 = fraction.clamp(0.0, 1.0);
        state.1 = message.into();
        Ok(())
    }

    /// Share something to show while the work goes on.
    pub fn publish(&self, partial: Json) {
        self.state.lock().unwrap().2 = Some(partial);
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    /// (fraction done, what is happening, the latest partial result).
    pub fn snapshot(&self) -> (f64, String, Option<Json>) {
        self.state.lock().unwrap().clone()
    }
}
