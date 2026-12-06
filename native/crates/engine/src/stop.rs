//! Stopping long engine calls; the flag itself lives in `modeldive_core::stop` so that network
//! reads in the core stop with the same cancel.
pub use modeldive_core::stop::*;
