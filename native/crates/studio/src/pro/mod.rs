//! Pro tools, round two of ROADMAP E: calibration and robustness of predictions (E21, with the
//! bring-your-own predictions file of E16 and a confident-mistakes list from E15) and the
//! deployment advisor (E17). Used by the views, the CLI and the catalog alike.

pub mod calibration;
pub mod deploy;
pub mod arena;
pub mod eval;
pub mod failures;
pub mod profile;
pub mod runs;
pub mod datalink;
pub mod plugins;
