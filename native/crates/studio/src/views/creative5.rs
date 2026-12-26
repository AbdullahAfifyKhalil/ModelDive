//! Pages that measure behaviour: What-if lab, Red-team bench and Watch mode, one file each, with
//! the small drawing helpers they share.

#[path = "bench_cli.rs"]
mod bench_cli;
#[path = "depth_parts.rs"]
pub mod depth_parts;
#[path = "redteam.rs"]
pub mod redteam;
#[path = "watching.rs"]
mod watching;
#[path = "whatif.rs"]
mod whatif;

pub use bench_cli::{answer_probe, next_probs, refuses, score, shift, suite_scores, top_k, RedRow, PROBES, SUITE_KEYS};
pub use redteam::RedTeam;
pub use watching::{watch_loop, Watch, WatchRun, Watcher};
pub use whatif::WhatIf;
