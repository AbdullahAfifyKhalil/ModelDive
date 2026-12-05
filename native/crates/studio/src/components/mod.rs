//! The app's building blocks, shared by every view so spacing, sizes, wording and behaviour match:
//! the view header, empty / loading / error states, the prompt box, layer and head pickers, stat
//! chips and key–value pairs, the legend, the "Open in…" menu and glossary terms in running text.

pub mod act;
pub mod ask;
pub mod header;
pub mod help;
mod open_in;
mod pickers;
mod prompt;
pub mod remote;
mod states;
mod stats;
pub mod terms;
pub mod client_tokens;
pub mod tokens;
pub mod table;
pub mod playback;
pub mod recorder;

pub use header::{header, header_actions};
pub use open_in::{open_in_menu, width as open_in_width, OpenIn};
pub use pickers::{head_picker, layer_slider, segmented, segmented_fit, segmented_width};
pub use prompt::prompt_box;
pub use states::{empty, error, error_retry, need_engine, working};
pub use stats::{button_width, chips, legend, pairs, pairs_ask, stat, stat_link};
