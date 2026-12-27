//! ModelDive's core: opens model files of every common format and reads their tensors.
//!
//! Nothing in a model file is ever executed. Headers are parsed by our own code, and tensor values
//! are read on demand, a range at a time, so opening a model of any size is instant.

pub mod bio;
pub mod bio_bin;
pub mod bio_db;
pub mod bio_h5ad;
pub mod bio_index;
pub mod bio_mzml;
pub mod blob;
pub mod codec;
pub mod edited;
pub mod datasets;
pub mod datatk;
pub mod dtype;
pub mod error;
pub mod json;
pub mod log;
pub mod layout;
pub mod map;
pub mod modality;
pub mod ollama;
pub mod quip;
pub mod readers;
pub mod remote;
pub mod source;
pub mod stop;
pub mod summary;
pub mod tokens;

pub use dtype::Storage;
pub use error::{Error, Result};
pub use json::Json;
pub use map::{atomic_replace, atomic_write, safe_rel_path};
pub use readers::open;
pub use source::{Source, TensorInfo, Values};
