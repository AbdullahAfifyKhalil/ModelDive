//! Weights tooling (the Convert tab): quantising to GGUF, importance matrices, quantisation
//! fidelity, dtype casts, shards, metadata edits, weight spectra, model merging and LoRA tools.
//! Everything streams one tensor at a time, so files larger than memory can be processed.

pub mod f16;
pub mod quants;
pub mod iq;
pub mod gguf_file;
pub mod hfquant;
pub mod exl2;
pub mod quip;
pub mod fidelity;
pub mod hfmeta;
pub mod imatrix;
pub mod input;
pub mod lora;
pub mod mlx_out;
pub mod output;
pub mod merge;
pub mod franken;
pub mod quantize;
pub mod spectra;
pub mod st_write;
pub mod tools;
pub mod ops;
