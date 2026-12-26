//! Training: reverse-mode autograd on a tape (`tape`), parameters and checkpoints (`params`),
//! optimisers and schedules (`optim`), trainable networks (`nets`), the run loop (`run`), and
//! exact gradients through loaded language models for interpretability (`engine_grad`).

pub mod engine_grad;
pub mod finetune;
pub mod keys;
pub mod llm;
pub mod lora;
pub mod nets;
pub mod optim;
pub mod params;
pub mod run;
pub mod tape;

#[cfg(test)]
mod gradcheck;
