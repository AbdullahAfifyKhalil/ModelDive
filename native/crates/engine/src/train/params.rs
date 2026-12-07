//! Named trainable tensors, their gradients, initialisation, and checkpoints.

use std::path::Path;
use std::sync::Arc;

use modeldive_core::{Error, Json, Result};

use super::tape::{Grads, Id, Tape};

/// A small seedable generator shared with the PyTorch parity scripts (SplitMix64).
#[derive(Debug, Clone)]
pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1) with 24 bits.
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n.max(1) as u64) as usize
    }
    /// Standard normal (Box–Muller).
    pub fn normal(&mut self) -> f32 {
        let u1 = (self.uniform() as f64).max(1e-12);
        let u2 = self.uniform() as f64;
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
    /// Fisher–Yates permutation of 0..n (the parity scripts reproduce it).
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut p: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = self.below(i + 1);
            p.swap(i, j);
        }
        p
    }
}

#[derive(Debug, Clone)]
pub struct Param {
    pub name: String,
    pub shape: Vec<usize>,
    pub value: Arc<Vec<f32>>,
    pub grad: Vec<f32>,
    pub trainable: bool,
    /// Excluded from weight decay (biases and norm weights, as most recipes do).
    pub no_decay: bool,
}

#[derive(Debug, Clone, Default)]
pub struct Params {
    pub list: Vec<Param>,
}

impl Params {
    pub fn add(&mut self, name: &str, shape: &[usize], value: Vec<f32>) -> usize {
        assert_eq!(value.len(), shape.iter().product::<usize>(), "{name}: value does not fit {shape:?}");
        let no_decay = shape.len() == 1;
        self.list.push(Param { name: name.to_string(), shape: shape.to_vec(), grad: Vec::new(), value: Arc::new(value), trainable: true, no_decay });
        self.list.len() - 1
    }
    /// PyTorch's default `nn.Linear` / `nn.Conv` initialisation: uniform(±1/√fan_in) for weights
    /// (kaiming_uniform with a=√5) and biases.
    pub fn uniform(&mut self, name: &str, shape: &[usize], fan_in: usize, rng: &mut Rng) -> usize {
        let bound = 1.0 / (fan_in.max(1) as f32).sqrt();
        let n: usize = shape.iter().product();
        let v = (0..n).map(|_| (rng.uniform() * 2.0 - 1.0) * bound).collect();
        self.add(name, shape, v)
    }
    pub fn normal(&mut self, name: &str, shape: &[usize], std: f32, rng: &mut Rng) -> usize {
        let n: usize = shape.iter().product();
        let v = (0..n).map(|_| rng.normal() * std).collect();
        self.add(name, shape, v)
    }
    pub fn constant(&mut self, name: &str, shape: &[usize], c: f32) -> usize {
        let n: usize = shape.iter().product();
        self.add(name, shape, vec![c; n])
    }
    pub fn index(&self, name: &str) -> Option<usize> {
        self.list.iter().position(|p| p.name == name)
    }
    pub fn count(&self) -> usize {
        self.list.iter().map(|p| p.value.len()).sum()
    }
    pub fn trainable_count(&self) -> usize {
        self.list.iter().filter(|p| p.trainable).map(|p| p.value.len()).sum()
    }
    /// Put parameter `i` on the tape (shared, no copy).
    pub fn on(&self, tape: &mut Tape, i: usize) -> Id {
        let p = &self.list[i];
        tape.shared(p.value.clone(), &p.shape, p.trainable, Some(i))
    }
    /// Adds the tape's parameter gradients (scaled) into the stored gradients.
    pub fn accumulate(&mut self, tape: &Tape, grads: &mut Grads, scale: f32) {
        for id in 0..tape.len() {
            let Some(i) = tape.param_of[id] else { continue };
            let Some(g) = grads.take(id) else { continue };
            let p = &mut self.list[i];
            if p.grad.len() != p.value.len() {
                p.grad = vec![0f32; p.value.len()];
            }
            p.grad.iter_mut().zip(&g).for_each(|(a, b)| *a += b * scale);
        }
    }
    pub fn zero_grad(&mut self) {
        for p in &mut self.list {
            p.grad.iter_mut().for_each(|g| *g = 0.0);
        }
    }
    /// Multiplies every stored gradient by `scale`.
    pub fn scale_grads(&mut self, scale: f32) {
        for p in &mut self.list {
            p.grad.iter_mut().for_each(|g| *g *= scale);
        }
    }
    /// True when every trainable parameter's gradient is finite (no NaN or Inf).
    pub fn grads_finite(&self) -> bool {
        self.list.iter().filter(|p| p.trainable).all(|p| p.grad.iter().all(|g| g.is_finite()))
    }
    /// Global gradient norm. Returns NaN/Inf if any gradient is non-finite.
    pub fn grad_norm(&self) -> f32 {
        let mut sum = 0f64;
        for g in self.list.iter().flat_map(|p| p.grad.iter()) {
            if !g.is_finite() {
                return if g.is_nan() { f32::NAN } else { f32::INFINITY };
            }
            sum += (*g as f64) * (*g as f64);
        }
        sum.sqrt() as f32
    }
    /// PyTorch's `clip_grad_norm_`: returns the norm before clipping.
    /// Does not scale when the norm is non-finite (preventing `Inf * 0.0 -> NaN`).
    pub fn clip_grad_norm(&mut self, max: f32) -> f32 {
        let total = self.grad_norm();
        if !total.is_finite() {
            return total;
        }
        if max > 0.0 && max.is_finite() {
            let coef = (max / (total + 1e-6)).min(1.0);
            if coef < 1.0 {
                for p in &mut self.list {
                    p.grad.iter_mut().for_each(|g| *g *= coef);
                }
            }
        }
        total
    }
    pub fn save(&self, path: &Path, extra: &[(String, Vec<usize>, Vec<f32>)], metadata: &[(&str, &str)]) -> Result<()> {
        let mut t: Vec<(String, Vec<usize>, &[f32])> = self.list.iter().map(|p| (p.name.clone(), p.shape.clone(), &p.value[..])).collect();
        for (n, s, v) in extra {
            t.push((n.clone(), s.clone(), v));
        }
        crate::interp::write_safetensors(path, &t, metadata)
    }
    /// Loads values by name from any weights file the readers know; returns names not found.
    pub fn load(&mut self, path: &Path) -> Result<(Vec<String>, Json)> {
        let src = modeldive_core::readers::open(path)?;
        let names: std::collections::HashSet<String> = src.tensors().iter().map(|t| t.name.clone()).collect();
        let mut missing = Vec::new();
        for p in &mut self.list {
            if !names.contains(&p.name) {
                missing.push(p.name.clone());
                continue;
            }
            let v = src.read(&p.name)?;
            if v.data.len() != p.value.len() {
                return Err(Error::new(format!("{}: the file has {} values, the model wants {:?}", p.name, v.data.len(), p.shape)));
            }
            p.value = Arc::new(v.data);
        }
        Ok((missing, src.metadata()))
    }
}

/// Reads every tensor of a safetensors file as f32 (name → (shape, values)).
pub fn read_all(path: &Path) -> Result<Vec<(String, Vec<usize>, Vec<f32>)>> {
    let src = modeldive_core::readers::open(path)?;
    let mut out = Vec::new();
    for t in src.tensors() {
        let v = src.read(&t.name)?;
        out.push((t.name.clone(), t.shape.iter().map(|&s| s as usize).collect(), v.data));
    }
    Ok(out)
}
