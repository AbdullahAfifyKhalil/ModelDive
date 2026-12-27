//! The model on the table: a behaviour turned down or pushed with a brush over the layers, layers
//! left out, and what that does, read from the loaded model before any copy is written. The same
//! `Cut` gives the runtime controls for the try and the steps that write the copy.

use modeldive_core::Result;

use super::direction::{unit, DirEdit};
use super::eval::{log_softmax, logits};
use super::Step;
use crate::inspect::{self, Flow, Sampling, Session};
use crate::measure::Scale;
use crate::model::{Controls, Model};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Tool {
    /// Take the behaviour out of what the layers write (strength 1 = all of it, 2 = turned round).
    #[default]
    Remove,
    /// Add the behaviour as a constant, shared out over the layers under the brush.
    Push,
}

/// How much of the brush lies on each layer: 1 at the centre, falling off like a bell.
pub fn bell(layers: usize, centre: f32, radius: f32) -> Vec<f32> {
    let r = radius.max(0.05);
    (0..layers).map(|l| (-((l as f32 - centre) / r).powi(2) / 2.0).exp()).map(|v| if v < 0.02 { 0.0 } else { v }).collect()
}

#[derive(Debug, Clone, Default)]
pub struct Cut {
    pub tool: Tool,
    /// The behaviour's direction after each layer (mean with − mean without, not made unit).
    pub dirs: Vec<Vec<f32>>,
    /// The layer whose direction `Remove` takes out everywhere.
    pub from: usize,
    pub centre: f32,
    pub radius: f32,
    pub strength: f32,
    pub attention: bool,
    pub mlp: bool,
    pub keep_norm: bool,
    /// Layers left out altogether.
    pub off: Vec<usize>,
}

impl Cut {
    /// Per layer: the share taken out (`Remove`) or the share of the direction added (`Push`).
    pub fn amounts(&self) -> Vec<f32> {
        let b = bell(self.dirs.len(), self.centre, self.radius);
        let k = match self.tool {
            Tool::Remove => self.strength,
            Tool::Push => self.strength / b.iter().sum::<f32>().max(1e-6),
        };
        b.iter().map(|v| v * k).collect()
    }

    pub fn touches(&self) -> bool {
        !self.off.is_empty() || (self.strength.abs() > 1e-4 && !self.dirs.is_empty() && (self.tool == Tool::Push || self.attention || self.mlp))
    }

    pub fn steps(&self) -> Vec<Step> {
        let mut out = Vec::new();
        let a: Vec<(usize, f32)> = self.amounts().into_iter().enumerate().filter(|(l, v)| v.abs() > 1e-4 && !self.off.contains(l)).collect();
        match self.tool {
            _ if a.is_empty() => {}
            Tool::Remove if self.attention || self.mlp => {
                if let Some(d) = self.dirs.get(self.from) {
                    out.push(Step::Direction(DirEdit::Brush { dir: d.clone(), scales: a.iter().map(|(l, v)| (*l, 1.0 - v)).collect(), attention: self.attention, mlp: self.mlp, keep_norm: self.keep_norm }));
                }
            }
            Tool::Remove => {}
            Tool::Push => out.extend(a.iter().map(|(l, v)| Step::Bias { layer: *l, vector: self.dirs[*l].iter().map(|x| x * v).collect(), llama: false })),
        }
        if !self.off.is_empty() {
            out.push(Step::Remove { layers: self.off.clone() });
        }
        out
    }

    pub fn controls(&self) -> Controls {
        let mut c = Controls::default();
        for s in self.steps() {
            match s {
                Step::Direction(d) => c.projections.extend(DirEdit::controls(&[d]).projections),
                Step::Bias { layer, vector, .. } => c.steering.push((layer, vector, 1.0)),
                Step::Remove { layers } => {
                    c.silenced_attention.extend(&layers);
                    c.silenced_feed_forward.extend(&layers);
                }
                _ => {}
            }
        }
        c
    }

    /// The same cut along directions that mean nothing, equally long: what any cut of this size does.
    pub fn at_random(&self, seed: u64) -> Cut {
        let mut c = self.clone();
        c.dirs = self.dirs.iter().enumerate().map(|(l, d)| crate::measure::random_direction(d, seed + l as u64)).collect();
        c
    }
}

/// One answer written under some controls and read by the untouched model.
#[derive(Debug, Clone, Default)]
pub struct Answer {
    pub tokens: Vec<u32>,
    /// +1 like the texts with the behaviour, −1 like those without it.
    pub leans: f32,
}

/// `reader`: the untouched model, the scale and the layer the answer is read at.
pub fn answer(model: &Model, c: &Controls, prompt: &[u32], reader: Option<(&Model, &Scale, usize)>, max: usize, stop: &[u32], on: &mut dyn FnMut(&[u32]) -> bool) -> Result<Answer> {
    let mut s = Session::new(model);
    s.controls = c.clone();
    let mut tokens = Vec::new();
    s.generate(prompt, &Sampling::greedy(), max, stop, |t| {
        tokens.push(t.token);
        if on(&tokens) { Flow::Continue } else { Flow::Stop }
    })?;
    let mut all = prompt.to_vec();
    all.extend_from_slice(&tokens);
    let leans = match reader {
        Some((m, scale, layer)) if !tokens.is_empty() => scale.read(m, layer, &all, prompt.len())?,
        _ => f32::NAN,
    };
    Ok(Answer { tokens, leans })
}

/// The untouched model on ordinary text, kept so that every try is compared with the same thing.
pub struct Healthy {
    texts: Vec<Vec<u32>>,
    logits: Vec<Vec<f32>>,
    pub perplexity: f64,
}

/// What a cut costs elsewhere.
#[derive(Debug, Clone, Copy, Default)]
pub struct Harm {
    pub perplexity: f64,
    /// Mean KL(original ‖ cut) over the words of ordinary text, in nats.
    pub kl: f64,
    /// Share of places where the first choice of next word stayed the same.
    pub same: f64,
}

fn nll(l: &[f32], ids: &[u32], v: usize) -> f64 {
    let n = ids.len().saturating_sub(1).max(1) as f64;
    (0..ids.len().saturating_sub(1)).map(|i| -log_softmax(&l[i * v..(i + 1) * v])[ids[i + 1] as usize]).sum::<f64>() / n
}

impl Healthy {
    pub fn new(model: &Model, texts: Vec<Vec<u32>>) -> Result<Healthy> {
        let none = Controls::default();
        let logits: Vec<Vec<f32>> = texts.iter().map(|t| logits(model, t, &none)).collect::<Result<_>>()?;
        let perplexity = (logits.iter().zip(&texts).map(|(l, t)| nll(l, t, model.vocab)).sum::<f64>() / texts.len().max(1) as f64).exp();
        Ok(Healthy { texts, logits, perplexity })
    }

    pub fn harm(&self, model: &Model, c: &Controls) -> Result<Harm> {
        let v = model.vocab;
        let (mut loss, mut kl, mut same, mut n) = (0f64, 0f64, 0usize, 0usize);
        for (t, base) in self.texts.iter().zip(&self.logits) {
            let l = logits(model, t, c)?;
            loss += nll(&l, t, v);
            for i in 0..t.len() {
                let (a, b) = (&base[i * v..(i + 1) * v], &l[i * v..(i + 1) * v]);
                kl += log_softmax(a).iter().zip(log_softmax(b)).map(|(p, q)| p.exp() * (p - q)).sum::<f64>().max(0.0);
                same += usize::from(inspect::argmax(a) == inspect::argmax(b));
                n += 1;
            }
        }
        Ok(Harm { perplexity: (loss / self.texts.len().max(1) as f64).exp(), kl: kl / n.max(1) as f64, same: same as f64 / n.max(1) as f64 })
    }
}

/// How closely each layer's direction points the way layer `to`'s does (−1…1).
pub fn agreement(dirs: &[Vec<f32>], to: usize) -> Vec<f32> {
    let Some(u) = dirs.get(to).map(|d| unit(d)) else { return Vec::new() };
    dirs.iter().map(|d| unit(d).iter().zip(&u).map(|(a, b)| a * b).sum()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_brush_is_strongest_at_its_centre_and_ends() {
        let b = bell(12, 5.0, 1.5);
        assert_eq!(b[5], 1.0);
        assert!(b[4] < 1.0 && (b[4] - b[6]).abs() < 1e-6 && b[0] == 0.0 && b[11] == 0.0);
    }

    #[test]
    fn a_push_shares_its_strength_out() {
        let c = Cut { tool: Tool::Push, dirs: vec![vec![1.0, 0.0]; 8], centre: 3.0, radius: 2.0, strength: 4.0, ..Default::default() };
        assert!((c.amounts().iter().sum::<f32>() - 4.0).abs() < 1e-4);
        assert!(!Cut { strength: 0.0, ..c.clone() }.touches());
        assert!(Cut { strength: 0.0, off: vec![2], ..c }.touches());
    }
}
