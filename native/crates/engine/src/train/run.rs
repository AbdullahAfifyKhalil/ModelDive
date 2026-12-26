//! A training run: recipe, data in memory, the step loop with gradient accumulation, clipping,
//! schedules, evaluation, sample predictions, per-layer statistics and checkpoints.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use modeldive_core::{bail, Error, Json, Result};

use super::nets::{Decoder, DecoderConfig, Layer, Stack};
use super::optim::{self, Optimizer, Schedule};
use super::params::{Params, Rng};
use super::tape::{Id, Tape};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    /// Class index per example (cross-entropy).
    Classify,
    /// Next-token prediction on token windows.
    Language,
    /// Real-valued targets (mean squared error).
    Regress,
}

impl Task {
    pub fn name(self) -> &'static str {
        match self {
            Task::Classify => "classify",
            Task::Language => "language",
            Task::Regress => "regress",
        }
    }
}

/// Examples in memory. Features are `n × prod(shape)`; for language, `tokens` holds `n` windows of
/// `shape[0] + 1` ids (inputs and shifted targets).
#[derive(Debug, Clone, Default)]
pub struct Examples {
    pub x: Vec<f32>,
    pub shape: Vec<usize>,
    pub y: Vec<i64>,
    pub yf: Vec<f32>,
    pub tokens: Vec<u32>,
    pub n: usize,
}

impl Examples {
    pub fn width(&self) -> usize {
        self.shape.iter().product()
    }
}

#[derive(Debug, Clone, Default)]
pub struct Data {
    pub task: Option<Task>,
    pub train: Examples,
    pub val: Examples,
    pub classes: usize,
    pub labels: Vec<String>,
    /// Images: (channels, height, width) when the features are pictures (augmentation applies).
    pub image: Option<(usize, usize, usize)>,
    pub name: String,
    /// What was done to the raw numbers, and what they are called: `features`, `mean`, `sd`,
    /// `target`, `classes` (and `target_mean`, `target_sd` for amounts). Saved with the network,
    /// so it can be used on raw values later.
    pub prep: Option<Json>,
}

#[derive(Debug, Clone)]
pub struct Recipe {
    pub opt: optim::Config,
    pub schedule: Schedule,
    pub warmup: usize,
    pub epochs: usize,
    pub batch: usize,
    pub accumulation: usize,
    pub clip: Option<f32>,
    pub seed: u64,
    /// Optional cap on optimiser steps (a short run).
    pub max_steps: Option<usize>,
    pub eval_every: usize,
    pub sample_every: usize,
    pub checkpoint_every: usize,
    /// Random crops (pad 4) and horizontal flips for pictures.
    pub augment: bool,
    pub shuffle: bool,
}

impl Default for Recipe {
    fn default() -> Self {
        Recipe { opt: optim::Config::default(), schedule: Schedule::Cosine, warmup: 0, epochs: 1, batch: 32, accumulation: 1, clip: Some(1.0), seed: 0, max_steps: None, eval_every: 50, sample_every: 100, checkpoint_every: 0, augment: false, shuffle: true }
    }
}

impl Recipe {
    pub fn from_json(j: &Json) -> Result<Recipe> {
        super::keys::check(j, &super::keys::RUN)?;
        let u = |k: &str, d: usize| j.get(k).and_then(Json::as_i64).map(|v| v.max(0) as usize).unwrap_or(d);
        let d = Recipe::default();
        Ok(Recipe {
            opt: optim::config_from(j)?,
            schedule: Schedule::from_name(j.get("schedule").and_then(Json::as_str).unwrap_or("cosine")),
            warmup: u("warmup", 0),
            epochs: u("epochs", 1).max(1),
            batch: u("batch", 32).max(1),
            accumulation: u("accumulation", 1).max(1),
            clip: match j.get("clip").and_then(Json::as_f64) {
                Some(c) if c > 0.0 => Some(c as f32),
                Some(_) => None,
                None => d.clip,
            },
            seed: u("seed", 0) as u64,
            max_steps: j.get("max_steps").and_then(Json::as_i64).filter(|&v| v > 0).map(|v| v as usize),
            eval_every: u("eval_every", d.eval_every),
            sample_every: u("sample_every", d.sample_every),
            checkpoint_every: u("checkpoint_every", 0),
            augment: j.get("augment").and_then(Json::as_bool).unwrap_or(false),
            shuffle: j.get("shuffle").and_then(Json::as_bool).unwrap_or(true),
        })
    }
    pub fn to_json(&self) -> Json {
        let mut j = modeldive_core::obj! {
            "optimizer" => self.opt.kind.name(), "lr" => self.opt.lr as f64, "momentum" => self.opt.momentum as f64,
            "nesterov" => self.opt.nesterov, "beta1" => self.opt.beta1 as f64, "beta2" => self.opt.beta2 as f64,
            "eps" => self.opt.eps as f64, "weight_decay" => self.opt.weight_decay as f64,
            "schedule" => self.schedule.name(), "warmup" => self.warmup, "epochs" => self.epochs, "batch" => self.batch,
            "accumulation" => self.accumulation, "clip" => self.clip.unwrap_or(0.0) as f64, "seed" => self.seed as i64,
            "eval_every" => self.eval_every, "sample_every" => self.sample_every, "checkpoint_every" => self.checkpoint_every,
            "augment" => self.augment, "shuffle" => self.shuffle,
        };
        if let Some(m) = self.max_steps {
            j.insert("max_steps", m);
        }
        j
    }
    /// Optimiser steps in the whole run.
    pub fn total_steps(&self, n_train: usize) -> usize {
        let micro = n_train.div_ceil(self.batch);
        let per_epoch = micro.div_ceil(self.accumulation);
        let all = per_epoch * self.epochs;
        self.max_steps.map_or(all, |m| m.min(all))
    }
}

#[derive(Debug, Clone)]
pub enum Net {
    Stack(Stack),
    Decoder(Decoder),
}

impl Net {
    /// Builds a network from a spec: `{"layers":[...], "input":[...]}` or a decoder config
    /// (`{"decoder": {hidden_size...}}`).
    pub fn from_spec(spec: &Json, params: &mut Params, rng: &mut Rng) -> Result<Net> {
        if let Some(c) = spec.get("decoder") {
            return Ok(Net::Decoder(Decoder::new(DecoderConfig::from_json(c)?, params, rng)));
        }
        let layers = spec.get("layers").and_then(Json::as_array).ok_or_else(|| Error::new("The network spec has no \"layers\""))?;
        let layers: Vec<Layer> = layers.iter().map(Layer::from_json).collect::<Result<_>>()?;
        let input = spec.get("input").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_i64).map(|v| v as usize).collect()).unwrap_or_default();
        Ok(Net::Stack(Stack::new(layers, input, params, rng)))
    }
    pub fn layer_names(&self) -> Vec<String> {
        match self {
            Net::Stack(s) => s.layers.iter().map(Layer::label).collect(),
            Net::Decoder(d) => (0..d.cfg.layers).map(|l| format!("Block {l}")).collect(),
        }
    }
}

/// Which "layer group" a parameter belongs to, for per-layer statistics.
pub fn group_of(name: &str) -> String {
    if let Some(rest) = name.strip_prefix("model.layers.") {
        return format!("Block {}", rest.split('.').next().unwrap_or(""));
    }
    if name.starts_with("model.embed") {
        return "Embedding".into();
    }
    if name.starts_with("lm_head") || name == "model.norm.weight" {
        return "Head".into();
    }
    name.split('.').next().unwrap_or(name).to_string()
}

#[derive(Debug, Clone, Default)]
pub struct LayerStat {
    pub name: String,
    pub grad_norm: f32,
    /// ‖Δw‖ / ‖w‖ for the last update.
    pub update_ratio: f32,
}

#[derive(Debug, Clone, Default)]
pub struct ActStat {
    pub name: String,
    pub mean: f32,
    pub std: f32,
    /// Share of values ≤ 0 (dead ReLUs show up here).
    pub zeros: f32,
}

#[derive(Debug, Clone, Default)]
pub struct StepEvent {
    pub step: usize,
    pub epoch: usize,
    pub loss: f32,
    pub lr: f32,
    pub grad_norm: f32,
    pub layers: Vec<LayerStat>,
    pub acts: Vec<ActStat>,
    pub seconds: f64,
    pub train_acc: Option<f32>,
}

#[derive(Debug, Clone, Default)]
pub struct EvalEvent {
    pub step: usize,
    pub loss: f32,
    pub accuracy: Option<f32>,
    /// Row = true class, column = predicted.
    pub confusion: Vec<Vec<u32>>,
    /// Generations on fixed prompts (token ids, prompt included).
    pub samples: Vec<Vec<u32>>,
}

#[derive(Debug, Clone)]
pub enum Event {
    Step(StepEvent),
    Eval(EvalEvent),
    Checkpoint { step: usize, path: PathBuf },
    Done { steps: usize, seconds: f64, stopped: bool },
}

/// Pause / stop switches shared with the UI thread.
#[derive(Debug, Default)]
pub struct Control {
    pub stop: AtomicBool,
    pub pause: AtomicBool,
}

pub struct Trainer {
    pub net: Net,
    pub params: Params,
    pub opt: Optimizer,
    pub recipe: Recipe,
    pub spec: Json,
    pub step: usize,
    /// Micro-batches already consumed (for resuming at the same place in the data).
    pub micro: usize,
    pub task: Task,
    /// Fixed prompts for language samples.
    pub prompts: Vec<Vec<u32>>,
    pub sample_tokens: usize,
    pub out_dir: Option<PathBuf>,
    /// `Data::prep` of the data it learned from.
    pub prep: Option<Json>,
}

impl Trainer {
    pub fn new(spec: &Json, recipe: Recipe, task: Task) -> Result<Trainer> {
        let mut params = Params::default();
        let mut rng = Rng::new(recipe.seed ^ 0x5eed_0000);
        let net = Net::from_spec(spec, &mut params, &mut rng)?;
        let opt = Optimizer::new(recipe.opt.clone(), &params);
        Ok(Trainer { net, params, opt, recipe, spec: spec.clone(), step: 0, micro: 0, task, prompts: Vec::new(), sample_tokens: 24, out_dir: None, prep: None })
    }

    /// Loads starting weights (any reader ModelDive knows) by name.
    pub fn load_weights(&mut self, path: &Path) -> Result<Vec<String>> {
        let (missing, _) = self.params.load(path)?;
        Ok(missing)
    }

    /// Forward on a batch; returns (tape, loss id, output id, taps).
    fn forward<'t>(&self, data: &Examples, idx: &[usize], training: bool, rng: Option<&mut Rng>, image: Option<(usize, usize, usize)>) -> Result<(Tape<'t>, Id, Id, Vec<(usize, Id)>)> {
        let mut tape = if training { Tape::new() } else { Tape::no_grad() };
        tape.training = training;
        tape.seed(self.recipe.seed.wrapping_add(self.micro as u64).wrapping_mul(0x9e37_79b9) | 1);
        let b = idx.len();
        let mut taps = Vec::new();
        let language = self.task == Task::Language || matches!(self.net, Net::Decoder(_));
        let (out, loss) = match &self.net {
            _ if language => {
                let t = data.shape[0];
                let mut ids = Vec::with_capacity(b * t);
                let mut targets = Vec::with_capacity(b * t);
                for &i in idx {
                    let w = &data.tokens[i * (t + 1)..(i + 1) * (t + 1)];
                    ids.extend(w[..t].iter().map(|&v| v as usize));
                    targets.extend(w[1..].iter().map(|&v| if v == u32::MAX { -1 } else { v as i64 }));
                }
                let logits = match &self.net {
                    Net::Decoder(d) => d.forward(&mut tape, &self.params, &ids, b, t, &mut taps),
                    Net::Stack(s) => {
                        let dummy = tape.input(vec![], &[0]);
                        s.forward(&mut tape, &self.params, dummy, Some((&ids, &[b, t])), &mut taps)?
                    }
                };
                let loss = tape.cross_entropy(logits, &targets);
                (logits, loss)
            }
            Net::Decoder(_) => unreachable!(),
            Net::Stack(s) => {
                let task = self.task;
                let w = data.width();
                let mut x = Vec::with_capacity(b * w);
                for &i in idx {
                    x.extend_from_slice(&data.x[i * w..(i + 1) * w]);
                }
                if let (Some(rng), Some((c, h, wd))) = (rng, image) {
                    augment(&mut x, b, c, h, wd, rng);
                }
                let mut shape = vec![b];
                shape.extend_from_slice(&data.shape);
                let xi = tape.input(x, &shape);
                let out = s.forward(&mut tape, &self.params, xi, None, &mut taps)?;
                let loss = match task {
                    Task::Regress => {
                        let yw = data.yf.len() / data.n.max(1);
                        let mut y = Vec::with_capacity(b * yw);
                        for &i in idx {
                            y.extend_from_slice(&data.yf[i * yw..(i + 1) * yw]);
                        }
                        let yi = tape.input(y, tape.shape(out).to_vec().as_slice());
                        tape.mse(out, yi)
                    }
                    _ => {
                        let y: Vec<i64> = idx.iter().map(|&i| data.y[i]).collect();
                        tape.cross_entropy(out, &y)
                    }
                };
                (out, loss)
            }
        };
        Ok((tape, loss, out, taps))
    }

    fn commit_buffers(&mut self) {
        if let Net::Stack(s) = &self.net {
            s.commit(&mut self.params);
        }
    }
    fn discard_buffers(&mut self) {
        if let Net::Stack(s) = &self.net {
            s.discard();
        }
    }

    /// Loss of a batch, with its gradients added to the parameters' stored gradients.
    pub fn grads(&mut self, ex: &Examples, idx: &[usize]) -> Result<f32> {
        let (tape, loss, _, _) = self.forward(ex, idx, true, None, None)?;
        self.commit_buffers();
        let mut g = tape.backward(loss);
        self.params.accumulate(&tape, &mut g, 1.0);
        Ok(tape.scalar(loss))
    }

    /// The order of training examples for `epoch` (same in the PyTorch parity scripts).
    pub fn order(&self, n: usize, epoch: usize) -> Vec<usize> {
        if !self.recipe.shuffle {
            return (0..n).collect();
        }
        let mut rng = Rng::new(self.recipe.seed.wrapping_mul(1_000_003).wrapping_add(epoch as u64));
        rng.permutation(n)
    }

    /// One forward + backward on a batch without updating (for estimates and gradient checks).
    pub fn probe(&mut self, data: &Data) -> Result<(f32, f64, usize)> {
        let n = data.train.n.min(self.recipe.batch);
        let idx: Vec<usize> = (0..n).collect();
        let t0 = Instant::now();
        let (tape, loss, _, _) = self.forward(&data.train, &idx, true, None, None)?;
        self.discard_buffers();
        let mut g = tape.backward(loss);
        let bytes = tape.bytes() + g.0.iter().flatten().map(|v| v.len() * 4).sum::<usize>();
        let l = tape.scalar(loss);
        self.params.accumulate(&tape, &mut g, 0.0);
        Ok((l, t0.elapsed().as_secs_f64(), bytes))
    }

    /// Runs the recipe from the current step to the end (or until stopped).
    pub fn run(&mut self, data: &Data, control: &Control, on: &mut dyn FnMut(Event)) -> Result<()> {
        let started = Instant::now();
        let r = self.recipe.clone();
        let n = data.train.n;
        if n == 0 {
            bail!("The training split is empty");
        }
        let micro_per_epoch = n.div_ceil(r.batch);
        let total = r.total_steps(n);
        let mut aug_rng = Rng::new(r.seed ^ 0xa11a);
        let groups = self.groups();
        let mut stopped = false;
        let mut acc_loss = 0f64;
        let mut acc_correct = (0usize, 0usize);
        let mut acc_n = 0usize;
        let mut step_t = Instant::now();
        let mut last_taps: Vec<ActStat> = Vec::new();
        'outer: while self.step < total {
            let epoch = self.micro / micro_per_epoch;
            let order = self.order(n, epoch);
            let within = self.micro % micro_per_epoch;
            for m in within..micro_per_epoch {
                while control.pause.load(Ordering::Relaxed) && !control.stop.load(Ordering::Relaxed) {
                    std::thread::sleep(std::time::Duration::from_millis(30));
                }
                if control.stop.load(Ordering::Relaxed) {
                    stopped = true;
                    break 'outer;
                }
                let idx = &order[m * r.batch..((m + 1) * r.batch).min(n)];
                let image = if r.augment { data.image } else { None };
                let (tape, loss, out, taps) = self.forward(&data.train, idx, true, Some(&mut aug_rng), image)?;
                self.commit_buffers();
                let lv = tape.scalar(loss);
                if !lv.is_finite() {
                    bail!("The loss became {lv} at step {}; lower the learning rate or turn on clipping", self.step);
                }
                if self.task == Task::Classify {
                    let c = *tape.shape(out).last().unwrap();
                    for (row, &i) in tape.value(out).chunks(c).zip(idx) {
                        acc_correct.1 += 1;
                        if argmax(row) as i64 == data.train.y[i] {
                            acc_correct.0 += 1;
                        }
                    }
                }
                let mut g = tape.backward(loss);
                // Accumulate raw gradients and normalize by actual `acc_n` at the step boundary
                // so a shorter end-of-epoch accumulation window is not artificially shrunk.
                self.params.accumulate(&tape, &mut g, 1.0);
                acc_loss += lv as f64;
                acc_n += 1;
                if self.step.is_multiple_of(5) || acc_n == 1 {
                    last_taps = taps.iter().map(|&(l, id)| act_stat(&format!("{l}"), tape.value(id))).collect();
                }
                drop(tape);
                self.micro += 1;
                let boundary = acc_n == r.accumulation || m + 1 == micro_per_epoch;
                if !boundary {
                    continue;
                }
                if acc_n > 1 {
                    self.params.scale_grads(1.0 / acc_n as f32);
                }
                let lr = r.opt.lr * r.schedule.factor(self.step, r.warmup, total);
                let mut layers = self.layer_grads(&groups);
                let gn = match r.clip {
                    Some(c) => self.params.clip_grad_norm(c),
                    None => self.params.grad_norm(),
                };
                let norms = if gn.is_finite() {
                    self.opt.update_with_norms(&mut self.params, lr)
                } else {
                    self.params.list.iter().map(|p| (0.0, p.value.iter().map(|&v| (v as f64) * (v as f64)).sum())).collect()
                };
                self.update_ratios(&groups, &norms, &mut layers);
                self.params.zero_grad();
                self.step += 1;
                let names = self.net.layer_names();
                let acts = last_taps.iter().map(|a| ActStat { name: a.name.parse::<usize>().ok().and_then(|i| names.get(i).cloned()).unwrap_or_else(|| a.name.clone()), ..a.clone() }).collect();
                let train_acc = if acc_correct.1 > 0 { Some(acc_correct.0 as f32 / acc_correct.1 as f32) } else { None };
                on(Event::Step(StepEvent { step: self.step, epoch, loss: (acc_loss / acc_n as f64) as f32, lr, grad_norm: gn, layers, acts, seconds: step_t.elapsed().as_secs_f64(), train_acc }));
                step_t = Instant::now();
                acc_loss = 0.0;
                acc_n = 0;
                acc_correct = (0, 0);
                let last = self.step >= total;
                if (r.eval_every > 0 && self.step.is_multiple_of(r.eval_every)) || last {
                    let samples = r.sample_every > 0 && (self.step.is_multiple_of(r.sample_every) || last || self.step == r.eval_every);
                    on(Event::Eval(self.evaluate(data, samples)?));
                }
                if let Some(dir) = &self.out_dir {
                    if (r.checkpoint_every > 0 && self.step.is_multiple_of(r.checkpoint_every)) || last {
                        let p = dir.join(format!("step-{:06}.safetensors", self.step));
                        self.save(&p)?;
                        on(Event::Checkpoint { step: self.step, path: p });
                    }
                }
                if last {
                    break 'outer;
                }
            }
        }
        if stopped {
            if let Some(dir) = &self.out_dir {
                let p = dir.join(format!("step-{:06}.safetensors", self.step));
                self.save(&p)?;
                on(Event::Checkpoint { step: self.step, path: p });
            }
        }
        on(Event::Done { steps: self.step, seconds: started.elapsed().as_secs_f64(), stopped });
        Ok(())
    }

    fn groups(&self) -> Vec<(String, Vec<usize>)> {
        let mut out: Vec<(String, Vec<usize>)> = Vec::new();
        let names = self.net.layer_names();
        for (i, p) in self.params.list.iter().enumerate() {
            let mut g = group_of(&p.name);
            if let Ok(k) = g.parse::<usize>() {
                g = names.get(k).cloned().map(|n| format!("{k} {n}")).unwrap_or(g);
            }
            match out.iter_mut().find(|(n, _)| *n == g) {
                Some((_, v)) => v.push(i),
                None => out.push((g, vec![i])),
            }
        }
        out
    }

    fn layer_grads(&self, groups: &[(String, Vec<usize>)]) -> Vec<LayerStat> {
        groups
            .iter()
            .map(|(name, ids)| {
                let s: f64 = ids.iter().flat_map(|&i| self.params.list[i].grad.iter()).map(|&g| (g as f64).powi(2)).sum();
                LayerStat { name: name.clone(), grad_norm: s.sqrt() as f32, update_ratio: 0.0 }
            })
            .collect()
    }

    fn update_ratios(&self, groups: &[(String, Vec<usize>)], norms: &[(f64, f64)], out: &mut [LayerStat]) {
        for ((_, ids), st) in groups.iter().zip(out.iter_mut()) {
            let (mut d, mut w) = (0f64, 0f64);
            for &i in ids {
                d += norms[i].0;
                w += norms[i].1;
            }
            st.update_ratio = (d.sqrt() / w.sqrt().max(1e-12)) as f32;
        }
    }

    /// Loss and accuracy on the validation split (and samples for language models).
    pub fn evaluate(&self, data: &Data, samples: bool) -> Result<EvalEvent> {
        let v = if data.val.n > 0 { &data.val } else { &data.train };
        let n = v.n.min(2048);
        let mut total = 0f64;
        let mut count = 0usize;
        let mut correct = 0usize;
        let classes = data.classes;
        let mut confusion = vec![vec![0u32; classes]; if self.task == Task::Classify { classes } else { 0 }];
        let bs = self.recipe.batch.max(16);
        let mut i = 0;
        while i < n {
            let idx: Vec<usize> = (i..(i + bs).min(n)).collect();
            let (tape, loss, out, _) = self.forward(v, &idx, false, None, None)?;
            total += tape.scalar(loss) as f64 * idx.len() as f64;
            count += idx.len();
            if self.task == Task::Classify {
                let c = *tape.shape(out).last().unwrap();
                for (row, &j) in tape.value(out).chunks(c).zip(&idx) {
                    let p = argmax(row);
                    let t = v.y[j] as usize;
                    if p == t {
                        correct += 1;
                    }
                    if t < classes && p < classes {
                        confusion[t][p] += 1;
                    }
                }
            }
            i += bs;
        }
        let samples = if samples && self.task == Task::Language { self.prompts.iter().map(|p| self.generate(p, self.sample_tokens)).collect() } else { Vec::new() };
        Ok(EvalEvent { step: self.step, loss: (total / count.max(1) as f64) as f32, accuracy: if self.task == Task::Classify { Some(correct as f32 / count.max(1) as f32) } else { None }, confusion, samples })
    }

    /// Greedy continuation of `prompt` (no cache; the models trained here are small).
    pub fn generate(&self, prompt: &[u32], n: usize) -> Vec<u32> {
        let mut ids: Vec<u32> = prompt.to_vec();
        let max = match &self.net {
            Net::Decoder(d) => d.cfg.max_positions,
            _ => 256,
        };
        if ids.is_empty() || max == 0 {
            return ids;
        }
        for _ in 0..n {
            let ctx: Vec<usize> = ids.iter().rev().take(max).rev().map(|&v| v as usize).collect();
            let t = ctx.len();
            if t == 0 {
                break;
            }
            let mut tape = Tape::no_grad();
            let mut taps = Vec::new();
            let logits = match &self.net {
                Net::Decoder(d) => d.forward(&mut tape, &self.params, &ctx, 1, t, &mut taps),
                Net::Stack(s) => {
                    let dummy = tape.input(vec![], &[0]);
                    match s.forward(&mut tape, &self.params, dummy, Some((&ctx, &[1, t])), &mut taps) {
                        Ok(l) => l,
                        Err(_) => break,
                    }
                }
            };
            let Some(&v) = tape.shape(logits).last() else { break };
            let vals = tape.value(logits);
            if v == 0 || vals.len() < t * v {
                break;
            }
            let last = &vals[(t - 1) * v..t * v];
            ids.push(argmax(last) as u32);
        }
        ids
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let state = self.opt.state_tensors(&self.params);
        let spec = self.spec.to_compact();
        let recipe = self.recipe.to_json().to_compact();
        let (step, micro) = (self.step.to_string(), self.micro.to_string());
        let prep = self.prep.as_ref().map(Json::to_compact);
        let mut meta = vec![("format", "pt"), ("modeldive_train", "1"), ("spec", spec.as_str()), ("recipe", recipe.as_str()), ("step", step.as_str()), ("micro", micro.as_str()), ("task", self.task.name())];
        if let Some(p) = &prep {
            meta.push(("prep", p));
        }
        // Parameters in one file the rest of the app opens; optimiser state beside it.
        self.params.save(path, &[], &meta)?;
        if !state.is_empty() {
            let opt_path = path.with_extension("optim.safetensors");
            let empty = Params::default();
            empty.save(&opt_path, &state, &meta)?;
        }
        if let Net::Decoder(d) = &self.net {
            if let Some(dir) = path.parent() {
                // A fine-tuned model keeps what else its config said (stop tokens, chat settings).
                let mut config = self.spec.get("decoder").cloned().unwrap_or_else(Json::object);
                for (k, v) in d.cfg.to_json().as_object().unwrap_or(&[]) {
                    if k != "architectures" || config.get(k).is_none() {
                        config.insert(k.clone(), v.clone());
                    }
                }
                crate::interp::write_atomic(&dir.join("config.json"), config.to_pretty().as_bytes())?;
            }
        }
        Ok(())
    }

    /// Resumes from a checkpoint written by `save` (weights, optimiser state, step, data position).
    pub fn resume(path: &Path) -> Result<Trainer> {
        let src = modeldive_core::readers::open(path)?;
        let meta = src.metadata();
        let get = |k: &str| meta.get(k).and_then(Json::as_str).map(str::to_string).ok_or_else(|| Error::new(format!("{} is not a ModelDive training checkpoint (no {k})", path.display())));
        let spec = Json::parse(&get("spec")?)?;
        let recipe = Recipe::from_json(&Json::parse(&get("recipe")?)?)?;
        let task = match get("task")?.as_str() {
            "language" => Task::Language,
            "regress" => Task::Regress,
            _ => Task::Classify,
        };
        let prep = get("prep").ok().and_then(|p| Json::parse(&p).ok());
        drop(src);
        let mut t = Trainer::new(&spec, recipe, task)?;
        t.prep = prep;
        t.params.load(path)?;
        t.step = get("step")?.parse().unwrap_or(0);
        t.micro = get("micro")?.parse().unwrap_or(0);
        let opt_path = path.with_extension("optim.safetensors");
        if opt_path.exists() {
            let state = super::params::read_all(&opt_path)?;
            t.opt.load_state(&t.params, &state, t.step as u64);
        } else {
            t.opt.step = t.step as u64;
        }
        Ok(t)
    }
}

pub fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .filter(|(_, x)| x.is_finite())
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn act_stat(name: &str, v: &[f32]) -> ActStat {
    let n = v.len().max(1) as f64;
    let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n;
    let var = v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n;
    let zeros = v.iter().filter(|&&x| x <= 0.0).count() as f64 / n;
    ActStat { name: name.to_string(), mean: mean as f32, std: var.sqrt() as f32, zeros: zeros as f32 }
}

/// Random crop (zero padding 4) and horizontal flip, per picture.
fn augment(x: &mut [f32], b: usize, c: usize, h: usize, w: usize, rng: &mut Rng) {
    let per = c * h * w;
    let mut tmp = vec![0f32; per];
    for i in 0..b {
        let img = &mut x[i * per..(i + 1) * per];
        let flip = rng.below(2) == 1;
        let (dy, dx) = (rng.below(9) as isize - 4, rng.below(9) as isize - 4);
        for ch in 0..c {
            for y in 0..h {
                for xx in 0..w {
                    let sy = y as isize + dy;
                    let sx0 = if flip { (w - 1 - xx) as isize } else { xx as isize };
                    let sx = sx0 + dx;
                    tmp[(ch * h + y) * w + xx] = if sy < 0 || sx < 0 || sy >= h as isize || sx >= w as isize { 0.0 } else { img[(ch * h + sy as usize) * w + sx as usize] };
                }
            }
        }
        img.copy_from_slice(&tmp);
    }
}

/// Memory needed by a run: weights, gradients, optimiser state, activations of one micro-batch.
#[derive(Debug, Clone, Default)]
pub struct Estimate {
    pub params: usize,
    pub weight_bytes: usize,
    pub grad_bytes: usize,
    pub optim_bytes: usize,
    pub activation_bytes: usize,
    pub step_seconds: f64,
    pub steps: usize,
    pub probe_loss: f32,
}

impl Estimate {
    pub fn total(&self) -> usize {
        self.weight_bytes + self.grad_bytes + self.optim_bytes + self.activation_bytes
    }
    pub fn to_json(&self) -> Json {
        modeldive_core::obj! {
            "params" => self.params, "weight_bytes" => self.weight_bytes, "grad_bytes" => self.grad_bytes,
            "optim_bytes" => self.optim_bytes, "activation_bytes" => self.activation_bytes, "total_bytes" => self.total(),
            "step_seconds" => self.step_seconds, "steps" => self.steps, "run_seconds" => self.step_seconds * self.steps as f64 * self.recipe_accum_hint(),
            "probe_loss" => self.probe_loss as f64,
        }
    }
    fn recipe_accum_hint(&self) -> f64 {
        1.0
    }
}

/// Estimates a run with a quick probe (one forward + backward on one micro-batch).
pub fn estimate(trainer: &mut Trainer, data: &Data) -> Result<Estimate> {
    let params = trainer.params.trainable_count();
    let per = Optimizer::state_per_param(trainer.recipe.opt.kind, trainer.recipe.opt.momentum);
    // Warm-up probe, then a timed one.
    let _ = trainer.probe(data)?;
    let (loss, secs, act) = trainer.probe(data)?;
    trainer.params.zero_grad();
    let steps = trainer.recipe.total_steps(data.train.n);
    Ok(Estimate { params, weight_bytes: trainer.params.count() * 4, grad_bytes: params * 4, optim_bytes: params * 4 * per, activation_bytes: act, step_seconds: secs * trainer.recipe.accumulation as f64, steps, probe_loss: loss })
}
