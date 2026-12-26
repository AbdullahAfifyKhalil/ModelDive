//! Time machine over a fine-tuning run (ROADMAP F37, with F48's watching): the checkpoints of a
//! run in step order, and how far every tensor has moved — from the first checkpoint (drift) and
//! from the one before (step) — as relative L2 norms over the whole tensor, plus the loss curve
//! the trainer logged (`trainer_state.json`).
//!
//! drift = ‖W_i − W_0‖ / ‖W_0‖, step = ‖W_i − W_{i−1}‖ / ‖W_{i−1}‖, read in chunks so tensors of
//! any size fit in memory; the run totals use the same sums over all tensors.

use std::path::{Path, PathBuf};

use modeldive_core::{obj, Json, Result, Source};

use crate::Progress;

/// One checkpoint of a run.
#[derive(Debug, Clone, PartialEq)]
pub struct Checkpoint {
    pub label: String,
    /// The training step (the number in `checkpoint-500`); the final weights get the last + 1.
    pub step: u64,
    pub path: PathBuf,
}

/// How a checkpoint differs from the first and from the previous one.
#[derive(Debug, Clone)]
pub struct Point {
    pub checkpoint: Checkpoint,
    /// Whole-model drift from the first checkpoint and step from the previous one.
    pub drift: f64,
    pub step: f64,
    /// The same two as plain distances (L2 over all weights).
    pub far: f64,
    pub walked: f64,
    /// Per tensor: (name, layer, drift, step).
    pub tensors: Vec<(String, Option<usize>, f64, f64)>,
}

impl Point {
    /// Drift per layer (its most-moved tensor), in layer order.
    pub fn layers(&self) -> Vec<(usize, f64)> {
        let mut out: Vec<(usize, f64)> = Vec::new();
        for (_, l, d, _) in &self.tensors {
            let Some(l) = *l else { continue };
            match out.iter_mut().find(|e| e.0 == l) {
                Some(e) => e.1 = e.1.max(*d),
                None => out.push((l, *d)),
            }
        }
        out.sort_by_key(|e| e.0);
        out
    }
    /// Per layer, in order: its most moved tensor's drift, or its step since the checkpoint before.
    pub fn layer_values(&self, step: bool) -> Vec<(usize, f64)> {
        if !step {
            return self.layers();
        }
        let mut by = std::collections::BTreeMap::new();
        for (_, l, _, s) in &self.tensors {
            if let Some(l) = *l {
                let e = by.entry(l).or_insert(0.0f64);
                *e = e.max(*s);
            }
        }
        by.into_iter().collect()
    }
    pub fn to_json(&self, tensors: usize) -> Json {
        let mut top: Vec<&(String, Option<usize>, f64, f64)> = self.tensors.iter().collect();
        top.sort_by(|a, b| b.2.total_cmp(&a.2));
        let list: Vec<Json> = top.iter().take(tensors).map(|t| obj! { "tensor" => t.0.clone(), "layer" => t.1.map(|l| l as i64), "drift" => t.2, "step" => t.3 }).collect();
        let layers: Vec<Json> = self.layers().iter().map(|(l, d)| obj! { "layer" => *l as i64, "drift" => *d }).collect();
        obj! { "label" => self.checkpoint.label.clone(), "step" => self.checkpoint.step as i64, "path" => self.checkpoint.path.display().to_string(), "drift" => self.drift, "step_change" => self.step, "layers" => layers, "most_changed" => list }
    }
}

/// The block number in a tensor name (`model.layers.12.mlp…` → 12), if it has one.
pub fn layer_of(name: &str) -> Option<usize> {
    let parts: Vec<&str> = name.split('.').collect();
    parts.windows(2).find(|w| matches!(w[0], "layers" | "layer" | "h" | "blocks" | "block" | "blk")).and_then(|w| w[1].parse().ok())
}

/// The number at the end of a checkpoint's name (`checkpoint-500`, `step_12`, `epoch-3`).
fn number_in(name: &str) -> Option<u64> {
    let stem = name.split('.').next().unwrap_or(name);
    let digits: String = stem.chars().rev().take_while(|c| c.is_ascii_digit()).collect::<Vec<_>>().into_iter().rev().collect();
    if digits.is_empty() {
        return None;
    }
    let before = stem[..stem.len() - digits.len()].to_lowercase();
    let ok = before.is_empty() || ["checkpoint", "ckpt", "step", "epoch", "iter", "global_step"].iter().any(|p| before.trim_end_matches(['-', '_', '.']).ends_with(p));
    ok.then(|| digits.parse().ok()).flatten()
}

/// The optimiser's own numbers, saved beside a checkpoint to continue the run: not a model.
fn optimiser(name: &str) -> bool {
    let n = name.to_lowercase();
    n.contains(".optim.") || n.starts_with("optimizer") || n.starts_with("optim.")
}

fn has_weights(dir: &Path) -> bool {
    std::fs::read_dir(dir).map(|rd| rd.flatten().any(|e| {
        let n = e.file_name().to_string_lossy().to_lowercase();
        !optimiser(&n) && (n.ends_with(".safetensors") || n.ends_with(".gguf") || n == "pytorch_model.bin" || n.ends_with(".pt") || n.ends_with(".pth") || n.ends_with(".ckpt"))
    })).unwrap_or(false)
}

/// The run folder for a path: the folder itself when it holds checkpoints, else its parent when
/// the path is one checkpoint of a run.
pub fn run_folder(path: &Path) -> PathBuf {
    let dir = if path.is_dir() { path.to_path_buf() } else { path.parent().map(Path::to_path_buf).unwrap_or_default() };
    if checkpoints(&dir).len() >= 2 {
        return dir;
    }
    match dir.parent() {
        Some(p) if dir.file_name().and_then(|n| number_in(&n.to_string_lossy())).is_some() && checkpoints(p).len() >= 2 => p.to_path_buf(),
        _ => dir,
    }
}

/// The checkpoints of a run folder in step order: numbered sub-folders that hold weights and
/// numbered weight files, then the folder's own weights (the final model) when it has them.
pub fn checkpoints(dir: &Path) -> Vec<Checkpoint> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else { return out };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if name.starts_with('.') || optimiser(&name) {
            continue;
        }
        let p = e.path();
        let Some(step) = number_in(&name) else { continue };
        let ok = if p.is_dir() { has_weights(&p) } else { [".safetensors", ".gguf", ".pt", ".pth", ".ckpt", ".bin"].iter().any(|x| name.to_lowercase().ends_with(x)) };
        if ok {
            out.push(Checkpoint { label: name, step, path: p });
        }
    }
    out.sort_by(|a, b| a.step.cmp(&b.step).then(a.label.cmp(&b.label)));
    // Weights that carry no step number are the final model; a folder of numbered files has none.
    let unnumbered = |n: &str| n.ends_with(".safetensors") && !n.starts_with('.') && !optimiser(n) && number_in(n).is_none();
    if !out.is_empty() && std::fs::read_dir(dir).map(|rd| rd.flatten().any(|e| unnumbered(&e.file_name().to_string_lossy()))).unwrap_or(false) {
        let last = out.last().map_or(0, |c| c.step);
        // The file itself: opening the folder would also gather the checkpoints inside it.
        let single = dir.join("model.safetensors");
        let path = if single.is_file() { single } else { dir.to_path_buf() };
        out.push(Checkpoint { label: "final".into(), step: last + 1, path });
    }
    out
}

/// The loss curve the trainer logged: (step, training loss, evaluation loss), from the newest
/// `trainer_state.json` in the run (it carries the whole history).
pub fn losses(dir: &Path, points: &[Checkpoint]) -> Vec<(u64, Option<f64>, Option<f64>)> {
    let mut files: Vec<PathBuf> = points.iter().rev().map(|c| c.path.join("trainer_state.json")).collect();
    files.push(dir.join("trainer_state.json"));
    let Some(text) = files.iter().find_map(|f| std::fs::read_to_string(f).ok()) else { return Vec::new() };
    let Ok(j) = Json::parse(&text) else { return Vec::new() };
    let mut out = Vec::new();
    for e in j.get("log_history").and_then(Json::as_array).unwrap_or_default() {
        let Some(step) = e.get("step").and_then(Json::as_f64) else { continue };
        let loss = e.get("loss").and_then(Json::as_f64);
        let eval = e.get("eval_loss").and_then(Json::as_f64);
        if loss.is_some() || eval.is_some() {
            out.push((step as u64, loss, eval));
        }
    }
    out
}

const CHUNK: u64 = 1 << 20;

/// (‖x‖², ‖y − x‖²) over one tensor of two sources.
fn sq(x: &dyn Source, y: &dyn Source, name: &str, numel: u64) -> Result<(f64, f64)> {
    let (mut nx, mut nd) = (0.0f64, 0.0f64);
    let mut at = 0;
    while at < numel {
        let n = CHUNK.min(numel - at);
        let a = x.read_range(name, at, n)?;
        let b = y.read_range(name, at, n)?;
        for (p, q) in a.iter().zip(&b) {
            nx += (*p as f64) * (*p as f64);
            let d = *q as f64 - *p as f64;
            nd += d * d;
        }
        at += n;
    }
    Ok((nx, nd))
}

fn ratio(d: f64, n: f64) -> f64 {
    if n > 0.0 { (d / n).sqrt() } else if d > 0.0 { f64::INFINITY } else { 0.0 }
}

/// Compare `cp` with the first checkpoint and with the previous one. Tensors are matched by name;
/// those missing or reshaped in either are left out.
pub fn measure(first: &dyn Source, prev: &dyn Source, cp: &Checkpoint, progress: &Progress) -> Result<Point> {
    let cur = modeldive_core::open(&cp.path)?;
    let mut tensors = Vec::new();
    let (mut n0, mut d0, mut np, mut dp) = (0.0, 0.0, 0.0, 0.0);
    let list: Vec<_> = cur.tensors().iter().filter(|t| t.readable).collect();
    for (i, t) in list.iter().enumerate() {
        progress.update(i as f64 / list.len().max(1) as f64, format!("{} · {}", cp.label, t.name))?;
        let same = |s: &dyn Source| s.info(&t.name).map(|o| o.shape == t.shape && o.readable).unwrap_or(false);
        if !same(first) || !same(prev) {
            continue;
        }
        let (a, da) = sq(first, &*cur, &t.name, t.numel())?;
        let (b, db) = sq(prev, &*cur, &t.name, t.numel())?;
        n0 += a;
        d0 += da;
        np += b;
        dp += db;
        tensors.push((t.name.clone(), layer_of(&t.name), ratio(da, a), ratio(db, b)));
    }
    Ok(Point { checkpoint: cp.clone(), drift: ratio(d0, n0), step: ratio(dp, np), far: d0.sqrt(), walked: dp.sqrt(), tensors })
}

/// Walk the checkpoints after `done` of them have been measured, one point at a time
/// (`each` returns false to stop). The first checkpoint is the reference, drift 0.
pub fn run(list: &[Checkpoint], done: usize, progress: &Progress, each: &mut dyn FnMut(Point) -> bool) -> Result<()> {
    run_from(list, 0, done, progress, each)
}

/// The same, with the drift measured from the checkpoint at `reference`: from the last one it says
/// how far each still was from where the run ended.
pub fn run_from(list: &[Checkpoint], reference: usize, done: usize, progress: &Progress, each: &mut dyn FnMut(Point) -> bool) -> Result<()> {
    let Some(from) = list.get(reference) else { return Ok(()) };
    let base = modeldive_core::open(&from.path)?;
    let mut prev: Option<Box<dyn Source>> = match done {
        0 => None,
        n => Some(modeldive_core::open(&list[n - 1].path)?),
    };
    for (i, cp) in list.iter().enumerate().skip(done) {
        let p = if i == 0 && reference == 0 {
            // The reference beside itself: nothing to read.
            let tensors = base.tensors().iter().filter(|t| t.readable).map(|t| (t.name.clone(), layer_of(&t.name), 0.0, 0.0)).collect();
            Point { checkpoint: cp.clone(), drift: 0.0, step: 0.0, far: 0.0, walked: 0.0, tensors }
        } else if let Some(prev) = prev.as_deref() {
            measure(&*base, prev, cp, progress)?
        } else {
            let own = modeldive_core::open(&cp.path)?;
            measure(&*base, &*own, cp, progress)?
        };
        if !each(p) {
            return Ok(());
        }
        prev = Some(modeldive_core::open(&cp.path)?);
    }
    progress.update(1.0, "done")?;
    Ok(())
}

/// How straight the run went: the distance between its two ends over the length of the way walked
/// between them, checkpoint by checkpoint. 1 is a straight line; a run that turns back on itself
/// comes near 0. `None` with fewer than three points, where it is 1 by definition. `points` must
/// be measured from the first or from the last checkpoint.
pub fn straight(points: &[Point], reference: usize) -> Option<f64> {
    if points.len() < 3 {
        return None;
    }
    let ends = match reference {
        0 => points.last()?.far,
        r if r + 1 == points.len() => points[0].far,
        _ => return None,
    };
    let way: f64 = points.iter().skip(1).map(|p| p.walked).sum();
    (way > 0.0).then(|| ends / way)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert_eq!(number_in("checkpoint-500"), Some(500));
        assert_eq!(number_in("step_12.safetensors"), Some(12));
        assert_eq!(number_in("epoch-3"), Some(3));
        assert_eq!(number_in("model.safetensors"), None);
        assert_eq!(number_in("llama3"), None);
        assert_eq!(layer_of("model.layers.12.mlp.up_proj.weight"), Some(12));
        assert_eq!(layer_of("transformer.h.3.attn.c_attn.weight"), Some(3));
        assert_eq!(layer_of("lm_head.weight"), None);
    }

    /// The app's own trainer writes `step-N.safetensors` with `step-N.optim.safetensors` beside
    /// it: the second is no checkpoint, and without unnumbered weights there is no final model.
    #[test]
    fn optimiser_files_are_not_checkpoints() {
        let dir = std::env::temp_dir().join(format!("modeldive-timeline-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for n in ["step-000200.safetensors", "step-000200.optim.safetensors", "step-000400.safetensors", "step-000400.optim.safetensors"] {
            std::fs::write(dir.join(n), b"x").unwrap();
        }
        let labels = |d: &Path| checkpoints(d).into_iter().map(|c| c.label).collect::<Vec<_>>();
        assert_eq!(labels(&dir), ["step-000200.safetensors", "step-000400.safetensors"]);
        std::fs::write(dir.join("model.safetensors"), b"x").unwrap();
        assert_eq!(labels(&dir), ["step-000200.safetensors", "step-000400.safetensors", "final"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn ratios() {
        assert_eq!(ratio(0.0, 4.0), 0.0);
        assert!((ratio(1.0, 4.0) - 0.5).abs() < 1e-12);
    }

    /// Three checkpoints of one tensor, worked out by hand, with the drift from either end.
    #[test]
    fn a_run_measured_from_either_end() {
        let dir = std::env::temp_dir().join(format!("modeldive-timeline-ends-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let write = |step: usize, v: [f32; 2]| {
            let head = r#"{"model.layers.0.w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
            let mut b = (head.len() as u64).to_le_bytes().to_vec();
            b.extend(head.as_bytes());
            v.iter().for_each(|x| b.extend(x.to_le_bytes()));
            std::fs::write(dir.join(format!("step-{step}.safetensors")), b).unwrap();
        };
        write(1, [1.0, 0.0]);
        write(2, [4.0, 4.0]);
        write(3, [4.0, 0.0]);
        let list = checkpoints(&dir);
        let from = |r: usize| {
            let mut v = Vec::new();
            run_from(&list, r, 0, &Progress::new(), &mut |p| { v.push(p); true }).unwrap();
            v
        };
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-6, "{a} {b}");
        let first = from(0);
        // From (1,0): 5 to the second, 3 to the third; steps 5 and 4.
        near(first[1].drift, 5.0);
        near(first[2].drift, 3.0);
        near(first[2].step, 4.0 / 32f64.sqrt());
        near(straight(&first, 0).unwrap(), 3.0 / 9.0);
        // From the end (4,0): 3 and 4 away, the last not at all; the steps are the same.
        let last = from(2);
        near(last[0].drift, 3.0 / 4.0);
        near(last[1].drift, 1.0);
        near(last[2].drift, 0.0);
        near(last[0].step, 0.0);
        near(last[1].step, first[1].step);
        near(straight(&last, 2).unwrap(), 3.0 / 9.0);
        assert_eq!(first[1].layer_values(true)[0].0, 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
