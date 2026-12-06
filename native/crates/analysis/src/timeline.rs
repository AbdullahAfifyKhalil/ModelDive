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

fn has_weights(dir: &Path) -> bool {
    std::fs::read_dir(dir).map(|rd| rd.flatten().any(|e| {
        let n = e.file_name().to_string_lossy().to_lowercase();
        n.ends_with(".safetensors") || n.ends_with(".gguf") || n == "pytorch_model.bin" || n.ends_with(".pt") || n.ends_with(".pth") || n.ends_with(".ckpt")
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
        if name.starts_with('.') {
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
    if !out.is_empty() && has_weights(dir) && std::fs::read_dir(dir).map(|rd| rd.flatten().any(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))).unwrap_or(false) {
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
    Ok(Point { checkpoint: cp.clone(), drift: ratio(d0, n0), step: ratio(dp, np), tensors })
}

/// Walk the checkpoints after `done` of them have been measured, one point at a time
/// (`each` returns false to stop). The first checkpoint is the reference, drift 0.
pub fn run(list: &[Checkpoint], done: usize, progress: &Progress, each: &mut dyn FnMut(Point) -> bool) -> Result<()> {
    let Some(first) = list.first() else { return Ok(()) };
    let base = modeldive_core::open(&first.path)?;
    if done == 0 {
        let tensors = base.tensors().iter().filter(|t| t.readable).map(|t| (t.name.clone(), layer_of(&t.name), 0.0, 0.0)).collect();
        if !each(Point { checkpoint: first.clone(), drift: 0.0, step: 0.0, tensors }) {
            return Ok(());
        }
    }
    let mut prev = if done <= 1 { None } else { Some(modeldive_core::open(&list[done - 1].path)?) };
    for (i, cp) in list.iter().enumerate().skip(done.max(1)) {
        let p = measure(&*base, prev.as_deref().unwrap_or(&*base), cp, progress)?;
        if !each(p) {
            return Ok(());
        }
        prev = Some(modeldive_core::open(&list[i].path)?);
    }
    progress.update(1.0, "done")?;
    Ok(())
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

    #[test]
    fn ratios() {
        assert_eq!(ratio(0.0, 4.0), 0.0);
        assert!((ratio(1.0, 4.0) - 0.5).abs() < 1e-12);
    }
}
