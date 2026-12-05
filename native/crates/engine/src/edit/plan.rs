//! A model copy as a plan: every output tensor names where its values come from (a tensor of
//! one of the source models, or values computed by an edit) and the operations to run on it
//! (keep / zero rows or columns, rescale a direction, add a delta). Writing streams one tensor at
//! a time into a new safetensors folder with the sidecar files and an updated `config.json`,
//! so the original is never touched and memory stays at about one tensor.

use std::path::{Path, PathBuf};

use modeldive_core::{bail, obj, Error, Json, Result, Source};

use crate::weights::st_write::{Decl, Dtype, StWriter};

/// What to do to a tensor, in order. Matrices are in Hugging Face layout `[rows, cols]`
/// (`[out, in]` for a projection, `[vocab, hidden]` for an embedding).
#[derive(Debug, Clone)]
pub enum Op {
    /// Keep these rows (elements for a vector), in this order.
    Rows(Vec<usize>),
    /// Keep these columns.
    Cols(Vec<usize>),
    ZeroRows(Vec<usize>),
    ZeroCols(Vec<usize>),
    /// The output side is the residual stream (o_proj / down_proj weight `[d, in]` or a bias of
    /// length d): every column `w ← w + (scale − 1)(r·w) r`, rescaled to its old norm when
    /// `keep_norm`.
    DirOut { dir: Vec<f32>, scale: f32, keep_norm: bool },
    /// The rows are residual vectors (an embedding `[vocab, d]`): the same on every row.
    DirRows { dir: Vec<f32>, scale: f32, keep_norm: bool },
    /// Add a delta of the same (current) shape.
    Add(Vec<f32>),
    /// `W += u vᵀ` (u: rows, v: cols).
    Rank1 { u: Vec<f32>, v: Vec<f32> },
}

#[derive(Debug, Clone)]
pub enum Src {
    /// (source index, tensor name).
    Tensor(usize, String),
    Data(Vec<f32>),
}

#[derive(Debug, Clone)]
pub struct Entry {
    pub src: Src,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
    pub ops: Vec<Op>,
}

pub struct Plan {
    /// Source 0 is the model being edited; others are donors (layer replacement).
    pub sources: Vec<Box<dyn Source>>,
    /// Output tensors in write order: (name, entry).
    pub entries: Vec<(String, Entry)>,
    pub config: Json,
    /// Extra files written next to the weights: (file name, contents).
    pub files: Vec<(String, String)>,
    /// Force every float tensor to this dtype (None: like the source).
    pub dtype: Option<Dtype>,
}

fn layer_of(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("model.layers.")?;
    let (n, tail) = rest.split_once('.')?;
    Some((n.parse().ok()?, tail))
}

pub fn layer_name(l: usize, tail: &str) -> String {
    format!("model.layers.{l}.{tail}")
}

impl Plan {
    pub fn new(src: &Path) -> Result<Plan> {
        let source = crate::gguf::open(src)?;
        if source.format().contains("gguf") {
            bail!("Edits work on safetensors models; convert the GGUF to safetensors first (Convert → Cast)");
        }
        let mut entries = Vec::new();
        for t in source.tensors() {
            if !t.readable {
                continue;
            }
            if !matches!(t.dtype.as_str(), "float32" | "float16" | "bfloat16" | "F32" | "F16" | "BF16") {
                bail!("Tensor {} is stored as {}; edits need float weights (dequantise in Convert first)", t.name, t.dtype);
            }
            entries.push((t.name.clone(), Entry { src: Src::Tensor(0, t.name.clone()), shape: t.shape.iter().map(|&v| v as usize).collect(), dtype: Dtype::like(&t.dtype), ops: Vec::new() }));
        }
        let config = source.config();
        Ok(Plan { sources: vec![source], entries, config, files: Vec::new(), dtype: None })
    }

    pub fn source(&self) -> &dyn Source {
        self.sources[0].as_ref()
    }

    pub fn has(&self, name: &str) -> bool {
        self.entries.iter().any(|(n, _)| n == name)
    }

    pub fn entry(&mut self, name: &str) -> Result<&mut Entry> {
        self.entries.iter_mut().find(|(n, _)| n == name).map(|(_, e)| e).ok_or_else(|| Error::new(format!("The model has no tensor {name}")))
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.entries.iter().find(|(n, _)| n == name).map(|(_, e)| e.shape.as_slice())
    }

    /// Queue an operation, keeping the entry's shape current.
    pub fn op(&mut self, name: &str, op: Op) -> Result<()> {
        let e = self.entry(name)?;
        let cols = if e.shape.len() >= 2 { e.shape[1..].iter().product() } else { 1 };
        match &op {
            Op::Rows(r) => e.shape[0] = r.len(),
            Op::Cols(c) => {
                if e.shape.len() != 2 {
                    bail!("{name} is not a matrix");
                }
                e.shape[1] = c.len();
            }
            Op::Add(v) if v.len() != e.shape.iter().product::<usize>() => bail!("{name}: delta of {} values for shape {:?}", v.len(), e.shape),
            Op::Rank1 { u, v } if u.len() != e.shape[0] || v.len() != cols => bail!("{name}: rank-one update {}×{} for shape {:?}", u.len(), v.len(), e.shape),
            _ => {}
        }
        e.ops.push(op);
        Ok(())
    }

    /// Add (or add to) a vector tensor, such as a bias the model did not have.
    pub fn add_vector(&mut self, name: &str, v: Vec<f32>) -> Result<()> {
        if self.has(name) {
            return self.op(name, Op::Add(v));
        }
        // Insert right after the matching weight so the file reads in order.
        let weight = name.strip_suffix(".bias").map(|b| format!("{b}.weight"));
        let at = weight.and_then(|w| self.entries.iter().position(|(n, _)| *n == w)).map_or(self.entries.len(), |i| i + 1);
        let n = v.len();
        self.entries.insert(at, (name.to_string(), Entry { src: Src::Data(v), shape: vec![n], dtype: Dtype::F32, ops: Vec::new() }));
        Ok(())
    }

    pub fn layers(&self) -> usize {
        self.config.get("num_hidden_layers").and_then(Json::as_i64).unwrap_or(0) as usize
    }

    /// Current values of a tensor, with its queued operations applied.
    pub fn values(&self, name: &str) -> Result<Vec<f32>> {
        let e = self.entries.iter().find(|(n, _)| n == name).map(|(_, e)| e).ok_or_else(|| Error::new(format!("The model has no tensor {name}")))?;
        materialise(&self.sources, e)
    }

    /// Drop layers and renumber the rest.
    pub fn remove_layers(&mut self, drop: &[usize]) -> Result<()> {
        let n = self.layers();
        if drop.iter().any(|&l| l >= n) {
            bail!("The model has {n} layers (0–{})", n.saturating_sub(1));
        }
        if drop.len() >= n {
            bail!("At least one layer must stay");
        }
        let mut map = vec![None; n];
        let mut k = 0;
        for (l, slot) in map.iter_mut().enumerate() {
            if !drop.contains(&l) {
                *slot = Some(k);
                k += 1;
            }
        }
        let old = std::mem::take(&mut self.entries);
        for (name, e) in old {
            match layer_of(&name) {
                Some((l, tail)) if l < n => {
                    if let Some(to) = map[l] {
                        self.entries.push((layer_name(to, tail), e));
                    }
                }
                _ => self.entries.push((name, e)),
            }
        }
        self.config.insert("num_hidden_layers", k as i64);
        // Per-layer lists in the config follow the layers.
        for key in ["layer_types", "sliding_window_pattern_list", "no_rope_layers"] {
            if let Some(Json::Array(a)) = self.config.get(key).cloned() {
                if a.len() == n {
                    let kept: Vec<Json> = a.into_iter().enumerate().filter(|(i, _)| map[*i].is_some()).map(|(_, v)| v).collect();
                    self.config.insert(key, Json::Array(kept));
                }
            }
        }
        if let Some(m) = self.config.get("max_window_layers").and_then(Json::as_i64) {
            let below = (0..(m.max(0) as usize).min(n)).filter(|l| map[*l].is_some()).count();
            self.config.insert("max_window_layers", below as i64);
        }
        Ok(())
    }

    /// Write the copy to the folder `out`. Returns a summary.
    pub fn write(&self, out: &Path, progress: &dyn Fn(f64, &str)) -> Result<Json> {
        let started = std::time::Instant::now();
        std::fs::create_dir_all(out)?;
        let src_dir = self.sources[0].folder();
        if same_dir(&src_dir, out) {
            bail!("Edits always go to a copy; choose an output folder other than the model's own");
        }
        let decls: Vec<Decl> = self.entries.iter().map(|(n, e)| Decl::new(n, &e.shape.iter().map(|&v| v as u64).collect::<Vec<_>>(), self.dtype.unwrap_or(e.dtype))).collect();
        let file = out.join("model.safetensors");
        let part = out.join("model.safetensors.part");
        let meta = vec![("format".to_string(), "pt".to_string()), ("modeldive".into(), "edit".into())];
        let mut w = StWriter::create(&part, decls.clone(), &meta)?;
        let total: usize = self.entries.iter().map(|(_, e)| e.shape.iter().product::<usize>()).sum();
        let mut done = 0usize;
        let r = (|| -> Result<()> {
            for ((name, e), d) in self.entries.iter().zip(&decls) {
                modeldive_core::stop::check()?;
                let dt = Dtype::from_name(&d.dtype).unwrap_or(Dtype::F32);
                let numel: usize = e.shape.iter().product();
                match (&e.src, e.ops.is_empty()) {
                    (Src::Tensor(si, n), true) => {
                        let step = 4usize << 20;
                        let mut at = 0;
                        while at < numel {
                            let c = step.min(numel - at);
                            let x = self.sources[*si].read_range(n, at as u64, c as u64)?;
                            let mut b = Vec::with_capacity(c * dt.size());
                            dt.encode(&x, &mut b);
                            w.part(&b)?;
                            at += c;
                        }
                        w.end()?;
                    }
                    _ => {
                        let y = materialise(&self.sources, e)?;
                        let mut b = Vec::with_capacity(y.len() * dt.size());
                        dt.encode(&y, &mut b);
                        w.tensor(&b)?;
                    }
                }
                done += numel;
                progress(done as f64 / total.max(1) as f64, name);
            }
            Ok(())
        })();
        if let Err(e) = r {
            drop(w);
            std::fs::remove_file(&part).ok();
            return Err(e);
        }
        let bytes = w.finish()?;
        if let Err(e) = std::fs::rename(&part, &file) {
            std::fs::remove_file(&part).ok();
            return Err(e.into());
        }
        {
            let stale = "model.safetensors.index.json";
            std::fs::remove_file(out.join(stale)).ok();
        }
        crate::weights::tools::copy_sidecars(&src_dir, out);
        let mut c = self.config.clone();
        c.remove("modeldive_interleaved_rope");
        std::fs::write(out.join("config.json"), c.to_pretty())?;
        for (f, text) in &self.files {
            std::fs::write(out.join(f), text)?;
        }
        Ok(obj! { "folder" => out.to_string_lossy().to_string(), "file" => file.to_string_lossy().to_string(), "tensors" => decls.len() as i64, "bytes" => bytes as i64, "seconds" => started.elapsed().as_secs_f64() })
    }
}

fn same_dir(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

/// The values of an entry after its operations.
pub fn materialise(sources: &[Box<dyn Source>], e: &Entry) -> Result<Vec<f32>> {
    let mut shape: Vec<usize> = match &e.src {
        Src::Tensor(si, n) => sources[*si].info(n)?.shape.iter().map(|&v| v as usize).collect(),
        Src::Data(v) => vec![v.len()],
    };
    let mut x = match &e.src {
        Src::Tensor(si, n) => {
            let numel: usize = shape.iter().product();
            sources[*si].read_range(n, 0, numel as u64)?
        }
        Src::Data(v) => v.clone(),
    };
    for op in &e.ops {
        apply(&mut x, &mut shape, op)?;
    }
    Ok(x)
}

/// One operation on values of `shape` (updated in place).
pub fn apply(x: &mut Vec<f32>, shape: &mut [usize], op: &Op) -> Result<()> {
    let rows = shape.first().copied().unwrap_or(1);
    let cols = if shape.len() >= 2 { shape[1..].iter().product() } else { 1 };
    match op {
        Op::Rows(keep) => {
            if shape.is_empty() {
                bail!("cannot select rows on a scalar tensor");
            }
            let mut y = Vec::with_capacity(keep.len() * cols);
            for &r in keep {
                if r >= rows {
                    bail!("row {r} of {rows}");
                }
                y.extend_from_slice(&x[r * cols..(r + 1) * cols]);
            }
            *x = y;
            shape[0] = keep.len();
        }
        Op::Cols(keep) => {
            if shape.len() < 2 {
                bail!("cannot select columns on a {}-D tensor", shape.len());
            }
            for &c in keep {
                if c >= cols {
                    bail!("column {c} of {cols}");
                }
            }
            let mut y = Vec::with_capacity(rows * keep.len());
            for r in 0..rows {
                for &c in keep {
                    y.push(x[r * cols + c]);
                }
            }
            *x = y;
            shape[1] = keep.len();
        }
        Op::ZeroRows(z) => z.iter().filter(|&&r| r < rows).for_each(|&r| x[r * cols..(r + 1) * cols].fill(0.0)),
        Op::ZeroCols(z) => {
            for r in 0..rows {
                z.iter().filter(|&&c| c < cols).for_each(|&c| x[r * cols + c] = 0.0);
            }
        }
        Op::DirOut { dir, scale, keep_norm } => {
            if dir.len() != rows {
                bail!("direction of {} for {rows} output rows", dir.len());
            }
            // Column j is x[·, j]; work in f64 per column.
            let s = (*scale - 1.0) as f64;
            let mut dot = vec![0f64; cols];
            let mut norm = vec![0f64; cols];
            for r in 0..rows {
                let dr = dir[r] as f64;
                for (c, (d, n)) in dot.iter_mut().zip(norm.iter_mut()).enumerate() {
                    let v = x[r * cols + c] as f64;
                    *d += dr * v;
                    *n += v * v;
                }
            }
            let mut new_norm = vec![0f64; cols];
            for r in 0..rows {
                let dr = dir[r] as f64;
                for c in 0..cols {
                    let v = x[r * cols + c] as f64 + s * dot[c] * dr;
                    x[r * cols + c] = v as f32;
                    new_norm[c] += v * v;
                }
            }
            if *keep_norm {
                for r in 0..rows {
                    for c in 0..cols {
                        if new_norm[c] > 0.0 {
                            x[r * cols + c] = (x[r * cols + c] as f64 * (norm[c] / new_norm[c]).sqrt()) as f32;
                        }
                    }
                }
            }
        }
        Op::DirRows { dir, scale, keep_norm } => {
            if dir.len() != cols {
                bail!("direction of {} for rows of {cols}", dir.len());
            }
            if cols == 0 {
                return Ok(());
            }
            let s = (*scale - 1.0) as f64;
            for row in x.chunks_mut(cols) {
                let n0: f64 = row.iter().map(|v| (*v as f64) * (*v as f64)).sum();
                let d: f64 = row.iter().zip(dir).map(|(a, b)| *a as f64 * *b as f64).sum();
                let y: Vec<f64> = row.iter().zip(dir).map(|(a, b)| *a as f64 + s * d * *b as f64).collect();
                let n1: f64 = y.iter().map(|v| v * v).sum();
                let k = if *keep_norm && n1 > 0.0 { (n0 / n1).sqrt() } else { 1.0 };
                row.iter_mut().zip(&y).for_each(|(a, b)| *a = (b * k) as f32);
            }
        }
        Op::Add(d) => {
            if d.len() != x.len() {
                bail!("delta of {} for {} values", d.len(), x.len());
            }
            x.iter_mut().zip(d).for_each(|(a, b)| *a += b);
        }
        Op::Rank1 { u, v } => {
            if u.len() != rows || v.len() != cols {
                bail!("rank-1 update ({}×{}) does not match {rows}×{cols}", u.len(), v.len());
            }
            for r in 0..rows {
                for c in 0..cols {
                    x[r * cols + c] += u[r] * v[c];
                }
            }
        }
    }
    Ok(())
}

/// A folder name for an edited copy next to `src` (`NAME-edited`, `-edited-2`, …).
pub fn default_out(src: &Path) -> PathBuf {
    let dir = if src.is_dir() { src.to_path_buf() } else { src.parent().unwrap_or(Path::new(".")).to_path_buf() };
    let stem = dir.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "model".into());
    let parent = dir.parent().unwrap_or(Path::new(".")).to_path_buf();
    let mut k = 1;
    loop {
        let p = parent.join(if k == 1 { format!("{stem}-edited") } else { format!("{stem}-edited-{k}") });
        if !p.exists() {
            return p;
        }
        k += 1;
    }
}
