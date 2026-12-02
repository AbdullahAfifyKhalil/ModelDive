//! Importance matrices (llama.cpp's `llama-imatrix`): for every weight matrix, the sum of the
//! squared input activations per input column over a calibration text, and how many token rows
//! were seen. Saved and loaded in both of llama.cpp's formats: the legacy `.dat` and the GGUF
//! `imatrix.gguf` (`<name>.in_sum2` + `<name>.counts`).

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use modeldive_core::{bail, obj, Error, Json, Result};

use super::gguf_file::{GgufFile, Value, Writer};
use crate::model::{Controls, Model, Record, Trace};

#[derive(Clone, Debug, Default)]
pub struct Entry {
    pub sums: Vec<f32>,
    /// Token rows seen.
    pub count: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Imatrix {
    /// Keyed by the GGUF tensor name (blk.0.attn_q.weight, …).
    pub entries: HashMap<String, Entry>,
    pub chunks: usize,
    pub chunk_size: usize,
    pub dataset: String,
}

/// The GGUF name for a tensor name as the engine sees it (Hugging Face names).
fn gguf_name(engine_name: &str) -> String {
    super::input::gguf_name(engine_name).unwrap_or_else(|| engine_name.to_string())
}

#[derive(Clone, Debug)]
pub struct Options {
    pub chunk_size: usize,
    pub max_chunks: usize,
    /// Also collect for the output matrix (llama-imatrix --process-output).
    pub process_output: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { chunk_size: 512, max_chunks: 0, process_output: false }
    }
}

/// Compute an importance matrix by running `model` over `ids` in chunks of `chunk_size` tokens.
pub fn compute(model: &Model, ids: &[u32], dataset: &str, opts: &Options, progress: &dyn Fn(f64, &str)) -> Result<Imatrix> {
    let chunk = opts.chunk_size.max(2).min(model.max_positions.max(2));
    let mut n_chunks = ids.len() / chunk;
    if n_chunks == 0 {
        bail!("The calibration text has {} tokens; at least {chunk} are needed for one chunk", ids.len());
    }
    if opts.max_chunks > 0 {
        n_chunks = n_chunks.min(opts.max_chunks);
    }
    let acc: Arc<Mutex<HashMap<String, Entry>>> = Arc::new(Mutex::new(HashMap::new()));
    let sink = acc.clone();
    let process_output = opts.process_output;
    let tap: Arc<crate::linear::Tap> = Arc::new(move |name: &str, x: &[f32], tokens: usize| {
        let g = gguf_name(name);
        if !process_output && (g == "output.weight" || g == "token_embd.weight") {
            return;
        }
        let cols = x.len() / tokens.max(1);
        let mut m = sink.lock().unwrap();
        let e = m.entry(g).or_insert_with(|| Entry { sums: vec![0.0; cols], count: 0 });
        if e.sums.len() != cols {
            return;
        }
        for t in 0..tokens {
            for (s, v) in e.sums.iter_mut().zip(&x[t * cols..(t + 1) * cols]) {
                *s += v * v;
            }
        }
        e.count += tokens as u64;
    });
    let _guard = crate::linear::TapGuard::install(tap);
    for c in 0..n_chunks {
        modeldive_core::stop::check()?;
        let part = &ids[c * chunk..(c + 1) * chunk];
        let mut cache = model.new_cache();
        let mut trace = Trace::default();
        model.forward(part, &mut cache, &Controls::default(), Record::default(), &mut trace)?;
        progress((c + 1) as f64 / n_chunks as f64, &format!("chunk {} of {n_chunks}", c + 1));
    }
    drop(_guard);
    let entries = std::mem::take(&mut *acc.lock().unwrap());
    Ok(Imatrix { entries, chunks: n_chunks, chunk_size: chunk, dataset: dataset.to_string() })
}

impl Imatrix {
    /// Mean squared activation per column (what the quantisers weight by).
    pub fn weights(&self) -> HashMap<String, Vec<f32>> {
        self.entries
            .iter()
            .map(|(k, e)| {
                let c = e.count.max(1) as f32;
                (k.clone(), e.sums.iter().map(|s| if e.count == 0 { 1.0 } else { s / c }).collect())
            })
            .collect()
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
            return self.save_gguf(path);
        }
        // Legacy .dat (llama-imatrix --output-format dat).
        let mut out = Vec::new();
        let mut names: Vec<&String> = self.entries.keys().collect();
        names.sort();
        out.extend((names.len() as i32).to_le_bytes());
        let ncall = self.chunks.max(1) as i32;
        for n in names {
            let e = &self.entries[n];
            out.extend((n.len() as i32).to_le_bytes());
            out.extend(n.as_bytes());
            out.extend(ncall.to_le_bytes());
            out.extend((e.sums.len() as i32).to_le_bytes());
            for s in &e.sums {
                let (v, c) = if e.count == 0 { (1.0, 1.0) } else { (*s, e.count as f32) };
                out.extend(((v / c) * ncall as f32).to_le_bytes());
            }
        }
        out.extend((self.chunks as i32).to_le_bytes());
        out.extend((self.dataset.len() as i32).to_le_bytes());
        out.extend(self.dataset.as_bytes());
        std::fs::write(path, out)?;
        Ok(())
    }

    fn save_gguf(&self, path: &Path) -> Result<()> {
        let kvs = vec![
            ("general.type".to_string(), Value::Str("imatrix".into())),
            ("imatrix.datasets".into(), Value::Array(8, vec![Value::Str(self.dataset.clone())])),
            ("imatrix.chunk_count".into(), Value::U32(self.chunks as u32)),
            ("imatrix.chunk_size".into(), Value::U32(self.chunk_size as u32)),
        ];
        let mut names: Vec<&String> = self.entries.keys().collect();
        names.sort();
        let mut decl = Vec::new();
        for n in &names {
            let e = &self.entries[*n];
            decl.push((format!("{n}.in_sum2"), vec![e.sums.len() as u64, 1], 0));
            decl.push((format!("{n}.counts"), vec![1, 1], 0));
        }
        let mut w = Writer::create(path, &kvs, &decl)?;
        for n in names {
            let e = &self.entries[n];
            w.write_tensor(&e.sums.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            w.write_tensor(&(e.count as f32).to_le_bytes())?;
        }
        w.finish()?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Imatrix> {
        let bytes = std::fs::read(path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
        if bytes.starts_with(b"GGUF") {
            let g = GgufFile::open(path)?;
            let mut f = std::fs::File::open(path)?;
            let mut entries = HashMap::new();
            for t in &g.tensors {
                if let Some(base) = t.name.strip_suffix(".in_sum2") {
                    let data = g.read_tensor(&mut f, t)?;
                    let sums: Vec<f32> = data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                    let ct = g.tensors.iter().find(|c| c.name == format!("{base}.counts"));
                    let count = match ct {
                        Some(ct) => {
                            let d = g.read_tensor(&mut f, ct)?;
                            d.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).sum::<f32>() as u64
                        }
                        None => 1,
                    };
                    entries.insert(base.to_string(), Entry { sums, count });
                }
            }
            let chunks = g.get("imatrix.chunk_count").and_then(Value::as_i64).unwrap_or(0) as usize;
            let chunk_size = g.get("imatrix.chunk_size").and_then(Value::as_i64).unwrap_or(0) as usize;
            let dataset = match g.get("imatrix.datasets") {
                Some(Value::Array(_, v)) => v.first().and_then(Value::as_str).unwrap_or("").to_string(),
                _ => String::new(),
            };
            return Ok(Imatrix { entries, chunks, chunk_size, dataset });
        }
        let mut at = 0usize;
        fn rd(b: &[u8], at: &mut usize) -> Result<i32> {
            let v = b.get(*at..*at + 4).ok_or_else(|| Error::new("The imatrix file ends early"))?;
            *at += 4;
            Ok(i32::from_le_bytes(v.try_into().unwrap()))
        }
        let n = rd(&bytes, &mut at)?;
        if !(0..1 << 20).contains(&n) {
            bail!("{} is not an imatrix file", path.display());
        }
        let mut entries = HashMap::new();
        for _ in 0..n {
            let len = rd(&bytes, &mut at)? as usize;
            let name = String::from_utf8_lossy(bytes.get(at..at + len).ok_or_else(|| Error::new("The imatrix file ends early"))?).into_owned();
            at += len;
            let ncall = rd(&bytes, &mut at)?;
            let nval = rd(&bytes, &mut at)? as usize;
            let vals = bytes.get(at..at + nval * 4).ok_or_else(|| Error::new("The imatrix file ends early"))?;
            at += nval * 4;
            // Stored as mean·ncall; keep as sums over `ncall` pseudo-rows.
            let sums: Vec<f32> = vals.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            entries.insert(name, Entry { sums, count: ncall.max(1) as u64 });
        }
        let chunks = rd(&bytes, &mut at).unwrap_or(0).max(0) as usize;
        let dataset = match rd(&bytes, &mut at) {
            Ok(l) if l > 0 => bytes.get(at..at + l as usize).map(|b| String::from_utf8_lossy(b).into_owned()).unwrap_or_default(),
            _ => String::new(),
        };
        Ok(Imatrix { entries, chunks, chunk_size: 0, dataset })
    }

    pub fn summary(&self) -> Json {
        let mut rows: Vec<(String, f64, usize)> = self
            .entries
            .iter()
            .map(|(k, e)| {
                let c = e.count.max(1) as f64;
                let mean = e.sums.iter().map(|&s| s as f64 / c).sum::<f64>() / e.sums.len().max(1) as f64;
                (k.clone(), mean, e.sums.len())
            })
            .collect();
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        obj! {
            "entries" => rows.len() as i64,
            "chunks" => self.chunks as i64,
            "chunk_size" => self.chunk_size as i64,
            "dataset" => self.dataset.as_str(),
            "tensors" => Json::Array(rows.into_iter().map(|(n, m, c)| obj! { "name" => n, "mean_sq" => m, "columns" => c as i64 }).collect()),
        }
    }
}
