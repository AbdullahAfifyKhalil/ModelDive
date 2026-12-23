//! Franken-models (ROADMAP F36): a new model stacked from slices of layers of one or more models
//! of the same width — mergekit's `passthrough` method. Slices are taken in order and their layers
//! renumbered from 0; everything outside the blocks (embeddings, final norm, output head) comes
//! from the first slice's model; `config.json`'s layer count is updated.
//!
//! Layer ranges are half-open like mergekit's `layer_range: [start, end]`.

use std::path::{Path, PathBuf};

use modeldive_core::{bail, obj, Error, Json, Result, Source};

use super::output;
use super::st_write::{Decl, Dtype, ShardedStWriter};

#[derive(Debug, Clone, PartialEq)]
pub struct Slice {
    pub model: PathBuf,
    pub start: usize,
    pub end: usize,
}

/// `PATH:START-END` (the last colon splits, so paths may hold colons).
pub fn parse_slice(s: &str) -> Result<Slice> {
    let (p, r) = s.rsplit_once(':').ok_or_else(|| Error::new(format!("{s}: expected PATH:START-END")))?;
    let (a, b) = r.split_once('-').ok_or_else(|| Error::new(format!("{s}: expected START-END after the colon")))?;
    let (start, end) = (a.trim().parse().map_err(|_| Error::new(format!("{s}: bad start")))?, b.trim().parse().map_err(|_| Error::new(format!("{s}: bad end")))?);
    if end <= start {
        bail!("{s}: the end layer must come after the start (ranges are half-open)");
    }
    Ok(Slice { model: PathBuf::from(p), start, end })
}

/// Where a tensor name holds its block number: (segment index, layer).
fn layer_at(name: &str) -> Option<(usize, usize)> {
    let parts: Vec<&str> = name.split('.').collect();
    (0..parts.len().saturating_sub(1)).find_map(|i| (matches!(parts[i], "layers" | "layer" | "h" | "blocks" | "block" | "blk")).then(|| parts[i + 1].parse().ok().map(|l| (i + 1, l))).flatten())
}

fn renumber(name: &str, seg: usize, layer: usize) -> String {
    name.split('.').enumerate().map(|(i, p)| if i == seg { layer.to_string() } else { p.to_string() }).collect::<Vec<_>>().join(".")
}

/// How many blocks a model has (highest block number + 1).
pub fn layer_count(src: &dyn Source) -> usize {
    src.tensors().iter().filter_map(|t| layer_at(&t.name)).map(|(_, l)| l + 1).max().unwrap_or(0)
}

/// One output tensor: its new name, shape, and where it is read from.
#[derive(Debug, Clone)]
pub struct Pick {
    pub name: String,
    pub shape: Vec<u64>,
    pub dtype: String,
    pub source: usize,
    pub from: String,
    /// The output block it belongs to, and the slice that made it.
    pub layer: Option<usize>,
    pub slice: Option<usize>,
}

/// The output's tensors in order: the first model's non-block tensors where they stand, with the
/// stacked blocks in place of its own.
pub fn plan(slices: &[Slice], sources: &[Box<dyn Source>]) -> Result<Vec<Pick>> {
    if slices.is_empty() {
        bail!("give at least one slice");
    }
    for (s, src) in slices.iter().zip(sources) {
        let n = layer_count(&**src);
        if s.end > n {
            bail!("{}: has {n} layers; the slice asks for {}–{}", s.model.display(), s.start, s.end);
        }
    }
    let first = &sources[0];
    let mut blocks = Vec::new();
    let mut out_layer = 0;
    for (k, (s, src)) in slices.iter().zip(sources).enumerate() {
        for l in s.start..s.end {
            for t in src.tensors().iter().filter(|t| t.readable) {
                let Some((seg, tl)) = layer_at(&t.name) else { continue };
                if tl != l {
                    continue;
                }
                let name = renumber(&t.name, seg, out_layer);
                // The same tensor in the first model's block 0 (when it has one) must match in shape.
                if let Ok(f) = first.info(&renumber(&t.name, seg, 0)) {
                    if f.shape != t.shape {
                        bail!("{}: {} is {:?} but {:?} in the first model — slices must share the width", s.model.display(), t.name, t.shape, f.shape);
                    }
                }
                blocks.push(Pick { name, shape: t.shape.clone(), dtype: t.dtype.clone(), source: k, from: t.name.clone(), layer: Some(out_layer), slice: Some(k) });
            }
            out_layer += 1;
        }
    }
    let mut out = Vec::new();
    let mut placed = false;
    for t in first.tensors().iter().filter(|t| t.readable) {
        if layer_at(&t.name).is_some() {
            if !placed {
                out.append(&mut blocks);
                placed = true;
            }
            continue;
        }
        out.push(Pick { name: t.name.clone(), shape: t.shape.clone(), dtype: t.dtype.clone(), source: 0, from: t.name.clone(), layer: None, slice: None });
    }
    if !placed {
        out.append(&mut blocks);
    }
    Ok(out)
}

/// Build the model at `out` (a folder, or a .safetensors path). `each` sees every written tensor.
pub fn run(slices: &[Slice], out: &Path, progress: &dyn Fn(f64, &str), each: &mut dyn FnMut(&Pick)) -> Result<Json> {
    let started = std::time::Instant::now();
    output::guard(out, output::Writes::NewConfig, &slices.iter().map(|s| s.model.as_path()).collect::<Vec<_>>())?;
    let target = output::safetensors_target(out)?;
    let sources: Vec<Box<dyn Source>> = slices.iter().map(|s| crate::gguf::open(&s.model)).collect::<Result<_>>()?;
    let picks = plan(slices, &sources)?;
    let layers = slices.iter().map(|s| s.end - s.start).sum::<usize>();
    let decls: Vec<Decl> = picks.iter().map(|p| Decl::new(&p.name, &p.shape, Dtype::like(&p.dtype))).collect();
    let recipe: Vec<String> = slices.iter().map(|s| format!("{}:{}-{}", modeldive_core::source::display_name(&s.model), s.start, s.end)).collect();
    let meta = vec![("format".to_string(), "pt".to_string()), ("merge_method".into(), "passthrough".into()), ("slices".into(), recipe.join(","))];
    let mut w = ShardedStWriter::create(&target.file, decls.iter().map(|d| vec![d.clone()]).collect(), meta, 0)?;
    let total: u64 = picks.iter().map(|p| p.shape.iter().product::<u64>()).sum();
    let mut done = 0u64;
    for (p, d) in picks.iter().zip(&decls) {
        modeldive_core::stop::check()?;
        let numel: u64 = p.shape.iter().product();
        let x = sources[p.source].read_range(&p.from, 0, numel)?;
        let mut bytes = Vec::with_capacity(d.bytes as usize);
        Dtype::from_name(&d.dtype).unwrap_or(Dtype::F32).encode(&x, &mut bytes);
        w.tensor(&bytes)?;
        done += numel;
        progress(done as f64 / total.max(1) as f64, &p.name);
        each(p);
    }
    let written = w.finish()?;
    // The slices' own blocks and the first model's other tensors that could not be read.
    let skipped: Vec<Json> = slices
        .iter()
        .zip(&sources)
        .enumerate()
        .flat_map(|(k, (s, src))| {
            let used = move |name: &str| layer_at(name).map_or(k == 0, |(_, l)| (s.start..s.end).contains(&l));
            match super::tools::left_out(src.tensors().iter().filter(|t| used(&t.name))) {
                Json::Array(a) => a,
                _ => Vec::new(),
            }
        })
        .collect();
    let dir = target.dir;
    super::tools::copy_sidecars(&sources[0].folder(), &dir);
    // The layer count in config.json.
    let cfg = dir.join("config.json");
    if let Ok(Json::Object(mut fields)) = std::fs::read_to_string(&cfg).map_err(Error::from).and_then(|t| Json::parse(&t)) {
        for (k, v) in fields.iter_mut() {
            if matches!(k.as_str(), "num_hidden_layers" | "n_layer" | "num_layers" | "n_layers") {
                *v = Json::from(layers as i64);
            }
            if k == "layer_types" {
                if let Json::Array(a) = v {
                    let old = a.clone();
                    *a = slices.iter().flat_map(|s| (s.start..s.end).map(|l| old.get(l).or(old.last()).cloned().unwrap_or(Json::Null))).collect();
                }
            }
        }
        std::fs::write(&cfg, Json::Object(fields).to_pretty()).ok();
    }
    Ok(obj! { "file" => target.file.to_string_lossy().to_string(), "layers" => layers as i64, "tensors" => decls.len() as i64, "removed" => Json::Array(written.removed.into_iter().map(Json::Str).collect()), "skipped" => Json::Array(skipped), "float64_as_float32" => Json::Array(picks.iter().filter(|p| p.dtype == "float64").map(|p| Json::Str(p.name.clone())).collect()), "bytes" => written.bytes as i64, "slices" => recipe, "seconds" => started.elapsed().as_secs_f64() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slices_and_names() {
        let s = parse_slice("/a:b/model:2-5").unwrap();
        assert_eq!((s.model, s.start, s.end), (PathBuf::from("/a:b/model"), 2, 5));
        assert!(parse_slice("m:5-2").is_err());
        assert_eq!(layer_at("model.layers.12.mlp.up_proj.weight"), Some((2, 12)));
        assert_eq!(renumber("model.layers.12.mlp.up_proj.weight", 2, 3), "model.layers.3.mlp.up_proj.weight");
        assert_eq!(layer_at("lm_head.weight"), None);
    }
}
