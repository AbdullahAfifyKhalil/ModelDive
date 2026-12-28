//! MLX (Apple's array framework) quantisation.
//!
//! MLX stores weights in safetensors or `.npz`, so the container is read by those readers. What is
//! specific to MLX is how it quantises: a layer's `weight` becomes `bits`-bit integers packed into
//! uint32 words, with one `scales` and one `biases` value per group of `group_size` weights, and
//! `w = q * scale + bias`. This wrapper presents such a triple as the weight it stands for.

use std::collections::HashMap;
use std::path::Path;

use crate::source::check_range;
use crate::{Error, Json, Result, Source, TensorInfo};

const GROUP_SIZES: [u64; 4] = [64, 32, 128, 16];
const BITS: [u64; 6] = [4, 8, 2, 3, 5, 6];

struct Quantised {
    layer: String,
    bits: u64,
    /// uint32 words per row of the packed tensor.
    packed_cols: u64,
}

pub struct MlxSource {
    inner: Box<dyn Source>,
    tensors: Vec<TensorInfo>,
    quantised: HashMap<String, Quantised>,
}

/// Unpack `bits`-wide unsigned integers from little-endian words, lowest bits first, as one stream.
pub fn unpack(words: &[u8], bits: u64, out: &mut Vec<u32>) {
    if bits == 0 || bits > 16 {
        return;
    }
    let total_bits = words.len() as u64 * 8;
    let mask = (1u64 << bits) - 1;
    let mut at = 0u64;
    while at + bits <= total_bits {
        let byte = (at / 8) as usize;
        let mut chunk = 0u64;
        for k in 0..(bits + (at % 8)).div_ceil(8) as usize {
            chunk |= (words.get(byte + k).copied().unwrap_or(0) as u64) << (8 * k);
        }
        out.push(((chunk >> (at % 8)) & mask) as u32);
        at += bits;
    }
}

fn layout(config: &Json, layer: &str, packed_cols: u64, groups: u64) -> Option<(u64, u64)> {
    if packed_cols == 0 || groups == 0 {
        return None;
    }
    let fits = |bits: u64, group: u64| {
        if !(1..=16).contains(&bits) || group == 0 {
            return false;
        }
        packed_cols.checked_mul(32) == groups.checked_mul(group).and_then(|g| g.checked_mul(bits))
    };
    let quantization = config.get("quantization");
    for settings in [quantization.and_then(|q| q.get(layer)), quantization].into_iter().flatten() {
        let (Some(bits), Some(group)) = (settings.get("bits").and_then(Json::as_i64), settings.get("group_size").and_then(Json::as_i64)) else {
            continue;
        };
        if bits <= 0 || bits > 16 || group <= 0 {
            continue;
        }
        if settings.get("mode").and_then(Json::as_str).is_some_and(|m| m != "affine") {
            return None;
        }
        if fits(bits as u64, group as u64) {
            return Some((bits as u64, group as u64));
        }
    }
    GROUP_SIZES.iter().flat_map(|&g| BITS.iter().map(move |&b| (b, g))).find(|&(b, g)| fits(b, g))
}

pub fn is_mlx(source: &dyn Source) -> bool {
    if source.metadata().get("format").and_then(Json::as_str) == Some("mlx") {
        return true;
    }
    let names: std::collections::HashSet<&str> = source.tensors().iter().map(|t| t.name.as_str()).collect();
    source.tensors().iter().any(|t| {
        t.dtype == "uint32" && t.name.ends_with(".weight") && names.contains(format!("{}.scales", &t.name[..t.name.len() - 7]).as_str())
    })
}

/// Present `source` as an MLX model if it is one, otherwise unchanged.
pub fn wrap(source: Box<dyn Source>) -> Box<dyn Source> {
    if !is_mlx(source.as_ref()) {
        return source;
    }
    let config = source.config();
    let by_name: HashMap<&str, &TensorInfo> = source.tensors().iter().map(|t| (t.name.as_str(), t)).collect();
    let mut tensors = Vec::new();
    let mut quantised = HashMap::new();
    for info in source.tensors() {
        let layer = info.name.strip_suffix(".weight");
        let scales = layer.and_then(|l| by_name.get(format!("{l}.scales").as_str()));
        let biases = layer.and_then(|l| by_name.get(format!("{l}.biases").as_str()));
        let (Some(layer), Some(scales), Some(biases)) = (layer, scales, biases) else {
            tensors.push(info.clone());
            continue;
        };
        if info.dtype != "uint32"
            || info.shape.is_empty()
            || scales.shape.len() != info.shape.len()
            || biases.shape != scales.shape
            || info.shape[..info.shape.len() - 1] != scales.shape[..scales.shape.len() - 1]
        {
            tensors.push(info.clone());
            continue;
        }
        let packed_cols = *info.shape.last().unwrap();
        let groups = *scales.shape.last().unwrap();
        match layout(&config, layer, packed_cols, groups) {
            None => {
                let mut kept = info.clone();
                kept.note = Some("Quantised by MLX with a scheme ModelDive cannot decode. The raw packed words are shown.".into());
                tensors.push(kept);
            }
            Some((bits, group)) => {
                let mut shape = info.shape.clone();
                *shape.last_mut().unwrap() = groups * group;
                let numel = crate::readers::common::product(&shape);
                let overhead = (scales.nbytes + biases.nbytes) as f64 * 8.0 / numel.max(1) as f64;
                let mut decoded = TensorInfo::new(&info.name, shape, format!("MLX_Q{bits}"), info.nbytes);
                decoded.readable = info.readable;
                decoded.note = Some(format!(
                    "Quantised by MLX to {bits} bits in groups of {group} ({:.2} bits per weight with its scales and biases). Values shown are dequantised.",
                    bits as f64 + overhead
                ));
                tensors.push(decoded);
                quantised.insert(info.name.clone(), Quantised { layer: layer.to_string(), bits, packed_cols });
            }
        }
    }
    Box::new(MlxSource { inner: source, tensors, quantised })
}

impl Source for MlxSource {
    fn format(&self) -> String {
        "mlx".into()
    }
    fn path(&self) -> &Path {
        self.inner.path()
    }
    fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    fn metadata(&self) -> Json {
        self.inner.metadata()
    }
    fn config(&self) -> Json {
        self.inner.config()
    }
    fn extras(&self) -> Json {
        self.inner.extras()
    }
    fn graph(&self) -> Option<Json> {
        self.inner.graph()
    }
    fn embedded_tokens(&self) -> Option<Vec<String>> {
        self.inner.embedded_tokens()
    }
    fn folder(&self) -> std::path::PathBuf {
        self.inner.folder()
    }
    fn mapped(&self, name: &str) -> Option<crate::map::Mapped> {
        if self.quantised.contains_key(name) {
            return None;
        }
        self.inner.mapped(name)
    }
    fn read_bytes(&self, name: &str, start: u64, count: u64) -> Result<Vec<u8>> {
        self.inner.read_bytes(name, start, count)
    }

    fn first_group(&self, name: &str) -> Option<(u32, usize, f32, f32)> {
        let q = self.quantised.get(name)?;
        let info = self.tensors.iter().find(|t| t.name == name)?;
        let scales_name = format!("{}.scales", q.layer);
        let groups = *self.inner.info(&scales_name).ok()?.shape.last()?;
        let group = (*info.shape.last()? / groups.max(1)) as usize;
        let scale = *self.inner.read_range(&scales_name, 0, 1).ok()?.first()?;
        let bias = *self.inner.read_range(&format!("{}.biases", q.layer), 0, 1).ok()?.first()?;
        Some((q.bits as u32, group, scale, bias))
    }

    fn read_range(&self, name: &str, start: u64, count: u64) -> Result<Vec<f32>> {
        let Some(q) = self.quantised.get(name) else { return self.inner.read_range(name, start, count) };
        let info = self.tensors.iter().find(|t| t.name == name).ok_or_else(|| Error::new(format!("No tensor named {name:?}")))?;
        check_range(info, start, count)?;
        let cols = *info.shape.last().unwrap_or(&0);
        let scales_name = format!("{}.scales", q.layer);
        let biases_name = format!("{}.biases", q.layer);
        let groups = *self.inner.info(&scales_name)?.shape.last().unwrap_or(&0);
        if cols == 0 || groups == 0 || cols % groups != 0 || q.bits == 0 || q.bits > 16 {
            return Err(Error::new(format!("Invalid MLX quantised shape for {name}")));
        }
        let group = cols / groups;
        let first_row = start / cols;
        let rows = (start + count).div_ceil(cols) - first_row;
        let words = self.inner.read_bytes(name, first_row * q.packed_cols, rows * q.packed_cols)?;
        let scales = self.inner.read_range(&scales_name, first_row * groups, rows * groups)?;
        let biases = self.inner.read_range(&biases_name, first_row * groups, rows * groups)?;
        let mut out = Vec::with_capacity((rows * cols) as usize);
        let mut unpacked = Vec::with_capacity(cols as usize);
        let row_bytes = (q.packed_cols * 4) as usize;
        for r in 0..rows as usize {
            unpacked.clear();
            unpack(&words[r * row_bytes..(r + 1) * row_bytes], q.bits, &mut unpacked);
            for (i, &v) in unpacked.iter().take(cols as usize).enumerate() {
                let g = r * groups as usize + i / group as usize;
                out.push(v as f32 * scales[g] + biases[g]);
            }
        }
        let skip = (start - first_row * cols) as usize;
        Ok(out[skip..skip + count as usize].to_vec())
    }
}
