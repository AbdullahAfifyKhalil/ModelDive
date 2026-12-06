//! The architecture map: how a model is laid out on disk, byte by byte.
//!
//! `build(path)` reads only structure (headers, tables, directories, protobuf field headers) and
//! returns a `Layout`: for every file of the model its regions (magic, header, metadata entries,
//! tensor table, padding, tensor data, tokenizer, index, config…) with exact byte offsets, the
//! tensors with their place, dtype and alignment, the quantisation block layouts in use, and the
//! logical layers the tensors belong to. Nothing is decoded and nothing is executed.
//!
//! Formats parsed byte-exactly: GGUF, safetensors (single, sharded with an index), model folders
//! (Hugging Face, MLX, quantised GPTQ/AWQ/… layouts, diffusers: every file mapped, weight files
//! parsed), NumPy .npy, zip containers (PyTorch .pt/.pth/.bin, .npz, Keras 3), ONNX (protobuf
//! fields of the model, graph and every initializer, external data). Every other format the
//! readers open gets a coarser map: the whole file, and tensors placed by their memory-mapped
//! offsets where the reader exposes them (otherwise listed without a byte position).

mod parse;
pub mod templates;

use std::path::{Path, PathBuf};

use crate::{obj, Json, Result};

/// What a region of a file holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Magic,
    Header,
    Metadata,
    Tokenizer,
    Table,
    Padding,
    Tensor,
    Index,
    Config,
    Graph,
    Container,
    Other,
}

impl Kind {
    pub const ALL: [Kind; 12] = [Kind::Magic, Kind::Header, Kind::Metadata, Kind::Tokenizer, Kind::Table, Kind::Padding, Kind::Tensor, Kind::Index, Kind::Config, Kind::Graph, Kind::Container, Kind::Other];
    pub fn id(self) -> &'static str {
        match self {
            Kind::Magic => "magic",
            Kind::Header => "header",
            Kind::Metadata => "metadata",
            Kind::Tokenizer => "tokenizer",
            Kind::Table => "table",
            Kind::Padding => "padding",
            Kind::Tensor => "tensor",
            Kind::Index => "index",
            Kind::Config => "config",
            Kind::Graph => "graph",
            Kind::Container => "container",
            Kind::Other => "other",
        }
    }
    pub fn from_id(s: &str) -> Option<Kind> {
        Kind::ALL.into_iter().find(|k| k.id() == s)
    }
}

/// One stretch of bytes in a file.
#[derive(Debug, Clone)]
pub struct Region {
    pub start: u64,
    pub len: u64,
    pub kind: Kind,
    /// Short name ("magic", a metadata key, a tensor name).
    pub label: String,
    /// One line about it (a value, a dtype and shape, a count).
    pub detail: String,
    /// The tensor whose bytes these are.
    pub tensor: Option<String>,
}

impl Region {
    pub fn new(start: u64, len: u64, kind: Kind, label: impl Into<String>, detail: impl Into<String>) -> Region {
        Region { start, len, kind, label: label.into(), detail: detail.into(), tensor: None }
    }
    pub fn end(&self) -> u64 {
        self.start + self.len
    }
}

/// One file of the model and its regions, in byte order.
#[derive(Debug, Clone)]
pub struct FileMap {
    pub path: PathBuf,
    pub name: String,
    pub size: u64,
    /// What the file is ("GGUF v3", "safetensors shard", "config").
    pub role: String,
    pub regions: Vec<Region>,
}

/// A tensor and where its bytes are.
#[derive(Debug, Clone)]
pub struct Place {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    /// Index into `Layout::files`, and the byte range there; None when the format does not say.
    pub file: Option<usize>,
    pub start: u64,
    pub len: u64,
    /// The largest power of two (up to 4096) the start offset is a multiple of.
    pub align: u64,
    /// Index into `Layout::layers`.
    pub layer: usize,
    /// Index into `Layout::quant` when the tensor is stored quantised.
    pub quant: Option<usize>,
}

/// One field of a quantised block, drawn bit by bit.
#[derive(Debug, Clone)]
pub struct Field {
    pub name: &'static str,
    pub bits: u32,
    pub what: &'static str,
}

/// How one block (or group) of quantised weights is stored.
#[derive(Debug, Clone)]
pub struct QuantBlock {
    pub name: String,
    /// Weights per block or group.
    pub weights: usize,
    /// Bytes per block, when the block is stored as one record (GGUF); 0 when its parts live in
    /// separate tensors (MLX, GPTQ, AWQ).
    pub bytes: usize,
    pub fields: Vec<Field>,
    pub note: String,
}

impl QuantBlock {
    pub fn bits_per_weight(&self) -> f64 {
        let bits: u32 = self.fields.iter().map(|f| f.bits).sum();
        bits as f64 / self.weights.max(1) as f64
    }
}

/// A logical layer: the tensors that belong to one block of the network.
#[derive(Debug, Clone)]
pub struct Layer {
    /// "embedding", "output", "other", or the name prefix with its number ("model.layers.3").
    pub key: String,
    pub number: Option<usize>,
    pub tensors: Vec<usize>,
    pub bytes: u64,
}

#[derive(Debug, Clone, Default)]
pub struct Layout {
    pub format: String,
    pub root: PathBuf,
    pub files: Vec<FileMap>,
    pub tensors: Vec<Place>,
    pub layers: Vec<Layer>,
    pub quant: Vec<QuantBlock>,
    /// Things worth knowing that the regions do not show (declared alignment, where the format
    /// keeps what was not mapped).
    pub notes: Vec<String>,
}

/// Map a model file or folder.
pub fn build(path: &Path) -> Result<Layout> {
    let mut l = Layout { root: path.to_path_buf(), ..Default::default() };
    if path.is_dir() {
        parse::folder(&mut l, path)?;
    } else {
        parse::file(&mut l, path)?;
    }
    l.finish();
    Ok(l)
}

impl Layout {
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    /// Add a file's map and return its index.
    pub(crate) fn push_file(&mut self, f: FileMap) -> usize {
        self.files.push(f);
        self.files.len() - 1
    }

    pub(crate) fn place(&mut self, name: &str, dtype: &str, shape: Vec<u64>, file: Option<usize>, start: u64, len: u64) {
        let align = if file.is_some() { alignment(start) } else { 0 };
        self.tensors.push(Place { name: name.to_string(), dtype: dtype.to_string(), shape, file, start, len, align, layer: 0, quant: None });
    }

    /// The quantisation block layout of `id` (added once).
    pub(crate) fn quant_index(&mut self, q: QuantBlock) -> usize {
        if let Some(i) = self.quant.iter().position(|b| b.name == q.name) {
            return i;
        }
        self.quant.push(q);
        self.quant.len() - 1
    }

    fn finish(&mut self) {
        for f in &mut self.files {
            f.regions.sort_by_key(|r| (r.start, std::cmp::Reverse(r.len)));
            fill_gaps(f);
        }
        // Quantised tensors: GGUF block types by dtype name, affine groups by their companions.
        let names: std::collections::HashSet<String> = self.tensors.iter().map(|t| t.name.clone()).collect();
        for i in 0..self.tensors.len() {
            let t = &self.tensors[i];
            let q = gguf_block(&t.dtype).or_else(|| group_block(&t.name, &names, &self.notes));
            if let Some(q) = q {
                let qi = self.quant_index(q);
                self.tensors[i].quant = Some(qi);
            }
        }
        // Logical layers, in the order they first appear by name and number.
        let mut keys: Vec<(String, Option<usize>)> = Vec::new();
        let mut of = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            let k = layer_key(&t.name);
            let i = keys.iter().position(|x| *x == k).unwrap_or_else(|| {
                keys.push(k.clone());
                keys.len() - 1
            });
            of.push(i);
        }
        let mut order: Vec<usize> = (0..keys.len()).collect();
        let rank = |k: &(String, Option<usize>)| match (k.0.as_str(), k.1) {
            ("embedding", _) => (0, String::new(), 0),
            ("output", _) => (2, String::new(), 0),
            ("other", _) => (3, String::new(), 0),
            (p, n) => (1, p.rsplit_once('.').map_or(p, |x| x.0).to_string(), n.unwrap_or(0)),
        };
        order.sort_by_key(|&i| rank(&keys[i]));
        let mut new_of = vec![0; keys.len()];
        for (pos, &i) in order.iter().enumerate() {
            new_of[i] = pos;
        }
        self.layers = order.iter().map(|&i| Layer { key: keys[i].0.clone(), number: keys[i].1, tensors: Vec::new(), bytes: 0 }).collect();
        for (ti, &k) in of.iter().enumerate() {
            let l = &mut self.layers[new_of[k]];
            l.tensors.push(ti);
            l.bytes += self.tensors[ti].len;
            self.tensors[ti].layer = new_of[k];
        }
    }

    /// The regions of one file that belong to a tensor, by tensor name.
    pub fn tensor_region(&self, name: &str) -> Option<(usize, usize)> {
        for (fi, f) in self.files.iter().enumerate() {
            if let Some(ri) = f.regions.iter().position(|r| r.tensor.as_deref() == Some(name)) {
                return Some((fi, ri));
            }
        }
        None
    }

    /// Bytes per kind over all files.
    pub fn bytes_by_kind(&self) -> Vec<(Kind, u64)> {
        Kind::ALL
            .into_iter()
            .map(|k| (k, self.files.iter().flat_map(|f| &f.regions).filter(|r| r.kind == k).map(|r| r.len).sum()))
            .filter(|(_, b)| *b > 0)
            .collect()
    }

    /// The map as data (for the API, MCP and the assistant): files with their regions (at most
    /// `max_regions` per file), tensors, layers, block layouts.
    pub fn to_json(&self, max_regions: usize) -> Json {
        let files: Vec<Json> = self
            .files
            .iter()
            .map(|f| {
                let regions: Vec<Json> = f
                    .regions
                    .iter()
                    .take(max_regions)
                    .map(|r| {
                        let mut o = obj! { "start" => r.start as i64, "len" => r.len as i64, "kind" => r.kind.id(), "label" => r.label.clone(), "detail" => r.detail.clone() };
                        if let Some(t) = &r.tensor {
                            o.insert("tensor", t.clone());
                        }
                        o
                    })
                    .collect();
                obj! { "name" => f.name.clone(), "path" => f.path.display().to_string(), "size" => f.size as i64, "role" => f.role.clone(), "regions" => regions.len() as i64, "regions_total" => f.regions.len() as i64, "region_list" => Json::Array(regions) }
            })
            .collect();
        let quant: Vec<Json> = self
            .quant
            .iter()
            .map(|q| obj! { "name" => q.name.clone(), "weights" => q.weights as i64, "bytes" => q.bytes as i64, "bits_per_weight" => q.bits_per_weight(), "fields" => Json::Array(q.fields.iter().map(|f| obj! { "name" => f.name, "bits" => f.bits as i64, "what" => f.what }).collect()), "note" => q.note.clone() })
            .collect();
        let layers: Vec<Json> = self.layers.iter().map(|l| obj! { "key" => l.key.clone(), "number" => l.number.map(|n| n as i64), "tensors" => l.tensors.len() as i64, "bytes" => l.bytes as i64 }).collect();
        let by_kind: Vec<Json> = self.bytes_by_kind().into_iter().map(|(k, b)| obj! { "kind" => k.id(), "bytes" => b as i64 }).collect();
        obj! {
            "format" => self.format.clone(), "root" => self.root.display().to_string(), "bytes" => self.total_bytes() as i64,
            "files" => Json::Array(files), "tensors" => self.tensors.len() as i64, "layers" => Json::Array(layers),
            "quant_blocks" => Json::Array(quant), "bytes_by_kind" => Json::Array(by_kind),
            "notes" => Json::Array(self.notes.iter().map(|n| Json::from(n.as_str())).collect()),
        }
    }

    /// One tensor's place, as data.
    pub fn tensor_json(&self, i: usize) -> Json {
        let t = &self.tensors[i];
        obj! {
            "name" => t.name.clone(), "dtype" => t.dtype.clone(), "shape" => Json::Array(t.shape.iter().map(|&d| Json::from(d as i64)).collect()),
            "file" => t.file.map(|f| self.files[f].name.clone()), "start" => t.start as i64, "end" => (t.start + t.len) as i64, "bytes" => t.len as i64,
            "aligned_to" => t.align as i64, "layer" => self.layers[t.layer].key.clone(), "quant" => t.quant.map(|q| self.quant[q].name.clone()),
        }
    }
}

/// The largest power of two up to 4096 that `offset` is a multiple of.
pub fn alignment(offset: u64) -> u64 {
    if offset == 0 {
        4096
    } else {
        (1u64 << offset.trailing_zeros().min(12)).min(4096)
    }
}

/// Bytes no region covers become "unmapped" regions, so the map always spans the file.
fn fill_gaps(f: &mut FileMap) {
    let mut out = Vec::with_capacity(f.regions.len() + 4);
    let mut at = 0u64;
    // Only top-level coverage counts: a region inside another (a tensor's bytes inside a zip
    // entry) does not move the cursor back.
    for r in std::mem::take(&mut f.regions) {
        if r.start > at {
            out.push(Region::new(at, r.start - at, Kind::Other, "unmapped", ""));
        }
        at = at.max(r.end());
        out.push(r);
    }
    if f.size > at {
        out.push(Region::new(at, f.size - at, Kind::Other, "unmapped", ""));
    }
    f.regions = out;
}

/// ("model.layers", Some(3)) for "model.layers.3.mlp.up_proj.weight"; "embedding", "output" or
/// "other" for tensors outside the numbered blocks.
pub fn layer_key(name: &str) -> (String, Option<usize>) {
    let parts: Vec<&str> = name.split(['.', '/']).collect();
    for (i, p) in parts.iter().enumerate() {
        if i > 0 && !p.is_empty() && p.len() < 6 && p.bytes().all(|b| b.is_ascii_digit()) {
            return (parts[..=i].join("."), p.parse().ok());
        }
    }
    let lower = name.to_lowercase();
    if ["embed", "tok_embd", "token_embd", "wte", "wpe", "word_embeddings", "position_embeddings", "token_embedding"].iter().any(|k| lower.contains(k)) {
        ("embedding".into(), None)
    } else if ["lm_head", "output", "head", "classifier", "final", "norm_f", "ln_f"].iter().any(|k| lower.contains(k)) {
        ("output".into(), None)
    } else {
        ("other".into(), None)
    }
}

const fn f(name: &'static str, bits: u32, what: &'static str) -> Field {
    Field { name, bits, what }
}

/// The block layouts of llama.cpp's quantised types, field by field (from ggml-common.h).
pub fn gguf_block(dtype: &str) -> Option<QuantBlock> {
    const D: &str = "block scale (f16)";
    const M: &str = "block minimum (f16)";
    const DMIN: &str = "scale of the sub-block minimums (f16)";
    let (weights, fields): (usize, Vec<Field>) = match dtype {
        "Q4_0" => (32, vec![f("d", 16, D), f("qs", 128, "32 × 4-bit values, two per byte")]),
        "Q4_1" => (32, vec![f("d", 16, D), f("m", 16, M), f("qs", 128, "32 × 4-bit values")]),
        "Q5_0" => (32, vec![f("d", 16, D), f("qh", 32, "the fifth bit of each value"), f("qs", 128, "low 4 bits of 32 values")]),
        "Q5_1" => (32, vec![f("d", 16, D), f("m", 16, M), f("qh", 32, "the fifth bit of each value"), f("qs", 128, "low 4 bits of 32 values")]),
        "Q8_0" => (32, vec![f("d", 16, D), f("qs", 256, "32 × 8-bit signed values")]),
        "Q8_1" => (32, vec![f("d", 16, D), f("s", 16, "d × sum of the values (f16)"), f("qs", 256, "32 × 8-bit signed values")]),
        "Q2_K" => (256, vec![f("scales", 128, "16 sub-blocks: 4-bit scale and 4-bit minimum each"), f("qs", 512, "256 × 2-bit values"), f("d", 16, "super-block scale (f16)"), f("dmin", 16, DMIN)]),
        "Q3_K" => (256, vec![f("hmask", 256, "the high (third) bit of each value"), f("qs", 512, "low 2 bits of 256 values"), f("scales", 96, "16 sub-block scales, 6 bits each"), f("d", 16, "super-block scale (f16)")]),
        "Q4_K" => (256, vec![f("d", 16, "super-block scale (f16)"), f("dmin", 16, DMIN), f("scales", 96, "8 sub-blocks of 32: 6-bit scale and 6-bit minimum each"), f("qs", 1024, "256 × 4-bit values")]),
        "Q5_K" => (256, vec![f("d", 16, "super-block scale (f16)"), f("dmin", 16, DMIN), f("scales", 96, "8 sub-blocks: 6-bit scale and 6-bit minimum each"), f("qh", 256, "the fifth bit of each value"), f("qs", 1024, "low 4 bits of 256 values")]),
        "Q6_K" => (256, vec![f("ql", 1024, "low 4 bits of 256 values"), f("qh", 512, "high 2 bits of 256 values"), f("scales", 128, "16 sub-block scales, 8-bit signed"), f("d", 16, "super-block scale (f16)")]),
        "Q8_K" => (256, vec![f("d", 32, "super-block scale (f32)"), f("qs", 2048, "256 × 8-bit values"), f("bsums", 256, "sums of each group of 16 (int16)")]),
        "IQ4_NL" => (32, vec![f("d", 16, D), f("qs", 128, "32 × 4-bit indices into a non-linear table")]),
        "IQ4_XS" => (256, vec![f("d", 16, "super-block scale (f16)"), f("scales_h", 16, "high 2 bits of 8 sub-block scales"), f("scales_l", 32, "low 4 bits of 8 sub-block scales"), f("qs", 1024, "256 × 4-bit indices into a non-linear table")]),
        "MXFP4" => (32, vec![f("e", 8, "shared exponent (E8M0)"), f("qs", 128, "32 × 4-bit E2M1 values")]),
        _ => {
            // Other block types (i-quants, ternary): the total, as one field.
            let id = (0..64).find(|&i| crate::readers::gguf::type_name(i) == dtype)?;
            let (w, b) = crate::readers::quant::block_layout(id)?;
            (w, vec![f("block", (b * 8) as u32, "codebook indices, signs and scales (see ggml-common.h)")])
        }
    };
    let bits: u32 = fields.iter().map(|x| x.bits).sum();
    Some(QuantBlock { name: dtype.to_string(), weights, bytes: (bits / 8) as usize, fields, note: String::new() })
}

/// Affine group quantisation kept as separate tensors: MLX (weight + scales + biases), GPTQ and
/// AWQ (qweight + qzeros + scales). `notes` carries "bits=N group=G" when the config says.
fn group_block(name: &str, names: &std::collections::HashSet<String>, notes: &[String]) -> Option<QuantBlock> {
    let (bits, group) = notes
        .iter()
        .find_map(|n| {
            let n = n.strip_prefix("quantization: ")?;
            let get = |k: &str| n.split_whitespace().find_map(|w| w.strip_prefix(k)?.parse::<usize>().ok());
            Some((get("bits=").unwrap_or(4), get("group=").unwrap_or(64)))
        })
        .unwrap_or((4, 64));
    let bits32 = bits as u32;
    if let Some(stem) = name.strip_suffix(".weight") {
        if names.contains(&format!("{stem}.scales")) {
            let biases = names.contains(&format!("{stem}.biases"));
            let mut fields = vec![Field { name: "q", bits: bits32 * group as u32, what: "the group's values, packed into 32-bit words (weight)" }, f("scale", 16, "one per group (scales tensor)")];
            if biases {
                fields.push(f("bias", 16, "one per group (biases tensor)"));
            }
            return Some(QuantBlock { name: format!("MLX affine {bits}-bit, group {group}"), weights: group, bytes: 0, fields, note: "w = q · scale + bias; weight, scales and biases are three tensors".into() });
        }
    }
    if let Some(stem) = name.strip_suffix(".qweight") {
        let zeros = names.contains(&format!("{stem}.qzeros"));
        let mut fields = vec![Field { name: "qweight", bits: bits32 * group as u32, what: "the group's values, 32/bits per int32 along the input dimension" }, f("scale", 16, "one per group and output column (scales, f16)")];
        if zeros {
            fields.push(Field { name: "qzero", bits: bits32, what: "zero point per group and column (qzeros, packed)" });
        }
        if names.contains(&format!("{stem}.g_idx")) {
            fields.push(f("g_idx", 0, "group of each input row (act-order); 32 bits per row, not per group"));
        }
        return Some(QuantBlock { name: format!("GPTQ/AWQ {bits}-bit, group {group}"), weights: group, bytes: 0, fields, note: "w = (q − zero) · scale".into() });
    }
    None
}
