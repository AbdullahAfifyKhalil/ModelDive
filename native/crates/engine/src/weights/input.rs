//! A model to convert, opened for streaming: a GGUF file (tensors already in llama.cpp names) or
//! Hugging Face safetensors (one file, shards with an index, or a folder) mapped to llama.cpp
//! names the way `convert_hf_to_gguf.py` does for Llama / Mistral / Qwen2 / Qwen3.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use modeldive_core::{bail, Error, Json, Result, Source};

use super::gguf_file::{GgufFile, TensorEntry, Value};
use super::quants::QType;

/// One tensor of the input, under its llama.cpp name.
#[derive(Clone, Debug)]
pub struct InTensor {
    pub name: String,
    /// ggml order (dims[0] = columns).
    pub dims: Vec<u64>,
    /// Stored type id (ggml) — for safetensors the closest ggml type of its dtype.
    pub type_id: u32,
    pub src: Src,
}

#[derive(Clone, Debug)]
pub enum Src {
    Gguf(usize),
    /// Safetensors name; `permute` = heads for llama.cpp's q/k row order; `shift` added to every
    /// value (Gemma's RMSNorm weights are stored as w − 1, llama.cpp wants w).
    St { name: String, permute: Option<usize>, shift: f32 },
    /// A tensor the converter computes (Llama 3's `rope_freqs`).
    Data(Vec<f32>),
    /// MoE experts stacked into one 3-D tensor, as `convert_hf_to_gguf` does: expert e's rows
    /// follow expert e−1's.
    Stack(Vec<String>),
}

impl InTensor {
    pub fn numel(&self) -> u64 {
        self.dims.iter().product()
    }
    pub fn cols(&self) -> usize {
        self.dims.first().copied().unwrap_or(1) as usize
    }
    pub fn rows(&self) -> usize {
        (self.numel() / self.cols().max(1) as u64) as usize
    }
}

pub enum Kind {
    Gguf { file: GgufFile, handle: Mutex<File> },
    St { source: Box<dyn Source>, config: Json, folder: PathBuf },
}

pub struct Input {
    pub path: PathBuf,
    pub kind: Kind,
    pub tensors: Vec<InTensor>,
    pub arch: String,
    pub heads: usize,
    pub kv_heads: usize,
    /// Experts per MoE layer (0 = dense).
    pub n_expert: usize,
}

fn hf_to_gguf_layer(arch: &str, rest: &str) -> Option<&'static str> {
    // Gemma 2 / 3 norm around attention and the MLP on both sides.
    if matches!(arch, "gemma2" | "gemma3_text") {
        match rest {
            "post_attention_layernorm.weight" => return Some("post_attention_norm.weight"),
            "pre_feedforward_layernorm.weight" => return Some("ffn_norm.weight"),
            "post_feedforward_layernorm.weight" => return Some("post_ffw_norm.weight"),
            _ => {}
        }
    }
    Some(match rest {
        "block_sparse_moe.gate.weight" | "mlp.gate.weight" => "ffn_gate_inp.weight",
        "mlp.shared_expert.gate_proj.weight" => "ffn_gate_shexp.weight",
        "mlp.shared_expert.up_proj.weight" => "ffn_up_shexp.weight",
        "mlp.shared_expert.down_proj.weight" => "ffn_down_shexp.weight",
        "mlp.shared_expert_gate.weight" => "ffn_gate_inp_shexp.weight",
        "self_attn.qkv_proj.weight" => "attn_qkv.weight",
        "mlp.gate_up_proj.weight" => "ffn_up.weight",
        "input_layernorm.weight" => "attn_norm.weight",
        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.q_proj.bias" => "attn_q.bias",
        "self_attn.k_proj.weight" => "attn_k.weight",
        "self_attn.k_proj.bias" => "attn_k.bias",
        "self_attn.v_proj.weight" => "attn_v.weight",
        "self_attn.v_proj.bias" => "attn_v.bias",
        "self_attn.o_proj.weight" => "attn_output.weight",
        "self_attn.o_proj.bias" => "attn_output.bias",
        "self_attn.q_norm.weight" => "attn_q_norm.weight",
        "self_attn.k_norm.weight" => "attn_k_norm.weight",
        "post_attention_layernorm.weight" => "ffn_norm.weight",
        "mlp.gate_proj.weight" => "ffn_gate.weight",
        "mlp.up_proj.weight" => "ffn_up.weight",
        "mlp.down_proj.weight" => "ffn_down.weight",
        _ => return None,
    })
}

/// The llama.cpp name of a Hugging Face tensor (None = not converted).
pub fn gguf_name(hf: &str) -> Option<String> {
    gguf_name_for("llama", hf)
}

/// The llama.cpp name of a Hugging Face tensor for a `model_type`.
pub fn gguf_name_for(arch: &str, hf: &str) -> Option<String> {
    if arch == "bert" {
        return bert_name(hf);
    }
    match hf {
        "model.embed_tokens.weight" => return Some("token_embd.weight".into()),
        "model.norm.weight" => return Some("output_norm.weight".into()),
        "lm_head.weight" => return Some("output.weight".into()),
        _ => {}
    }
    let rest = hf.strip_prefix("model.layers.")?;
    let (n, part) = rest.split_once('.')?;
    let n: usize = n.parse().ok()?;
    Some(format!("blk.{n}.{}", hf_to_gguf_layer(arch, part)?))
}

/// `BertModel.filter_tensors` + gguf-py's tensor map for BERT (pooler / MLM heads dropped → None
/// with an empty name, handled by the caller).
fn bert_name(hf: &str) -> Option<String> {
    let hf = hf.strip_prefix("bert.").unwrap_or(hf);
    let fixed = |s: &str| s.replace(".gamma", ".weight").replace(".beta", ".bias");
    let hf = &fixed(hf);
    let top = match hf.as_str() {
        "embeddings.word_embeddings.weight" => "token_embd.weight",
        "embeddings.position_embeddings.weight" => "position_embd.weight",
        "embeddings.token_type_embeddings.weight" => "token_types.weight",
        "embeddings.LayerNorm.weight" => "token_embd_norm.weight",
        "embeddings.LayerNorm.bias" => "token_embd_norm.bias",
        _ => "",
    };
    if !top.is_empty() {
        return Some(top.into());
    }
    let rest = hf.strip_prefix("encoder.layer.")?;
    let (n, part) = rest.split_once('.')?;
    let n: usize = n.parse().ok()?;
    let (stem, kind) = part.rsplit_once('.')?;
    let g = match stem {
        "attention.self.query" => "attn_q",
        "attention.self.key" => "attn_k",
        "attention.self.value" => "attn_v",
        "attention.output.dense" => "attn_output",
        "attention.output.LayerNorm" => "attn_output_norm",
        "intermediate.dense" => "ffn_up",
        "output.dense" => "ffn_down",
        "output.LayerNorm" => "layer_output_norm",
        _ => return None,
    };
    Some(format!("blk.{n}.{g}.{kind}"))
}

/// Tensors BERT's converter leaves out.
fn bert_skipped(hf: &str) -> bool {
    let hf = hf.strip_prefix("bert.").unwrap_or(hf);
    matches!(hf, "embeddings.position_ids" | "pooler.dense.weight" | "pooler.dense.bias") || hf.starts_with("cls.predictions") || hf.starts_with("cls.seq_relationship")
}

fn st_type(dtype: &str) -> u32 {
    match dtype {
        "float16" => 1,
        "bfloat16" => 30,
        _ => 0,
    }
}

pub const CONVERTIBLE: &[&str] = &["llama", "mistral", "mixtral", "qwen2", "qwen3", "qwen2_moe", "qwen3_moe", "gemma", "gemma2", "gemma3_text", "phi3", "bert"];

/// An expert weight's (layer, expert, stacked llama.cpp name), e.g. Mixtral's
/// `model.layers.3.block_sparse_moe.experts.5.w1.weight` → (3, 5, "ffn_gate_exps").
fn expert_of(hf: &str) -> Option<(usize, usize, &'static str)> {
    let rest = hf.strip_prefix("model.layers.")?;
    let (l, rest) = rest.split_once('.')?;
    let rest = rest.strip_prefix("block_sparse_moe.experts.").or_else(|| rest.strip_prefix("mlp.experts."))?;
    let (e, w) = rest.split_once('.')?;
    let name = match w {
        "w1.weight" | "gate_proj.weight" => "ffn_gate_exps",
        "w2.weight" | "down_proj.weight" => "ffn_down_exps",
        "w3.weight" | "up_proj.weight" => "ffn_up_exps",
        _ => return None,
    };
    Some((l.parse().ok()?, e.parse().ok()?, name))
}

impl Input {
    pub fn open(path: &Path) -> Result<Input> {
        let is_gguf = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        if is_gguf {
            let file = GgufFile::open(path)?;
            let arch = file.arch();
            let int = |k: &str| file.get(&format!("{arch}.{k}")).and_then(Value::as_i64).unwrap_or(0) as usize;
            let (heads, kv, n_expert) = (int("attention.head_count"), int("attention.head_count_kv"), int("expert_count"));
            let tensors = file.tensors.iter().enumerate().map(|(i, t)| InTensor { name: t.name.clone(), dims: t.dims.clone(), type_id: t.type_id, src: Src::Gguf(i) }).collect();
            let handle = Mutex::new(File::open(path)?);
            return Ok(Input { path: path.to_path_buf(), kind: Kind::Gguf { file, handle }, tensors, arch, heads, kv_heads: if kv == 0 { heads } else { kv }, n_expert });
        }
        let source = modeldive_core::open(path)?;
        if !source.format().contains("safetensors") {
            bail!("Converting needs a GGUF file or Hugging Face safetensors; this is {}", source.format());
        }
        let config = source.config();
        let arch = config.get("model_type").and_then(Json::as_str).unwrap_or("").to_string();
        if !CONVERTIBLE.contains(&arch.as_str()) {
            bail!("Safetensors to GGUF covers {} models; this one is \"{arch}\". Convert it with llama.cpp first, then quantise the GGUF here.", CONVERTIBLE.join(", "));
        }
        let int = |k: &str| config.get(k).and_then(Json::as_i64).unwrap_or(0) as usize;
        let heads = int("num_attention_heads");
        let kv = if int("num_key_value_heads") == 0 { heads } else { int("num_key_value_heads") };
        let tied = config.get("tie_word_embeddings").and_then(Json::as_bool).unwrap_or(false);
        let permute = matches!(arch.as_str(), "llama" | "mistral" | "mixtral");
        let mut tensors = Vec::new();
        let n_expert = int("num_local_experts").max(int("num_experts"));
        let mut stacks: Vec<(String, Vec<Option<String>>, Vec<u64>, u32)> = Vec::new();
        for t in source.tensors() {
            if let Some((l, e, kind)) = expert_of(&t.name) {
                let name = format!("blk.{l}.{kind}.weight");
                let at = match stacks.iter().position(|s| s.0 == name) {
                    Some(i) => i,
                    None => {
                        let mut dims: Vec<u64> = t.shape.iter().rev().copied().collect();
                        dims.push(n_expert as u64);
                        stacks.push((name, vec![None; n_expert], dims, st_type(&t.dtype)));
                        stacks.len() - 1
                    }
                };
                if e < n_expert {
                    stacks[at].1[e] = Some(t.name.clone());
                }
                continue;
            }
            if t.name == "lm_head.weight" && tied {
                continue;
            }
            if t.name.contains("rotary_emb.inv_freq") || (arch == "bert" && bert_skipped(&t.name)) {
                continue;
            }
            let Some(name) = gguf_name_for(&arch, &t.name) else {
                bail!("Tensor {} has no llama.cpp name; this model layout is not supported for conversion", t.name);
            };
            let mut dims: Vec<u64> = t.shape.iter().rev().copied().collect();
            if dims.is_empty() {
                dims.push(1);
            }
            let p = if !permute {
                None
            } else if name.ends_with("attn_q.weight") {
                Some(heads)
            } else if name.ends_with("attn_k.weight") {
                Some(kv)
            } else {
                None
            };
            let shift = if arch.starts_with("gemma") && name.ends_with("norm.weight") { 1.0 } else { 0.0 };
            tensors.push(InTensor { name, dims, type_id: st_type(&t.dtype), src: Src::St { name: t.name.clone(), permute: p, shift } });
        }
        for (name, parts, dims, type_id) in stacks {
            let Some(parts) = parts.into_iter().collect::<Option<Vec<String>>>() else { bail!("{name}: some experts are missing") };
            tensors.push(InTensor { name, dims, type_id, src: Src::Stack(parts) });
        }
        if let Some(f) = super::hfmeta::llama3_rope_freqs(&config).filter(|_| arch == "llama") {
            tensors.insert(0, InTensor { name: "rope_freqs.weight".into(), dims: vec![f.len() as u64], type_id: 0, src: Src::Data(f) });
        }
        // Gemma 3 drops out-of-vocabulary embedding rows (`Gemma3Model.modify_tensors`).
        if arch == "gemma3_text" {
            if let Some(n) = super::hfmeta::gemma3_vocab_rows(path, &config) {
                if let Some(t) = tensors.iter_mut().find(|t| t.name == "token_embd.weight") {
                    if t.dims.len() == 2 && t.dims[1] > n as u64 {
                        t.dims[1] = n as u64;
                    }
                }
            }
        }
        if let Some((long, short)) = super::hfmeta::phi3_rope_factors(&config).filter(|_| arch == "phi3") {
            tensors.insert(0, InTensor { name: "rope_factors_short.weight".into(), dims: vec![short.len() as u64], type_id: 0, src: Src::Data(short) });
            tensors.insert(0, InTensor { name: "rope_factors_long.weight".into(), dims: vec![long.len() as u64], type_id: 0, src: Src::Data(long) });
        }
        let folder = if path.is_dir() { path.to_path_buf() } else { path.parent().unwrap_or(Path::new(".")).to_path_buf() };
        let arch_out = match arch.as_str() {
            "mistral" | "mixtral" => "llama".to_string(),
            "qwen2_moe" => "qwen2moe".to_string(),
            "qwen3_moe" => "qwen3moe".to_string(),
            "gemma3_text" => "gemma3".to_string(),
            _ => arch,
        };
        Ok(Input { path: path.to_path_buf(), kind: Kind::St { source, config, folder }, tensors, arch: arch_out, heads, kv_heads: kv, n_expert })
    }

    pub fn is_gguf(&self) -> bool {
        matches!(self.kind, Kind::Gguf { .. })
    }

    pub fn gguf(&self) -> Option<&GgufFile> {
        match &self.kind {
            Kind::Gguf { file, .. } => Some(file),
            _ => None,
        }
    }

    pub fn in_bytes(&self) -> u64 {
        match &self.kind {
            Kind::Gguf { file, .. } => file.tensors.iter().map(TensorEntry::nbytes).sum(),
            Kind::St { source, .. } => source.tensors().iter().map(|t| t.nbytes).sum(),
        }
    }

    /// Rows `row0..row0 + n` of a tensor as f32 (dequantised if stored quantised).
    pub fn read_rows(&self, t: &InTensor, row0: usize, n: usize) -> Result<Vec<f32>> {
        let cols = t.cols();
        match (&self.kind, &t.src) {
            (Kind::Gguf { file, handle }, Src::Gguf(i)) => {
                let e = &file.tensors[*i];
                let rb = super::gguf_file::try_type_bytes(e.type_id, cols as u64)
                    .ok_or_else(|| Error::new(format!("Tensor {} has unsupported or invalid ggml type {} for row width {cols}", e.name, e.type_id)))? as usize;
                let total_bytes = rb.checked_mul(n).ok_or_else(|| Error::new(format!("Tensor {} row buffer size overflow", e.name)))?;
                let mut buf = vec![0u8; total_bytes];
                {
                    let mut f = handle.lock().unwrap();
                    let off = (rb as u64).checked_mul(row0 as u64).and_then(|o| file.data_start.checked_add(e.offset)?.checked_add(o)).ok_or_else(|| Error::new(format!("Tensor {} offset overflow", e.name)))?;
                    f.seek(SeekFrom::Start(off))?;
                    f.read_exact(&mut buf).map_err(|_| Error::new(format!("The file ends inside tensor {}", e.name)))?;
                }
                let mut out = Vec::with_capacity(cols * n);
                match e.type_id {
                    0 | 1 | 30 => super::quants::dequantize(QType::from_id(e.type_id).unwrap(), &buf, &mut out),
                    24 => out.extend(buf.iter().map(|&b| b as i8 as f32)),
                    25 => out.extend(buf.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32)),
                    26 => out.extend(buf.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32)),
                    28 => out.extend(buf.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)),
                    q if modeldive_core::readers::quant::can_decode(q) => modeldive_core::readers::quant::decode(q, &buf, &mut out),
                    q => bail!("Tensor {} is stored as {}, which cannot be decoded", e.name, modeldive_core::readers::gguf::type_name(q)),
                }
                Ok(out)
            }
            (_, Src::Data(v)) => Ok(v[row0 * cols..(row0 + n) * cols].to_vec()),
            (Kind::St { source, .. }, Src::Stack(parts)) => {
                let per = t.rows() / parts.len().max(1);
                let mut out = Vec::with_capacity(n * cols);
                let mut r = row0;
                while r < row0 + n {
                    let (e, i) = (r / per, r % per);
                    let take = (per - i).min(row0 + n - r);
                    out.extend(source.read_range(&parts[e], (i * cols) as u64, (take * cols) as u64)?);
                    r += take;
                }
                Ok(out)
            }
            (Kind::St { source, .. }, Src::St { name, shift, .. }) if *shift != 0.0 => {
                let mut v = source.read_range(name, (row0 * cols) as u64, (n * cols) as u64)?;
                // Gemma's converter adds 1 after widening the norm to f32.
                v.iter_mut().for_each(|x| *x += *shift);
                Ok(v)
            }
            (Kind::St { source, .. }, Src::St { name, permute, .. }) => match permute {
                None => source.read_range(name, (row0 * cols) as u64, (n * cols) as u64),
                Some(h) => {
                    // llama.cpp stores each head's rotary halves interleaved: within a head of hd
                    // rows, output row i*2+j comes from input row j*(hd/2)+i. Chunks are whole heads.
                    let hd = t.rows() / h;
                    let first = row0 / hd * hd;
                    let last = (row0 + n).div_ceil(hd) * hd;
                    let raw = source.read_range(name, (first * cols) as u64, ((last - first) * cols) as u64)?;
                    let mut out = Vec::with_capacity(n * cols);
                    for r in row0..row0 + n {
                        let (head, w) = (r / hd, r % hd);
                        let (i, j) = (w / 2, w % 2);
                        let src = head * hd + j * (hd / 2) + i - first;
                        out.extend_from_slice(&raw[src * cols..(src + 1) * cols]);
                    }
                    Ok(out)
                }
            },
            _ => bail!("tensor source mismatch"),
        }
    }

    /// Raw stored bytes of a GGUF tensor (copied unchanged when its type is kept).
    pub fn raw_rows(&self, t: &InTensor, row0: usize, n: usize) -> Result<Option<Vec<u8>>> {
        let (Kind::Gguf { file, handle }, Src::Gguf(i)) = (&self.kind, &t.src) else { return Ok(None) };
        let e = &file.tensors[*i];
        let rb = super::gguf_file::try_type_bytes(e.type_id, t.cols() as u64)
            .ok_or_else(|| Error::new(format!("Tensor {} has unsupported or invalid ggml type {} for row width {}", e.name, e.type_id, t.cols())))? as usize;
        let total_bytes = rb.checked_mul(n).ok_or_else(|| Error::new(format!("Tensor {} row buffer size overflow", e.name)))?;
        let mut buf = vec![0u8; total_bytes];
        let mut f = handle.lock().unwrap();
        let off = (rb as u64).checked_mul(row0 as u64).and_then(|o| file.data_start.checked_add(e.offset)?.checked_add(o)).ok_or_else(|| Error::new(format!("Tensor {} offset overflow", e.name)))?;
        f.seek(SeekFrom::Start(off))?;
        f.read_exact(&mut buf)?;
        Ok(Some(buf))
    }

    pub fn config(&self) -> Option<&Json> {
        match &self.kind {
            Kind::St { config, .. } => Some(config),
            _ => None,
        }
    }

    pub fn folder(&self) -> Option<&Path> {
        match &self.kind {
            Kind::St { folder, .. } => Some(folder),
            _ => None,
        }
    }

    pub fn has_output(&self) -> bool {
        self.tensors.iter().any(|t| t.name == "output.weight")
    }
}
