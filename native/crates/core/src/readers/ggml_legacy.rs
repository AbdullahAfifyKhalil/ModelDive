//! Legacy GGML files from before GGUF (llama.cpp and whisper.cpp, 2023): `ggml` (unversioned),
//! `ggmf` v1, `ggjt` v1–3, `ggla` (LoRA adapters) and `ggsn` (saved sessions, not models).
//!
//! Header, vocabulary and tensor table are read; tensors decode for inspection, including the old
//! block layouts: before ggjt v3 Q4_0/Q4_1/Q8_0 kept f32 scales, before ggjt v2 the 4-bit nibbles
//! were interleaved, and Q4_2/Q4_3 (16-weight blocks) existed only until May 2023. These files
//! are legacy: current llama.cpp only reads GGUF.

use std::path::Path;

use super::plain::{Enc, PlainSource};
use crate::blob::{Blob, Cursor};
use crate::dtype::f16_to_f32;
use crate::{bail, obj, Error, Json, Result};

pub const GGML: u32 = 0x6767_6d6c;
pub const GGMF: u32 = 0x6767_6d66;
pub const GGJT: u32 = 0x6767_6a74;
pub const GGLA: u32 = 0x6767_6c61;
pub const GGSN: u32 = 0x6767_736e;

pub fn sniff(head: &[u8]) -> bool {
    head.len() >= 8 && matches!(u32::from_le_bytes([head[0], head[1], head[2], head[3]]), GGML | GGMF | GGJT | GGLA | GGSN)
}

pub fn type_name(t: u32) -> &'static str {
    match t & 0xff {
        0 => "float32",
        1 => "float16",
        2 => "Q4_0",
        3 => "Q4_1",
        4 => "Q4_2",
        5 => "Q4_3",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        _ => "ggml type ?",
    }
}

/// Legacy codes are `type | layout << 8`: layout 1 = f32 scales, nibbles interleaved (ggml,
/// ggmf, ggjt v1); 2 = f32 scales, nibbles split low/high (ggjt v2).
pub fn legacy_layout(code: u32) -> Option<(usize, usize)> {
    Some(match code & 0xff {
        2 => (32, 20),
        3 => (32, 24),
        4 => (16, 10),
        5 => (16, 12),
        8 => (32, 36),
        _ => return None,
    })
}

fn f32_at(b: &[u8], at: usize) -> f32 {
    f32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn h_at(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// Push nibble values of `qs` (`w = a·q + c`), interleaved or split low/high.
fn nibbles(qs: &[u8], interleaved: bool, a: f32, c: f32, out: &mut Vec<f32>) {
    if interleaved {
        for &q in qs {
            out.push((q & 0xf) as f32 * a + c);
            out.push((q >> 4) as f32 * a + c);
        }
    } else {
        out.extend(qs.iter().map(|&q| (q & 0xf) as f32 * a + c));
        out.extend(qs.iter().map(|&q| (q >> 4) as f32 * a + c));
    }
}

pub fn decode_legacy(code: u32, data: &[u8], out: &mut Vec<f32>) {
    let Some((_, bytes)) = legacy_layout(code) else { return };
    let interleaved = code >> 8 == 1;
    for b in data.chunks_exact(bytes) {
        match code & 0xff {
            2 => {
                let d = f32_at(b, 0);
                nibbles(&b[4..20], interleaved, d, -8.0 * d, out);
            }
            3 => {
                let (d, m) = (f32_at(b, 0), f32_at(b, 4));
                nibbles(&b[8..24], interleaved, d, m, out);
            }
            4 => {
                let d = h_at(b, 0);
                nibbles(&b[2..10], true, d, -8.0 * d, out);
            }
            5 => {
                let (d, m) = (h_at(b, 0), h_at(b, 2));
                nibbles(&b[4..12], true, d, m, out);
            }
            8 => {
                let d = f32_at(b, 0);
                out.extend(b[4..36].iter().map(|&q| q as i8 as f32 * d));
            }
            _ => {}
        }
    }
}

fn i32s(c: &mut Cursor, n: usize) -> Result<Vec<i64>> {
    (0..n).map(|_| c.u32().map(|v| v as i32 as i64)).collect()
}

/// Maximum bytes read into RAM for the header + vocabulary (tensor payloads are streamed by offset).
const MAX_HEADER: usize = 64 << 20;

pub fn open(path: &Path) -> Result<PlainSource> {
    let blob = Blob::open(path)?;
    let name = blob.name();
    let head = blob.read(0, (blob.len() as usize).min(MAX_HEADER))?;
    let mut c = Cursor::new(&head);
    let magic = c.u32()?;
    let version = if magic == GGML { 0 } else { c.u32()? };
    let label = match magic {
        GGML => "ggml (unversioned)".to_string(),
        GGMF => format!("ggmf v{version}"),
        GGJT => format!("ggjt v{version}"),
        GGLA => format!("ggla v{version} (LoRA adapter)"),
        GGSN => format!("ggsn v{version}"),
        _ => bail!("{name} is not a legacy GGML file"),
    };
    let mut src = PlainSource::new(path, "ggml")?;
    let mut meta = obj! { "container" => label.clone(), "legacy" => "Pre-GGUF llama.cpp/whisper.cpp file (2023). Current llama.cpp reads only GGUF; convert with the old convert scripts if you need to run it." };
    if magic == GGSN {
        meta.insert("note", "A llama.cpp saved session (prompt cache / KV state), not model weights.");
        src.metadata = meta;
        return Ok(src);
    }
    if magic == GGJT && !(1..=3).contains(&version) || magic == GGMF && version != 1 {
        bail!("{name}: unknown {label}");
    }
    // ggml/ggmf/ggjt v1 interleave nibbles; ggjt v2 splits them; v3 is today's block layout (including K-quants).
    let layout = if magic == GGJT && version >= 3 { 3 } else if magic == GGJT && version == 2 { 2 } else { 1 };
    let aligned = magic == GGJT || magic == GGLA;
    let mut tokens = Vec::new();
    let mut pos: u64 = if magic == GGLA {
        let h = i32s(&mut c, 2)?;
        meta.insert("lora_r", h[0]);
        meta.insert("lora_alpha", h[1]);
        (head.len() - c.remaining()) as u64
    } else if let Some(t) = try_llama(&head, magic, &mut meta, &mut tokens)? {
        t as u64
    } else {
        whisper(&head, &mut meta, &mut tokens)? as u64
    };
    let max_type = if layout >= 3 { 15 } else { 9 };
    let mut count = 0;
    while pos < blob.len() && count < 1_000_000 {
        let at = pos;
        let hdr_raw = blob.read(pos, 12)?;
        let n_dims = u32::from_le_bytes(hdr_raw[0..4].try_into().unwrap()) as usize;
        let name_len = u32::from_le_bytes(hdr_raw[4..8].try_into().unwrap()) as usize;
        let ttype = u32::from_le_bytes(hdr_raw[8..12].try_into().unwrap());
        if !(1..=4).contains(&n_dims) || name_len == 0 || name_len > 4096 || ttype > max_type {
            bail!("{name}: corrupt tensor record at byte {at}");
        }
        pos += 12;
        let rec_len = n_dims * 4 + name_len;
        let rec = blob.read(pos, rec_len)?;
        pos += rec_len as u64;
        let mut dims: Vec<u64> = (0..n_dims)
            .map(|i| u32::from_le_bytes(rec[4 * i..4 * i + 4].try_into().unwrap()) as u64)
            .collect();
        let tname = String::from_utf8_lossy(&rec[n_dims * 4..]).into_owned();
        let mut offset = pos;
        if aligned {
            offset = offset.div_ceil(32).checked_mul(32).ok_or_else(|| Error::new(format!("{name}: offset overflow at byte {at}")))?;
        }
        dims.reverse();
        let enc = match ttype {
            0 | 1 => Enc::Ggml(ttype),
            2 | 3 | 8 if layout < 3 => Enc::GgmlLegacy(ttype | layout << 8),
            4 | 5 => Enc::GgmlLegacy(ttype | 1 << 8),
            t => Enc::Ggml(t),
        };
        src.add(tname, dims, enc, offset);
        let nbytes = src.tensors.last().map_or(0, |t| t.nbytes);
        let Some(next) = offset.checked_add(nbytes) else { break };
        if next > blob.len() || next <= at {
            break;
        }
        pos = next;
        count += 1;
    }
    meta.insert("tensor_count", count as u64);
    meta.insert("vocab_size", tokens.len() as u64);
    src.metadata = meta;
    if !tokens.is_empty() {
        src.tokens = Some(tokens);
    }
    Ok(src)
}

/// llama.cpp: 7 hparams, then the vocabulary (with scores from ggmf on). Returns where the
/// tensors start, or None when the numbers do not look like a llama header.
fn try_llama(head: &[u8], magic: u32, meta: &mut Json, tokens: &mut Vec<String>) -> Result<Option<usize>> {
    let mut c = Cursor::new(head);
    c.take(if magic == GGML { 4 } else { 8 })?;
    let h = i32s(&mut c, 7)?;
    let (n_vocab, n_embd, n_mult, n_head, n_layer, n_rot, ftype) = (h[0], h[1], h[2], h[3], h[4], h[5], h[6]);
    if !(1..=1_000_000).contains(&n_vocab) || !(1..=65536).contains(&n_embd) || !(1..=65536).contains(&n_mult) || !(1..=1024).contains(&n_head) || !(1..=1024).contains(&n_layer) || !(0..=65536).contains(&n_rot) || !(0..=32).contains(&ftype) {
        return Ok(None);
    }
    let mut words = Vec::new();
    for _ in 0..n_vocab {
        let Ok(len) = c.u32() else { return Ok(None) };
        if len > 4096 {
            return Ok(None);
        }
        let Ok(w) = c.take(len as usize) else { return Ok(None) };
        words.push(String::from_utf8_lossy(w).into_owned());
        if magic != GGML && c.take(4).is_err() {
            return Ok(None);
        }
    }
    meta.insert("model", "llama");
    for (k, v) in [("n_vocab", n_vocab), ("n_embd", n_embd), ("n_mult", n_mult), ("n_head", n_head), ("n_layer", n_layer), ("n_rot", n_rot), ("ftype", ftype)] {
        meta.insert(k, v);
    }
    *tokens = words;
    Ok(Some(head.len() - c.remaining()))
}

/// whisper.cpp: 11 hparams, mel filters, vocabulary without scores.
fn whisper(head: &[u8], meta: &mut Json, tokens: &mut Vec<String>) -> Result<usize> {
    let mut c = Cursor::new(head);
    c.take(4)?;
    let keys = ["n_vocab", "n_audio_ctx", "n_audio_state", "n_audio_head", "n_audio_layer", "n_text_ctx", "n_text_state", "n_text_head", "n_text_layer", "n_mels", "ftype"];
    let h = i32s(&mut c, keys.len())?;
    if h.iter().any(|&v| !(0..=1_000_000).contains(&v)) {
        bail!("Neither a llama.cpp nor a whisper.cpp ggml header (unknown ggml model family)");
    }
    meta.insert("model", "whisper");
    for (k, v) in keys.iter().zip(&h) {
        meta.insert(*k, *v);
    }
    let n_mel = c.u32()? as usize;
    let n_fft = c.u32()? as usize;
    if n_mel.saturating_mul(n_fft) > 1 << 24 {
        bail!("Corrupt whisper.cpp mel filter table");
    }
    c.take(n_mel * n_fft * 4)?;
    let n = c.u32()? as usize;
    if n > 1_000_000 {
        bail!("Corrupt whisper.cpp vocabulary");
    }
    for _ in 0..n {
        let len = c.u32()? as usize;
        tokens.push(String::from_utf8_lossy(c.take(len).map_err(|_| Error::new("whisper.cpp vocabulary ends early"))?).into_owned());
    }
    Ok(head.len() - c.remaining())
}
