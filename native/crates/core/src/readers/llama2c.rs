//! llama2.c checkpoints (`stories15M.bin` and friends): a header of seven int32 values
//! (dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size — negative when the classifier is
//! not shared — and seq_len), then every weight as float32 in a fixed order. The newer
//! `export.py --version 1` files start with magic "ak42", version 1, the same seven values, a
//! shared-classifier byte, padded to 256 bytes. A file is claimed only when its size matches the
//! header exactly, so other raw `.bin` blobs are never misread.

use std::path::Path;

use super::plain::{Enc, PlainSource};
use crate::blob::Blob;
use crate::{bail, obj, Result, Storage};

const MAGIC: u32 = 0x616b_3432;

struct Header {
    dim: u64,
    hidden: u64,
    layers: u64,
    heads: u64,
    kv_heads: u64,
    vocab: u64,
    seq: u64,
    shared: bool,
    start: u64,
    version: u32,
}

fn header(head: &[u8]) -> Option<Header> {
    let i = |k: usize| head.get(k * 4..k * 4 + 4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    let (version, base, start) = if i(0)? as u32 == MAGIC { (i(1)? as u32, 2, 256u64) } else { (0, 0, 28) };
    let v: Vec<i32> = (0..7).map(|k| i(base + k)).collect::<Option<_>>()?;
    let shared = if version == 1 { head.get(36).copied()? != 0 } else { v[5] > 0 };
    if version > 1 || v.iter().enumerate().any(|(k, &x)| if k == 5 { x == 0 } else { x <= 0 }) {
        return None;
    }
    let h = Header { dim: v[0] as u64, hidden: v[1] as u64, layers: v[2] as u64, heads: v[3] as u64, kv_heads: v[4] as u64, vocab: v[5].unsigned_abs() as u64, seq: v[6] as u64, shared, start, version };
    (h.dim <= 1 << 16 && h.hidden <= 1 << 18 && h.layers <= 1024 && h.heads <= h.dim && h.kv_heads <= h.heads && h.heads > 0 && h.dim.is_multiple_of(h.heads) && h.vocab <= 1 << 20 && h.seq <= 1 << 20).then_some(h)
}

/// The tensors in file order: (name, shape).
fn layout(h: &Header) -> Vec<(String, Vec<u64>)> {
    let (d, f, l, v, s) = (h.dim, h.hidden, h.layers, h.vocab, h.seq);
    let head = d / h.heads;
    let kv = head * h.kv_heads;
    let mut t = vec![("tok_embeddings.weight".to_string(), vec![v, d]), ("rms_att_weight".into(), vec![l, d]), ("wq".into(), vec![l, d, d]), ("wk".into(), vec![l, kv, d]), ("wv".into(), vec![l, kv, d]), ("wo".into(), vec![l, d, d]), ("rms_ffn_weight".into(), vec![l, d]), ("w1".into(), vec![l, f, d]), ("w2".into(), vec![l, d, f]), ("w3".into(), vec![l, f, d]), ("rms_final_weight".into(), vec![d])];
    if h.version == 0 {
        t.push(("freq_cis_real".into(), vec![s, head / 2]));
        t.push(("freq_cis_imag".into(), vec![s, head / 2]));
    }
    if !h.shared {
        t.push(("wcls".into(), vec![v, d]));
    }
    t
}

/// Whether a file is a llama2.c checkpoint (its size matches its header).
pub fn matches(path: &Path) -> bool {
    let Ok(b) = Blob::open(path) else { return false };
    let Ok(head) = b.read(0, (b.len() as usize).min(256)) else { return false };
    let Some(h) = header(&head) else { return false };
    let total: u64 = layout(&h).iter().map(|(_, s)| crate::readers::common::product(s).saturating_mul(4)).fold(0, u64::saturating_add);
    h.start.saturating_add(total) == b.len()
}

pub fn open(path: &Path) -> Result<PlainSource> {
    let mut src = PlainSource::new(path, "llama2c")?;
    let head = src.blob.read(0, (src.blob.len() as usize).min(256))?;
    let Some(h) = header(&head) else { bail!("{} is not a llama2.c checkpoint", src.blob.name()) };
    let mut at = h.start;
    for (name, shape) in layout(&h) {
        let n = crate::readers::common::product(&shape);
        src.add(name, shape, Enc::Plain(Storage::F32), at);
        at = at.saturating_add(n.saturating_mul(4));
    }
    if at != src.blob.len() {
        bail!("{}: its size does not match a llama2.c header", src.blob.name());
    }
    src.metadata = obj! {
        "container" => if h.version == 1 { "llama2.c export v1 (ak42)" } else { "llama2.c legacy export" },
        "dim" => h.dim, "hidden_dim" => h.hidden, "n_layers" => h.layers, "n_heads" => h.heads,
        "n_kv_heads" => h.kv_heads, "vocab_size" => h.vocab, "seq_len" => h.seq, "shared_classifier" => h.shared,
    };
    Ok(src)
}
