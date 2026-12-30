//! JAX / Flax checkpoints.
//!
//! * `flax_model.msgpack` (`flax.serialization.to_bytes`): a MessagePack tree whose leaves are
//!   extension values — type 1 an ndarray, type 3 a NumPy scalar, each a nested
//!   `(shape, dtype name, raw bytes)`; type 2 a Python complex. Arrays over 1 GB are split into
//!   `{"__msgpack_chunked_array__": True, "shape", "chunks"}` dicts.
//! * Orbax checkpoints (a folder with `_METADATA` and `manifest.ocdbt` or TensorStore Zarr arrays):
//!   decodes the TensorStore OCDBT B-tree (`manifest.ocdbt`, versioned interior/leaf nodes in `d/`,
//!   Zstd-compressed blocks, inline and indirect value references) and Zarr v2 (`.zarray`) / Zarr v3
//!   (`zarr.json`) chunk metadata so tensor values are read natively.

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};

use super::plain::{Enc, PlainSource};
use crate::codec::msgpack::{self, Value};
use crate::{bail, obj, Error, Json, Result, Storage};

pub fn sniff(head: &[u8], name: &str) -> bool {
    let lower = name.to_lowercase();
    lower.ends_with(".msgpack") && head.first().is_some_and(|&b| (0x80..=0x8f).contains(&b) || b == 0xde || b == 0xdf)
}

pub fn is_orbax(dir: &Path) -> bool {
    dir.is_dir() && dir.join("_METADATA").is_file() && (dir.join("manifest.ocdbt").is_file() || dir.join("_CHECKPOINT_METADATA").is_file())
}

pub fn open(path: &Path) -> Result<PlainSource> {
    let mut src = PlainSource::new(path, "flax")?;
    let len = src.blob.len();
    if len > 64 << 30 {
        bail!("{} is too large", src.blob.name());
    }
    let map = crate::map::Mapping::open(path)?;
    let bytes = map.bytes();
    let root = msgpack::parse(bytes)?;
    if !matches!(root, Value::Map(_)) {
        bail!("{} is not a Flax checkpoint (the top level is not a map)", src.blob.name());
    }
    let mut scalars = Json::object();
    walk(bytes, &root, String::new(), &mut src, &mut scalars)?;
    src.metadata = obj! { "serialization" => "flax.serialization (MessagePack)", "tensor_count" => src.tensors.len() as u64 };
    if !scalars.is_empty() {
        src.metadata.insert("scalars", scalars);
    }
    Ok(src)
}

fn walk(bytes: &[u8], v: &Value, prefix: String, src: &mut PlainSource, scalars: &mut Json) -> Result<()> {
    if src.tensors.len() > 1_000_000 {
        bail!("Too many tensors");
    }
    match v {
        Value::Map(items) => {
            if items.iter().any(|(k, _)| k.as_str() == Some("__msgpack_chunked_array__")) {
                let shape = items.iter().find(|(k, _)| k.as_str() == Some("shape")).map(|(_, s)| dict_list(s).iter().filter_map(Value::as_u64).collect()).unwrap_or_default();
                src.add_note(prefix, shape, "chunked", 0, "An array over 1 GB stored in chunks; listed, not read");
                return Ok(());
            }
            for (k, child) in items {
                let key = k.key_text();
                let name = if prefix.is_empty() { key } else { format!("{prefix}/{key}") };
                walk(bytes, child, name, src, scalars)?;
            }
        }
        Value::Ext { kind: 1 | 3, offset, len } => {
            let inner = bytes.get(*offset..offset + len).ok_or_else(|| Error::new("Flax array out of range"))?;
            let mut p = msgpack::Parser::new(inner, *offset);
            let Value::Array(parts) = p.value()? else { bail!("{prefix}: corrupt Flax array") };
            let [shape, dtype, Value::Bin { offset: data, len: nbytes }] = parts.as_slice() else { bail!("{prefix}: corrupt Flax array") };
            let shape: Vec<u64> = match shape {
                Value::Array(d) => d.iter().map(|x| x.as_u64().ok_or_else(|| Error::new("bad Flax shape"))).collect::<Result<_>>()?,
                _ => bail!("{prefix}: corrupt Flax shape"),
            };
            let dname = match dtype {
                Value::Str(s) => s.clone(),
                Value::Bin { offset, len } => String::from_utf8_lossy(bytes.get(*offset..offset + len).unwrap_or(&[])).into_owned(),
                _ => String::new(),
            };
            match Storage::from_name(&dname) {
                Some(s) if shape.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).and_then(|n| n.checked_mul(s.size() as u64)) == Some(*nbytes as u64) => {
                    src.add(prefix, shape, Enc::Plain(s), *data as u64)
                }
                Some(_) => bail!("{prefix}: {dname} array of shape {shape:?} has {nbytes} bytes"),
                None => {
                    let note = if dname.starts_with("complex") { "Complex values: shape and size shown, values not decoded" } else { "This dtype is not decoded" };
                    src.add_note(prefix, shape, &dname, *nbytes as u64, note);
                }
            }
        }
        Value::Ext { kind: 2, .. } => {
            scalars.insert(prefix, "complex");
        }
        Value::Int(i) => scalars.insert(prefix, *i),
        Value::UInt(u) => scalars.insert(prefix, *u),
        Value::Float(f) => scalars.insert(prefix, *f),
        Value::Str(s) => scalars.insert(prefix, s.clone()),
        Value::Bool(b) => scalars.insert(prefix, *b),
        Value::Array(items) => {
            for (i, child) in items.iter().enumerate() {
                walk(bytes, child, format!("{prefix}/{i}"), src, scalars)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Flax stores tuples as {"0": a, "1": b, ...}.
fn dict_list(v: &Value) -> Vec<Value> {
    match v {
        Value::Map(items) => items.iter().map(|(_, x)| x.clone()).collect(),
        Value::Array(items) => items.clone(),
        _ => Vec::new(),
    }
}

/// An Orbax checkpoint folder: tree metadata from `_METADATA` plus native TensorStore OCDBT
/// B-tree and Zarr v2 (`.zarray`) / Zarr v3 (`zarr.json`) tensor value decoding.
pub fn open_orbax(dir: &Path) -> Result<super::memory::MemorySource> {
    let meta = super::common::read_json(&dir.join("_METADATA"));
    let ocdbt_present = dir.join("manifest.ocdbt").is_file();
    let kv: HashMap<String, OcdbtValue> = if ocdbt_present {
        read_ocdbt_store(dir)?
    } else {
        HashMap::new()
    };

    let mut dtypes = HashMap::new();
    if let Ok(rd) = std::fs::read_dir(dir.join("array_metadatas")) {
        for e in rd.flatten().take(1024) {
            let j = super::common::read_json(&e.path());
            for a in j.get("array_metadatas").and_then(Json::as_array).unwrap_or(&[]) {
                if let Some(m) = a.get("array_metadata") {
                    let n = m.get("param_name").and_then(Json::as_str).unwrap_or("").to_string();
                    dtypes.insert(n, m.get("compression_algorithm").and_then(Json::as_str).unwrap_or("").to_string());
                }
            }
        }
    }

    // Collect (display_name, store_prefix, fallback_shape, fallback_dtype) from _METADATA tree_metadata,
    // or directly from OCDBT `.zarray` / `zarr.json` entries when _METADATA lacks a tree_metadata map.
    let mut entries: Vec<(String, String, Vec<u64>, String)> = Vec::new();
    if let Some(tree) = meta.get("tree_metadata").and_then(Json::as_object) {
        for (_, entry) in tree.iter().take(1_000_000) {
            let keys: Vec<String> = entry
                .get("key_metadata")
                .and_then(Json::as_array)
                .unwrap_or(&[])
                .iter()
                .filter_map(|k| k.get("key").map(|v| v.as_str().map_or_else(|| v.to_compact(), str::to_string)))
                .collect();
            let vm = entry.get("value_metadata").cloned().unwrap_or_else(Json::object);
            let shape: Vec<u64> = vm
                .get("write_shape")
                .and_then(Json::as_array)
                .unwrap_or(&[])
                .iter()
                .filter_map(Json::as_i64)
                .map(|d| d.max(0) as u64)
                .collect();
            let kind = vm.get("value_type").and_then(Json::as_str).unwrap_or("?").to_string();
            let display = keys.join("/");
            let dot_key = keys.join(".");
            entries.push((display, dot_key, shape, kind));
        }
    } else if ocdbt_present {
        let mut prefixes: Vec<String> = kv
            .keys()
            .filter_map(|k| k.strip_suffix("/.zarray").or_else(|| k.strip_suffix("/zarr.json")).map(str::to_string))
            .collect();
        prefixes.sort();
        prefixes.dedup();
        for p in prefixes {
            entries.push((p.replace('.', "/"), p, Vec::new(), "?".into()));
        }
    } else {
        return Err(Error::new("This Orbax checkpoint has no tree metadata"));
    }

    let mut src = super::memory::MemorySource::new(dir, "orbax");
    let mut decoded_count = 0usize;
    let mut file_cache: HashMap<String, Vec<u8>> = HashMap::new();

    for (display, dot_prefix, fallback_shape, fallback_kind) in entries {
        // Locate Zarr v2 (.zarray) or Zarr v3 (zarr.json) metadata for this array.
        let candidates = [dot_prefix.as_str(), display.as_str()];
        let mut zmeta: Option<(String, bool, Json)> = None;
        for cand in candidates {
            let k2 = format!("{cand}/.zarray");
            let k3 = format!("{cand}/zarr.json");
            if let Some(raw) = ocdbt_get(dir, &kv, &k2, &mut file_cache) {
                if let Ok(j) = Json::parse(&String::from_utf8_lossy(&raw)) {
                    zmeta = Some((cand.to_string(), false, j));
                    break;
                }
            }
            if let Some(raw) = ocdbt_get(dir, &kv, &k3, &mut file_cache) {
                if let Ok(j) = Json::parse(&String::from_utf8_lossy(&raw)) {
                    zmeta = Some((cand.to_string(), true, j));
                    break;
                }
            }
            if !ocdbt_present {
                let p2 = dir.join(&k2);
                if p2.is_file() {
                    let j = super::common::read_json(&p2);
                    if j.get("shape").is_some() {
                        zmeta = Some((cand.to_string(), false, j));
                        break;
                    }
                }
                let p3 = dir.join(&k3);
                if p3.is_file() {
                    let j = super::common::read_json(&p3);
                    if j.get("shape").is_some() {
                        zmeta = Some((cand.to_string(), true, j));
                        break;
                    }
                }
            }
        }

        if let Some((prefix, is_v3, meta_j)) = zmeta {
            match decode_zarr_array(dir, &kv, ocdbt_present, &prefix, is_v3, &meta_j, &mut file_cache) {
                Ok((shape, dtype_name, nbytes, values)) => {
                    src.push(display, shape, &dtype_name, nbytes, values);
                    decoded_count += 1;
                    continue;
                }
                Err(e) => {
                    let shape: Vec<u64> = meta_j
                        .get("shape")
                        .and_then(Json::as_array)
                        .unwrap_or(&[])
                        .iter()
                        .filter_map(Json::as_i64)
                        .map(|d| d.max(0) as u64)
                        .collect();
                    let sh = if shape.is_empty() { fallback_shape } else { shape };
                    src.push_unreadable(display, sh, &fallback_kind, 0, &format!("Could not decode Orbax Zarr array: {e}"));
                    continue;
                }
            }
        }

        let comp = dtypes.get(&dot_prefix).cloned().unwrap_or_default();
        let note = format!(
            "Stored in an Orbax {} store{}; array chunk metadata not found",
            if ocdbt_present { "OCDBT" } else { "TensorStore" },
            if comp.is_empty() { String::new() } else { format!(" ({comp}-compressed)") }
        );
        src.push_unreadable(display, fallback_shape, &fallback_kind, 0, &note);
    }

    src.metadata = obj! {
        "checkpoint" => "Orbax",
        "kv_store" => if ocdbt_present { "OCDBT" } else { "TensorStore (zarr)" },
        "ocdbt_keys" => kv.len() as u64,
        "decoded_tensors" => decoded_count as u64,
    };
    if let Some(c) = std::fs::read_to_string(dir.join("_CHECKPOINT_METADATA")).ok().and_then(|t| Json::parse(&t).ok()) {
        src.metadata.insert("checkpoint_metadata", c);
    }
    Ok(src)
}

// ---------------------------------------------------------------------------
// Native TensorStore OCDBT B-tree reader (`manifest.ocdbt` + `d/` data files)
// ---------------------------------------------------------------------------

const OCDBT_MANIFEST_MAGIC: u32 = 0x2a3a_db0c;
const OCDBT_BTREE_MAGIC: u32 = 0xde20_db0c;
const OCDBT_MAX_NODE_BYTES: usize = 256 << 20;
const OCDBT_MAX_KEYS: usize = 1_000_000;

enum OcdbtValue {
    Inline(Vec<u8>),
    Indirect { rel_path: String, offset: u64, len: usize },
}

fn ocdbt_varint(b: &[u8], pos: &mut usize) -> Result<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let Some(&byte) = b.get(*pos) else { bail!("OCDBT: truncated varint") };
        *pos += 1;
        v |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(v);
        }
    }
    bail!("OCDBT: malformed varint")
}

/// Safe relative path inside `root` (rejects `..`, root dir, prefixes).
fn ocdbt_safe_path(root: &Path, rel: &str) -> Result<PathBuf> {
    let p = Path::new(rel);
    let mut out = root.to_path_buf();
    for c in p.components() {
        match c {
            Component::Normal(s) => out.push(s),
            Component::CurDir => {}
            _ => bail!("OCDBT: unsafe relative path {rel:?}"),
        }
    }
    Ok(out)
}

/// Decode one OCDBT container block (manifest or B-tree node) starting at `raw[0..length]`.
fn ocdbt_decode_block(raw: &[u8], expected_magic: u32) -> Result<Vec<u8>> {
    if raw.len() < 18 {
        bail!("OCDBT: block shorter than 18-byte header");
    }
    let magic = u32::from_le_bytes(raw[0..4].try_into().unwrap());
    if magic != expected_magic {
        bail!("OCDBT: unexpected block magic 0x{magic:08x} (expected 0x{expected_magic:08x})");
    }
    let length = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
    let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
    if version != 0 {
        bail!("OCDBT: unsupported format version {version}");
    }
    if length < 18 || length > raw.len() {
        bail!("OCDBT: bad block length {length} (have {})", raw.len());
    }
    // Bytes [12..14]: compression format (0x00,0x00 = raw; 0x00,0x01 = zstd). Trailing 4 bytes: CRC32C.
    let comp = u16::from_be_bytes([raw[12], raw[13]]);
    let payload = &raw[14..length - 4];
    match comp {
        0 => Ok(payload.to_vec()),
        1 => crate::codec::zstd::decompress(payload, OCDBT_MAX_NODE_BYTES),
        other => bail!("OCDBT: unsupported block compression {other}"),
    }
}

/// Read an OCDBT columnar `DataFileTable` (`num_files`, prefix_lens, suffix_lens, base_path_lens, suffixes).
fn ocdbt_read_files(b: &[u8], pos: &mut usize) -> Result<Vec<String>> {
    let n = ocdbt_varint(b, pos)? as usize;
    if n > 1 << 20 {
        bail!("OCDBT: too many data files ({n})");
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut prefs = Vec::with_capacity(n.saturating_sub(1));
    for _ in 0..n - 1 {
        prefs.push(ocdbt_varint(b, pos)? as usize);
    }
    let mut sufs = Vec::with_capacity(n);
    for _ in 0..n {
        sufs.push(ocdbt_varint(b, pos)? as usize);
    }
    // `base_path_lengths` (splits each full path into base_path + relative_path; concatenated it is the full relative path).
    for _ in 0..n {
        let _ = ocdbt_varint(b, pos)?;
    }
    let mut files = Vec::with_capacity(n);
    let mut prev: Vec<u8> = Vec::new();
    for i in 0..n {
        let mut cur = Vec::new();
        if i > 0 {
            let pl = prefs[i - 1];
            let pslice = prev.get(..pl).ok_or_else(|| Error::new("OCDBT: bad file prefix length"))?;
            cur.extend_from_slice(pslice);
        }
        let sl = sufs[i];
        let sslice = b.get(*pos..pos.checked_add(sl).ok_or_else(|| Error::new("OCDBT: file table overflow"))?)
            .ok_or_else(|| Error::new("OCDBT: truncated file table"))?;
        *pos += sl;
        cur.extend_from_slice(sslice);
        files.push(String::from_utf8_lossy(&cur).into_owned());
        prev = cur;
    }
    Ok(files)
}

fn read_ocdbt_store(root: &Path) -> Result<HashMap<String, OcdbtValue>> {
    let mraw = std::fs::read(root.join("manifest.ocdbt"))?;
    let m = ocdbt_decode_block(&mraw, OCDBT_MANIFEST_MAGIC)?;
    // Manifest: uuid(16), manifest_kind(1), max_inline(varint), max_decoded(varint),
    // version_tree_arity_log2(1), compression(1 [+ 4 if zstd]), DataFileTable, inline versions...
    if m.len() < 18 {
        bail!("OCDBT: truncated manifest");
    }
    let mut pos = 17usize;
    let _max_inline = ocdbt_varint(&m, &mut pos)?;
    let _max_decoded = ocdbt_varint(&m, &mut pos)?;
    let _arity_log2 = *m.get(pos).ok_or_else(|| Error::new("OCDBT: truncated manifest"))?;
    pos += 1;
    let comp_cfg = *m.get(pos).ok_or_else(|| Error::new("OCDBT: truncated manifest"))?;
    pos += 1;
    if comp_cfg == 1 {
        pos = pos.checked_add(4).filter(|&e| e <= m.len()).ok_or_else(|| Error::new("OCDBT: truncated zstd config"))?;
    }
    let files = ocdbt_read_files(&m, &mut pos)?;
    let nv = ocdbt_varint(&m, &mut pos)? as usize;
    if nv == 0 {
        return Ok(HashMap::new());
    }
    if nv > 1 << 20 {
        bail!("OCDBT: too many manifest versions ({nv})");
    }
    // Skip generation numbers (nv varints) and root heights (nv u8s).
    for _ in 0..nv {
        let _ = ocdbt_varint(&m, &mut pos)?;
    }
    pos = pos.checked_add(nv).filter(|&e| e <= m.len()).ok_or_else(|| Error::new("OCDBT: truncated version heights"))?;
    let mut fids = Vec::with_capacity(nv);
    let mut offs = Vec::with_capacity(nv);
    let mut lens = Vec::with_capacity(nv);
    for _ in 0..nv {
        fids.push(ocdbt_varint(&m, &mut pos)? as usize);
    }
    for _ in 0..nv {
        offs.push(ocdbt_varint(&m, &mut pos)?);
    }
    for _ in 0..nv {
        lens.push(ocdbt_varint(&m, &mut pos)? as usize);
    }
    // Latest version is the final inline version entry.
    let last = nv - 1;
    let root_len = lens[last];
    if root_len == 0 {
        return Ok(HashMap::new());
    }
    let root_file = files.get(fids[last]).ok_or_else(|| Error::new("OCDBT: root file id out of range"))?;
    let mut kv = HashMap::new();
    let mut cache: HashMap<String, Vec<u8>> = HashMap::new();
    ocdbt_walk_node(root, root_file, offs[last], root_len, &[], 0, &mut cache, &mut kv)?;
    Ok(kv)
}

#[allow(clippy::too_many_arguments)]
fn ocdbt_walk_node(
    root: &Path,
    rel_file: &str,
    offset: u64,
    length: usize,
    prefix: &[u8],
    depth: usize,
    cache: &mut HashMap<String, Vec<u8>>,
    out: &mut HashMap<String, OcdbtValue>,
) -> Result<()> {
    if depth > 16 || out.len() > OCDBT_MAX_KEYS {
        bail!("OCDBT: B-tree exceeds safety bounds");
    }
    if !cache.contains_key(rel_file) {
        let path = ocdbt_safe_path(root, rel_file)?;
        let bytes = std::fs::read(&path)?;
        cache.insert(rel_file.to_string(), bytes);
    }
    let raw_file = &cache[rel_file];
    let start = usize::try_from(offset).map_err(|_| Error::new("OCDBT: node offset overflow"))?;
    let end = start.checked_add(length).ok_or_else(|| Error::new("OCDBT: node length overflow"))?;
    let slice = raw_file.get(start..end).ok_or_else(|| Error::new("OCDBT: node range out of bounds"))?;
    let nd = ocdbt_decode_block(slice, OCDBT_BTREE_MAGIC)?;
    if nd.is_empty() {
        bail!("OCDBT: empty B-tree node");
    }
    let height = nd[0];
    let mut p = 1usize;
    let nfiles = ocdbt_read_files(&nd, &mut p)?;
    let ne = ocdbt_varint(&nd, &mut p)? as usize;
    if ne > 1 << 20 {
        bail!("OCDBT: too many entries in B-tree node ({ne})");
    }
    let mut prefs = Vec::with_capacity(ne.saturating_sub(1));
    for _ in 0..ne.saturating_sub(1) {
        prefs.push(ocdbt_varint(&nd, &mut p)? as usize);
    }
    let mut sufs = Vec::with_capacity(ne);
    for _ in 0..ne {
        sufs.push(ocdbt_varint(&nd, &mut p)? as usize);
    }
    if height > 0 {
        // Interior node: subtree_common_prefix_lengths, key suffixes, child file_ids, offsets, lengths.
        let mut sub_prefs = Vec::with_capacity(ne);
        for _ in 0..ne {
            sub_prefs.push(ocdbt_varint(&nd, &mut p)? as usize);
        }
        let mut keys: Vec<Vec<u8>> = Vec::with_capacity(ne);
        let mut prev: Vec<u8> = Vec::new();
        for i in 0..ne {
            let mut k = Vec::new();
            if i > 0 {
                let pl = prefs[i - 1];
                let ps = prev.get(..pl).ok_or_else(|| Error::new("OCDBT: bad interior key prefix"))?;
                k.extend_from_slice(ps);
            }
            let sl = sufs[i];
            let ss = nd.get(p..p.checked_add(sl).ok_or_else(|| Error::new("OCDBT: key overflow"))?)
                .ok_or_else(|| Error::new("OCDBT: truncated interior key"))?;
            p += sl;
            k.extend_from_slice(ss);
            prev = k.clone();
            keys.push(k);
        }
        let mut cfids = Vec::with_capacity(ne);
        let mut coffs = Vec::with_capacity(ne);
        let mut clens = Vec::with_capacity(ne);
        for _ in 0..ne {
            cfids.push(ocdbt_varint(&nd, &mut p)? as usize);
        }
        for _ in 0..ne {
            coffs.push(ocdbt_varint(&nd, &mut p)?);
        }
        for _ in 0..ne {
            clens.push(ocdbt_varint(&nd, &mut p)? as usize);
        }
        for i in 0..ne {
            let cfile = nfiles.get(cfids[i]).ok_or_else(|| Error::new("OCDBT: child file id out of range"))?;
            let sp = sub_prefs[i];
            let extra = keys[i].get(..sp).ok_or_else(|| Error::new("OCDBT: bad subtree common prefix"))?;
            let mut child_prefix = Vec::with_capacity(prefix.len() + extra.len());
            child_prefix.extend_from_slice(prefix);
            child_prefix.extend_from_slice(extra);
            ocdbt_walk_node(root, cfile, coffs[i], clens[i], &child_prefix, depth + 1, cache, out)?;
        }
    } else {
        // Leaf node: key suffixes, value lengths, value kinds (0=inline, 1=indirect), indirect locs, inline payloads.
        let mut keys: Vec<String> = Vec::with_capacity(ne);
        let mut prev: Vec<u8> = Vec::new();
        for i in 0..ne {
            let mut k = Vec::new();
            if i > 0 {
                let pl = prefs[i - 1];
                let ps = prev.get(..pl).ok_or_else(|| Error::new("OCDBT: bad leaf key prefix"))?;
                k.extend_from_slice(ps);
            }
            let sl = sufs[i];
            let ss = nd.get(p..p.checked_add(sl).ok_or_else(|| Error::new("OCDBT: key overflow"))?)
                .ok_or_else(|| Error::new("OCDBT: truncated leaf key"))?;
            p += sl;
            k.extend_from_slice(ss);
            prev = k.clone();
            let mut full = Vec::with_capacity(prefix.len() + k.len());
            full.extend_from_slice(prefix);
            full.extend_from_slice(&k);
            keys.push(String::from_utf8_lossy(&full).into_owned());
        }
        let mut vlens = Vec::with_capacity(ne);
        for _ in 0..ne {
            vlens.push(ocdbt_varint(&nd, &mut p)? as usize);
        }
        let kinds = nd.get(p..p + ne).ok_or_else(|| Error::new("OCDBT: truncated value kinds"))?.to_vec();
        p += ne;
        let n_ind = kinds.iter().filter(|&&k| k == 1).count();
        let mut ifids = Vec::with_capacity(n_ind);
        let mut ioffs = Vec::with_capacity(n_ind);
        for _ in 0..n_ind {
            ifids.push(ocdbt_varint(&nd, &mut p)? as usize);
        }
        for _ in 0..n_ind {
            ioffs.push(ocdbt_varint(&nd, &mut p)?);
        }
        let mut ii = 0usize;
        for i in 0..ne {
            match kinds[i] {
                0 => {
                    let vlen = vlens[i];
                    let val = nd.get(p..p.checked_add(vlen).ok_or_else(|| Error::new("OCDBT: inline overflow"))?)
                        .ok_or_else(|| Error::new("OCDBT: truncated inline value"))?;
                    p += vlen;
                    out.insert(keys[i].clone(), OcdbtValue::Inline(val.to_vec()));
                }
                1 => {
                    let rel = nfiles
                        .get(ifids[ii])
                        .ok_or_else(|| Error::new("OCDBT: indirect file id out of range"))?
                        .clone();
                    let off = ioffs[ii];
                    ii += 1;
                    out.insert(keys[i].clone(), OcdbtValue::Indirect { rel_path: rel, offset: off, len: vlens[i] });
                }
                other => bail!("OCDBT: unsupported leaf value kind {other}"),
            }
        }
    }
    Ok(())
}

fn ocdbt_get(
    root: &Path,
    kv: &HashMap<String, OcdbtValue>,
    key: &str,
    cache: &mut HashMap<String, Vec<u8>>,
) -> Option<Vec<u8>> {
    match kv.get(key)? {
        OcdbtValue::Inline(b) => Some(b.clone()),
        OcdbtValue::Indirect { rel_path, offset, len } => {
            if !cache.contains_key(rel_path) {
                let p = ocdbt_safe_path(root, rel_path).ok()?;
                let bytes = std::fs::read(&p).ok()?;
                cache.insert(rel_path.clone(), bytes);
            }
            let buf = cache.get(rel_path)?;
            let start = usize::try_from(*offset).ok()?;
            let end = start.checked_add(*len)?;
            buf.get(start..end).map(<[u8]>::to_vec)
        }
    }
}

// ---------------------------------------------------------------------------
// Zarr v2 (`.zarray`) and Zarr v3 (`zarr.json`) chunk assembly & decoding
// ---------------------------------------------------------------------------

fn parse_zarr_dtype(name: &str, v3: bool) -> Option<(Storage, bool)> {
    if v3 {
        let st = match name {
            "float32" => Storage::F32,
            "float64" => Storage::F64,
            "float16" => Storage::F16,
            "bfloat16" => Storage::BF16,
            "int8" => Storage::I8,
            "int16" => Storage::I16,
            "int32" => Storage::I32,
            "int64" => Storage::I64,
            "uint8" => Storage::U8,
            "uint16" => Storage::U16,
            "uint32" => Storage::U32,
            "uint64" => Storage::U64,
            "bool" => Storage::Bool,
            _ => return None,
        };
        return Some((st, false));
    }
    let big_endian = name.starts_with('>');
    let code = name.trim_start_matches(['<', '>', '|', '=']);
    let st = match code {
        "bfloat16" | "V2" => Storage::BF16,
        "f2" | "float16" => Storage::F16,
        "f4" | "float32" => Storage::F32,
        "f8" | "float64" => Storage::F64,
        "i1" | "int8" => Storage::I8,
        "i2" | "int16" => Storage::I16,
        "i4" | "int32" => Storage::I32,
        "i8" | "int64" => Storage::I64,
        "u1" | "uint8" => Storage::U8,
        "u2" | "uint16" => Storage::U16,
        "u4" | "uint32" => Storage::U32,
        "u8" | "uint64" => Storage::U64,
        "b1" | "bool" => Storage::Bool,
        _ => Storage::from_name(name)?,
    };
    Some((st, big_endian))
}

fn decompress_zarr_chunk(raw: &[u8], codec_id: &str, expected: usize) -> Result<Vec<u8>> {
    let cap = expected.saturating_add(64).min(256 << 20);
    match codec_id {
        "" | "none" | "raw" | "bytes" => Ok(raw.to_vec()),
        "zstd" => crate::codec::zstd::decompress(raw, cap),
        "gzip" => crate::datasets::compress::gzip(raw, cap),
        "zlib" => {
            let body = raw.get(2..).ok_or_else(|| Error::new("Zarr zlib chunk too short"))?;
            crate::readers::inflate::inflate_max(body, expected, cap)
        }
        "blosc" => crate::codec::blosc::decompress(raw, cap),
        "bz2" => crate::codec::bzip2::decompress(raw, cap),
        "lz4" => {
            // Numcodecs LZ4 prepends a 4-byte LE uncompressed length.
            let body = raw.get(4..).ok_or_else(|| Error::new("Zarr lz4 chunk too short"))?;
            let mut out = Vec::with_capacity(expected.min(cap));
            crate::datasets::compress::lz4_block(body, &mut out)?;
            Ok(out)
        }
        other => bail!("Unsupported Zarr compressor {other:?}"),
    }
}

fn decode_zarr_array(
    root: &Path,
    kv: &HashMap<String, OcdbtValue>,
    ocdbt_present: bool,
    prefix: &str,
    is_v3: bool,
    meta: &Json,
    cache: &mut HashMap<String, Vec<u8>>,
) -> Result<(Vec<u64>, String, u64, Vec<f32>)> {
    let shape: Vec<u64> = meta
        .get("shape")
        .and_then(Json::as_array)
        .ok_or_else(|| Error::new("Zarr metadata missing shape"))?
        .iter()
        .filter_map(Json::as_i64)
        .map(|d| d.max(0) as u64)
        .collect();
    let numel: u64 = shape.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).filter(|&n| n <= super::netbuild::MAX_NUMEL)
        .ok_or_else(|| Error::new("Zarr array too large"))?;

    let (chunks, storage, mut big_endian, fortran, codecs, key_prefix, dim_sep) = if is_v3 {
        let chunks: Vec<u64> = meta
            .at(&["chunk_grid", "configuration", "chunk_shape"])
            .and_then(Json::as_array)
            .ok_or_else(|| Error::new("Zarr v3 metadata missing chunk_shape"))?
            .iter()
            .filter_map(Json::as_i64)
            .map(|d| d.max(1) as u64)
            .collect();
        let dstr = meta.get("data_type").and_then(Json::as_str).unwrap_or("");
        let (st, be) = parse_zarr_dtype(dstr, true).ok_or_else(|| Error::new(format!("Unsupported Zarr v3 dtype {dstr:?}")))?;
        let mut big = be;
        let mut pipe = Vec::new();
        for c in meta.get("codecs").and_then(Json::as_array).unwrap_or(&[]) {
            let cname = c.get("name").and_then(Json::as_str).unwrap_or("");
            if cname == "bytes" {
                if c.at(&["configuration", "endian"]).and_then(Json::as_str) == Some("big") {
                    big = true;
                }
            } else if !cname.is_empty() {
                pipe.push(cname.to_string());
            }
        }
        let enc_name = meta.at(&["chunk_key_encoding", "name"]).and_then(Json::as_str).unwrap_or("default");
        let sep = meta
            .at(&["chunk_key_encoding", "configuration", "separator"])
            .and_then(Json::as_str)
            .unwrap_or(if enc_name == "v2" { "." } else { "/" })
            .to_string();
        let kp = if enc_name == "v2" { String::new() } else { "c".to_string() };
        (chunks, st, big, false, pipe, kp, sep)
    } else {
        let chunks: Vec<u64> = meta
            .get("chunks")
            .and_then(Json::as_array)
            .ok_or_else(|| Error::new("Zarr v2 metadata missing chunks"))?
            .iter()
            .filter_map(Json::as_i64)
            .map(|d| d.max(1) as u64)
            .collect();
        let dstr = meta.get("dtype").and_then(Json::as_str).unwrap_or("");
        let (st, be) = parse_zarr_dtype(dstr, false).ok_or_else(|| Error::new(format!("Unsupported Zarr v2 dtype {dstr:?}")))?;
        let order = meta.get("order").and_then(Json::as_str).unwrap_or("C");
        let comp = meta.at(&["compressor", "id"]).and_then(Json::as_str).unwrap_or("").to_string();
        let sep = meta.get("dimension_separator").and_then(Json::as_str).unwrap_or(".").to_string();
        let pipe = if comp.is_empty() { Vec::new() } else { vec![comp] };
        (chunks, st, be, order == "F", pipe, String::new(), sep)
    };
    let _ = &mut big_endian;

    let rank = shape.len();
    if chunks.len() != rank {
        bail!("Zarr chunk rank {} != array rank {rank}", chunks.len());
    }
    let fill_val = meta.get("fill_value").and_then(Json::as_f64).unwrap_or(0.0) as f32;
    let esize = storage.size();
    let chunk_numel = crate::readers::common::product(&chunks);
    let chunk_bytes = (chunk_numel as usize).checked_mul(esize).ok_or_else(|| Error::new("Zarr chunk size overflow"))?;
    let nbytes = numel.saturating_mul(esize as u64);
    let mut out = vec![fill_val; numel as usize];

    if numel == 0 {
        return Ok((shape, storage.name().to_string(), 0, out));
    }
    let grid: Vec<u64> = shape.iter().zip(&chunks).map(|(&d, &c)| d.div_ceil(c.max(1))).collect();
    let nchunks: usize = grid.iter().try_fold(1usize, |a, &g| a.checked_mul(g as usize)).ok_or_else(|| Error::new("too many Zarr chunks"))?;

    let mut chunk_coords = vec![0u64; rank];
    let mut elem_idx = vec![0usize; rank];
    for ci in 0..nchunks {
        let mut rest = ci as u64;
        for d in (0..rank).rev() {
            chunk_coords[d] = rest % grid[d].max(1);
            rest /= grid[d].max(1);
        }
        let suffix = if rank == 0 {
            if key_prefix.is_empty() { "0".to_string() } else { key_prefix.clone() }
        } else {
            let joined = chunk_coords.iter().map(u64::to_string).collect::<Vec<_>>().join(&dim_sep);
            if key_prefix.is_empty() { joined } else { format!("{key_prefix}{dim_sep}{joined}") }
        };
        let chunk_key = format!("{prefix}/{suffix}");
        let raw_opt = if ocdbt_present {
            ocdbt_get(root, kv, &chunk_key, cache)
        } else {
            let p = ocdbt_safe_path(root, &chunk_key)?;
            std::fs::read(&p).ok()
        };
        let Some(mut chunk_raw) = raw_opt else { continue };
        for codec in codecs.iter().rev() {
            chunk_raw = decompress_zarr_chunk(&chunk_raw, codec, chunk_bytes)?;
        }
        if chunk_raw.len() < chunk_bytes {
            bail!("Zarr chunk {chunk_key} decoded to {} bytes, expected {chunk_bytes}", chunk_raw.len());
        }
        if big_endian && esize > 1 {
            for ch in chunk_raw[..chunk_bytes].chunks_exact_mut(esize) {
                ch.reverse();
            }
        }
        let mut vals = Vec::with_capacity(chunk_numel as usize);
        storage.decode(&chunk_raw[..chunk_bytes], &mut vals)?;
        if rank == 0 {
            out[0] = vals[0];
            continue;
        }
        // Scatter chunk into full C-order `out`, clipping at edges.
        for (k, &v) in vals.iter().enumerate() {
            let mut r = k;
            if fortran {
                for d in 0..rank {
                    let cd = chunks[d] as usize;
                    elem_idx[d] = r % cd;
                    r /= cd;
                }
            } else {
                for d in (0..rank).rev() {
                    let cd = chunks[d] as usize;
                    elem_idx[d] = r % cd;
                    r /= cd;
                }
            }
            let mut flat = 0usize;
            let mut inside = true;
            for d in 0..rank {
                let g = (chunk_coords[d] * chunks[d]) as usize + elem_idx[d];
                if g >= shape[d] as usize {
                    inside = false;
                    break;
                }
                flat = flat * shape[d] as usize + g;
            }
            if inside {
                out[flat] = v;
            }
        }
    }

    Ok((shape, storage.name().to_string(), nbytes, out))
}

/// Equinox `eqx.tree_serialise_leaves`: every array leaf written with `np.save`, one after
/// another (no names: leaves are numbered in tree order).
pub fn sniff_eqx(head: &[u8], name: &str) -> bool {
    name.to_lowercase().ends_with(".eqx") && head.starts_with(b"\x93NUMPY")
}

pub fn open_eqx(path: &Path) -> Result<PlainSource> {
    let mut src = PlainSource::new(path, "equinox")?;
    let len = src.blob.len();
    let mut at = 0u64;
    let mut i = 0;
    while at < len && i < 1_000_000 {
        let head = src.blob.read(at, (len - at).min(65_536 + 12) as usize)?;
        let h = super::npz::parse_npy_header(&head)?;
        let numel = crate::readers::common::product(&h.shape);
        let start = at + h.len as u64;
        let name = format!("leaf_{i}");
        let size = match h.storage {
            Some(s) if !h.fortran => {
                src.add(name, h.shape.clone(), Enc::Plain(s), start);
                numel.saturating_mul(s.size() as u64)
            }
            _ => {
                let item = h.descr.trim_start_matches(['<', '>', '|', '=']).get(1..).and_then(|n| n.parse::<u64>().ok()).unwrap_or(0);
                let bytes = numel.saturating_mul(item);
                src.add_note(name, h.shape.clone(), &h.descr, bytes, "This dtype or layout is not decoded");
                bytes
            }
        };
        if size == 0 && numel != 0 {
            bail!("{}: leaf {i} has an unknown item size", src.blob.name());
        }
        at = match start.checked_add(size) {
            Some(end) if end <= len => end,
            _ => bail!("{}: leaf {i} says it holds {size} bytes, more than the file has", src.blob.name()),
        };
        i += 1;
    }
    src.metadata = obj! { "serialization" => "equinox tree_serialise_leaves (consecutive .npy records)", "leaves" => i as u64 };
    Ok(src)
}
