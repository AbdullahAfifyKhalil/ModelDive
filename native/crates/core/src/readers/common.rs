//! Bits shared by the format readers.

use std::path::Path;

use crate::{Json, Result};

const MAX_CONFIG_BYTES: u64 = 8 << 20;

/// A JSON object from a file, or an empty object for anything missing, huge or malformed.
pub fn read_json(path: &Path) -> Json {
    let ok = std::fs::metadata(path).map(|m| m.is_file() && m.len() <= MAX_CONFIG_BYTES).unwrap_or(false);
    if !ok {
        return Json::object();
    }
    match std::fs::read_to_string(path).ok().and_then(|text| Json::parse(&text).ok()) {
        Some(value @ Json::Object(_)) => value,
        _ => Json::object(),
    }
}

/// The `config.json` beside a weights file, if there is one.
pub fn sibling_config(path: &Path) -> Json {
    path.parent().map_or_else(Json::object, |dir| read_json(&dir.join("config.json")))
}

/// How many values a shape holds. A damaged file can claim more than fits: then the most there is.
pub fn product(shape: &[u64]) -> u64 {
    shape.iter().fold(1, |a, &d| a.saturating_mul(d))
}

/// Read a tensor stored as plain contiguous values at `offset` in a blob.
pub fn read_plain(
    blob: &crate::blob::Blob,
    offset: u64,
    storage: crate::Storage,
    start: u64,
    count: u64,
) -> Result<Vec<f32>> {
    let size = storage.size() as u64;
    let bytes = blob.read(offset + start * size, (count * size) as usize)?;
    let mut out = Vec::with_capacity(count as usize);
    storage.decode(&bytes, &mut out)?;
    Ok(out)
}
