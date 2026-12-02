//! Files whose contents cannot be inspected: engines compiled for one device (TensorRT, SNPE,
//! RKNN, Hailo, Edge TPU) and files of no known format. They open as a source with no tensors
//! and metadata describing what could be read: the vendor, any version, the readable strings and
//! (for unknown files) a hex preview of the first bytes.

use std::path::Path;

use super::memory::MemorySource;
use crate::{obj, Json, Result};

const PREVIEW: usize = 256;
const SCAN: usize = 1 << 20;

/// A vendor-compiled binary recognised by its leading bytes or name: (format id, vendor).
pub fn vendor(head: &[u8], name: &str) -> Option<(&'static str, &'static str)> {
    let lower = name.to_lowercase();
    let ext = lower.rsplit('.').next().unwrap_or("");
    if head.starts_with(b"ftrt") || head.get(..4) == Some(b"ptrt") || ((ext == "engine" || ext == "plan" || ext == "trt") && head.len() >= 4) {
        return Some(("tensorrt", "NVIDIA TensorRT"));
    }
    if head.starts_with(b"RKNN") || ext == "rknn" {
        return Some(("rknn", "Rockchip RKNN"));
    }
    if ext == "hef" {
        return Some(("hailo", "Hailo HEF"));
    }
    if ext == "dlc" {
        return Some(("snpe", "Qualcomm SNPE"));
    }
    if super::tflite::is_tflite(head) && head.windows(16).any(|w| w == b"edgetpu-custom-o") {
        return Some(("edgetpu", "Google Edge TPU"));
    }
    None
}

/// Runs of printable ASCII of at least 6 characters, at most `limit` of them.
pub fn strings(bytes: &[u8], limit: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut run = Vec::new();
    for &b in bytes {
        if (0x20..0x7f).contains(&b) {
            run.push(b);
            continue;
        }
        if run.len() >= 6 {
            out.push(String::from_utf8_lossy(&run).into_owned());
            if out.len() >= limit {
                return out;
            }
        }
        run.clear();
    }
    if run.len() >= 6 && out.len() < limit {
        out.push(String::from_utf8_lossy(&run).into_owned());
    }
    out
}

/// Classic hex dump lines of the first bytes.
pub fn hex_preview(bytes: &[u8]) -> Vec<String> {
    bytes[..bytes.len().min(PREVIEW)]
        .chunks(16)
        .enumerate()
        .map(|(i, row)| {
            let hex: Vec<String> = row.iter().map(|b| format!("{b:02x}")).collect();
            let text: String = row.iter().map(|&b| if (0x20..0x7f).contains(&b) { b as char } else { '.' }).collect();
            format!("{:08x}  {:<47}  {text}", i * 16, hex.join(" "))
        })
        .collect()
}

fn head(path: &Path) -> Result<Vec<u8>> {
    use std::io::Read;
    let mut buf = Vec::new();
    std::fs::File::open(path)?.take(SCAN as u64).read_to_end(&mut buf)?;
    Ok(buf)
}

/// A compiled engine: vendor, size, and what strings say about versions and devices.
pub fn open_compiled(path: &Path, format: &str, vendor_name: &str) -> Result<MemorySource> {
    let bytes = head(path)?;
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let found = strings(&bytes, 400);
    let hints: Vec<String> = found
        .iter()
        .filter(|s| {
            let l = s.to_lowercase();
            ["version", "sm_", "cuda", "tensorrt", "trt", "gpu", "npu", "device", "target", "rk3", "hailo", "snpe", "dsp", "htp", "edgetpu", "input", "output"].iter().any(|k| l.contains(k))
        })
        .take(40)
        .cloned()
        .collect();
    let mut source = MemorySource::new(path, format);
    source.metadata = obj! {
        "compiled" => true,
        "vendor" => vendor_name,
        "bytes" => size,
        "notice" => "Compiled for one device: the contents are not inspectable.",
        "hints" => hints,
        "hex" => hex_preview(&bytes),
    };
    if let Some(v) = bytes.get(4..8).filter(|_| format == "tensorrt") {
        source.metadata.insert("header_word", u32::from_le_bytes([v[0], v[1], v[2], v[3]]));
    }
    Ok(source)
}

/// A file of no known format: a hex and strings preview instead of an error.
pub fn open_unknown(path: &Path) -> Result<MemorySource> {
    let bytes = head(path)?;
    let mut source = MemorySource::new(path, "unknown");
    source.metadata = obj! {
        "unknown" => true,
        "notice" => "ModelDive does not recognise this file's format.",
        "bytes" => std::fs::metadata(path).map(|m| m.len()).unwrap_or(0),
        "hex" => hex_preview(&bytes),
        "strings" => strings(&bytes, 60),
    };
    source.extras = Json::object();
    Ok(source)
}
