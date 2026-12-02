//! ROADMAP 6n: files written by newer upstream tools (unknown GGUF tensor types, metadata value
//! types and versions; unknown safetensors dtypes) open, show what can be read, explain what is
//! new, and never panic.

use std::path::PathBuf;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("modeldive-unknown-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn s(out: &mut Vec<u8>, text: &str) {
    out.extend((text.len() as u64).to_le_bytes());
    out.extend(text.as_bytes());
}

/// A GGUF with `kvs` (key, value type, raw value bytes) and tensors (name, dims, type, offset);
/// the data region holds `data` bytes of 0x11.
fn gguf(version: u32, kvs: &[(&str, u32, Vec<u8>)], tensors: &[(&str, &[u64], u32, u64)], data: usize) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend(version.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((kvs.len() as u64).to_le_bytes());
    for (k, t, v) in kvs {
        s(&mut b, k);
        b.extend(t.to_le_bytes());
        b.extend(v);
    }
    for (n, dims, t, off) in tensors {
        s(&mut b, n);
        b.extend((dims.len() as u32).to_le_bytes());
        for d in dims.iter() {
            b.extend(d.to_le_bytes());
        }
        b.extend(t.to_le_bytes());
        b.extend(off.to_le_bytes());
    }
    while !b.len().is_multiple_of(32) {
        b.push(0);
    }
    b.extend(std::iter::repeat_n(0x11u8, data));
    b
}

fn arch() -> (&'static str, u32, Vec<u8>) {
    let mut v = Vec::new();
    s(&mut v, "zz-future-arch");
    ("general.architecture", 8, v)
}

#[test]
fn gguf_unknown_tensor_type_is_listed_not_decoded() {
    // Type 99 (unknown) between an f32 tensor and Q1_0 (41: decoded 1-bit blocks).
    let p = scratch("type99.gguf");
    let t: &[(&str, &[u64], u32, u64)] = &[("a", &[8], 0, 0), ("b", &[64], 99, 32), ("c", &[128], 41, 96)];
    std::fs::write(&p, gguf(3, &[arch()], t, 32 + 64 + 18)).unwrap();
    let src = modeldive_core::open(&p).expect("opens");
    let ts = src.tensors();
    assert_eq!(ts.len(), 3);
    assert_eq!(src.read_range("a", 0, 8).unwrap().len(), 8);
    let b = ts.iter().find(|t| t.name == "b").unwrap();
    assert_eq!(b.dtype, "type99");
    assert_eq!(b.nbytes, 64, "size from the gap to the next tensor");
    assert!(b.note.as_deref().unwrap_or("").contains("newer than this ModelDive"), "{:?}", b.note);
    assert!(!b.readable);
    let c = ts.iter().find(|t| t.name == "c").unwrap();
    assert_eq!((c.dtype.as_str(), c.nbytes), ("Q1_0", 18));
    assert!(c.readable, "Q1_0 should now be decoded");
    assert_eq!(src.read_range("c", 0, 128).unwrap().len(), 128);
    let _ = modeldive_core::summary::summarize(src.as_ref());
}

#[test]
fn gguf_f8_e4m3_is_plain() {
    let p = scratch("f8.gguf");
    std::fs::write(&p, gguf(3, &[arch()], &[("w", &[4], 43, 0)], 32)).unwrap();
    let src = modeldive_core::open(&p).unwrap();
    assert_eq!(src.tensors()[0].dtype, "float8_e4m3");
    // 0x11: exponent 2, mantissa 1 → 2^(2-7) · (1 + 1/8).
    let v = src.read_range("w", 0, 4).unwrap();
    assert!((v[0] - 0.035_156_25).abs() < 1e-7, "{v:?}");
}

#[test]
fn gguf_unknown_metadata_value_type_stops_gently() {
    let p = scratch("kv13.gguf");
    let kvs = vec![arch(), ("future.key", 13u32, vec![1, 2, 3, 4]), ("never.read", 4, 7u32.to_le_bytes().to_vec())];
    std::fs::write(&p, gguf(3, &kvs, &[("a", &[8], 0, 0)], 32)).unwrap();
    let src = modeldive_core::open(&p).expect("opens with what it could read");
    let m = src.metadata();
    assert_eq!(m.get("general.architecture").and_then(|v| v.as_str()), Some("zz-future-arch"));
    assert!(m.get("never.read").is_none());
    let note = m.get("modeldive.unknown_value_type").and_then(|v| v.as_str()).unwrap_or("");
    assert!(note.contains("future.key") && note.contains("13"), "{note}");
    assert!(src.tensors().is_empty());
}

#[test]
fn gguf_newer_version_is_read_with_a_note() {
    let p = scratch("v4.gguf");
    std::fs::write(&p, gguf(4, &[arch()], &[("a", &[8], 0, 0)], 32)).unwrap();
    let src = modeldive_core::open(&p).expect("opens");
    assert!(src.metadata().get("modeldive.newer_version").is_some());
    assert_eq!(src.read_range("a", 0, 8).unwrap().len(), 8);
    let p = scratch("v999.gguf");
    std::fs::write(&p, gguf(999, &[], &[], 0)).unwrap();
    assert!(modeldive_core::open(&p).is_err());
}

#[test]
fn safetensors_unknown_dtypes_are_listed() {
    let header = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F4","shape":[4],"data_offsets":[8,10]},"c":{"dtype":"Z9_FUTURE","shape":[3],"data_offsets":[10,13]},"__metadata__":{"format":"pt"}}"#;
    let mut b = (header.len() as u64).to_le_bytes().to_vec();
    b.extend(header.as_bytes());
    b.extend(1.5f32.to_le_bytes());
    b.extend(2.5f32.to_le_bytes());
    b.extend([0x12, 0x34, 1, 2, 3]);
    let p = scratch("future.safetensors");
    std::fs::write(&p, b).unwrap();
    let src = modeldive_core::open(&p).expect("opens");
    assert_eq!(src.read_range("a", 0, 2).unwrap(), vec![1.5, 2.5]);
    let ts = src.tensors();
    let f4 = ts.iter().find(|t| t.name == "b").unwrap();
    assert!(f4.readable);
    assert!(f4.note.as_deref().unwrap_or("").contains("4 bits per element"), "{:?}", f4.note);
    assert_eq!(src.read_range("b", 0, 4).unwrap(), vec![1.0, 0.5, 2.0, 1.5]);
    let z = ts.iter().find(|t| t.name == "c").unwrap();
    assert_eq!(z.nbytes, 3);
    assert!(z.note.as_deref().unwrap_or("").contains("newer than this ModelDive"), "{:?}", z.note);
    let _ = modeldive_core::summary::summarize(src.as_ref());
}
