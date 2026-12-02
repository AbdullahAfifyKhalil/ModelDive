//! Small helpers for the catalog and its servers: base64, random tokens, path checks.

use std::path::{Path, PathBuf};

use super::CallError;

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn base64(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [chunk[0], chunk.get(1).copied().unwrap_or(0), chunk.get(2).copied().unwrap_or(0)];
        let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        out.push(B64[(n >> 18) as usize & 63] as char);
        out.push(B64[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 { B64[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { B64[n as usize & 63] as char } else { '=' });
    }
    out
}

/// Decode standard base64 (padding optional); None if it is not base64.
pub fn base64_decode(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut acc = 0u32;
    let mut bits = 0;
    for c in s.trim_end_matches('=').bytes() {
        let v = B64.iter().position(|b| *b == c)? as u32;
        acc = acc << 6 | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Some(out)
}

/// `n` random bytes as hex: from the system's random source, or (where there is none) mixed
/// from the clock, the process id and addresses — weaker, and said so in the docs.
pub fn random_hex(n: usize) -> String {
    let mut bytes = vec![0u8; n];
    #[cfg(unix)]
    let ok = {
        use std::io::Read;
        std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut bytes)).is_ok()
    };
    #[cfg(not(unix))]
    let ok = false;
    if !ok {
        let mut x = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1) ^ (std::process::id() as u64) << 32 ^ (&bytes as *const _ as u64);
        for b in bytes.iter_mut() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *b = (x >> 24) as u8;
        }
    }
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// A path the caller wants the app to read: it must exist (a file or a folder), as anything the
/// app could open from its own open panel. `hf://` and Hub URLs pass through.
pub fn readable(path: &str) -> Result<PathBuf, CallError> {
    if path.is_empty() {
        return Err(CallError::bad("the path is empty"));
    }
    if path.contains('\0') {
        return Err(CallError::bad("the path is not valid"));
    }
    let p = PathBuf::from(path);
    if !p.exists() {
        return Err(CallError::new("not_found", format!("no file or folder at {path}")));
    }
    refuse_private(&p)?;
    Ok(p)
}

/// A path the caller wants written: an absolute path whose folder exists; an existing file is
/// replaced only with `overwrite`; never inside the app's secrets folder.
pub fn writable(path: &str, overwrite: bool) -> Result<PathBuf, CallError> {
    if path.is_empty() || path.contains('\0') {
        return Err(CallError::bad("the path is not valid"));
    }
    let p = PathBuf::from(path);
    if !p.is_absolute() {
        return Err(CallError::bad("give an absolute path to write"));
    }
    let parent = p.parent().ok_or_else(|| CallError::bad("the path has no folder"))?;
    if !parent.is_dir() {
        return Err(CallError::new("not_found", format!("the folder {} does not exist", parent.display())));
    }
    if p.is_dir() {
        return Err(CallError::bad("the path is a folder"));
    }
    if p.exists() && !overwrite {
        return Err(CallError::new("refused", format!("{path} exists; pass \"overwrite\": true to replace it")));
    }
    refuse_private(&p)?;
    Ok(p)
}

/// Where a view action puts what it makes (`output`: a file or a folder the view writes, and may
/// replace as it would from its own controls): absolute, its folder exists, never the app's
/// private settings.
pub fn output_path(path: &str) -> Result<PathBuf, CallError> {
    if path.is_empty() || path.contains('\0') {
        return Err(CallError::bad("the path is not valid"));
    }
    let p = PathBuf::from(path);
    if !p.is_absolute() {
        return Err(CallError::bad("give an absolute output path"));
    }
    let parent = p.parent().ok_or_else(|| CallError::bad("the path has no folder"))?;
    if !parent.is_dir() {
        return Err(CallError::new("not_found", format!("the folder {} does not exist", parent.display())));
    }
    refuse_private(&p)?;
    Ok(p)
}

/// Keys and tokens are never read or written through the API.
fn refuse_private(p: &Path) -> Result<(), CallError> {
    let secrets = crate::settings::dir().join("secrets");
    let canon = |q: &Path| q.canonicalize().unwrap_or_else(|_| q.to_path_buf());
    let full = canon(p);
    let full = if full.exists() { full } else { p.parent().map(|d| canon(d).join(p.file_name().unwrap_or_default())).unwrap_or(full) };
    if full.starts_with(canon(&secrets)) || full.file_name().is_some_and(|n| n == "settings.json") {
        return Err(CallError::new("refused", "that path holds the app's private settings"));
    }
    Ok(())
}

/// Milliseconds since the epoch.
pub fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    #[test]
    fn base64_matches_rfc4648() {
        assert_eq!(super::base64(b""), "");
        assert_eq!(super::base64(b"f"), "Zg==");
        assert_eq!(super::base64(b"fo"), "Zm8=");
        assert_eq!(super::base64(b"foobar"), "Zm9vYmFy");
        assert_eq!(super::random_hex(16).len(), 32);
        assert_eq!(super::base64_decode("SGVsbG8sIOS4lueVjA==").as_deref(), Some("Hello, 世界".as_bytes()));
        assert_eq!(super::base64_decode("Zm9vYmFy").as_deref(), Some(&b"foobar"[..]));
        assert!(super::base64_decode("a$b").is_none());
    }
}
