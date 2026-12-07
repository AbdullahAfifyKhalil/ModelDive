//! "Keep a local copy": download a remote model's files into the standard Hugging Face cache
//! layout (`hub/models--owner--repo/{blobs,snapshots/<commit>,refs}`) so other tools reuse them.
//! Only ever started by the user.

use std::io::Read;
use std::path::{Path, PathBuf};

use super::{http, RemoteError};
use crate::map::{atomic_replace, atomic_write, safe_rel_path, validate_path_segment, validate_revision_or_sha, verify_under};
use crate::Json;

/// `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else `~/.cache/huggingface/hub`.
pub fn hub_cache() -> PathBuf {
    std::env::var_os("HF_HUB_CACHE").map(PathBuf::from).unwrap_or_else(|| super::hf_home().join("hub"))
}

fn validate_repo_id(repo: &str) -> Result<String, RemoteError> {
    let mut parts = repo.split('/');
    let (Some(owner), Some(name), None) = (parts.next(), parts.next(), parts.next()) else {
        return Err(RemoteError::Corrupt(format!("invalid repository id '{repo}'")));
    };
    validate_path_segment(owner).map_err(|e| RemoteError::Corrupt(e.0))?;
    validate_path_segment(name).map_err(|e| RemoteError::Corrupt(e.0))?;
    let slug = format!("models--{owner}--{name}");
    validate_path_segment(&slug).map_err(|e| RemoteError::Corrupt(e.0))?;
    Ok(slug)
}

pub fn repo_dir(repo: &str) -> PathBuf {
    let cache = hub_cache();
    if let Ok(slug) = validate_repo_id(repo) {
        return cache.join(slug);
    }
    // Safe fallback for malformed caller inputs: hash instead of joining traversal segments.
    cache.join(format!("models--invalid-{}", super::cache::key_of(repo)))
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Download every file of a stub folder (small files are copied from it). `progress(done, total)`.
/// Returns the snapshot folder.
pub fn keep(stub: &Path, progress: &dyn Fn(u64, u64, &str)) -> Result<PathBuf, RemoteError> {
    let manifest = std::fs::read_to_string(stub.join(super::MANIFEST)).ok().and_then(|t| Json::parse(&t).ok()).ok_or_else(|| RemoteError::Io("no manifest".into()))?;
    let repo = manifest.get("repo").and_then(Json::as_str).unwrap_or("").to_string();
    let sha = manifest.get("sha").and_then(Json::as_str).unwrap_or("").to_string();
    let revision = manifest.get("revision").and_then(Json::as_str).unwrap_or("main").to_string();
    let slug = validate_repo_id(&repo)?;
    validate_revision_or_sha(&sha).map_err(|_| RemoteError::Corrupt("the manifest has an invalid commit id".into()))?;
    let cache_root = hub_cache();
    let io = |e: std::io::Error| RemoteError::Io(e.to_string());
    std::fs::create_dir_all(&cache_root).map_err(io)?;
    let base = safe_rel_path(&cache_root, &slug).map_err(|e| RemoteError::Corrupt(e.0))?;
    let snap = base.join("snapshots").join(&sha);
    let blobs = base.join("blobs");
    let refs = base.join("refs");
    verify_under(&cache_root, &snap).map_err(|e| RemoteError::Corrupt(e.0))?;
    verify_under(&cache_root, &blobs).map_err(|e| RemoteError::Corrupt(e.0))?;
    verify_under(&cache_root, &refs).map_err(|e| RemoteError::Corrupt(e.0))?;
    std::fs::create_dir_all(&snap).map_err(io)?;
    std::fs::create_dir_all(&blobs).map_err(io)?;
    std::fs::create_dir_all(&refs).map_err(io)?;
    if validate_revision_or_sha(&revision).is_ok() && revision != sha {
        let ref_path = safe_rel_path(&refs, &revision).map_err(|e| RemoteError::Corrupt(e.0))?;
        atomic_write(&ref_path, sha.as_bytes()).map_err(io)?;
    }
    let remote = manifest.get("files").and_then(Json::as_array).unwrap_or(&[]).to_vec();
    let total: u64 = remote.iter().filter_map(|f| f.get("size").and_then(Json::as_f64)).sum::<f64>() as u64;
    let mut done = 0u64;
    for f in &remote {
        if crate::stop::requested() {
            return Err(RemoteError::Cancelled);
        }
        let (Some(path), Some(url)) = (f.get("path").and_then(Json::as_str), f.get("url").and_then(Json::as_str)) else { continue };
        let Ok(dst_in_snap) = safe_rel_path(&snap, path) else { continue };
        let size = f.get("size").and_then(Json::as_f64).unwrap_or(0.0).max(0.0) as u64;
        let etag = f.get("etag").and_then(Json::as_str).unwrap_or("").trim_matches('"');
        let blob_name = if validate_path_segment(etag).is_ok() && !etag.contains('.') { etag.to_string() } else { super::cache::key_of(url) };
        let blob = safe_rel_path(&blobs, &blob_name).map_err(|e| RemoteError::Corrupt(e.0))?;
        let mut blob_ok = std::fs::metadata(&blob).map(|m| m.is_file() && m.len() == size).unwrap_or(false);
        if blob_ok && is_sha256_hex(etag) {
            let got = sha256_file_hex(&blob).map_err(io)?;
            if !got.eq_ignore_ascii_case(etag) {
                let _ = std::fs::remove_file(&blob);
                blob_ok = false;
            }
        }
        if !blob_ok {
            let part = safe_rel_path(&blobs, &format!("{blob_name}.incomplete")).map_err(|e| RemoteError::Corrupt(e.0))?;
            let existing = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
            if size > 0 && existing > size {
                let _ = std::fs::remove_file(&part);
            }
            let have_complete = size > 0 && std::fs::metadata(&part).map(|m| m.len()).ok() == Some(size);
            if !have_complete {
                let initial = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
                let clamped_init = if size > 0 { initial.min(size) } else { initial };
                progress(done.saturating_add(clamped_init), total, path);
                http::download_with_progress(url, super::token(), &part, path, size, &|live_bytes| {
                    let clamped = if size > 0 { live_bytes.min(size) } else { live_bytes };
                    progress(done.saturating_add(clamped), total, path);
                })?;
            }
            if std::fs::metadata(&part).map(|m| m.len()).ok() != Some(size) {
                return Err(RemoteError::Corrupt(format!("{path}: the download has the wrong size")));
            }
            if is_sha256_hex(etag) {
                let got = sha256_file_hex(&part).map_err(io)?;
                if !got.eq_ignore_ascii_case(etag) {
                    let _ = std::fs::remove_file(&part);
                    return Err(RemoteError::Corrupt(format!("{path}: SHA-256 verification failed")));
                }
            }
            atomic_replace(&part, &blob).map_err(io)?;
        }
        done += size;
        progress(done, total, path);
        link(&dst_in_snap, &blob)?;
    }
    // Small files: copy from the stub into blobs, linked like the rest.
    copy_small(stub, stub, &snap, &blobs)?;
    Ok(snap)
}

/// The local snapshot of `repo` at commit `sha` when every file in `files` is there (with the
/// right size where known): opening it needs no network at all.
pub fn local_snapshot(repo: &str, sha: &str, files: &[(String, u64)]) -> Option<PathBuf> {
    validate_repo_id(repo).ok()?;
    validate_revision_or_sha(sha).ok()?;
    let base = repo_dir(repo);
    let snap = safe_rel_path(&base.join("snapshots"), sha).ok()?;
    let ok = !files.is_empty()
        && files.iter().all(|(p, size)| {
            safe_rel_path(&snap, p).ok().is_some_and(|fp| std::fs::metadata(fp).is_ok_and(|m| m.is_file() && (*size == 0 || m.len() == *size)))
        });
    ok.then_some(snap)
}

/// The commit a revision points to in the local cache (`refs/<revision>`), or the revision itself
/// when it is a commit id.
pub fn local_ref(repo: &str, revision: &str) -> Option<String> {
    validate_repo_id(repo).ok()?;
    if revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Some(revision.to_string());
    }
    validate_revision_or_sha(revision).ok()?;
    let ref_path = safe_rel_path(&repo_dir(repo).join("refs"), revision).ok()?;
    std::fs::read_to_string(ref_path).ok().map(|s| s.trim().to_string()).filter(|s| s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// Git's blob id: SHA-1 of "blob <len>\0" + content.
pub fn git_blob_id(bytes: &[u8]) -> String {
    let mut m = format!("blob {}\0", bytes.len()).into_bytes();
    m.extend_from_slice(bytes);
    sha1(&m).iter().map(|b| format!("{b:02x}")).collect()
}

/// SHA-1 (git object ids; the WebSocket handshake).
pub fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0];
    let mut msg = data.to_vec();
    let bits = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bits.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 80];
        for (i, c) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | (!b & d), 0x5A827999),
                20..=39 => (b ^ c ^ d, 0x6ED9EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1BBCDC),
                _ => (b ^ c ^ d, 0xCA62C1D6),
            };
            let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(*wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = t;
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e]) {
            *x = x.wrapping_add(y);
        }
    }
    let mut out = [0u8; 20];
    for (i, v) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_be_bytes());
    }
    out
}

/// Streaming FIPS 180-4 SHA-256 hasher.
struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            h: [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19],
            buf: [0; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(h: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, c) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(Self::K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            let take = need.min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                Self::compress(&mut self.h, &blk);
                self.buf_len = 0;
            }
        }
        for chunk in data.chunks_exact(64) {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(chunk);
            Self::compress(&mut self.h, &blk);
        }
        let rem = data.chunks_exact(64).remainder();
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    fn finish(mut self) -> [u8; 32] {
        let bits = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let blk = self.buf;
            Self::compress(&mut self.h, &blk);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bits.to_be_bytes());
        let blk = self.buf;
        Self::compress(&mut self.h, &blk);
        let mut out = [0u8; 32];
        for (i, v) in self.h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&v.to_be_bytes());
        }
        out
    }
}

/// SHA-256 digest of a byte slice.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finish()
}

/// Streaming lowercase hex SHA-256 of a file on disk.
pub fn sha256_file_hex(path: &Path) -> std::io::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 64 << 10];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finish().iter().map(|b| format!("{b:02x}")).collect())
}

#[cfg(test)]
#[test]
fn git_blob_ids() {
    // `git hash-object` of "hello\n".
    assert_eq!(git_blob_id(b"hello\n"), "ce013625030ba8dba906f756967f9e9ca394464a");
    let d: String = sha256(b"abc").iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(d, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

fn copy_small(stub: &Path, dir: &Path, snap: &Path, blobs: &Path) -> Result<(), RemoteError> {
    let io = |e: std::io::Error| RemoteError::Io(e.to_string());
    for e in std::fs::read_dir(dir).map_err(io)?.flatten() {
        if crate::stop::requested() {
            return Err(RemoteError::Cancelled);
        }
        let p = e.path();
        let meta = std::fs::symlink_metadata(&p).map_err(io)?;
        if meta.file_type().is_symlink() {
            continue;
        }
        let rel = p.strip_prefix(stub).map_err(|_| RemoteError::Io("path".into()))?;
        if meta.is_dir() {
            copy_small(stub, &p, snap, blobs)?;
            continue;
        }
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        if rel_str.ends_with(super::MANIFEST) || super::lookup(&p).is_some() {
            continue;
        }
        let Ok(dst) = safe_rel_path(snap, &rel_str) else { continue };
        let bytes = std::fs::read(&p).map_err(io)?;
        // Named by the git blob id, as huggingface_hub names non-LFS files.
        let blob = safe_rel_path(blobs, &git_blob_id(&bytes)).map_err(|e| RemoteError::Corrupt(e.0))?;
        atomic_write(&blob, &bytes).map_err(io)?;
        link(&dst, &blob)?;
    }
    Ok(())
}

fn link(at: &Path, blob: &Path) -> Result<(), RemoteError> {
    let io = |e: std::io::Error| RemoteError::Io(e.to_string());
    if let Some(p) = at.parent() {
        std::fs::create_dir_all(p).map_err(io)?;
    }
    let _ = std::fs::remove_file(at);
    // Prefer a cross-platform hard link so blobs are shared without doubling disk space or
    // requiring Windows Developer Mode / symlink privileges; fall back to a copy across volumes.
    if std::fs::hard_link(blob, at).is_ok() {
        return Ok(());
    }
    std::fs::copy(blob, at).map(|_| ()).map_err(io)
}
