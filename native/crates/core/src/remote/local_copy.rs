//! "Keep a local copy": download a remote model's files into the standard Hugging Face cache
//! layout (`hub/models--owner--repo/{blobs,snapshots/<commit>,refs}`) so other tools reuse them.
//! Only ever started by the user.

use std::path::{Path, PathBuf};

use super::{http, RemoteError};
use crate::Json;

/// `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else `~/.cache/huggingface/hub`.
pub fn hub_cache() -> PathBuf {
    std::env::var_os("HF_HUB_CACHE").map(PathBuf::from).unwrap_or_else(|| super::hf_home().join("hub"))
}

pub fn repo_dir(repo: &str) -> PathBuf {
    hub_cache().join(format!("models--{}", repo.replace('/', "--")))
}

/// Download every file of a stub folder (small files are copied from it). `progress(done, total)`.
/// Returns the snapshot folder.
pub fn keep(stub: &Path, progress: &dyn Fn(u64, u64, &str)) -> Result<PathBuf, RemoteError> {
    let manifest = std::fs::read_to_string(stub.join(super::MANIFEST)).ok().and_then(|t| Json::parse(&t).ok()).ok_or_else(|| RemoteError::Io("no manifest".into()))?;
    let repo = manifest.get("repo").and_then(Json::as_str).unwrap_or("").to_string();
    let sha = manifest.get("sha").and_then(Json::as_str).unwrap_or("").to_string();
    let revision = manifest.get("revision").and_then(Json::as_str).unwrap_or("main").to_string();
    if repo.is_empty() || sha.is_empty() || sha.contains(['/', '\\', '.']) {
        return Err(RemoteError::Corrupt("the manifest has no repository or commit".into()));
    }
    let base = repo_dir(&repo);
    let snap = base.join("snapshots").join(&sha);
    let blobs = base.join("blobs");
    let io = |e: std::io::Error| RemoteError::Io(e.to_string());
    std::fs::create_dir_all(&snap).map_err(io)?;
    std::fs::create_dir_all(&blobs).map_err(io)?;
    std::fs::create_dir_all(base.join("refs")).map_err(io)?;
    if !revision.contains(['/', '\\']) && revision != sha {
        std::fs::write(base.join("refs").join(&revision), &sha).map_err(io)?;
    }
    let remote = manifest.get("files").and_then(Json::as_array).unwrap_or(&[]).to_vec();
    let total: u64 = remote.iter().filter_map(|f| f.get("size").and_then(Json::as_f64)).sum::<f64>() as u64;
    let mut done = 0u64;
    for f in &remote {
        if crate::stop::requested() {
            return Err(RemoteError::Cancelled);
        }
        let (Some(path), Some(url)) = (f.get("path").and_then(Json::as_str), f.get("url").and_then(Json::as_str)) else { continue };
        if path.split('/').any(|c| c == ".." || c.is_empty()) {
            continue;
        }
        let size = f.get("size").and_then(Json::as_f64).unwrap_or(0.0) as u64;
        let etag = f.get("etag").and_then(Json::as_str).unwrap_or("");
        let blob_name = if etag.is_empty() || etag.contains(['/', '\\', '.']) { super::cache::key_of(url) } else { etag.to_string() };
        let blob = blobs.join(&blob_name);
        if std::fs::metadata(&blob).map(|m| m.len()).ok() != Some(size) {
            let part = blobs.join(format!("{blob_name}.incomplete"));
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
            std::fs::rename(&part, &blob).map_err(io)?;
        }
        done += size;
        progress(done, total, path);
        link(&snap.join(path), &blob)?;
    }
    // Small files: copy from the stub into blobs, linked like the rest.
    copy_small(stub, stub, &snap, &blobs)?;
    Ok(snap)
}

/// The local snapshot of `repo` at commit `sha` when every file in `files` is there (with the
/// right size where known): opening it needs no network at all.
pub fn local_snapshot(repo: &str, sha: &str, files: &[(String, u64)]) -> Option<PathBuf> {
    if sha.is_empty() || sha.contains(['/', '\\', '.']) {
        return None;
    }
    let snap = repo_dir(repo).join("snapshots").join(sha);
    let ok = !files.is_empty()
        && files.iter().all(|(p, size)| !p.split('/').any(|c| c == ".." || c.is_empty()) && std::fs::metadata(snap.join(p)).is_ok_and(|m| m.is_file() && (*size == 0 || m.len() == *size)));
    ok.then_some(snap)
}

/// The commit a revision points to in the local cache (`refs/<revision>`), or the revision itself
/// when it is a commit id.
pub fn local_ref(repo: &str, revision: &str) -> Option<String> {
    if revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Some(revision.to_string());
    }
    if revision.contains(['/', '\\', '.']) {
        return None;
    }
    std::fs::read_to_string(repo_dir(repo).join("refs").join(revision)).ok().map(|s| s.trim().to_string()).filter(|s| s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit()))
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

#[cfg(test)]
#[test]
fn git_blob_ids() {
    // `git hash-object` of "hello\n".
    assert_eq!(git_blob_id(b"hello\n"), "ce013625030ba8dba906f756967f9e9ca394464a");
}

fn copy_small(stub: &Path, dir: &Path, snap: &Path, blobs: &Path) -> Result<(), RemoteError> {
    let io = |e: std::io::Error| RemoteError::Io(e.to_string());
    for e in std::fs::read_dir(dir).map_err(io)?.flatten() {
        if crate::stop::requested() {
            return Err(RemoteError::Cancelled);
        }
        let p = e.path();
        let rel = p.strip_prefix(stub).map_err(|_| RemoteError::Io("path".into()))?;
        if p.is_dir() {
            copy_small(stub, &p, snap, blobs)?;
            continue;
        }
        let name = rel.to_string_lossy();
        if name.ends_with(super::MANIFEST) || super::lookup(&p).is_some() {
            continue;
        }
        let bytes = std::fs::read(&p).map_err(io)?;
        // Named by the git blob id, as huggingface_hub names non-LFS files.
        let blob = blobs.join(git_blob_id(&bytes));
        std::fs::write(&blob, &bytes).map_err(io)?;
        link(&snap.join(rel), &blob)?;
    }
    Ok(())
}

fn link(at: &Path, blob: &Path) -> Result<(), RemoteError> {
    let io = |e: std::io::Error| RemoteError::Io(e.to_string());
    if let Some(p) = at.parent() {
        std::fs::create_dir_all(p).map_err(io)?;
    }
    let _ = std::fs::remove_file(at);
    #[cfg(unix)]
    {
        // Relative, like huggingface_hub (`../../blobs/<id>`), so the cache folder can move.
        let depth = at.parent().and_then(|p| p.strip_prefix(blob.parent()?.parent()?).ok()).map_or(0, |r| r.components().count());
        let mut target = PathBuf::new();
        for _ in 0..depth {
            target.push("..");
        }
        target.push("blobs");
        target.push(blob.file_name().unwrap_or_default());
        std::os::unix::fs::symlink(&target, at).map_err(io)
    }
    #[cfg(not(unix))]
    {
        std::fs::copy(blob, at).map(|_| ()).map_err(io)
    }
}
