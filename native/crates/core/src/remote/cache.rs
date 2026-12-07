//! The block cache: fixed-size blocks of remote files on disk, keyed by URL + etag (or commit),
//! least recently used blocks removed once the cache grows past its cap. A small in-memory LRU
//! sits in front so header parsing does not touch the disk for every few bytes.
//!
//! What is on disk is tracked in an index (`blocks/index.tsv`: key, block, size, last use), kept
//! in memory and written back every 64 changes and at eviction, so eviction never walks
//! the folder. A missing or unreadable index is rebuilt by one scan.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

/// Bytes per block.
pub const BLOCK: u64 = 1 << 20;
/// Blocks kept in memory.
const HOT: usize = 48;

pub struct BlockCache {
    pub dir: PathBuf,
    /// Size cap on disk in bytes; 0 keeps nothing on disk.
    cap: AtomicU64,
    /// Bytes on disk, once counted.
    used: Mutex<Option<u64>>,
    /// (key, block) → (size, last use in ms since 1970), loaded on first need.
    index: Mutex<Option<std::collections::HashMap<(String, u64), (u64, u64)>>>,
    dirty: AtomicU64,
    hot: Mutex<VecDeque<(String, u64, std::sync::Arc<Vec<u8>>)>>,
}

impl BlockCache {
    pub fn new(dir: PathBuf, cap: u64) -> BlockCache {
        BlockCache { dir, cap: AtomicU64::new(cap), used: Mutex::new(None), hot: Mutex::new(VecDeque::new()), index: Mutex::new(None), dirty: AtomicU64::new(0) }
    }

    pub fn set_cap(&self, cap: u64) {
        self.cap.store(cap, Ordering::Relaxed);
        self.evict();
    }

    pub fn cap(&self) -> u64 {
        self.cap.load(Ordering::Relaxed)
    }

    fn file(&self, key: &str, index: u64) -> PathBuf {
        let prefix = key.get(..2).unwrap_or("00");
        self.dir.join(prefix).join(key).join(format!("{index}"))
    }

    /// Whether the block is on disk or in memory (no read).
    pub fn has(&self, key: &str, index: u64) -> bool {
        self.hot.lock().is_ok_and(|h| h.iter().any(|(k, i, _)| k == key && *i == index)) || self.file(key, index).is_file()
    }

    pub fn get(&self, key: &str, index: u64, expect: usize) -> Option<std::sync::Arc<Vec<u8>>> {
        if let Ok(mut hot) = self.hot.lock() {
            if let Some(pos) = hot.iter().position(|(k, i, _)| k == key && *i == index) {
                let e = hot.remove(pos)?;
                if e.2.len() == expect {
                    let data = e.2.clone();
                    hot.push_back(e);
                    return Some(data);
                }
            }
        }
        let path = self.file(key, index);
        let data = std::fs::read(&path).ok()?;
        if data.len() != expect {
            // A torn or foreign file: drop it and fetch again.
            let _ = std::fs::remove_file(&path);
            return None;
        }
        // Mark it used, so eviction sees it as recent (saved with the next change).
        if let Ok(mut g) = self.index.lock() {
            g.get_or_insert_with(|| self.load_index()).insert((key.to_string(), index), (data.len() as u64, Self::now()));
        }
        let data = std::sync::Arc::new(data);
        self.remember(key, index, data.clone());
        Some(data)
    }

    fn remember(&self, key: &str, index: u64, data: std::sync::Arc<Vec<u8>>) {
        if let Ok(mut hot) = self.hot.lock() {
            hot.push_back((key.to_string(), index, data));
            while hot.len() > HOT {
                hot.pop_front();
            }
        }
    }

    pub fn put(&self, key: &str, index: u64, data: Vec<u8>) -> std::sync::Arc<Vec<u8>> {
        let data = std::sync::Arc::new(data);
        self.remember(key, index, data.clone());
        if self.cap() == 0 {
            return data;
        }
        let path = self.file(key, index);
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        static PART_N: AtomicU64 = AtomicU64::new(0);
        let tmp = path.with_extension(format!("{}.{}.part", std::process::id(), PART_N.fetch_add(1, Ordering::Relaxed)));
        if std::fs::write(&tmp, data.as_slice()).is_ok() {
            if crate::map::atomic_replace(&tmp, &path).is_ok() {
                self.note(key, index, Some(data.len() as u64));
                let over = {
                    let mut used = self.used.lock().ok();
                    match used.as_deref_mut() {
                        Some(Some(u)) => {
                            *u += data.len() as u64;
                            *u > self.cap()
                        }
                        _ => true,
                    }
                };
                if over {
                    self.evict();
                }
            } else {
                let _ = std::fs::remove_file(&tmp);
            }
        }
        data
    }

    fn now() -> u64 {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
    }

    fn index_path(&self) -> PathBuf {
        self.dir.join("index.tsv")
    }

    /// Record a block as present and used now (`None` removes it).
    fn note(&self, key: &str, index: u64, size: Option<u64>) {
        let Ok(mut g) = self.index.lock() else { return };
        let map = g.get_or_insert_with(|| self.load_index());
        match size {
            Some(n) => {
                map.insert((key.to_string(), index), (n, Self::now()));
            }
            None => {
                map.remove(&(key.to_string(), index));
            }
        }
        if self.dirty.fetch_add(1, Ordering::Relaxed) >= 64 {
            self.dirty.store(0, Ordering::Relaxed);
            self.save_index(map);
        }
    }

    /// The index from disk, or one scan of the folder when it is missing.
    fn load_index(&self) -> std::collections::HashMap<(String, u64), (u64, u64)> {
        let mut map = std::collections::HashMap::new();
        if let Ok(text) = std::fs::read_to_string(self.index_path()) {
            let had_lines = text.lines().any(|l| !l.trim().is_empty());
            for line in text.lines() {
                let mut f = line.split('\t');
                let (Some(k), Some(i), Some(n), Some(t)) = (f.next(), f.next(), f.next(), f.next()) else { continue };
                if k.len() < 2 || k.contains(['/', '\\', '.', ':']) {
                    continue;
                }
                if let (Ok(i), Ok(n), Ok(t)) = (i.parse(), n.parse(), t.parse()) {
                    map.insert((k.to_string(), i), (n, t));
                }
            }
            if !had_lines || !map.is_empty() {
                return map;
            }
        }
        for (path, size, at) in self.scan() {
            let index = path.file_name().and_then(|n| n.to_str()).and_then(|n| n.parse().ok());
            let key = path.parent().and_then(|p| p.file_name()).and_then(|n| n.to_str()).map(str::to_string);
            if let (Some(k), Some(i)) = (key, index) {
                let t = at.duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64);
                map.insert((k, i), (size, t));
            }
        }
        self.save_index(&map);
        map
    }

    fn save_index(&self, map: &std::collections::HashMap<(String, u64), (u64, u64)>) {
        let mut text = String::with_capacity(map.len() * 56);
        for ((k, i), (n, t)) in map {
            text.push_str(&format!("{k}\t{i}\t{n}\t{t}\n"));
        }
        let _ = std::fs::create_dir_all(&self.dir);
        static IDX_N: AtomicU64 = AtomicU64::new(0);
        let tmp = self.dir.join(format!("index.{}.{}.part", std::process::id(), IDX_N.fetch_add(1, Ordering::Relaxed)));
        if std::fs::write(&tmp, text).is_ok() && crate::map::atomic_replace(&tmp, &self.index_path()).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }

    /// Every block file on disk: (path, size, last change). Only to rebuild a lost index.
    fn scan(&self) -> Vec<(PathBuf, u64, std::time::SystemTime)> {
        let mut out = Vec::new();
        let Ok(prefixes) = std::fs::read_dir(&self.dir) else { return out };
        for p in prefixes.flatten() {
            let Ok(keys) = std::fs::read_dir(p.path()) else { continue };
            for k in keys.flatten() {
                let Ok(files) = std::fs::read_dir(k.path()) else { continue };
                for f in files.flatten() {
                    if let Ok(m) = f.metadata() {
                        if m.is_file() {
                            out.push((f.path(), m.len(), m.modified().unwrap_or(std::time::UNIX_EPOCH)));
                        }
                    }
                }
            }
        }
        out
    }

    /// Bytes on disk now (from the index).
    pub fn size(&self) -> u64 {
        let Ok(mut g) = self.index.lock() else { return 0 };
        g.get_or_insert_with(|| self.load_index()).values().map(|v| v.0).sum()
    }

    /// Remove least recently used blocks until the cache is at 90 % of its cap.
    pub fn evict(&self) {
        let cap = self.cap();
        let Ok(mut g) = self.index.lock() else { return };
        let map = g.get_or_insert_with(|| self.load_index());
        let mut total: u64 = map.values().map(|v| v.0).sum();
        let over = total > cap;
        if over {
            let mut list: Vec<((String, u64), (u64, u64))> = map.iter().map(|(k, v)| (k.clone(), *v)).collect();
            list.sort_by_key(|e| e.1 .1);
            let target = cap / 10 * 9;
            for ((key, index), (size, _)) in list {
                if total <= target {
                    break;
                }
                let path = self.file(&key, index);
                if std::fs::remove_file(&path).is_ok() || !path.exists() {
                    total = total.saturating_sub(size);
                    map.remove(&(key, index));
                }
            }
        }
        if over || self.dirty.swap(0, Ordering::Relaxed) > 0 {
            self.save_index(map);
        }
        if let Ok(mut u) = self.used.lock() {
            *u = Some(total);
        }
    }

    /// Remove everything.
    pub fn clear(&self) {
        let _ = std::fs::remove_dir_all(&self.dir);
        if let Ok(mut g) = self.index.lock() {
            *g = Some(std::collections::HashMap::new());
        }
        if let Ok(mut h) = self.hot.lock() {
            h.clear();
        }
        if let Ok(mut u) = self.used.lock() {
            *u = Some(0);
        }
    }
}

/// A 128-bit FNV-1a hash in hex, for cache keys (not for security).
pub fn key_of(text: &str) -> String {
    let mut a: u64 = 0xcbf29ce484222325;
    let mut b: u64 = 0x84222325cbf29ce4;
    for &c in text.as_bytes() {
        a = (a ^ c as u64).wrapping_mul(0x100000001b3);
        b = (b ^ c as u64).wrapping_mul(0x100000001b3).rotate_left(5);
    }
    format!("{a:016x}{b:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lru_evicts_oldest() {
        let dir = std::env::temp_dir().join(format!("md-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let c = BlockCache::new(dir.clone(), 3000);
        for i in 0..5 {
            c.put("abcd", i, vec![i as u8; 1000]);
            std::thread::sleep(std::time::Duration::from_millis(15));
        }
        assert!(c.size() <= 3000);
        assert!(!c.file("abcd", 0).is_file());
        assert!(c.file("abcd", 4).is_file());
        assert_eq!(c.get("abcd", 4, 1000).map(|d| d[0]), Some(4));
        // The index is on disk and a fresh cache rebuilds from it (or from a scan without it).
        c.evict();
        assert!(dir.join("index.tsv").is_file());
        let again = BlockCache::new(dir.clone(), 3000);
        assert_eq!(again.size(), c.size());
        let _ = std::fs::remove_file(dir.join("index.tsv"));
        let scanned = BlockCache::new(dir.clone(), 3000);
        assert_eq!(scanned.size(), c.size());
        let _ = std::fs::remove_dir_all(&dir);
        assert_ne!(key_of("a"), key_of("b"));
    }
}
