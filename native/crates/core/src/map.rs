//! Memory-mapping files, so a model larger than memory can be used: the operating system reads in
//! only the parts actually touched, and shares them with the file cache.
//!
//! Also provides cross-platform atomic file replacement and safe relative-path validation shared
//! across format readers, caches, and remote loaders.

use std::fs::File;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::{Error, Result};

pub struct Mapping {
    ptr: *const u8,
    len: usize,
    /// Bytes held in memory instead of mapped (a remote file streamed into RAM).
    #[cfg_attr(not(any(unix, windows)), allow(dead_code))]
    owned: Option<Vec<u8>>,
}

// The mapping is read-only and lives until dropped; sharing it between threads is safe.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

#[cfg(unix)]
mod sys {
    use std::os::raw::{c_int, c_void};
    pub const PROT_READ: c_int = 1;
    pub const MAP_PRIVATE: c_int = 2;
    extern "C" {
        pub fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> c_int;
    }
}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;
    pub type Handle = *mut c_void;
    pub const PAGE_READONLY: u32 = 0x02;
    pub const FILE_MAP_READ: u32 = 0x0004;
    pub const MOVEFILE_REPLACE_EXISTING: u32 = 0x01;
    pub const MOVEFILE_WRITE_THROUGH: u32 = 0x08;
    #[link(name = "kernel32")]
    extern "system" {
        pub fn CreateFileMappingW(
            file: Handle,
            attrs: *const c_void,
            protect: u32,
            max_high: u32,
            max_low: u32,
            name: *const u16,
        ) -> Handle;
        pub fn MapViewOfFile(
            mapping: Handle,
            access: u32,
            offset_high: u32,
            offset_low: u32,
            bytes: usize,
        ) -> *mut c_void;
        pub fn UnmapViewOfFile(base: *const c_void) -> i32;
        pub fn CloseHandle(handle: Handle) -> i32;
        pub fn MoveFileExW(existing: *const u16, new: *const u16, flags: u32) -> i32;
    }
}

impl Mapping {
    /// Bytes already in memory, used as a mapping.
    pub fn from_vec(bytes: Vec<u8>) -> Arc<Mapping> {
        let ptr = if bytes.is_empty() { std::ptr::NonNull::dangling().as_ptr() } else { bytes.as_ptr() };
        Arc::new(Mapping { ptr, len: bytes.len(), owned: Some(bytes) })
    }

    /// Map a file. A remote placeholder is never mapped (its pages would read as zeros); when the
    /// user chose "stream into memory" its bytes are fetched into RAM instead.
    pub fn open(path: &Path) -> Result<Arc<Mapping>> {
        if let Some(r) = crate::remote::lookup(path) {
            if !r.stream.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(Error::new(format!("{} is on a server; choose \"stream into memory\" to run it", r.name)));
            }
            return Ok(Mapping::from_vec(r.read_all(&|_, _| {})?));
        }
        if let Some(m) = crate::readers::archive::lookup(path) {
            return Ok(Mapping::from_vec(m.read_all()?));
        }
        Self::open_file(path)
    }

    #[cfg(unix)]
    fn open_file(path: &Path) -> Result<Arc<Mapping>> {
        use std::os::unix::io::AsRawFd;
        let file = File::open(path).map_err(|e| Error::new(format!("Could not open {}: {e}", path.display())))?;
        let len = usize::try_from(file.metadata()?.len()).map_err(|_| Error::new(format!("{} is too large to map", path.display())))?;
        if len == 0 {
            return Ok(Arc::new(Mapping { ptr: std::ptr::NonNull::dangling().as_ptr(), len: 0, owned: None }));
        }
        let ptr = unsafe { sys::mmap(std::ptr::null_mut(), len, sys::PROT_READ, sys::MAP_PRIVATE, file.as_raw_fd(), 0) };
        if ptr as isize == -1 {
            return Err(Error::new(format!("Could not map {} into memory", path.display())));
        }
        Ok(Arc::new(Mapping { ptr: ptr as *const u8, len, owned: None }))
    }

    #[cfg(windows)]
    fn open_file(path: &Path) -> Result<Arc<Mapping>> {
        use std::os::windows::io::AsRawHandle;
        let file = File::open(path).map_err(|e| Error::new(format!("Could not open {}: {e}", path.display())))?;
        let len = usize::try_from(file.metadata()?.len()).map_err(|_| Error::new(format!("{} is too large to map", path.display())))?;
        if len == 0 {
            return Ok(Self::from_vec(Vec::new()));
        }
        // SAFETY: `file` is a valid open handle; `CreateFileMappingW` + `MapViewOfFile` create a
        // read-only view whose mapping handle can be closed immediately because the view retains a
        // kernel reference until `UnmapViewOfFile` in `Drop`.
        unsafe {
            let mapping = sys::CreateFileMappingW(
                file.as_raw_handle() as sys::Handle,
                std::ptr::null(),
                sys::PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            );
            if mapping.is_null() {
                let e = std::io::Error::last_os_error();
                return Err(Error::new(format!("Could not create file mapping for {}: {e}", path.display())));
            }
            let view = sys::MapViewOfFile(mapping, sys::FILE_MAP_READ, 0, 0, len);
            let _ = sys::CloseHandle(mapping);
            if view.is_null() {
                let e = std::io::Error::last_os_error();
                return Err(Error::new(format!("Could not map {} into memory: {e}", path.display())));
            }
            Ok(Arc::new(Mapping { ptr: view as *const u8, len, owned: None }))
        }
    }

    #[cfg(not(any(unix, windows)))]
    fn open_file(path: &Path) -> Result<Arc<Mapping>> {
        let bytes = std::fs::read(path).map_err(|e| Error::new(format!("Could not read {}: {e}", path.display())))?;
        Ok(Self::from_vec(bytes))
    }

    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        #[cfg(unix)]
        if self.len > 0 && self.owned.is_none() {
            unsafe {
                sys::munmap(self.ptr as *mut _, self.len);
            }
        }
        #[cfg(windows)]
        if self.len > 0 && self.owned.is_none() {
            unsafe {
                sys::UnmapViewOfFile(self.ptr as *const std::ffi::c_void);
            }
        }
    }
}

/// Atomically replace `dst` with `tmp` across platforms.
///
/// On Unix this uses `std::fs::rename`; on Windows it uses `MoveFileExW` with
/// `MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH` because `std::fs::rename` fails with
/// `ERROR_ALREADY_EXISTS` when the destination already exists.
pub fn atomic_replace(tmp: &Path, dst: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let to_wide = |p: &Path| -> Vec<u16> { p.as_os_str().encode_wide().chain(std::iter::once(0)).collect() };
        let src = to_wide(tmp);
        let target = to_wide(dst);
        // SAFETY: both pointers are NUL-terminated UTF-16 buffers alive across the call.
        let ok = unsafe { sys::MoveFileExW(src.as_ptr(), target.as_ptr(), sys::MOVEFILE_REPLACE_EXISTING | sys::MOVEFILE_WRITE_THROUGH) };
        if ok == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        std::fs::rename(tmp, dst)
    }
}

/// Write `data` to a sibling temporary file and atomically replace `dst`.
pub fn atomic_write(dst: &Path, data: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = dst.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let base = dst.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let tmp_name = format!(".{base}.{}.{seq}.tmp", std::process::id());
    let tmp = match dst.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    };
    if let Err(e) = std::fs::write(&tmp, data) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = atomic_replace(&tmp, dst) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// Validate a single cross-platform path segment: rejects empty, `.`, `..`, `/`, `\`, `:`, NUL,
/// and any `Component::Prefix` / `Component::RootDir` / non-normal component.
pub fn validate_path_segment(seg: &str) -> Result<()> {
    if seg.is_empty() || seg == "." || seg == ".." || seg.len() > 255 {
        return Err(Error::new(format!("invalid path segment '{seg}'")));
    }
    if seg.contains(['/', '\\', ':', '\0']) {
        return Err(Error::new(format!("forbidden character in path segment '{seg}'")));
    }
    let mut comps = Path::new(seg).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(Error::new(format!("non-normal path segment '{seg}'"))),
    }
}

/// Validate a Git revision or commit SHA for safe filesystem and URL path usage:
/// strictly `[A-Za-z0-9._-]`, non-empty, length <= 128, rejecting `.` and `..`.
pub fn validate_revision_or_sha(s: &str) -> Result<()> {
    if s.is_empty() || s.len() > 128 || s == "." || s == ".." {
        return Err(Error::new(format!("invalid revision or commit '{s}'")));
    }
    if !s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')) {
        return Err(Error::new(format!("invalid characters in revision or commit '{s}'")));
    }
    validate_path_segment(s)
}

/// Validate a relative POSIX-style path (separated by `/`) and build a clean relative `PathBuf`.
pub fn validate_rel_path(rel: &str) -> Result<PathBuf> {
    if rel.is_empty() || rel.len() > 4096 || rel.starts_with('/') || rel.contains(['\\', ':', '\0']) {
        return Err(Error::new(format!("invalid relative path '{rel}'")));
    }
    let mut out = PathBuf::new();
    for seg in rel.split('/') {
        validate_path_segment(seg)?;
        out.push(seg);
    }
    if out.as_os_str().is_empty() {
        return Err(Error::new("empty relative path"));
    }
    for c in out.components() {
        if !matches!(c, Component::Normal(_)) {
            return Err(Error::new(format!("invalid path component in '{rel}'")));
        }
    }
    Ok(out)
}

/// Verify that `path` (and its deepest existing ancestor or symlink target) stays inside `root`.
pub fn verify_under(root: &Path, path: &Path) -> Result<()> {
    let root_canon = match root.canonicalize() {
        Ok(c) => c,
        Err(_) => {
            // Root does not exist yet: ensure lexical prefix containment and no `..` / prefix escapes.
            if !path.starts_with(root) {
                return Err(Error::new("path escapes base directory"));
            }
            if let Ok(rel) = path.strip_prefix(root) {
                if rel.components().any(|c| !matches!(c, Component::Normal(_))) {
                    return Err(Error::new("path escapes base directory"));
                }
            }
            return Ok(());
        }
    };
    // Reject dangling or escaping symlinks at the target itself.
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() || path.exists() {
            let canon = path.canonicalize().map_err(|_| Error::new("path escapes base directory"))?;
            if !canon.starts_with(&root_canon) {
                return Err(Error::new("path escapes base directory"));
            }
            return Ok(());
        }
    }
    // Check deepest existing ancestor so an intermediate symlink cannot redirect writes outside `root`.
    let mut cur = path;
    while let Some(parent) = cur.parent() {
        if std::fs::symlink_metadata(parent).is_ok() {
            let canon = parent.canonicalize().map_err(|_| Error::new("path escapes base directory"))?;
            if !canon.starts_with(&root_canon) {
                return Err(Error::new("path escapes base directory"));
            }
            return Ok(());
        }
        cur = parent;
    }
    Err(Error::new("path escapes base directory"))
}

/// Resolve a relative path `rel` strictly inside `base`, rejecting `..`, absolute paths, `\`,
/// Windows drive prefixes (`:`), NUL bytes, and canonical symlink escapes.
pub fn safe_rel_path(base: &Path, rel: &str) -> Result<PathBuf> {
    let rel_pb = validate_rel_path(rel)?;
    let joined = base.join(&rel_pb);
    verify_under(base, &joined)?;
    Ok(joined)
}

/// A run of bytes inside a mapped file, kept alive with the mapping.
#[derive(Clone)]
pub struct Mapped {
    pub mapping: Arc<Mapping>,
    pub offset: usize,
    pub len: usize,
}

impl Mapped {
    pub fn bytes(&self) -> &[u8] {
        let buf = self.mapping.bytes();
        match self.offset.checked_add(self.len) {
            Some(end) if end <= buf.len() => &buf[self.offset..end],
            _ => &[],
        }
    }
}
