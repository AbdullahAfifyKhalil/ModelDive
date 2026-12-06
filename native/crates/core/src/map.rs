//! Memory-mapping files, so a model larger than memory can be used: the operating system reads in
//! only the parts actually touched, and shares them with the file cache.

#[cfg(unix)]
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use crate::{Error, Result};

pub struct Mapping {
    ptr: *const u8,
    len: usize,
    /// Bytes held in memory instead of mapped (a remote file streamed into RAM).
    #[cfg_attr(not(unix), allow(dead_code))]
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

    #[cfg(not(unix))]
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
    }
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
