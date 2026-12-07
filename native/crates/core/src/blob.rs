//! Reading byte ranges out of a file without loading it, so a 50 GB model opens instantly.

use std::fs::File;
use std::path::{Path, PathBuf};

use crate::{Error, Result};

#[derive(Debug)]
pub struct Blob {
    file: Option<File>,
    /// Set when the path is a placeholder for a file on a server (`remote`).
    remote: Option<std::sync::Arc<crate::remote::RemoteFile>>,
    /// Set when the path is a placeholder for a member of an archive (`readers::archive`).
    member: Option<std::sync::Arc<crate::readers::archive::Member>>,
    path: PathBuf,
    len: u64,
}

impl Blob {
    pub fn open(path: &Path) -> Result<Blob> {
        if let Some(r) = crate::remote::lookup(path) {
            return Ok(Blob { file: None, len: r.size, remote: Some(r), member: None, path: path.to_path_buf() });
        }
        if let Some(m) = crate::readers::archive::lookup(path) {
            return Ok(Blob { file: None, len: m.len(), remote: None, member: Some(m), path: path.to_path_buf() });
        }
        let file = File::open(path).map_err(|e| Error::new(format!("Could not open {}: {e}", path.display())))?;
        let len = file.metadata()?.len();
        Ok(Blob { file: Some(file), remote: None, member: None, path: path.to_path_buf(), len })
    }

    /// Wrap an in-memory buffer as a `Blob` (no temporary files on disk).
    pub(crate) fn from_memory(name: &str, bytes: Vec<u8>) -> Blob {
        let len = bytes.len();
        let member = std::sync::Arc::new(crate::readers::archive::Member::Memory {
            bytes: std::sync::Arc::new(bytes),
            offset: 0,
            len,
        });
        Blob { file: None, remote: None, member: Some(member), path: PathBuf::from(name), len: len as u64 }
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Exactly `len` bytes from `offset`, or an error naming the file if it is shorter.
    pub fn read(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        // Check the range before allocating: a damaged header may ask for gigabytes.
        if offset.checked_add(len as u64).is_none_or(|end| end > self.len) {
            return Err(Error::new(format!("{} is truncated: wanted bytes {}..{} of {}", self.name(), offset, offset.saturating_add(len as u64), self.len)));
        }
        let mut buf = vec![0u8; len];
        self.read_into(offset, &mut buf)?;
        Ok(buf)
    }

    pub fn read_into(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        if offset.checked_add(buf.len() as u64).is_none_or(|end| end > self.len) {
            return Err(Error::new(format!(
                "{} is truncated: wanted bytes {}..{} of {}",
                self.name(),
                offset,
                offset.saturating_add(buf.len() as u64),
                self.len
            )));
        }
        if let Some(r) = &self.remote {
            return r.read_at(offset, buf);
        }
        if let Some(m) = &self.member {
            return m.read_at(offset, buf);
        }
        let Some(file) = &self.file else { return Err(Error::new("no file")) };
        read_exact_at(file, buf, offset).map_err(|e| Error::new(format!("Could not read {}: {e}", self.name())))
    }

    /// A few bytes for parsing structure: small pages from a server, a plain read locally.
    pub fn peek(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        match &self.remote {
            Some(r) if len < 256 << 10 => r.peek(offset, len),
            _ => self.read(offset, len),
        }
    }

    /// Whether the bytes come from a server.
    pub fn is_remote(&self) -> bool {
        self.remote.is_some()
    }

    pub fn name(&self) -> String {
        self.path.file_name().map_or_else(|| self.path.display().to_string(), |n| n.to_string_lossy().into_owned())
    }
}

#[cfg(unix)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

/// A little-endian cursor over bytes already in memory, for parsing headers.
pub struct Cursor<'a> {
    pub bytes: &'a [u8],
    pub pos: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Cursor { bytes, pos: 0 }
    }

    pub fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.bytes.len());
        match end {
            Some(end) => {
                let slice = &self.bytes[self.pos..end];
                self.pos = end;
                Ok(slice)
            }
            None => Err(Error::new("The file ends in the middle of its header")),
        }
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    pub fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    pub fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }
}
