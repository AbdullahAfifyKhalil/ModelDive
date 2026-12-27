//! Zip archives (PyTorch checkpoints and NumPy .npz files are both zips).

use crate::blob::{Blob, Cursor};
use crate::{bail, Result};

#[derive(Debug, Clone)]
pub struct Entry {
    pub name: String,
    /// 0 = stored, 8 = deflated.
    pub method: u16,
    pub compressed: u64,
    pub size: u64,
    crc: u32,
    header_offset: u64,
}

pub struct Zip {
    pub entries: Vec<Entry>,
    /// Set when the directory is not where readers that trust different fields would all find it.
    pub odd: Option<String>,
}

const END: u32 = 0x0605_4b50;
const END64_LOCATOR: u32 = 0x0706_4b50;
const END64: u32 = 0x0606_4b50;
const CENTRAL: u32 = 0x0201_4b50;
const LOCAL: u32 = 0x0403_4b50;

pub fn is_zip(blob: &Blob) -> bool {
    blob.len() >= 22 && blob.read(0, 4).map(|m| u32::from_le_bytes(m.try_into().unwrap()) == LOCAL).unwrap_or(false)
}

impl Zip {
    /// A zip held in memory, with the blob its entries read from.
    pub fn open_bytes(name: &str, bytes: Vec<u8>) -> Result<(Blob, Zip)> {
        let blob = Blob::from_memory(name, bytes);
        let zip = Zip::open(&blob)?;
        Ok((blob, zip))
    }

    pub fn open(blob: &Blob) -> Result<Zip> {
        let name = blob.name();
        // The end record sits in the last 64 KB + 22 bytes (it may be followed by a comment).
        let tail_len = blob.len().min(65_557) as usize;
        let tail_start = blob.len() - tail_len as u64;
        let tail = blob.read(tail_start, tail_len)?;
        let Some(at) = (0..tail.len().saturating_sub(21))
            .rev()
            .find(|&i| u32::from_le_bytes(tail[i..i + 4].try_into().unwrap()) == END)
        else {
            bail!("{name} is not a valid zip archive");
        };
        let mut c = Cursor::new(&tail[at + 4..]);
        c.take(6)?;
        let mut count = c.u16()? as u64;
        let mut dir_size = c.u32()? as u64;
        let mut dir_offset = c.u32()? as u64;
        // Where the directory must end: right before this record (or the ZIP64 one).
        let mut dir_end = tail_start + at as u64;
        // Archives over 4 GB keep the real values in a ZIP64 record just before.
        if at >= 20 && u32::from_le_bytes(tail[at - 20..at - 16].try_into().unwrap()) == END64_LOCATOR {
            let mut l = Cursor::new(&tail[at - 16..at]);
            l.take(4)?;
            let record = l.u64()?;
            dir_end = record;
            let raw = blob.read(record, 56)?;
            let mut r = Cursor::new(&raw);
            if r.u32()? != END64 {
                bail!("{name} has a damaged ZIP64 directory");
            }
            r.take(20)?;
            r.u64()?;
            count = r.u64()?;
            dir_size = r.u64()?;
            dir_offset = r.u64()?;
        }
        if dir_offset.checked_add(dir_size).is_none_or(|e| e > blob.len()) || dir_size > 1 << 31 {
            bail!("{name} has a damaged zip directory");
        }
        let dir = blob.read(dir_offset, dir_size as usize)?;
        let mut c = Cursor::new(&dir);
        let max_entries = (dir_size / 46).min(1 << 20);
        if count > max_entries {
            bail!("{name} has a damaged zip directory");
        }
        let mut entries = Vec::with_capacity(count.min(1 << 16) as usize);
        for _ in 0..count {
            if c.u32()? != CENTRAL {
                bail!("{name} has a damaged zip directory");
            }
            c.take(6)?;
            let method = c.u16()?;
            c.take(4)?;
            let crc = c.u32()?;
            let mut compressed = c.u32()? as u64;
            let mut size = c.u32()? as u64;
            let name_len = c.u16()? as usize;
            let extra_len = c.u16()? as usize;
            let comment_len = c.u16()? as usize;
            c.take(8)?;
            let mut header_offset = c.u32()? as u64;
            let entry_name = String::from_utf8_lossy(c.take(name_len)?).into_owned();
            let extra = c.take(extra_len)?;
            c.take(comment_len)?;
            // ZIP64 extra field: 64-bit values for whichever fields were saturated.
            let mut e = Cursor::new(extra);
            while e.remaining() >= 4 {
                let id = e.u16()?;
                let len = e.u16()? as usize;
                let body = e.take(len.min(e.remaining()))?;
                if id == 1 {
                    let mut b = Cursor::new(body);
                    if size == u32::MAX as u64 {
                        size = b.u64()?;
                    }
                    if compressed == u32::MAX as u64 {
                        compressed = b.u64()?;
                    }
                    if header_offset == u32::MAX as u64 {
                        header_offset = b.u64()?;
                    }
                }
            }
            entries.push(Entry { name: entry_name, method, compressed, size, crc, header_offset });
        }
        let odd = (dir_offset + dir_size != dir_end).then(|| "the zip directory is not directly before its end record".to_string());
        Ok(Zip { entries, odd })
    }

    pub fn find(&self, name: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.name == name)
    }
}

impl Entry {
    /// The entry's expected CRC-32 checksum.
    pub fn crc(&self) -> u32 {
        self.crc
    }

    /// Where the entry's local header begins in the archive.
    pub fn header_offset(&self) -> u64 {
        self.header_offset
    }

    /// Where the entry's bytes begin in the archive.
    pub fn data_offset(&self, blob: &Blob) -> Result<u64> {
        let header = blob.read(self.header_offset, 30)?;
        let mut c = Cursor::new(&header);
        if c.u32()? != LOCAL {
            bail!("Corrupt zip entry {} in {}", self.name, blob.name());
        }
        c.take(22)?;
        let name_len = c.u16()? as u64;
        let extra_len = c.u16()? as u64;
        self.header_offset
            .checked_add(30)
            .and_then(|o| o.checked_add(name_len))
            .and_then(|o| o.checked_add(extra_len))
            .ok_or_else(|| crate::Error::new(format!("Corrupt zip entry {} in {}", self.name, blob.name())))
    }

    /// The entry's bytes as they are in the archive (still compressed), when the whole archive is in memory.
    pub fn raw<'a>(&self, zip: &'a [u8]) -> Result<&'a [u8]> {
        let short = || crate::Error::new(format!("{} runs past the end of the archive", self.name));
        let at = usize::try_from(self.header_offset).map_err(|_| short())?;
        let header = zip.get(at..).and_then(|z| z.get(..30)).ok_or_else(short)?;
        if u32::from_le_bytes([header[0], header[1], header[2], header[3]]) != LOCAL {
            bail!("Corrupt zip entry {}", self.name);
        }
        let skip = 30 + u16::from_le_bytes([header[26], header[27]]) as usize + u16::from_le_bytes([header[28], header[29]]) as usize;
        let len = usize::try_from(self.compressed).map_err(|_| short())?;
        zip.get(at + skip..).and_then(|z| z.get(..len)).ok_or_else(short)
    }

    /// The whole entry, decompressed.
    pub fn read_all(&self, blob: &Blob) -> Result<Vec<u8>> {
        if self.size > 2 << 30 {
            bail!("{} in {} is too large to decompress in memory", self.name, blob.name());
        }
        let start = self.data_offset(blob)?;
        let comp = usize::try_from(self.compressed).map_err(|_| crate::Error::new(format!("{} in {} is too large", self.name, blob.name())))?;
        let raw = blob.read(start, comp)?;
        let out = match self.method {
            0 => raw,
            8 => super::inflate::inflate_max(&raw, self.size as usize, self.size as usize)?,
            other => bail!("{} in {} uses zip compression method {other}, which is not supported", self.name, blob.name()),
        };
        if out.len() as u64 != self.size {
            bail!("{} in {} decompressed to {} bytes, expected {}", self.name, blob.name(), out.len(), self.size);
        }
        if crc32(&out) != self.crc {
            bail!("{} in {} failed CRC-32 verification", self.name, blob.name());
        }
        Ok(out)
    }
}

/// Write the checksums of the stored entries again after their bytes were changed in place
/// (`touched`: the changed ranges), and those of the zips inside them.
pub fn reseal(zip: &mut [u8], touched: &[std::ops::Range<usize>]) -> Result<()> {
    let entries = {
        let blob = Blob::from_memory("zip", zip.to_vec());
        let z = Zip::open(&blob)?;
        z.entries.iter().map(|e| Ok((e.clone(), e.data_offset(&blob)? as usize))).collect::<Result<Vec<_>>>()?
    };
    let u32_at = |z: &[u8], at: usize| z.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    for (e, data) in entries {
        let end = data + e.compressed as usize;
        let inside: Vec<_> = touched.iter().filter(|r| r.start < end && r.end > data).map(|r| r.start.max(data) - data..r.end.min(end) - data).collect();
        if inside.is_empty() {
            continue;
        }
        if e.method != 0 || end > zip.len() {
            bail!("{} is packed and cannot be changed in place", e.name);
        }
        if u32_at(zip, data) == Some(LOCAL) {
            reseal(&mut zip[data..end], &inside)?;
        }
        let (old, new) = (e.crc.to_le_bytes(), crc32(&zip[data..end]).to_le_bytes());
        let head = e.header_offset as usize;
        // The checksum stands in the local header, or in a record after the data (flag 8), and in the directory.
        if zip[head + 6] & 8 == 0 {
            zip[head + 14..head + 18].copy_from_slice(&new);
        } else {
            let at = if u32_at(zip, end) == Some(0x0807_4b50) { end + 4 } else { end };
            if zip.get(at..at + 4) == Some(&old) {
                zip[at..at + 4].copy_from_slice(&new);
            }
        }
        let name = e.name.as_bytes();
        let central = CENTRAL.to_le_bytes();
        let place = (0..zip.len().saturating_sub(46 + name.len())).rev().find(|&i| zip[i..i + 4] == central && zip[i + 16..i + 20] == old && zip[i + 46..i + 46 + name.len()] == *name);
        let Some(i) = place else { bail!("{} is not in the zip's directory", e.name) };
        zip[i + 16..i + 20].copy_from_slice(&new);
    }
    Ok(())
}

/// The CRC-32 used by zip, gzip and xz (reflected, polynomial 0xEDB88320).
pub fn crc32(data: &[u8]) -> u32 {
    static T: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let t = T.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, e) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            }
            *e = c;
        }
        t
    });
    let mut c = 0xffff_ffffu32;
    for &b in data {
        c = t[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}
