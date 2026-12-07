//! LevelDB-style sorted tables (TensorFlow's checkpoint `.index` files): a footer pointing at an
//! index block, whose entries point at data blocks of prefix-compressed key/value entries.
//! Blocks may be Snappy-compressed. Untrusted input: every offset is checked, sizes are capped.

use super::proto::varint;
use crate::{bail, Result};

const MAGIC: u64 = 0xdb47_7524_8b80_fb57;
const FOOTER: usize = 48;
/// Most entries a table may hold (a checkpoint has one per tensor).
const MAX_ENTRIES: usize = 2_000_000;
/// Cap total decoded key + value bytes to prevent decompression/shared-prefix OOM bombs.
const MAX_TOTAL_BYTES: usize = 256 << 20;

pub fn is_sstable(bytes: &[u8]) -> bool {
    bytes.len() >= FOOTER && bytes[bytes.len() - 8..] == MAGIC.to_le_bytes()
}

/// CRC32C (Castagnoli, reflected polynomial `0x82F63B78`).
fn crc32c(data: &[u8]) -> u32 {
    static T: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let t = T.get_or_init(|| {
        let mut tbl = [0u32; 256];
        for (i, slot) in tbl.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0x82f6_3b78 ^ (c >> 1) } else { c >> 1 };
            }
            *slot = c;
        }
        tbl
    });
    let mut c = 0xffff_ffffu32;
    for &b in data {
        c = t[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

fn unmask_crc(masked: u32) -> u32 {
    masked.wrapping_sub(0xa282_ead8).rotate_left(15)
}

fn handle(b: &[u8], pos: &mut usize) -> Result<(usize, usize)> {
    let off = varint(b, pos)?;
    let size = varint(b, pos)?;
    Ok((usize::try_from(off).unwrap_or(usize::MAX), usize::try_from(size).unwrap_or(usize::MAX)))
}

fn block(file: &[u8], (off, size): (usize, usize)) -> Result<Vec<u8>> {
    if size > MAX_TOTAL_BYTES {
        bail!("table block exceeds size limit");
    }
    let end = off.checked_add(size).filter(|&e| e.checked_add(5).is_some_and(|t| t <= file.len()));
    let Some(end) = end else { bail!("table block lies outside the file") };
    let stored_crc = u32::from_le_bytes([file[end + 1], file[end + 2], file[end + 3], file[end + 4]]);
    if stored_crc != 0 {
        let actual = crc32c(&file[off..end + 1]);
        if unmask_crc(stored_crc) != actual {
            bail!("table block CRC32C mismatch");
        }
    }
    let raw = &file[off..end];
    let decoded = match file[end] {
        0 => raw.to_vec(),
        1 => crate::datasets::compress::snappy(raw)?,
        t => bail!("table block compression {t} is not supported"),
    };
    if decoded.len() > MAX_TOTAL_BYTES {
        bail!("decoded table block exceeds size limit");
    }
    Ok(decoded)
}

/// The entries of one block, in order.
fn entries(b: &[u8], out: &mut Vec<(Vec<u8>, Vec<u8>)>, total_bytes: &mut usize) -> Result<()> {
    if b.len() < 4 {
        bail!("table block is too short");
    }
    let restarts = u32::from_le_bytes(b[b.len() - 4..].try_into().unwrap_or([0; 4])) as usize;
    let limit = b.len().checked_sub(4usize.saturating_add(restarts.saturating_mul(4))).ok_or_else(|| crate::Error::new("table block restart array is too long"))?;
    let mut pos = 0;
    let mut key: Vec<u8> = Vec::new();
    while pos < limit {
        let shared = usize::try_from(varint(b, &mut pos)?).map_err(|_| crate::Error::new("table shared length overflow"))?;
        let fresh = usize::try_from(varint(b, &mut pos)?).map_err(|_| crate::Error::new("table fresh length overflow"))?;
        let vlen = usize::try_from(varint(b, &mut pos)?).map_err(|_| crate::Error::new("table value length overflow"))?;
        if shared > key.len() {
            bail!("table entry shares more than the previous key");
        }
        let kend = pos.checked_add(fresh).filter(|&e| e <= limit).ok_or_else(|| crate::Error::new("table key runs past its block"))?;
        let vend = kend.checked_add(vlen).filter(|&e| e <= limit).ok_or_else(|| crate::Error::new("table value runs past its block"))?;
        let next_key_len = shared.checked_add(fresh).ok_or_else(|| crate::Error::new("table key length overflow"))?;
        let entry_bytes = next_key_len.checked_add(vlen).ok_or_else(|| crate::Error::new("table size overflow"))?;
        *total_bytes = total_bytes.checked_add(entry_bytes).filter(|&t| t <= MAX_TOTAL_BYTES).ok_or_else(|| crate::Error::new("table exceeds memory cap"))?;
        key.truncate(shared);
        key.extend_from_slice(&b[pos..kend]);
        out.push((key.clone(), b[kend..vend].to_vec()));
        if out.len() > MAX_ENTRIES {
            bail!("table has too many entries");
        }
        pos = vend;
    }
    Ok(())
}

/// Every (key, value) of the table, in key order.
pub fn read(file: &[u8]) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
    if !is_sstable(file) {
        bail!("not a sorted-table file (no footer magic)");
    }
    let footer = &file[file.len() - FOOTER..];
    let mut pos = 0;
    let _meta = handle(footer, &mut pos)?;
    let index = handle(footer, &mut pos)?;
    let mut index_entries = Vec::new();
    let mut total_bytes = 0usize;
    entries(&block(file, index)?, &mut index_entries, &mut total_bytes)?;
    let mut out = Vec::new();
    for (_, v) in index_entries {
        let mut p = 0;
        let h = handle(&v, &mut p)?;
        entries(&block(file, h)?, &mut out, &mut total_bytes)?;
    }
    Ok(out)
}
