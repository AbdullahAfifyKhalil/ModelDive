//! LevelDB-style sorted tables (TensorFlow's checkpoint `.index` files): a footer pointing at an
//! index block, whose entries point at data blocks of prefix-compressed key/value entries.
//! Blocks may be Snappy-compressed. Untrusted input: every offset is checked, sizes are capped.

use super::proto::varint;
use crate::{bail, Result};

const MAGIC: u64 = 0xdb47_7524_8b80_fb57;
const FOOTER: usize = 48;
/// Most entries a table may hold (a checkpoint has one per tensor).
const MAX_ENTRIES: usize = 2_000_000;

pub fn is_sstable(bytes: &[u8]) -> bool {
    bytes.len() >= FOOTER && bytes[bytes.len() - 8..] == MAGIC.to_le_bytes()
}

fn handle(b: &[u8], pos: &mut usize) -> Result<(usize, usize)> {
    let off = varint(b, pos)?;
    let size = varint(b, pos)?;
    Ok((usize::try_from(off).unwrap_or(usize::MAX), usize::try_from(size).unwrap_or(usize::MAX)))
}

fn block(file: &[u8], (off, size): (usize, usize)) -> Result<Vec<u8>> {
    let end = off.checked_add(size).filter(|&e| e.checked_add(5).is_some_and(|t| t <= file.len()));
    let Some(end) = end else { bail!("table block lies outside the file") };
    let raw = &file[off..end];
    match file[end] {
        0 => Ok(raw.to_vec()),
        1 => crate::datasets::compress::snappy(raw),
        t => bail!("table block compression {t} is not supported"),
    }
}

/// The entries of one block, in order.
fn entries(b: &[u8], out: &mut Vec<(Vec<u8>, Vec<u8>)>) -> Result<()> {
    if b.len() < 4 {
        bail!("table block is too short");
    }
    let restarts = u32::from_le_bytes(b[b.len() - 4..].try_into().unwrap_or([0; 4])) as usize;
    let limit = b.len().checked_sub(4 + restarts.saturating_mul(4)).ok_or_else(|| crate::Error::new("table block restart array is too long"))?;
    let mut pos = 0;
    let mut key: Vec<u8> = Vec::new();
    while pos < limit {
        let shared = varint(b, &mut pos)? as usize;
        let fresh = varint(b, &mut pos)? as usize;
        let vlen = varint(b, &mut pos)? as usize;
        if shared > key.len() {
            bail!("table entry shares more than the previous key");
        }
        let kend = pos.checked_add(fresh).filter(|&e| e <= limit).ok_or_else(|| crate::Error::new("table key runs past its block"))?;
        key.truncate(shared);
        key.extend_from_slice(&b[pos..kend]);
        let vend = kend.checked_add(vlen).filter(|&e| e <= limit).ok_or_else(|| crate::Error::new("table value runs past its block"))?;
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
    entries(&block(file, index)?, &mut index_entries)?;
    let mut out = Vec::new();
    for (_, v) in index_entries {
        let mut p = 0;
        let h = handle(&v, &mut p)?;
        entries(&block(file, h)?, &mut out)?;
    }
    Ok(out)
}
