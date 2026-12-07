//! The decompressors data files use: Snappy (Parquet's default), LZ4 (Arrow/Feather's default)
//! and gzip (DEFLATE with a header, reusing the zip reader's inflate).

use crate::{bail, Result};

fn varint(data: &[u8], pos: &mut usize) -> Result<u64> {
    let mut out = 0u64;
    for shift in (0..64).step_by(7) {
        let Some(&b) = data.get(*pos) else { bail!("Compressed data ends early") };
        *pos += 1;
        out |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(out);
        }
    }
    bail!("Bad length in compressed data")
}

/// Copy `len` bytes from `offset` back, byte by byte so overlapping copies repeat.
fn back_copy(out: &mut Vec<u8>, offset: usize, len: usize) -> Result<()> {
    if offset == 0 || offset > out.len() {
        bail!("Compressed data refers before the start");
    }
    let start = out.len() - offset;
    for i in 0..len {
        let b = out[start + i];
        out.push(b);
    }
    Ok(())
}

/// Snappy's raw block format (what Parquet stores).
pub fn snappy(data: &[u8]) -> Result<Vec<u8>> {
    let mut pos = 0;
    let expected = varint(data, &mut pos)? as usize;
    if expected > 1 << 31 {
        bail!("Snappy block claims to be {expected} bytes");
    }
    // A Snappy copy element of 2-5 bytes yields at most 64 bytes, so a real block expands by at
    // most ~32x: reserve no more than that whatever the header says.
    let mut out = Vec::with_capacity(expected.min(data.len().saturating_mul(32)));
    while pos < data.len() {
        let tag = data[pos];
        pos += 1;
        match tag & 3 {
            0 => {
                let mut len = (tag >> 2) as usize;
                if len >= 60 {
                    let extra = len - 59;
                    let Some(bytes) = pos.checked_add(extra).and_then(|e| data.get(pos..e)) else { bail!("Snappy literal length ends early") };
                    len = bytes.iter().rev().fold(0usize, |acc, &b| acc << 8 | b as usize);
                    pos += extra;
                }
                let Some(len) = len.checked_add(1) else { bail!("Snappy literal length overflow") };
                if out.len().saturating_add(len) > expected {
                    bail!("Snappy block expands past stated length {expected}");
                }
                let Some(lit) = pos.checked_add(len).and_then(|e| data.get(pos..e)) else { bail!("Snappy literal ends early") };
                out.extend_from_slice(lit);
                pos += len;
            }
            1 => {
                let Some(&b) = data.get(pos) else { bail!("Snappy copy ends early") };
                pos += 1;
                let len = 4 + ((tag >> 2) & 7) as usize;
                let offset = ((tag as usize & 0xe0) << 3) | b as usize;
                if out.len().saturating_add(len) > expected {
                    bail!("Snappy block expands past stated length {expected}");
                }
                back_copy(&mut out, offset, len)?;
            }
            2 => {
                let Some(b) = pos.checked_add(2).and_then(|e| data.get(pos..e)) else { bail!("Snappy copy ends early") };
                pos += 2;
                let len = 1 + (tag >> 2) as usize;
                let offset = u16::from_le_bytes([b[0], b[1]]) as usize;
                if out.len().saturating_add(len) > expected {
                    bail!("Snappy block expands past stated length {expected}");
                }
                back_copy(&mut out, offset, len)?;
            }
            _ => {
                let Some(b) = pos.checked_add(4).and_then(|e| data.get(pos..e)) else { bail!("Snappy copy ends early") };
                pos += 4;
                let len = 1 + (tag >> 2) as usize;
                let offset = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
                if out.len().saturating_add(len) > expected {
                    bail!("Snappy block expands past stated length {expected}");
                }
                back_copy(&mut out, offset, len)?;
            }
        }
    }
    if out.len() != expected {
        bail!("Snappy block decoded to {} bytes, not {expected}", out.len());
    }
    Ok(out)
}

/// One LZ4 block (the raw sequence format, no frame), using the default file memory cap.
pub fn lz4_block(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    lz4_block_max(data, out, crate::readers::memory::MAX_MEMORY_FILE as usize)
}

/// One LZ4 block capped at `max_bytes` total bytes in `out`.
pub fn lz4_block_max(data: &[u8], out: &mut Vec<u8>, max_bytes: usize) -> Result<()> {
    let limit = max_bytes.min(crate::readers::memory::MAX_MEMORY_FILE as usize);
    let mut pos = 0usize;
    let long = |data: &[u8], pos: &mut usize, mut n: usize| -> Result<usize> {
        if n == 15 {
            loop {
                let Some(&b) = data.get(*pos) else { bail!("LZ4 block ends early") };
                *pos += 1;
                n = n.checked_add(b as usize).ok_or_else(|| crate::Error::new("LZ4 length overflow"))?;
                if n > limit {
                    bail!("LZ4 block expands past the memory limit");
                }
                if b != 255 {
                    break;
                }
            }
        }
        Ok(n)
    };
    while pos < data.len() {
        let token = data[pos];
        pos += 1;
        let lit = long(data, &mut pos, (token >> 4) as usize)?;
        if out.len().checked_add(lit).is_none_or(|e| e > limit) {
            bail!("LZ4 block expands past the memory limit");
        }
        let end = pos.checked_add(lit).filter(|&e| e <= data.len()).ok_or_else(|| crate::Error::new("LZ4 literal ends early"))?;
        out.extend_from_slice(&data[pos..end]);
        pos = end;
        if pos >= data.len() {
            break;
        }
        let off_end = pos.checked_add(2).filter(|&e| e <= data.len()).ok_or_else(|| crate::Error::new("LZ4 offset ends early"))?;
        let offset = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
        pos = off_end;
        let len = long(data, &mut pos, (token & 15) as usize)?
            .checked_add(4)
            .ok_or_else(|| crate::Error::new("LZ4 match length overflow"))?;
        if out.len().checked_add(len).is_none_or(|e| e > limit) {
            bail!("LZ4 block expands past the memory limit");
        }
        back_copy(out, offset, len)?;
    }
    Ok(())
}

/// An LZ4 frame (magic 0x184D2204), as Arrow IPC bodies use.
pub fn lz4_frame(data: &[u8]) -> Result<Vec<u8>> {
    lz4_frame_max(data, crate::readers::memory::MAX_MEMORY_FILE as usize)
}

/// An LZ4 frame capped at `max_bytes` decompressed bytes.
pub fn lz4_frame_max(data: &[u8], max_bytes: usize) -> Result<Vec<u8>> {
    let limit = max_bytes.min(crate::readers::memory::MAX_MEMORY_FILE as usize);
    if data.len() < 7 || data[..4] != [0x04, 0x22, 0x4d, 0x18] {
        bail!("Not an LZ4 frame");
    }
    let flg = data[4];
    let _independent = flg & 0x20 != 0;
    let block_checksum = flg & 0x10 != 0;
    let content_size = flg & 0x08 != 0;
    let dict_id = flg & 0x01 != 0;
    let mut pos = 6 + if content_size { 8 } else { 0 } + if dict_id { 4 } else { 0 } + 1;
    if pos > data.len() {
        bail!("LZ4 frame header ends early");
    }
    let mut out = Vec::new();
    loop {
        let size_end = pos.checked_add(4).filter(|&e| e <= data.len()).ok_or_else(|| crate::Error::new("LZ4 frame ends early"))?;
        let size = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        pos = size_end;
        if size == 0 {
            break;
        }
        let uncompressed = size & 0x8000_0000 != 0;
        let n = (size & 0x7fff_ffff) as usize;
        let blk_end = pos.checked_add(n).filter(|&e| e <= data.len()).ok_or_else(|| crate::Error::new("LZ4 block ends early"))?;
        let block = &data[pos..blk_end];
        if uncompressed {
            if out.len().checked_add(block.len()).is_none_or(|e| e > limit) {
                bail!("LZ4 frame expands past the memory limit");
            }
            out.extend_from_slice(block);
        } else {
            lz4_block_max(block, &mut out, limit)?;
        }
        pos = blk_end.checked_add(if block_checksum { 4 } else { 0 }).ok_or_else(|| crate::Error::new("LZ4 offset overflow"))?;
        if pos > data.len() {
            bail!("LZ4 block checksum ends early");
        }
    }
    Ok(out)
}

/// One or more concatenated gzip members: header, DEFLATE body, CRC-32 and ISIZE trailer.
pub fn gzip(data: &[u8], expected: usize) -> Result<Vec<u8>> {
    gzip_max(data, expected, crate::readers::memory::MAX_MEMORY_FILE as usize)
}

/// Concatenated gzip members capped at `limit` bytes, verifying each member's CRC-32 and ISIZE.
pub fn gzip_max(data: &[u8], expected: usize, limit: usize) -> Result<Vec<u8>> {
    let limit = limit.min(crate::readers::memory::MAX_MEMORY_FILE as usize);
    let mut out = Vec::with_capacity(expected.min(limit).min(1 << 24));
    let mut pos = 0usize;
    let mut members = 0usize;
    while pos < data.len() {
        // Ignore trailing zero padding only after at least one valid member.
        if members > 0 && data[pos..].iter().all(|&b| b == 0) {
            break;
        }
        if data.len().saturating_sub(pos) < 18 || data[pos] != 0x1f || data[pos + 1] != 0x8b || data[pos + 2] != 8 {
            bail!("Not gzip data");
        }
        let flags = data[pos + 3];
        pos += 10;
        if flags & 4 != 0 {
            let xlen_end = pos.checked_add(2).filter(|&e| e <= data.len()).ok_or_else(|| crate::Error::new("gzip header runs past the end"))?;
            let n = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
            pos = xlen_end.checked_add(n).filter(|&e| e <= data.len()).ok_or_else(|| crate::Error::new("gzip header runs past the end"))?;
        }
        for bit in [8u8, 16] {
            if flags & bit != 0 {
                while pos < data.len() && data[pos] != 0 {
                    pos += 1;
                }
                if pos >= data.len() {
                    bail!("gzip header runs past the end");
                }
                pos += 1;
            }
        }
        if flags & 2 != 0 {
            pos = pos.checked_add(2).filter(|&e| e <= data.len()).ok_or_else(|| crate::Error::new("gzip header runs past the end"))?;
        }
        if data.len().saturating_sub(pos) < 8 {
            bail!("gzip header runs past the end");
        }
        let rem_limit = limit.saturating_sub(out.len());
        let hint = expected.saturating_sub(out.len());
        let (member, used) = crate::readers::inflate::inflate_used(&data[pos..], hint, rem_limit)?;
        pos = pos.checked_add(used).ok_or_else(|| crate::Error::new("gzip offset overflow"))?;
        let trailer_end = pos.checked_add(8).filter(|&e| e <= data.len()).ok_or_else(|| crate::Error::new("gzip trailer truncated"))?;
        let stored_crc = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let stored_isize = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]);
        if crate::readers::zip::crc32(&member) != stored_crc {
            bail!("gzip CRC-32 mismatch");
        }
        if (member.len() as u32) != stored_isize {
            bail!("gzip ISIZE mismatch");
        }
        out.extend_from_slice(&member);
        pos = trailer_end;
        members += 1;
    }
    if members == 0 {
        bail!("Not gzip data");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snappy_round_trip_by_hand() {
        // "abcabcabcabc": literal "abc" then a copy of 9 bytes from offset 3.
        let data = [12, 0x08, b'a', b'b', b'c', (5 << 2) | 1, 3];
        assert_eq!(snappy(&data).unwrap(), b"abcabcabcabc");
    }

    #[test]
    fn lz4_block_by_hand() {
        // literal "abcd" (4), then match offset 4 length 4+4 = "abcdabcd", then a final literal "!".
        let data = [0x44, b'a', b'b', b'c', b'd', 4, 0, 0x10, b'!'];
        let mut out = Vec::new();
        lz4_block(&data, &mut out).unwrap();
        assert_eq!(out, b"abcdabcdabcd!");
    }
}
