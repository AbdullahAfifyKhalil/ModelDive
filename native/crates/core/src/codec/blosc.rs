//! Native, zero-dependency Blosc1 decompressor (HDF5 filter ID `32001`).
//!
//! Supports the 16-byte Blosc1 header, `BLOSC_MEMCPYED` (0x02), byte-shuffle (`BLOSC_DOSHUFFLE`,
//! 0x01), bit-shuffle (`BLOSC_DOBITSHUFFLE`, 0x04), split vs non-split (`0x10`) streams, zero-run
//! blocks (`cbytes == 0`), uncompressed stream fallback (`cbytes == stream_len`), and all five
//! Blosc1 inner codecs: BloscLZ (0), LZ4/LZ4HC (1), Snappy (2), Zlib (3), and Zstd (4).

use crate::{Error, Result};

const BLOSC_DOSHUFFLE: u8 = 0x01;
const BLOSC_MEMCPYED: u8 = 0x02;
const BLOSC_DOBITSHUFFLE: u8 = 0x04;
const BLOSC_DELTA: u8 = 0x08;
const BLOSC_NON_SPLIT: u8 = 0x10;

const MAX_OUT_CAP: usize = 1 << 29; // 512 MiB safety cap

fn err(msg: &str) -> Error {
    Error::new(format!("Blosc: {msg}"))
}

/// Decompress a Blosc1-encoded buffer, capping output at `max_out` bytes.
pub fn decompress(input: &[u8], max_out: usize) -> Result<Vec<u8>> {
    if input.len() < 16 {
        return Err(err("buffer shorter than 16-byte header"));
    }
    let _version = input[0];
    let _versionlz = input[1];
    let flags = input[2];
    let typesize = input[3] as usize;
    let nbytes = u32::from_le_bytes(input[4..8].try_into().unwrap()) as usize;
    let blocksize = u32::from_le_bytes(input[8..12].try_into().unwrap()) as usize;
    let cbytes = u32::from_le_bytes(input[12..16].try_into().unwrap()) as usize;

    let cap = max_out.min(MAX_OUT_CAP);
    if nbytes > cap {
        return Err(err(&format!("uncompressed size {nbytes} exceeds limit {cap}")));
    }
    if nbytes == 0 {
        return Ok(Vec::new());
    }
    if cbytes > input.len() || cbytes < 16 {
        return Err(err(&format!("bad compressed size {cbytes} for {} input bytes", input.len())));
    }
    let buf = &input[..cbytes];

    // Fast path: uncompressed memcpyed chunk.
    if flags & BLOSC_MEMCPYED != 0 {
        return buf
            .get(16..16 + nbytes)
            .map(<[u8]>::to_vec)
            .ok_or_else(|| err("memcpyed payload truncated"));
    }

    if typesize == 0 || blocksize == 0 {
        return Err(err("zero typesize or blocksize"));
    }
    let nblocks = nbytes.div_ceil(blocksize);
    let leftover = nbytes % blocksize;
    let bstarts_end = 16usize
        .checked_add(nblocks.checked_mul(4).ok_or_else(|| err("block count overflow"))?)
        .filter(|&e| e <= buf.len())
        .ok_or_else(|| err("bstarts table truncated"))?;

    let mut bstarts = Vec::with_capacity(nblocks);
    for i in 0..nblocks {
        let p = 16 + i * 4;
        bstarts.push(u32::from_le_bytes(buf[p..p + 4].try_into().unwrap()) as usize);
    }

    let codec = flags >> 5;
    let do_shuffle = flags & BLOSC_DOSHUFFLE != 0;
    let do_bitshuffle = flags & BLOSC_DOBITSHUFFLE != 0;
    let do_delta = flags & BLOSC_DELTA != 0;
    let split_block = flags & BLOSC_NON_SPLIT == 0;

    let mut out = vec![0u8; nbytes];
    let mut tmp = Vec::with_capacity(blocksize.min(nbytes));
    let mut dref: Vec<u8> = Vec::new();

    for bi in 0..nblocks {
        let is_leftover = bi + 1 == nblocks && leftover != 0;
        let bsize = if is_leftover { leftover } else { blocksize };
        let bstart = bstarts[bi];
        if bstart < bstarts_end || bstart > buf.len() {
            return Err(err("block start offset out of bounds"));
        }
        // In C-Blosc1, leftover blocks are never split into per-byte streams.
        let split_this = split_block && !is_leftover && typesize > 1 && bsize.is_multiple_of(typesize);
        let nstreams = if split_this { typesize } else { 1 };
        let stream_len = bsize / nstreams;

        tmp.clear();
        tmp.resize(bsize, 0);
        let mut pos = bstart;
        for s in 0..nstreams {
            let sz_bytes = buf.get(pos..pos + 4).ok_or_else(|| err("truncated stream size"))?;
            let csz = u32::from_le_bytes(sz_bytes.try_into().unwrap()) as usize;
            pos += 4;
            let dst = &mut tmp[s * stream_len..(s + 1) * stream_len];
            if csz == 0 {
                // Zero-run optimization: stream is all zeros.
                dst.fill(0);
                continue;
            }
            let cdata = buf.get(pos..pos.checked_add(csz).ok_or_else(|| err("stream offset overflow"))?)
                .ok_or_else(|| err("truncated compressed stream"))?;
            pos += csz;
            if csz == stream_len {
                // Incompressible stream stored verbatim.
                dst.copy_from_slice(cdata);
            } else {
                decompress_stream(codec, cdata, dst)?;
            }
        }

        // C-Blosc1 `BLOSC_DELTA`: block 0 is stored as the reference; subsequent blocks are XORed
        // against the reference block prior to unshuffling.
        if do_delta {
            if bi == 0 {
                dref = tmp.clone();
            } else {
                for (dst_b, &ref_b) in tmp.iter_mut().zip(dref.iter()) {
                    *dst_b ^= ref_b;
                }
            }
        }

        let out_slice = &mut out[bi * blocksize..bi * blocksize + bsize];
        // C-Blosc1 (`blosc.c`) only applies bitshuffle when `bsize` is a multiple of `8 * typesize`;
        // shorter leftover blocks are stored unshuffled verbatim.
        if do_bitshuffle && typesize >= 1 && bsize.is_multiple_of(8 * typesize) {
            bitunshuffle(&tmp, out_slice, typesize);
        } else if do_shuffle && typesize > 1 {
            byte_unshuffle(&tmp, out_slice, typesize);
        } else {
            out_slice.copy_from_slice(&tmp);
        }
    }
    Ok(out)
}

fn decompress_stream(codec: u8, src: &[u8], dst: &mut [u8]) -> Result<()> {
    let want = dst.len();
    match codec {
        0 => blosclz_decompress(src, dst),
        1 => {
            let mut dec = Vec::with_capacity(want.min(1 << 22));
            crate::datasets::compress::lz4_block_max(src, &mut dec, want)?;
            if dec.len() != want {
                return Err(err(&format!("LZ4 stream decoded to {} bytes, expected {want}", dec.len())));
            }
            dst.copy_from_slice(&dec);
            Ok(())
        }
        2 => {
            let dec = crate::datasets::compress::snappy(src)?;
            if dec.len() != want {
                return Err(err(&format!("Snappy stream decoded to {} bytes, expected {want}", dec.len())));
            }
            dst.copy_from_slice(&dec);
            Ok(())
        }
        3 => {
            // Zlib: 2-byte header + deflate stream + 4-byte Adler-32.
            let body = src.get(2..).ok_or_else(|| err("short zlib stream"))?;
            let dec = crate::readers::inflate::inflate_max(body, want, want)?;
            if dec.len() != want {
                return Err(err(&format!("zlib stream decoded to {} bytes, expected {want}", dec.len())));
            }
            dst.copy_from_slice(&dec);
            Ok(())
        }
        4 => {
            let dec = crate::codec::zstd::decompress(src, want.saturating_add(64))?;
            if dec.len() != want {
                return Err(err(&format!("zstd stream decoded to {} bytes, expected {want}", dec.len())));
            }
            dst.copy_from_slice(&dec);
            Ok(())
        }
        other => Err(err(&format!("unsupported Blosc inner codec {other}"))),
    }
}

/// Native BloscLZ decompressor (supporting both BloscLZ 1.x and BloscLZ 2.x far-distance matches).
pub fn blosclz_decompress(src: &[u8], dst: &mut [u8]) -> Result<()> {
    if src.is_empty() {
        return if dst.is_empty() { Ok(()) } else { Err(err("empty BloscLZ stream")) };
    }
    let far_ext = (src[0] >> 5) >= 1;
    let mut ip = 1usize;
    let mut op = 0usize;
    let mut ctrl = (src[0] & 31) as usize;
    let out_len = dst.len();

    loop {
        if ctrl >= 32 {
            let mut len = (ctrl >> 5) - 1;
            let mut ofs = (ctrl & 31) << 8;
            if len == 6 {
                loop {
                    let c = *src.get(ip).ok_or_else(|| err("BloscLZ match length truncated"))? as usize;
                    ip += 1;
                    len += c;
                    if c != 255 {
                        break;
                    }
                }
            }
            let c = *src.get(ip).ok_or_else(|| err("BloscLZ match offset truncated"))? as usize;
            ip += 1;
            ofs += c;
            if far_ext && c == 255 && (ctrl & 31) == 31 {
                let hi = *src.get(ip).ok_or_else(|| err("BloscLZ far offset truncated"))? as usize;
                let lo = *src.get(ip + 1).ok_or_else(|| err("BloscLZ far offset truncated"))? as usize;
                ip += 2;
                ofs += (hi << 8) | lo;
            }
            let back = ofs + 1;
            let match_len = len + 3;
            if back > op {
                return Err(err("BloscLZ match refers before start of output"));
            }
            if op.checked_add(match_len).is_none_or(|e| e > out_len) {
                return Err(err("BloscLZ match overflows output buffer"));
            }
            let from = op - back;
            for i in 0..match_len {
                dst[op + i] = dst[from + i];
            }
            op += match_len;
        } else {
            let lit = ctrl + 1;
            let bytes = src.get(ip..ip + lit).ok_or_else(|| err("BloscLZ literal run truncated"))?;
            if op.checked_add(lit).is_none_or(|e| e > out_len) {
                return Err(err("BloscLZ literal overflows output buffer"));
            }
            dst[op..op + lit].copy_from_slice(bytes);
            ip += lit;
            op += lit;
        }
        if ip >= src.len() {
            break;
        }
        ctrl = src[ip] as usize;
        ip += 1;
    }
    if op != out_len {
        return Err(err(&format!("BloscLZ decoded {op} bytes, expected {out_len}")));
    }
    Ok(())
}

/// Undo Blosc byte-shuffle (interleave `typesize` byte planes back into elements).
fn byte_unshuffle(src: &[u8], dst: &mut [u8], typesize: usize) {
    let n = src.len() / typesize;
    let tail_start = n * typesize;
    for b in 0..typesize {
        let plane = &src[b * n..(b + 1) * n];
        for i in 0..n {
            dst[i * typesize + b] = plane[i];
        }
    }
    if tail_start < src.len() {
        dst[tail_start..].copy_from_slice(&src[tail_start..]);
    }
}

/// Undo Blosc bit-shuffle (`bshuf_untrans_bit_elem`): bit `k` (`0..8*typesize`) of element `e`
/// (`0..size_8`) sits in `src[k * (size_8/8) + e/8]` at bit `e % 8`.
fn bitunshuffle(src: &[u8], dst: &mut [u8], typesize: usize) {
    let nelem = src.len() / typesize;
    let size8 = nelem - (nelem % 8);
    let stride = size8 / 8;
    let total_bits = typesize * 8;
    dst.fill(0);
    for bit_in_elem in 0..total_bits {
        let byte_in_elem = bit_in_elem >> 3;
        let bit_shift = bit_in_elem & 7;
        let row = &src[bit_in_elem * stride..(bit_in_elem + 1) * stride];
        for (g, &packed) in row.iter().enumerate() {
            if packed == 0 {
                continue;
            }
            let base_e = g * 8;
            for j in 0..8 {
                if (packed >> j) & 1 != 0 {
                    dst[(base_e + j) * typesize + byte_in_elem] |= 1u8 << bit_shift;
                }
            }
        }
    }
    let tail_start = size8 * typesize;
    if tail_start < src.len() {
        dst[tail_start..].copy_from_slice(&src[tail_start..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blosc_memcpy_and_snappy_roundtrip() {
        // Construct a Blosc1 MEMCPYED buffer directly.
        let payload = b"hello blosc1 memcpy!";
        let mut buf = Vec::new();
        buf.extend_from_slice(&[2, 1, BLOSC_MEMCPYED, 4]);
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(&((16 + payload.len()) as u32).to_le_bytes());
        buf.extend_from_slice(payload);
        assert_eq!(decompress(&buf, 1024).unwrap(), payload);

        // Construct a Blosc1 Snappy (codec=2, non-split=0x10) buffer with Snappy raw block.
        let orig = b"AAAABBBBAAAABBBB";
        // Snappy: varint(16), tag=literal(16 bytes = (15<<2)|0 = 60? wait len 16 -> tag = (15<<2)|0 = 0x3c) + 16 bytes
        let mut sn = vec![16u8, (15 << 2)];
        sn.extend_from_slice(orig);
        let mut b2 = Vec::new();
        let flags = (2 << 5) | BLOSC_NON_SPLIT; // Snappy, non-split
        let cbytes = 16 + 4 + 4 + sn.len();
        b2.extend_from_slice(&[2, 1, flags, 4]);
        b2.extend_from_slice(&(orig.len() as u32).to_le_bytes());
        b2.extend_from_slice(&(orig.len() as u32).to_le_bytes());
        b2.extend_from_slice(&(cbytes as u32).to_le_bytes());
        b2.extend_from_slice(&20u32.to_le_bytes()); // bstart[0]
        b2.extend_from_slice(&(sn.len() as u32).to_le_bytes());
        b2.extend_from_slice(&sn);
        assert_eq!(decompress(&b2, 1024).unwrap(), orig);
    }

    #[test]
    fn blosc_zero_run_and_bitunshuffle() {
        // Test bitunshuffle matches exact bit mapping for 16 u16s.
        let mut shuf = vec![0u8; 32];
        // elem 0 = 0x0001 -> bit 0, byte 0, bit 0
        shuf[0] |= 1 << 0;
        // elem 9 = 0x8000 -> bit 15, stride=2 -> row 15 starts at 30, elem 9 -> byte 31, bit 1
        shuf[31] |= 1 << 1;
        let mut out = vec![0u8; 32];
        bitunshuffle(&shuf, &mut out, 2);
        assert_eq!(u16::from_le_bytes([out[0], out[1]]), 0x0001);
        assert_eq!(u16::from_le_bytes([out[18], out[19]]), 0x8000);
    }
}
