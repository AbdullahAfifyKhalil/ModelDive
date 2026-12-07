//! Native, zero-dependency HDF5 SZIP / CCSDS-121.0-B-2 Adaptive Rice decoder (HDF5 filter ID `4`).
//!
//! Supports HDF5 `H5Z_FILTER_SZIP` parameters (`options_mask`, `pixels_per_block`,
//! `bits_per_pixel`, `pixels_per_scanline`), Nearest-Neighbor (`NN`) and Entropy-Coding (`EC`)
//! modes, MSB/LSB pixel byte order, zero-block runs (including Remainder-of-Segment),
//! second-extension pair coding, split-sample Rice coding, uncompressed block fallback, and
//! `libsz` / `libaec` byte-plane splitting for 32-bit and 64-bit pixels.

use crate::{Error, Result};

/// `szlib.h` / `H5Zpublic.h` option masks.
pub const SZ_ALLOW_K13_OPTION_MASK: u32 = 1;
pub const SZ_EC_OPTION_MASK: u32 = 4;
pub const SZ_LSB_OPTION_MASK: u32 = 8;
pub const SZ_MSB_OPTION_MASK: u32 = 16;
pub const SZ_NN_OPTION_MASK: u32 = 32;

fn err(msg: &str) -> Error {
    Error::new(format!("SZIP: {msg}"))
}

struct Bits<'a> {
    src: &'a [u8],
    bit_pos: usize,
}

impl<'a> Bits<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self { src, bit_pos: 0 }
    }

    fn read_bits(&mut self, k: usize) -> Result<u64> {
        if k == 0 {
            return Ok(0);
        }
        let total = self.src.len().saturating_mul(8);
        if self.bit_pos.checked_add(k).is_none_or(|e| e > total) {
            return Err(err("bitstream ended early"));
        }
        let mut v = 0u64;
        for _ in 0..k {
            let b = (self.src[self.bit_pos >> 3] >> (7 - (self.bit_pos & 7))) & 1;
            v = (v << 1) | u64::from(b);
            self.bit_pos += 1;
        }
        Ok(v)
    }

    /// Fundamental Sequence: count `0` bits until a terminating `1` bit.
    fn read_fs(&mut self) -> Result<u64> {
        let total = self.src.len().saturating_mul(8);
        let mut c = 0u64;
        loop {
            if self.bit_pos >= total {
                return Err(err("unterminated fundamental sequence"));
            }
            let b = (self.src[self.bit_pos >> 3] >> (7 - (self.bit_pos & 7))) & 1;
            self.bit_pos += 1;
            if b != 0 {
                return Ok(c);
            }
            c += 1;
            if c > (1 << 24) {
                return Err(err("runaway fundamental sequence"));
            }
        }
    }
}

const MAX_SZIP_BYTES: usize = 1 << 28; // 256 MiB safety cap

/// Invert CCSDS-121 triangular pairing `m = (a + b) * (a + b + 1) / 2 + b`.
#[inline]
fn unpair_second_ext(m: u64) -> (u64, u64) {
    // Integer floor((sqrt(8*m + 1) - 1) / 2) using exact integer square root.
    let disc = (m as u128).saturating_mul(8).saturating_add(1);
    let mut r = (disc as f64).sqrt() as u128;
    while (r + 1).saturating_mul(r + 1) <= disc {
        r += 1;
    }
    while r.saturating_mul(r) > disc {
        r -= 1;
    }
    let s = ((r.saturating_sub(1)) / 2) as u64;
    let tri = (s as u128).saturating_mul((s as u128) + 1) / 2;
    let b = m.saturating_sub(tri as u64);
    let a = s.saturating_sub(b);
    (a, b)
}

#[inline]
fn unmap_nn(prev: u64, d: u64, xmax: u64) -> Result<u64> {
    if prev > xmax || d > xmax {
        return Err(err("NN delta exceeds sample range"));
    }
    let theta = prev.min(xmax - prev);
    let two_theta = theta.saturating_mul(2);
    let val = if d <= two_theta {
        if d & 1 == 0 {
            prev.wrapping_add(d >> 1)
        } else {
            prev.wrapping_sub((d >> 1).wrapping_add(1))
        }
    } else if theta == prev {
        d
    } else {
        xmax.wrapping_sub(d)
    };
    Ok(val & xmax)
}

fn decode_plane(
    bits: &mut Bits<'_>,
    n_pixels: usize,
    bpp: usize,
    ppb: usize,
    pps: usize,
    nn: bool,
    allow_k13: bool,
) -> Result<Vec<u64>> {
    if !(1..=32).contains(&bpp) || ppb == 0 || ppb > 64 || pps == 0 || n_pixels > MAX_SZIP_BYTES {
        return Err(err("invalid CCSDS-121 parameters"));
    }
    let id_len = if allow_k13 && bpp <= 4 {
        if bpp <= 2 { 2 } else { 3 }
    } else if bpp <= 8 {
        3
    } else if bpp <= 16 {
        4
    } else {
        5
    };
    let max_id = (1u64 << id_len) - 1;
    let xmax = (1u64 << bpp) - 1;
    let blocks_per_scan = pps.div_ceil(ppb);

    let mut out = Vec::with_capacity(n_pixels.min(1 << 20));
    let mut scan_pos = 0usize;
    let mut prev = 0u64;

    let emit = |out: &mut Vec<u64>, prev: &mut u64, d: u64| -> Result<()> {
        if nn {
            let x = unmap_nn(*prev, d, xmax)?;
            *prev = x;
            out.push(x);
        } else {
            if d > xmax {
                return Err(err("sample exceeds bits_per_pixel range"));
            }
            out.push(d);
        }
        Ok(())
    };

    while out.len() < n_pixels {
        let is_ref = nn && scan_pos == 0;
        let cid = bits.read_bits(id_len)?;
        if cid == 0 {
            let ext = bits.read_bits(1)?;
            if ext == 0 {
                // Zero-block option.
                let ref_val = if is_ref { Some(bits.read_bits(bpp)?) } else { None };
                let fs = bits.read_fs()? as usize;
                let blk_in_scan = scan_pos / ppb;
                let rem_blocks = n_pixels.saturating_sub(out.len()).div_ceil(ppb);
                let n_zblk = (if fs == 4 {
                    blocks_per_scan.saturating_sub(blk_in_scan).max(1)
                } else if fs < 4 {
                    fs + 1
                } else {
                    fs
                })
                .min(rem_blocks);
                for zb in 0..n_zblk {
                    for k in 0..ppb {
                        if zb == 0 && k == 0 {
                            if let Some(rv) = ref_val {
                                prev = rv;
                                out.push(rv);
                                continue;
                            }
                        }
                        emit(&mut out, &mut prev, 0)?;
                    }
                    scan_pos = scan_pos.saturating_add(ppb);
                    if scan_pos >= pps {
                        scan_pos = 0;
                    }
                    if out.len() >= n_pixels {
                        break;
                    }
                }
                continue;
            }
            // Second-extension option.
            let mut rem = ppb;
            if is_ref {
                prev = bits.read_bits(bpp)?;
                out.push(prev);
                let m = bits.read_fs()?;
                let (_, b) = unpair_second_ext(m);
                if ppb > 1 {
                    emit(&mut out, &mut prev, b)?;
                }
                rem = ppb.saturating_sub(2);
            }
            while rem > 0 {
                let m = bits.read_fs()?;
                let (a, b) = unpair_second_ext(m);
                emit(&mut out, &mut prev, a)?;
                rem -= 1;
                if rem > 0 {
                    emit(&mut out, &mut prev, b)?;
                    rem -= 1;
                }
            }
        } else if cid == max_id {
            // Uncompressed option (in NN mode, sample 0 of scanline is raw reference; rest are mapped deltas).
            if is_ref {
                prev = bits.read_bits(bpp)?;
                out.push(prev);
                for _ in 1..ppb {
                    let d = bits.read_bits(bpp)?;
                    emit(&mut out, &mut prev, d)?;
                }
            } else {
                for _ in 0..ppb {
                    let d = bits.read_bits(bpp)?;
                    emit(&mut out, &mut prev, d)?;
                }
            }
        } else {
            // Split-sample Rice coding with k = cid - 1 split bits.
            let k = (cid - 1) as usize;
            if k >= bpp {
                return Err(err("split parameter k exceeds bits_per_pixel"));
            }
            let n_d = if is_ref {
                prev = bits.read_bits(bpp)?;
                out.push(prev);
                ppb - 1
            } else {
                ppb
            };
            let mut fss = Vec::with_capacity(n_d);
            for _ in 0..n_d {
                fss.push(bits.read_fs()?);
            }
            for f in fss {
                let lsb = if k > 0 { bits.read_bits(k)? } else { 0 };
                let hi = f.checked_shl(k as u32).ok_or_else(|| err("split-sample shift overflow"))?;
                emit(&mut out, &mut prev, hi | lsb)?;
            }
        }
        scan_pos = scan_pos.saturating_add(ppb);
        if scan_pos >= pps {
            scan_pos = 0;
        }
    }

    out.truncate(n_pixels);
    Ok(out)
}

/// Pure CCSDS-121.0-B-2 decoder for a single pixel stream of `bpp` in `1..=32`.
#[allow(clippy::too_many_arguments)]
pub fn decompress_ccsds121(
    src: &[u8],
    n_pixels: usize,
    bpp: usize,
    ppb: usize,
    pps: usize,
    nn: bool,
    msb: bool,
    allow_k13: bool,
) -> Result<Vec<u8>> {
    let b_pix = if bpp <= 8 { 1 } else if bpp <= 16 { 2 } else { 4 };
    let total_bytes = n_pixels.checked_mul(b_pix).filter(|&b| b <= MAX_SZIP_BYTES).ok_or_else(|| err("output size exceeds cap"))?;
    let mut bits = Bits::new(src);
    let vals = decode_plane(&mut bits, n_pixels, bpp, ppb, pps, nn, allow_k13)?;
    let mut out = Vec::with_capacity(total_bytes.min(1 << 22));
    for v in vals {
        match (b_pix, msb) {
            (1, _) => out.push(v as u8),
            (2, false) => out.extend_from_slice(&(v as u16).to_le_bytes()),
            (2, true) => out.extend_from_slice(&(v as u16).to_be_bytes()),
            (4, false) => out.extend_from_slice(&(v as u32).to_le_bytes()),
            (4, true) => out.extend_from_slice(&(v as u32).to_be_bytes()),
            _ => unreachable!(),
        }
    }
    Ok(out)
}

/// Decompress an HDF5 filter `4` (`H5Z_FILTER_SZIP`) chunk using its `cd_values`
/// (`[options_mask, pixels_per_block, bits_per_pixel, pixels_per_scanline]`).
pub fn decompress_hdf5(src: &[u8], cd_values: &[u32], expected_bytes: usize) -> Result<Vec<u8>> {
    if cd_values.len() < 4 {
        return Err(err("HDF5 SZIP filter requires 4 cd_values"));
    }
    if expected_bytes > MAX_SZIP_BYTES {
        return Err(err("expected SZIP output exceeds cap"));
    }
    let mask = cd_values[0];
    let ppb = cd_values[1] as usize;
    let bpp = cd_values[2] as usize;
    let pps = cd_values[3] as usize;
    if ppb == 0 || bpp == 0 || pps == 0 {
        return Err(err("zero SZIP parameter"));
    }
    let nn = mask & SZ_NN_OPTION_MASK != 0;
    let msb = (mask & SZ_MSB_OPTION_MASK != 0) && (mask & SZ_LSB_OPTION_MASK == 0);
    let allow_k13 = mask & SZ_ALLOW_K13_OPTION_MASK != 0;

    // HDF5 / libsz (and libaec's `SZ_BufftoBuffCompress` compatibility layer) splits 32-bit
    // and 64-bit pixels into 4 or 8 sequential 8-bit CCSDS-121 planes. Try that layout first,
    // and if decoding fails (e.g. a native single-stream 32-bit libaec payload), fall back to
    // single-stream 32-bit CCSDS-121 decoding (splitting 64-bit into two 32-bit pixels).
    if bpp == 32 || bpp == 64 {
        let n_planes = bpp / 8;
        if !expected_bytes.is_multiple_of(n_planes) {
            return Err(err("expected byte size not divisible by pixel byte width"));
        }
        let n_pixels = expected_bytes / n_planes;
        let plane_attempt = (|| -> Result<Vec<u8>> {
            let mut bits = Bits::new(src);
            let mut planes = Vec::with_capacity(n_planes);
            for _ in 0..n_planes {
                planes.push(decode_plane(&mut bits, n_pixels, 8, ppb, pps, nn, allow_k13)?);
            }
            let mut out = vec![0u8; expected_bytes];
            for (p_idx, pl) in planes.iter().enumerate() {
                for (i, &v) in pl.iter().enumerate() {
                    out[i * n_planes + p_idx] = v as u8;
                }
            }
            Ok(out)
        })();
        if let Ok(out) = plane_attempt {
            return Ok(out);
        }
        let n32 = expected_bytes / 4;
        let pps32 = if bpp == 64 { pps.saturating_mul(2) } else { pps };
        return decompress_ccsds121(src, n32, 32, ppb, pps32, nn, msb, allow_k13);
    }
    if bpp > 32 {
        return Err(err("unsupported bits_per_pixel"));
    }
    let b_pix = if bpp <= 8 { 1 } else if bpp <= 16 { 2 } else { 4 };
    if !expected_bytes.is_multiple_of(b_pix) {
        return Err(err("expected byte size not divisible by pixel storage size"));
    }
    let n_pixels = expected_bytes / b_pix;
    decompress_ccsds121(src, n_pixels, bpp, ppb, pps, nn, msb, allow_k13)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpair_second_extension_exact() {
        for a in 0..16u64 {
            for b in 0..16u64 {
                let m = (a + b) * (a + b + 1) / 2 + b;
                assert_eq!(unpair_second_ext(m), (a, b));
            }
        }
    }

    #[test]
    fn nn_zero_block_and_split_sample() {
        // 16 constant bytes of 0x42 encoded with NN|LSB, bpp=8, ppb=16, pps=16:
        // id=000, ext=0, ref=01000010 (0x42), fs=1 (1 zero block) -> 0000_0100_0010_1000 = [0x04, 0x28]
        let stream = [0x04u8, 0x28u8];
        let out = decompress_hdf5(&stream, &[SZ_NN_OPTION_MASK | SZ_LSB_OPTION_MASK, 16, 8, 16], 16).unwrap();
        assert_eq!(out, vec![0x42u8; 16]);
    }
}
