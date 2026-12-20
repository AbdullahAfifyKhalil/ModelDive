//! CRAM v3.0/v3.1 entropy codecs (ITF-8/LTF-8, rANS 4x8 & 32x16, adaptive arithmetic, FQZComp, NameTok).

use super::*;

// ---------------------------------------------------------------- primitives (ITF-8, LTF-8, bitstream)

pub(super) fn read_u8(data: &[u8], pos: &mut usize) -> Result<u8, String> {
    let b = *data.get(*pos).ok_or("CRAM: unexpected EOF")?;
    *pos += 1;
    Ok(b)
}

pub(super) fn read_u16_le(data: &[u8], pos: &mut usize) -> Result<u16, String> {
    let end = pos.checked_add(2).ok_or("CRAM: unexpected EOF (u16)")?;
    let s = data.get(*pos..end).ok_or("CRAM: unexpected EOF (u16)")?;
    *pos = end;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

pub(super) fn read_i32_le(data: &[u8], pos: &mut usize) -> Result<i32, String> {
    let end = pos.checked_add(4).ok_or("CRAM: unexpected EOF (i32)")?;
    let s = data.get(*pos..end).ok_or("CRAM: unexpected EOF (i32)")?;
    *pos = end;
    Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

pub(super) fn read_u32_le(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    let end = pos.checked_add(4).ok_or("CRAM: unexpected EOF (u32)")?;
    let s = data.get(*pos..end).ok_or("CRAM: unexpected EOF (u32)")?;
    *pos = end;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

pub(super) fn slice_checked<'a>(data: &'a [u8], pos: &mut usize, len: usize, msg: &str) -> Result<&'a [u8], String> {
    let end = pos.checked_add(len).ok_or_else(|| msg.to_string())?;
    let s = data.get(*pos..end).ok_or_else(|| msg.to_string())?;
    *pos = end;
    Ok(s)
}

/// RFC 1321 MD5 digest (used to verify CRAM slice reference MD5 checksums).
pub(super) fn md5(data: &[u8]) -> [u8; 16] {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
        5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20,
        4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
        6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
        0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
        0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
        0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
        0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
        0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
        0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
    ];
    let mut a0 = 0x6745_2301u32;
    let mut b0 = 0xefcd_ab89u32;
    let mut c0 = 0x98ba_dcfeu32;
    let mut d0 = 0x1032_5476u32;
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_le_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut m = [0u32; 16];
        for (i, w) in m.iter_mut().enumerate() {
            *w = u32::from_le_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let temp = d;
            d = c;
            c = b;
            b = b.wrapping_add(a.wrapping_add(f).wrapping_add(K[i]).wrapping_add(m[g]).rotate_left(S[i]));
            a = temp;
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&a0.to_le_bytes());
    out[4..8].copy_from_slice(&b0.to_le_bytes());
    out[8..12].copy_from_slice(&c0.to_le_bytes());
    out[12..16].copy_from_slice(&d0.to_le_bytes());
    out
}

pub(super) fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let (mut s1, mut s2) = (1u32, 0u32);
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += b as u32;
            s2 += s1;
        }
        s1 %= MOD;
        s2 %= MOD;
    }
    (s2 << 16) | s1
}

pub(super) fn zlib_decompress(data: &[u8], expected: usize) -> Result<Vec<u8>, String> {
    if data.len() < 6 {
        return Err("CRAM zlib: truncated stream".into());
    }
    let (cmf, flg) = (data[0], data[1]);
    if (cmf & 0x0f) != 8 || (cmf >> 4) > 7 || ((u16::from(cmf) * 256 + u16::from(flg)) % 31) != 0 || (flg & 0x20) != 0 {
        return Err("CRAM zlib: invalid header".into());
    }
    let want_adler = u32::from_be_bytes([data[data.len() - 4], data[data.len() - 3], data[data.len() - 2], data[data.len() - 1]]);
    let out = crate::readers::inflate::inflate_max(&data[2..data.len() - 4], expected.min(MAX_BLOCK_BYTES), MAX_BLOCK_BYTES).map_err(|e| e.to_string())?;
    if adler32(&out) != want_adler {
        return Err("CRAM zlib: Adler-32 mismatch".into());
    }
    Ok(out)
}

/// Decode one unsigned LEB128 variable-length 32-bit integer (`htscodecs/varint.h`, CRAM v3.1).
pub fn read_var_u32(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    let mut val = 0u32;
    let mut shift = 0u32;
    loop {
        let b = read_u8(data, pos)?;
        if shift >= 32 || (shift == 28 && (b & 0x70) != 0) {
            return Err("CRAM varint: u32 overflow".into());
        }
        val |= ((b & 0x7f) as u32) << shift;
        if b & 0x80 == 0 {
            return Ok(val);
        }
        shift += 7;
    }
}

pub(super) fn read_uint7_freq(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    let f0 = read_u8(data, pos)? as u32;
    if f0 & 0x80 != 0 {
        let f1 = read_u8(data, pos)? as u32;
        Ok(((f0 & 0x7f) << 8) | f1)
    } else {
        Ok(f0)
    }
}

/// Decode one CRAM v3.0 ITF-8 signed 32-bit integer (1–5 bytes, big-endian payload).
pub fn read_itf8(data: &[u8], pos: &mut usize) -> Result<i32, String> {
    let b0 = read_u8(data, pos)?;
    if b0 & 0x80 == 0 {
        Ok(b0 as i32)
    } else if b0 & 0x40 == 0 {
        let b1 = read_u8(data, pos)? as u32;
        Ok((((b0 & 0x3f) as u32) << 8 | b1) as i32)
    } else if b0 & 0x20 == 0 {
        let b1 = read_u8(data, pos)? as u32;
        let b2 = read_u8(data, pos)? as u32;
        Ok((((b0 & 0x1f) as u32) << 16 | b1 << 8 | b2) as i32)
    } else if b0 & 0x10 == 0 {
        let b1 = read_u8(data, pos)? as u32;
        let b2 = read_u8(data, pos)? as u32;
        let b3 = read_u8(data, pos)? as u32;
        Ok((((b0 & 0x0f) as u32) << 24 | b1 << 16 | b2 << 8 | b3) as i32)
    } else {
        let b1 = read_u8(data, pos)? as u32;
        let b2 = read_u8(data, pos)? as u32;
        let b3 = read_u8(data, pos)? as u32;
        let b4 = read_u8(data, pos)? as u32;
        Ok((((b0 & 0x0f) as u32) << 28 | b1 << 20 | b2 << 12 | b3 << 4 | (b4 & 0x0f)) as i32)
    }
}

/// Decode one CRAM v3.0 LTF-8 signed 64-bit integer (1–9 bytes, big-endian payload).
pub fn read_ltf8(data: &[u8], pos: &mut usize) -> Result<i64, String> {
    let b0 = read_u8(data, pos)?;
    let n = (!b0).leading_zeros() as usize; // 0..=8
    let mut v: u64 = if n < 7 { (b0 & ((1u8 << (7 - n)) - 1)) as u64 } else { 0 };
    for _ in 0..n {
        v = (v << 8) | read_u8(data, pos)? as u64;
    }
    Ok(v as i64)
}

/// MSB-first bitstream reader for CRAM `CORE_DATA` blocks.
pub(super) struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, buf: 0, bits: 0 }
    }

    pub(super) fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        if n > 32 {
            return Err(format!("CRAM bitstream: invalid read width {n}"));
        }
        while self.bits < n {
            let b = *self.data.get(self.pos).ok_or("CRAM core bitstream ends early")?;
            self.pos += 1;
            self.buf = (self.buf << 8) | b as u64;
            self.bits += 8;
        }
        self.bits -= n;
        let mask = if n == 32 { u32::MAX as u64 } else { (1u64 << n) - 1 };
        Ok(((self.buf >> self.bits) & mask) as u32)
    }

    pub(super) fn read_bit(&mut self) -> Result<u32, String> {
        self.read_bits(1)
    }
}

// ---------------------------------------------------------------- rANS 4x8 (order-0 & order-1)

pub(super) struct RansTable {
    freq: [u32; 256],
    cum: [u32; 256],
    lookup: [u8; RANS_TOTFREQ],
}

pub(super) fn read_rans_freq_table(buf: &[u8], pos: &mut usize) -> Result<RansTable, String> {
    let mut freq = [0u32; 256];
    let mut sym = read_u8(buf, pos)? as usize;
    let mut rle = 0usize;
    loop {
        let f0 = read_u8(buf, pos)? as u32;
        let f = if f0 & 0x80 != 0 {
            let f1 = read_u8(buf, pos)? as u32;
            ((f0 & 0x7f) << 8) | f1
        } else {
            f0
        };
        freq[sym] = f;
        if rle > 0 {
            rle -= 1;
            sym += 1;
            if sym >= 256 {
                return Err("CRAM rANS: frequency table RLE overflow".into());
            }
        } else {
            let next = read_u8(buf, pos)? as usize;
            if next == 0 {
                break;
            }
            if next == sym + 1 {
                rle = read_u8(buf, pos)? as usize;
            }
            sym = next;
        }
    }
    let mut cum = [0u32; 256];
    let mut lookup = [0u8; RANS_TOTFREQ];
    let mut total = 0u32;
    for s in 0..256 {
        cum[s] = total;
        let f = freq[s];
        if f > 0 {
            let end = total.checked_add(f).ok_or("CRAM rANS: frequency sum overflow")?;
            if end as usize > RANS_TOTFREQ {
                return Err(format!("CRAM rANS: frequency sum {end} exceeds {RANS_TOTFREQ}"));
            }
            lookup[total as usize..end as usize].fill(s as u8);
            total = end;
        }
    }
    if total == 0 {
        return Err("CRAM rANS: empty frequency table".into());
    }
    Ok(RansTable { freq, cum, lookup })
}

#[inline]
pub(super) fn rans_step(state: &mut u32, tab: &RansTable, buf: &[u8], pos: &mut usize) -> Result<u8, String> {
    let m = *state & RANS_MASK;
    let sym = tab.lookup[m as usize];
    let f = tab.freq[sym as usize];
    if f == 0 {
        return Err("CRAM rANS: zero-frequency symbol encountered".into());
    }
    *state = f * (*state >> RANS_TOTFREQ_BITS) + m - tab.cum[sym as usize];
    while *state < RANS_BYTE_L {
        let b = *buf.get(*pos).ok_or("CRAM rANS: truncated bitstream")?;
        *pos += 1;
        *state = (*state << 8) | b as u32;
    }
    Ok(sym)
}

/// Decompress a CRAM v3.0 rANS 4x8 payload (order-0 or order-1).
pub fn rans4x8_decompress(data: &[u8]) -> Result<(Vec<u8>, u8), String> {
    if data.len() < 9 {
        return Err("CRAM rANS: header truncated".into());
    }
    let order = data[0];
    let in_size = u32::from_le_bytes([data[1], data[2], data[3], data[4]]) as usize;
    let out_size = u32::from_le_bytes([data[5], data[6], data[7], data[8]]) as usize;
    if out_size > MAX_BLOCK_BYTES {
        return Err(format!("CRAM rANS: uncompressed size {out_size} exceeds limit"));
    }
    let payload_end = 9usize.checked_add(in_size).ok_or("CRAM rANS: size overflow")?;
    if payload_end > data.len() {
        return Err(format!("CRAM rANS: payload ({payload_end} B) exceeds block ({} B)", data.len()));
    }
    let buf = &data[9..payload_end];
    if out_size == 0 {
        return Ok((Vec::new(), order));
    }

    let mut pos = 0usize;
    let mut out = vec![0u8; out_size];
    match order {
        0 => {
            let tab = read_rans_freq_table(buf, &mut pos)?;
            let mut r = [0u32; 4];
            for st in &mut r {
                *st = read_u32_le(buf, &mut pos)?;
            }
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = rans_step(&mut r[i & 3], &tab, buf, &mut pos)?;
            }
            Ok((out, 0))
        }
        1 => {
            let mut tables: Vec<Option<Box<RansTable>>> = (0..256).map(|_| None).collect();
            let mut ctx = read_u8(buf, &mut pos)? as usize;
            let mut rle = 0usize;
            loop {
                tables[ctx] = Some(Box::new(read_rans_freq_table(buf, &mut pos)?));
                if rle > 0 {
                    rle -= 1;
                    ctx += 1;
                    if ctx >= 256 {
                        return Err("CRAM rANS O1: context table RLE overflow".into());
                    }
                } else {
                    let next = read_u8(buf, &mut pos)? as usize;
                    if next == 0 {
                        break;
                    }
                    if next == ctx + 1 {
                        rle = read_u8(buf, &mut pos)? as usize;
                    }
                    ctx = next;
                }
            }
            let mut r = [0u32; 4];
            for st in &mut r {
                *st = read_u32_le(buf, &mut pos)?;
            }
            let sz4 = out_size >> 2;
            let mut idx = [0usize, sz4, 2 * sz4, 3 * sz4];
            let mut last = [0u8; 4];
            for _ in 0..sz4 {
                for lane in 0..4 {
                    let tab = tables[last[lane] as usize].as_deref().ok_or("CRAM rANS O1: missing context table")?;
                    let c = rans_step(&mut r[lane], tab, buf, &mut pos)?;
                    out[idx[lane]] = c;
                    idx[lane] += 1;
                    last[lane] = c;
                }
            }
            for _ in 0..(out_size & 3) {
                let tab = tables[last[3] as usize].as_deref().ok_or("CRAM rANS O1: missing context table")?;
                let c = rans_step(&mut r[3], tab, buf, &mut pos)?;
                out[idx[3]] = c;
                idx[3] += 1;
                last[3] = c;
            }
            Ok((out, 1))
        }
        _ => Err(format!("CRAM rANS: unsupported order {order}")),
    }
}

// ---------------------------------------------------------------- CRAM v3.1 shared transforms (PACK, RLE)

pub(super) fn unpack_bytes(packed: &[u8], pmap: &[u8], out_sz: usize) -> Result<Vec<u8>, String> {
    let nsym = pmap.len();
    if nsym == 0 || nsym > 16 {
        return Err(format!("CRAM PACK: invalid alphabet size {nsym}"));
    }
    if nsym == 1 && packed.is_empty() {
        return Ok(vec![pmap[0]; out_sz]);
    }
    let mut out = Vec::with_capacity(out_sz);
    if nsym <= 2 {
        let need = out_sz.div_ceil(8);
        if packed.len() < need {
            return Err("CRAM PACK (1-bit): truncated packed stream".into());
        }
        for &b in &packed[..need] {
            for shift in 0..8 {
                if out.len() == out_sz {
                    break;
                }
                let idx = ((b >> shift) & 1) as usize;
                let sym = *pmap.get(idx).ok_or("CRAM PACK (1-bit): symbol index out of range")?;
                out.push(sym);
            }
        }
    } else if nsym <= 4 {
        let need = out_sz.div_ceil(4);
        if packed.len() < need {
            return Err("CRAM PACK (2-bit): truncated packed stream".into());
        }
        for &b in &packed[..need] {
            for shift in (0..8).step_by(2) {
                if out.len() == out_sz {
                    break;
                }
                let idx = ((b >> shift) & 3) as usize;
                let sym = *pmap.get(idx).ok_or("CRAM PACK (2-bit): symbol index out of range")?;
                out.push(sym);
            }
        }
    } else {
        let need = out_sz.div_ceil(2);
        if packed.len() < need {
            return Err("CRAM PACK (4-bit): truncated packed stream".into());
        }
        for &b in &packed[..need] {
            for shift in (0..8).step_by(4) {
                if out.len() == out_sz {
                    break;
                }
                let idx = ((b >> shift) & 15) as usize;
                let sym = *pmap.get(idx).ok_or("CRAM PACK (4-bit): symbol index out of range")?;
                out.push(sym);
            }
        }
    }
    Ok(out)
}

pub(super) fn unrle_bytes(lit: &[u8], rle_meta: &[u8], out_sz: usize) -> Result<Vec<u8>, String> {
    if out_sz == 0 {
        return Ok(Vec::new());
    }
    if rle_meta.is_empty() {
        return Err("CRAM RLE: empty metadata".into());
    }
    let n_rle = rle_meta[0] as usize;
    if 1 + n_rle > rle_meta.len() {
        return Err("CRAM RLE: truncated symbol list".into());
    }
    let mut is_rle = [false; 256];
    for &s in &rle_meta[1..1 + n_rle] {
        is_rle[s as usize] = true;
    }
    let mut mpos = 1 + n_rle;
    let mut out = Vec::with_capacity(out_sz);
    for &b in lit {
        if out.len() >= out_sz {
            return Err("CRAM RLE: output exceeds expected size".into());
        }
        out.push(b);
        if is_rle[b as usize] {
            let extra = read_var_u32(rle_meta, &mut mpos)? as usize;
            if out.len().saturating_add(extra) > out_sz {
                return Err("CRAM RLE: run length overflows output".into());
            }
            out.resize(out.len() + extra, b);
        }
    }
    if out.len() != out_sz {
        return Err(format!("CRAM RLE: decoded {} B, expected {out_sz} B", out.len()));
    }
    Ok(out)
}

// ---------------------------------------------------------------- CRAM v3.1 Method 5: rANS Nx16

pub(super) struct Rans16Table {
    freq: [u32; 256],
    cum: [u32; 256],
    lookup: Vec<u8>,
    shift: u32,
    mask: u32,
}

pub(super) fn build_rans16_table(freq: [u32; 256], shift: u32) -> Result<Option<Rans16Table>, String> {
    let totfreq = 1usize << shift;
    let mut cum = [0u32; 256];
    let mut lookup = vec![0u8; totfreq];
    let mut total = 0u32;
    for s in 0..256 {
        cum[s] = total;
        let f = freq[s];
        if f > 0 {
            let end = total.checked_add(f).ok_or("CRAM rANS Nx16: frequency sum overflow")?;
            if end as usize > totfreq {
                return Err(format!("CRAM rANS Nx16: frequency sum {end} exceeds {totfreq}"));
            }
            lookup[total as usize..end as usize].fill(s as u8);
            total = end;
        }
    }
    if total == 0 {
        return Ok(None);
    }
    Ok(Some(Rans16Table { freq, cum, lookup, shift, mask: (totfreq as u32) - 1 }))
}

pub(super) fn read_rans16_freq0(buf: &[u8], pos: &mut usize) -> Result<Rans16Table, String> {
    let mut freq = [0u32; 256];
    let mut sym = read_u8(buf, pos)? as usize;
    let mut rle = 0usize;
    loop {
        freq[sym] = read_uint7_freq(buf, pos)?;
        if rle > 0 {
            rle -= 1;
            sym += 1;
            if sym >= 256 {
                return Err("CRAM rANS Nx16 O0: frequency table RLE overflow".into());
            }
        } else {
            let next = read_u8(buf, pos)? as usize;
            if next == 0 {
                break;
            }
            if next == sym + 1 {
                rle = read_u8(buf, pos)? as usize;
            }
            sym = next;
        }
    }
    build_rans16_table(freq, 12)?.ok_or_else(|| "CRAM rANS Nx16 O0: empty frequency table".into())
}

pub(super) fn read_rans16_alphabet(buf: &[u8], pos: &mut usize) -> Result<Vec<u8>, String> {
    let mut present = [false; 256];
    let mut sym = read_u8(buf, pos)? as usize;
    let mut rle = 0usize;
    loop {
        present[sym] = true;
        if rle > 0 {
            rle -= 1;
            sym += 1;
            if sym >= 256 {
                return Err("CRAM rANS Nx16 O1: alphabet RLE overflow".into());
            }
        } else {
            let next = read_u8(buf, pos)? as usize;
            if next == 0 {
                break;
            }
            if next == sym + 1 {
                rle = read_u8(buf, pos)? as usize;
            }
            sym = next;
        }
    }
    Ok((0..256).filter(|&s| present[s]).map(|s| s as u8).collect())
}

pub(super) fn parse_rans16_o1_tables(buf: &[u8], pos: &mut usize, shift: u32) -> Result<Vec<Option<Box<Rans16Table>>>, String> {
    let alphabet = read_rans16_alphabet(buf, pos)?;
    if alphabet.is_empty() {
        return Err("CRAM rANS Nx16 O1: empty alphabet".into());
    }
    let mut contexts = Vec::with_capacity(alphabet.len() + 1);
    contexts.push(0u8);
    for &s in &alphabet {
        if s != 0 {
            contexts.push(s);
        }
    }
    let mut tables: Vec<Option<Box<Rans16Table>>> = (0..256).map(|_| None).collect();
    for ctx in contexts {
        let mut freq = [0u32; 256];
        let mut ai = 0usize;
        while ai < alphabet.len() {
            let f = read_uint7_freq(buf, pos)?;
            if f == 0 {
                let skip = read_u8(buf, pos)? as usize;
                ai = ai.checked_add(1 + skip).ok_or("CRAM rANS Nx16 O1: zero-RLE overflow")?;
                if ai > alphabet.len() {
                    return Err("CRAM rANS Nx16 O1: zero-RLE past alphabet".into());
                }
            } else {
                freq[alphabet[ai] as usize] = f;
                ai += 1;
            }
        }
        if let Some(tab) = build_rans16_table(freq, shift)? {
            tables[ctx as usize] = Some(Box::new(tab));
        }
    }
    Ok(tables)
}

#[inline]
pub(super) fn rans16_step(state: &mut u32, tab: &Rans16Table, buf: &[u8], pos: &mut usize) -> Result<u8, String> {
    let m = *state & tab.mask;
    let sym = tab.lookup[m as usize];
    let f = tab.freq[sym as usize];
    if f == 0 {
        return Err("CRAM rANS Nx16: zero-frequency symbol encountered".into());
    }
    *state = f * (*state >> tab.shift) + m - tab.cum[sym as usize];
    if *state < RANS16_L {
        let w = read_u16_le(buf, pos)? as u32;
        *state = (*state << 16) | w;
    }
    Ok(sym)
}

pub(super) fn decode_rans16_o0_raw(buf: &[u8], out_sz: usize, n_lanes: usize) -> Result<Vec<u8>, String> {
    if out_sz == 0 {
        return Ok(Vec::new());
    }
    let mut pos = 0usize;
    let tab = read_rans16_freq0(buf, &mut pos)?;
    let mut r = vec![0u32; n_lanes];
    for st in &mut r {
        *st = read_u32_le(buf, &mut pos)?;
    }
    let mut out = vec![0u8; out_sz];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = rans16_step(&mut r[i % n_lanes], &tab, buf, &mut pos)?;
    }
    Ok(out)
}

pub(super) fn decode_rans16_o1_raw(buf: &[u8], out_sz: usize, n_lanes: usize) -> Result<Vec<u8>, String> {
    if out_sz == 0 {
        return Ok(Vec::new());
    }
    let mut pos = 0usize;
    let comp = read_u8(buf, &mut pos)?;
    let shift_raw = comp >> 4;
    let shift = if shift_raw == 0 { 12u32 } else { shift_raw as u32 };
    if !(1..=12).contains(&shift) {
        return Err(format!("CRAM rANS Nx16 O1: invalid frequency shift {shift}"));
    }
    let tables = if comp & 1 != 0 {
        let u_size = read_var_u32(buf, &mut pos)? as usize;
        let c_size = read_var_u32(buf, &mut pos)? as usize;
        if u_size > MAX_BLOCK_BYTES {
            return Err("CRAM rANS Nx16 O1: compressed table size exceeds limit".into());
        }
        let c_slice = slice_checked(buf, &mut pos, c_size, "CRAM rANS Nx16 O1: truncated compressed table")?;
        let raw_tab = decode_rans16_o0_raw(c_slice, u_size, 4)?;
        let mut tpos = 0usize;
        parse_rans16_o1_tables(&raw_tab, &mut tpos, shift)?
    } else {
        parse_rans16_o1_tables(buf, &mut pos, shift)?
    };

    let mut r = vec![0u32; n_lanes];
    for st in &mut r {
        *st = read_u32_le(buf, &mut pos)?;
    }
    let q = out_sz / n_lanes;
    let rem = out_sz % n_lanes;
    let mut idx: Vec<usize> = (0..n_lanes).map(|j| j * q).collect();
    let mut last = vec![0u8; n_lanes];
    let mut out = vec![0u8; out_sz];
    for _ in 0..q {
        for lane in 0..n_lanes {
            let tab = tables[last[lane] as usize].as_deref().ok_or("CRAM rANS Nx16 O1: missing context table")?;
            let c = rans16_step(&mut r[lane], tab, buf, &mut pos)?;
            out[idx[lane]] = c;
            idx[lane] += 1;
            last[lane] = c;
        }
    }
    let tail_lane = n_lanes - 1;
    for _ in 0..rem {
        let tab = tables[last[tail_lane] as usize].as_deref().ok_or("CRAM rANS Nx16 O1: missing context table")?;
        let c = rans16_step(&mut r[tail_lane], tab, buf, &mut pos)?;
        out[idx[tail_lane]] = c;
        idx[tail_lane] += 1;
        last[tail_lane] = c;
    }
    Ok(out)
}

/// Decompress a CRAM v3.1 Method 5 (**rANS Nx16**) block payload (`N=4` or `N=32`, order-0/order-1,
/// `STRIPE`, `PACK`, `RLE`, `CAT`, `NOSZ`). Pass `expected_size` when `RANS_ORDER_NOSZ` may be set.
pub fn rans_nx16_decompress(data: &[u8], expected_size: Option<usize>) -> Result<(Vec<u8>, u8), String> {
    rans_nx16_decompress_inner(data, expected_size, 0)
}

pub(super) fn rans_nx16_decompress_inner(data: &[u8], expected_size: Option<usize>, depth: u8) -> Result<(Vec<u8>, u8), String> {
    if depth > 8 {
        return Err("CRAM rANS Nx16: stripe nesting depth exceeded".into());
    }
    let mut pos = 0usize;
    let order = read_u8(data, &mut pos)?;
    let out_sz = if order & RANS_ORDER_NOSZ != 0 {
        expected_size.ok_or("CRAM rANS Nx16: NOSZ set without caller size")?
    } else {
        read_var_u32(data, &mut pos)? as usize
    };
    if out_sz > MAX_BLOCK_BYTES {
        return Err(format!("CRAM rANS Nx16: uncompressed size {out_sz} exceeds limit"));
    }
    if out_sz == 0 {
        return Ok((Vec::new(), order));
    }

    if order & RANS_ORDER_STRIPE != 0 {
        let n_stripes = read_u8(data, &mut pos)? as usize;
        if n_stripes == 0 {
            return Err("CRAM rANS Nx16 STRIPE: zero stripes".into());
        }
        let mut clens = Vec::with_capacity(n_stripes);
        for _ in 0..n_stripes {
            clens.push(read_var_u32(data, &mut pos)? as usize);
        }
        let mut out = vec![0u8; out_sz];
        for (j, clen) in clens.into_iter().enumerate() {
            let ulen = out_sz / n_stripes + usize::from(j < out_sz % n_stripes);
            let sub = slice_checked(data, &mut pos, clen, "CRAM rANS Nx16 STRIPE: truncated sub-stream")?;
            let (dec, _) = rans_nx16_decompress_inner(sub, Some(ulen), depth + 1)?;
            if dec.len() != ulen {
                return Err(format!("CRAM rANS Nx16 STRIPE: stripe {j} decoded to {} B, expected {ulen} B", dec.len()));
            }
            for (i, &b) in dec.iter().enumerate() {
                out[i * n_stripes + j] = b;
            }
        }
        return Ok((out, order));
    }

    let mut stage_sz = out_sz;
    let pack_meta = if order & RANS_ORDER_PACK != 0 {
        let nsym = read_u8(data, &mut pos)? as usize;
        if nsym == 0 || nsym > 16 {
            return Err(format!("CRAM rANS Nx16 PACK: invalid symbol count {nsym}"));
        }
        let pmap = slice_checked(data, &mut pos, nsym, "CRAM rANS Nx16 PACK: truncated alphabet")?.to_vec();
        let packed_sz = read_var_u32(data, &mut pos)? as usize;
        if packed_sz > MAX_BLOCK_BYTES {
            return Err("CRAM rANS Nx16 PACK: packed size exceeds limit".into());
        }
        stage_sz = packed_sz;
        Some((pmap, packed_sz))
    } else {
        None
    };

    let post_rle_sz = stage_sz;
    let rle_meta = if order & RANS_ORDER_RLE != 0 {
        let meta_flag = read_var_u32(data, &mut pos)? as usize;
        let meta = if meta_flag & 1 != 0 {
            let mlen = meta_flag >> 1;
            slice_checked(data, &mut pos, mlen, "CRAM rANS Nx16 RLE: truncated raw meta")?.to_vec()
        } else {
            let u_len = meta_flag >> 1;
            let c_len = read_var_u32(data, &mut pos)? as usize;
            if u_len > MAX_BLOCK_BYTES {
                return Err("CRAM rANS Nx16 RLE: meta size exceeds limit".into());
            }
            let c = slice_checked(data, &mut pos, c_len, "CRAM rANS Nx16 RLE: truncated compressed meta")?;
            decode_rans16_o0_raw(c, u_len, 4)?
        };
        let lit_sz = read_var_u32(data, &mut pos)? as usize;
        if lit_sz > MAX_BLOCK_BYTES {
            return Err("CRAM rANS Nx16 RLE: literal size exceeds limit".into());
        }
        stage_sz = lit_sz;
        Some(meta)
    } else {
        None
    };

    let rest = data.get(pos..).ok_or("CRAM rANS Nx16: truncated payload")?;
    let n_lanes = if order & RANS_ORDER_X32 != 0 { 32 } else { 4 };
    let mut buf = if order & RANS_ORDER_CAT != 0 {
        rest.get(..stage_sz).ok_or("CRAM rANS Nx16 CAT: truncated raw payload")?.to_vec()
    } else if order & RANS_ORDER_1 != 0 {
        decode_rans16_o1_raw(rest, stage_sz, n_lanes)?
    } else {
        decode_rans16_o0_raw(rest, stage_sz, n_lanes)?
    };

    if let Some(meta) = rle_meta {
        buf = unrle_bytes(&buf, &meta, post_rle_sz)?;
    }
    if let Some((pmap, _)) = pack_meta {
        buf = unpack_bytes(&buf, &pmap, out_sz)?;
    }
    Ok((buf, order))
}

// ---------------------------------------------------------------- CRAM v3.1 Method 6: Adaptive Arithmetic Coder

/// Subbotin 32-bit carryless range decoder (`htscodecs/clr.h`).
pub(super) struct RangeDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    low: u32,
    range: u32,
    code: u32,
}

impl<'a> RangeDecoder<'a> {
    fn new(data: &'a [u8]) -> Self {
        let mut dec = Self { data, pos: 0, low: 0, range: u32::MAX, code: 0 };
        for _ in 0..4 {
            dec.code = (dec.code << 8) | dec.next_byte() as u32;
        }
        dec
    }

    #[inline]
    fn next_byte(&mut self) -> u8 {
        if let Some(&b) = self.data.get(self.pos) {
            self.pos += 1;
            b
        } else {
            0
        }
    }

    #[inline]
    fn get_freq(&mut self, tot_freq: u32) -> Result<u32, String> {
        if tot_freq == 0 || tot_freq > RC_BOT {
            return Err(format!("CRAM arith: invalid total frequency {tot_freq}"));
        }
        self.range /= tot_freq;
        if self.range == 0 {
            return Err("CRAM arith: range underflow".into());
        }
        let v = self.code.wrapping_sub(self.low) / self.range;
        if v >= tot_freq {
            return Err("CRAM arith: range symbol out of bounds".into());
        }
        Ok(v)
    }

    #[inline]
    fn decode(&mut self, cum_freq: u32, freq: u32) {
        self.low = self.low.wrapping_add(cum_freq.wrapping_mul(self.range));
        self.range = self.range.wrapping_mul(freq);
        loop {
            let same_top = (self.low ^ self.low.wrapping_add(self.range)) < RC_TOP;
            if !same_top {
                if self.range < RC_BOT {
                    self.range = self.low.wrapping_neg() & (RC_BOT - 1);
                } else {
                    break;
                }
            }
            self.code = (self.code << 8) | self.next_byte() as u32;
            self.range <<= 8;
            self.low <<= 8;
        }
    }
}

/// Adaptive move-to-front symbol frequency model (`htscodecs/simple_model.h`).
#[derive(Clone)]
pub(super) struct SimpleModel {
    stats: Vec<(u16, u16)>, // (freq, sym)
    tot_freq: u32,
    max_freq: u32,
    step: u16,
}

impl SimpleModel {
    fn new(nsym: usize, max_freq: u32, step: u16) -> Self {
        let stats: Vec<(u16, u16)> = (0..nsym).map(|s| (1u16, s as u16)).collect();
        Self { stats, tot_freq: nsym as u32, max_freq, step }
    }

    fn decode(&mut self, rc: &mut RangeDecoder) -> Result<u16, String> {
        let target = rc.get_freq(self.tot_freq)?;
        let mut cum = 0u32;
        let mut idx = 0usize;
        while idx < self.stats.len() {
            let f = self.stats[idx].0 as u32;
            if cum + f > target {
                break;
            }
            cum += f;
            idx += 1;
        }
        if idx >= self.stats.len() {
            return Err("CRAM arith: model symbol lookup failed".into());
        }
        let (freq, sym) = self.stats[idx];
        rc.decode(cum, freq as u32);

        self.stats[idx].0 = self.stats[idx].0.saturating_add(self.step);
        self.tot_freq += self.step as u32;
        while idx > 0 && self.stats[idx].0 > self.stats[idx - 1].0 {
            self.stats.swap(idx, idx - 1);
            idx -= 1;
        }
        if self.tot_freq > self.max_freq {
            let mut tot = 0u32;
            for entry in &mut self.stats {
                entry.0 = (entry.0 >> 1).max(1);
                tot += entry.0 as u32;
            }
            self.tot_freq = tot;
        }
        Ok(sym)
    }
}

pub(super) fn decode_arith_o0_raw(buf: &[u8], out_sz: usize) -> Result<Vec<u8>, String> {
    if out_sz == 0 {
        return Ok(Vec::new());
    }
    let mut pos = 0usize;
    let ms = read_u8(buf, &mut pos)?;
    let nsym = if ms == 0 { 256usize } else { ms as usize };
    let mut rc = RangeDecoder::new(&buf[pos..]);
    let mut model = SimpleModel::new(nsym, 0x3fff, 16);
    let mut out = Vec::with_capacity(out_sz);
    for _ in 0..out_sz {
        out.push(model.decode(&mut rc)? as u8);
    }
    Ok(out)
}

pub(super) fn decode_arith_o1_raw(buf: &[u8], out_sz: usize) -> Result<Vec<u8>, String> {
    if out_sz == 0 {
        return Ok(Vec::new());
    }
    let mut pos = 0usize;
    let ms = read_u8(buf, &mut pos)?;
    let nsym = if ms == 0 { 256usize } else { ms as usize };
    let mut rc = RangeDecoder::new(&buf[pos..]);
    let mut models: Vec<Option<Box<SimpleModel>>> = (0..nsym).map(|_| None).collect();
    let mut last = 0usize;
    let mut out = Vec::with_capacity(out_sz);
    for _ in 0..out_sz {
        let m = models[last].get_or_insert_with(|| Box::new(SimpleModel::new(nsym, 0x3fff, 16)));
        let sym = m.decode(&mut rc)? as usize;
        out.push(sym as u8);
        last = sym;
    }
    Ok(out)
}

/// Decompress a CRAM v3.1 Method 6 (**Adaptive Arithmetic Coder**) block payload (`O0`, `O1`,
/// `EXT`, `STRIPE`, `PACK`, `RLE`, `CAT`, `NOSZ`).
pub fn arith_decompress(data: &[u8], expected_size: Option<usize>) -> Result<(Vec<u8>, u8), String> {
    arith_decompress_inner(data, expected_size, 0)
}

pub(super) fn arith_decompress_inner(data: &[u8], expected_size: Option<usize>, depth: u8) -> Result<(Vec<u8>, u8), String> {
    if depth > 8 {
        return Err("CRAM arith: stripe nesting depth exceeded".into());
    }
    let mut pos = 0usize;
    let order = read_u8(data, &mut pos)?;
    let out_sz = if order & ARITH_NOSZ != 0 {
        expected_size.ok_or("CRAM arith: NOSZ set without caller size")?
    } else {
        read_var_u32(data, &mut pos)? as usize
    };
    if out_sz > MAX_BLOCK_BYTES {
        return Err(format!("CRAM arith: uncompressed size {out_sz} exceeds limit"));
    }
    if out_sz == 0 {
        return Ok((Vec::new(), order));
    }

    if order & ARITH_STRIPE != 0 {
        let n_stripes = read_u8(data, &mut pos)? as usize;
        if n_stripes == 0 {
            return Err("CRAM arith STRIPE: zero stripes".into());
        }
        let mut clens = Vec::with_capacity(n_stripes);
        for _ in 0..n_stripes {
            clens.push(read_var_u32(data, &mut pos)? as usize);
        }
        let mut out = vec![0u8; out_sz];
        for (j, clen) in clens.into_iter().enumerate() {
            let ulen = out_sz / n_stripes + usize::from(j < out_sz % n_stripes);
            let sub = slice_checked(data, &mut pos, clen, "CRAM arith STRIPE: truncated sub-stream")?;
            let (dec, _) = arith_decompress_inner(sub, Some(ulen), depth + 1)?;
            if dec.len() != ulen {
                return Err(format!("CRAM arith STRIPE: stripe {j} decoded to {} B, expected {ulen} B", dec.len()));
            }
            for (i, &b) in dec.iter().enumerate() {
                out[i * n_stripes + j] = b;
            }
        }
        return Ok((out, order));
    }

    let mut stage_sz = out_sz;
    let pack_meta = if order & ARITH_PACK != 0 {
        let nsym = read_u8(data, &mut pos)? as usize;
        if nsym == 0 || nsym > 16 {
            return Err(format!("CRAM arith PACK: invalid symbol count {nsym}"));
        }
        let pmap = slice_checked(data, &mut pos, nsym, "CRAM arith PACK: truncated alphabet")?.to_vec();
        let packed_sz = read_var_u32(data, &mut pos)? as usize;
        if packed_sz > MAX_BLOCK_BYTES {
            return Err("CRAM arith PACK: packed size exceeds limit".into());
        }
        stage_sz = packed_sz;
        Some((pmap, packed_sz))
    } else {
        None
    };

    let post_rle_sz = stage_sz;
    let rle_meta = if order & ARITH_RLE != 0 {
        let meta_flag = read_var_u32(data, &mut pos)? as usize;
        let meta = if meta_flag & 1 != 0 {
            let mlen = meta_flag >> 1;
            slice_checked(data, &mut pos, mlen, "CRAM arith RLE: truncated raw meta")?.to_vec()
        } else {
            let u_len = meta_flag >> 1;
            let c_len = read_var_u32(data, &mut pos)? as usize;
            if u_len > MAX_BLOCK_BYTES {
                return Err("CRAM arith RLE: meta size exceeds limit".into());
            }
            let c = slice_checked(data, &mut pos, c_len, "CRAM arith RLE: truncated compressed meta")?;
            decode_arith_o0_raw(c, u_len)?
        };
        let lit_sz = read_var_u32(data, &mut pos)? as usize;
        if lit_sz > MAX_BLOCK_BYTES {
            return Err("CRAM arith RLE: literal size exceeds limit".into());
        }
        stage_sz = lit_sz;
        Some(meta)
    } else {
        None
    };

    let rest = data.get(pos..).ok_or("CRAM arith: truncated payload")?;
    let mut buf = if order & ARITH_CAT != 0 {
        rest.get(..stage_sz).ok_or("CRAM arith CAT: truncated raw payload")?.to_vec()
    } else if order & ARITH_EXT != 0 {
        if rest.starts_with(b"BZh") {
            crate::codec::bzip2::decompress(rest, stage_sz.saturating_add(1)).map_err(|e| format!("CRAM arith EXT bzip2: {e}"))?
        } else if rest.starts_with(&[0x1f, 0x8b]) {
            gunzip(rest).map_err(|e| format!("CRAM arith EXT gzip: {e}"))?
        } else if crate::codec::xz::sniff_xz(rest) {
            crate::codec::xz::decompress_xz(rest, stage_sz.saturating_add(1)).map_err(|e| format!("CRAM arith EXT xz: {e}"))?
        } else if rest.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
            crate::codec::zstd::decompress(rest, stage_sz.saturating_add(1)).map_err(|e| format!("CRAM arith EXT zstd: {e}"))?
        } else if let Ok(z) = zlib_decompress(rest, stage_sz) {
            if z.len() == stage_sz {
                z
            } else {
                rans_nx16_decompress(rest, Some(stage_sz))?.0
            }
        } else {
            rans_nx16_decompress(rest, Some(stage_sz))?.0
        }
    } else if order & ARITH_O1 != 0 {
        decode_arith_o1_raw(rest, stage_sz)?
    } else {
        decode_arith_o0_raw(rest, stage_sz)?
    };

    if let Some(meta) = rle_meta {
        buf = unrle_bytes(&buf, &meta, post_rle_sz)?;
    }
    if let Some((pmap, _)) = pack_meta {
        buf = unpack_bytes(&buf, &pmap, out_sz)?;
    }
    Ok((buf, order))
}

// ---------------------------------------------------------------- CRAM v3.1 Method 7: FQZcomp

pub(super) struct FqzParam {
    context: u16,
    nsym: usize,
    qbits: u8,
    qshift: u8,
    qloc: u8,
    sloc: u8,
    ploc: u8,
    dloc: u8,
    fixed_len: usize,
    do_dedup: bool,
    do_len: bool,
    do_sel: bool,
    do_pos: bool,
    do_delta: bool,
    qmap: Vec<u8>,
    qtab: Vec<u8>,
    ptab: Vec<u8>,
    dtab: Vec<u8>,
}

/// RLE table reader used by FQZcomp (`htscodecs/fqzcomp_qual.c` `read_array`): two consecutive
/// identical bytes are followed by a 1-byte count of additional copies.
pub(super) fn fqz_read_array(data: &[u8], pos: &mut usize, len: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(len);
    let mut last: i16 = -1;
    while out.len() < len {
        let c = read_u8(data, pos)?;
        out.push(c);
        if c as i16 == last {
            let run = read_u8(data, pos)? as usize;
            if out.len() + run > len {
                return Err("CRAM FQZcomp: RLE table overflow".into());
            }
            out.resize(out.len() + run, c);
            last = -1;
        } else {
            last = c as i16;
        }
    }
    Ok(out)
}

/// Decompress a CRAM v3.1 Method 7 (**FQZcomp**) quality score block payload.
/// Uses canonical GA4GH CRAM v3.1 / `htscodecs` encoding (RLE 256-entry `stab` and countdown
/// `ptab[min(1023, rlen - i)]`).
pub fn fqzcomp_decompress(data: &[u8]) -> Result<Vec<u8>, String> {
    match fqzcomp_decompress_inner(data, true, true) {
        Ok(out) => Ok(out),
        Err(primary_err) => {
            // Compatibility fallback for legacy raw-selector-table test vectors when GFLAG_HAVE_SFLAG is set.
            if let Ok(out) = fqzcomp_decompress_inner(data, false, false) {
                Ok(out)
            } else {
                Err(primary_err)
            }
        }
    }
}

pub(super) fn fqzcomp_decompress_inner(data: &[u8], rle_stab: bool, countdown_ptab: bool) -> Result<Vec<u8>, String> {
    let mut pos = 0usize;
    let vers = read_u8(data, &mut pos)?;
    if vers != 5 {
        return Err(format!("CRAM FQZcomp: unsupported version {vers} (expected 5)"));
    }
    let out_sz = read_var_u32(data, &mut pos)? as usize;
    if out_sz > MAX_BLOCK_BYTES {
        return Err(format!("CRAM FQZcomp: uncompressed size {out_sz} exceeds limit"));
    }
    if out_sz == 0 {
        return Ok(Vec::new());
    }

    let gflags = read_u8(data, &mut pos)?;
    let nparam = if gflags & FQZ_GFLAG_MULTI_PARAM != 0 { read_u8(data, &mut pos)? as usize } else { 1 };
    if nparam == 0 {
        return Err("CRAM FQZcomp: zero parameter blocks".into());
    }
    let (stab, n_sel_syms): (Vec<u8>, usize) = if gflags & FQZ_GFLAG_HAVE_SFLAG != 0 {
        let max_sel = read_u8(data, &mut pos)? as usize;
        if rle_stab {
            // GA4GH CRAM v3.1 / htscodecs fqzcomp_qual.c: 256-entry RLE selector table.
            let s = fqz_read_array(data, &mut pos, 256)?;
            let n_sel = (max_sel + 1).min(256);
            if s[..n_sel].iter().any(|&p| (p as usize) >= nparam) {
                return Err("CRAM FQZcomp: selector table entry exceeds parameter count".into());
            }
            (s, n_sel)
        } else {
            if max_sel == 0 {
                return Err("CRAM FQZcomp: empty selector table".into());
            }
            let s = slice_checked(data, &mut pos, max_sel, "CRAM FQZcomp: truncated selector table")?.to_vec();
            (s, max_sel)
        }
    } else {
        ((0..nparam as u8).collect(), nparam)
    };

    let mut params = Vec::with_capacity(nparam);
    let mut any_sel = nparam > 1 || (gflags & FQZ_GFLAG_HAVE_SFLAG != 0);
    for _ in 0..nparam {
        let context = read_u16_le(data, &mut pos)?;
        let pflags = read_u8(data, &mut pos)?;
        let max_sym = read_u8(data, &mut pos)?;
        let nsym = (max_sym as usize) + 1;
        let b_qb = read_u8(data, &mut pos)?;
        let qbits = b_qb & 0x0f;
        let qshift = b_qb >> 4;
        let b_qs = read_u8(data, &mut pos)?;
        let qloc = b_qs & 0x0f;
        let sloc = b_qs >> 4;
        let b_pd = read_u8(data, &mut pos)?;
        let ploc = b_pd & 0x0f;
        let dloc = b_pd >> 4;
        let do_dedup = pflags & FQZ_PFLAG_DO_DEDUP != 0;
        let do_len = pflags & FQZ_PFLAG_DO_LEN != 0;
        let do_sel = pflags & FQZ_PFLAG_DO_SEL != 0;
        if do_sel {
            any_sel = true;
        }
        let fixed_len = if !do_len { read_var_u32(data, &mut pos)? as usize } else { 0 };
        let qmap = if pflags & FQZ_PFLAG_HAVE_QMAP != 0 {
            slice_checked(data, &mut pos, nsym, "CRAM FQZcomp: truncated qmap")?.to_vec()
        } else {
            (0..nsym).map(|i| i as u8).collect()
        };
        let qtab = if pflags & FQZ_PFLAG_HAVE_QTAB != 0 {
            fqz_read_array(data, &mut pos, 256)?
        } else {
            (0u8..=255).collect()
        };
        let do_pos = (pflags & (FQZ_PFLAG_HAVE_PTAB | FQZ_PFLAG_DO_POS)) != 0;
        let ptab = if pflags & FQZ_PFLAG_HAVE_PTAB != 0 {
            fqz_read_array(data, &mut pos, 1024)?
        } else if do_pos {
            (0..1024).map(|i| (i & 0xff) as u8).collect()
        } else {
            vec![0u8; 1024]
        };
        let do_delta = (pflags & FQZ_PFLAG_HAVE_DTAB) != 0 || dloc != 0;
        let dtab = if pflags & FQZ_PFLAG_HAVE_DTAB != 0 {
            fqz_read_array(data, &mut pos, 256)?
        } else if do_delta {
            (0u8..=255).collect()
        } else {
            vec![0u8; 256]
        };
        params.push(FqzParam { context, nsym, qbits, qshift, qloc, sloc, ploc, dloc, fixed_len, do_dedup, do_len, do_sel, do_pos, do_delta, qmap, qtab, ptab, dtab });
    }

    let mut rc = RangeDecoder::new(data.get(pos..).ok_or("CRAM FQZcomp: truncated arithmetic stream")?);
    let mut model_sel = SimpleModel::new(n_sel_syms.max(1), 0x3fff, 8);
    let mut model_len = [
        SimpleModel::new(256, 0x3fff, 8),
        SimpleModel::new(256, 0x3fff, 8),
        SimpleModel::new(256, 0x3fff, 8),
        SimpleModel::new(256, 0x3fff, 8),
    ];
    let mut model_rev = SimpleModel::new(2, 0x3fff, 8);
    let mut model_dup = SimpleModel::new(2, 0x3fff, 8);
    let mut model_qual: Vec<Option<Box<SimpleModel>>> = (0..65536).map(|_| None).collect();

    let mut out = Vec::with_capacity(out_sz.min(65_536));
    let mut prev_read: Vec<u8> = Vec::new();
    let mut read_guard = 0usize;

    while out.len() < out_sz {
        read_guard += 1;
        if read_guard > out_sz + 1 {
            return Err("CRAM FQZcomp: zero-length read loop".into());
        }
        let sel = if any_sel { model_sel.decode(&mut rc)? as usize } else { 0 };
        let pidx = *stab.get(sel).ok_or("CRAM FQZcomp: selector out of bounds")? as usize;
        let p = params.get(pidx).ok_or("CRAM FQZcomp: parameter index out of bounds")?;

        let rlen = if p.do_len {
            let b0 = model_len[0].decode(&mut rc)? as u32;
            let b1 = model_len[1].decode(&mut rc)? as u32;
            let b2 = model_len[2].decode(&mut rc)? as u32;
            let b3 = model_len[3].decode(&mut rc)? as u32;
            (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)) as usize
        } else {
            p.fixed_len
        };
        if out.len().saturating_add(rlen) > out_sz {
            return Err(format!("CRAM FQZcomp: read length {rlen} exceeds remaining output ({} B)", out_sz - out.len()));
        }

        let is_rev = if gflags & FQZ_GFLAG_DO_REV != 0 { model_rev.decode(&mut rc)? != 0 } else { false };
        let is_dup = if p.do_dedup { model_dup.decode(&mut rc)? != 0 } else { false };

        let mut cur = if is_dup {
            if prev_read.len() != rlen {
                return Err("CRAM FQZcomp: DEDUP read length mismatch or no previous read".into());
            }
            prev_read.clone()
        } else {
            let mut qctx = 0u32;
            let mut delta = 0u32;
            let mut prev_q = 0u8;
            let qmask = (1u32 << (p.qbits as u32)) - 1;
            let mut decoded = Vec::with_capacity(rlen.min(65_536));
            for i in 0..rlen {
                let mut ctx = p.context as u32;
                ctx = ctx.wrapping_add((qctx & qmask).wrapping_shl(p.qloc as u32));
                if p.do_sel || any_sel {
                    ctx = ctx.wrapping_add((sel as u32).wrapping_shl(p.sloc as u32));
                }
                if p.do_pos {
                    // Canonical htscodecs counts position down from rlen..=1 (`x = len; ...; x--`).
                    let p_idx = if countdown_ptab { (rlen - i).min(1023) } else { i.min(1023) };
                    ctx = ctx.wrapping_add((p.ptab[p_idx] as u32).wrapping_shl(p.ploc as u32));
                }
                if p.do_delta {
                    ctx = ctx.wrapping_add((p.dtab[delta.min(255) as usize] as u32).wrapping_shl(p.dloc as u32));
                }
                let ctx16 = (ctx & 0xffff) as usize;
                let m = model_qual[ctx16].get_or_insert_with(|| Box::new(SimpleModel::new(p.nsym, 0x3fff, 8)));
                let q = m.decode(&mut rc)? as u8;
                decoded.push(*p.qmap.get(q as usize).ok_or("CRAM FQZcomp: quality symbol outside qmap")?);
                if i > 0 && q != prev_q {
                    delta = (delta + 1).min(255);
                }
                prev_q = q;
                qctx = (qctx.wrapping_shl(p.qshift as u32)).wrapping_add(p.qtab[q as usize] as u32);
            }
            prev_read = decoded.clone();
            decoded
        };
        if is_rev {
            cur.reverse();
        }
        out.extend_from_slice(&cur);
    }

    Ok(out)
}

// ---------------------------------------------------------------- CRAM v3.1 Method 8: Name Tokeniser (tok3)

#[derive(Clone)]
pub(super) enum TokVal {
    Text(Vec<u8>),
    Num(u32, u8), // (value, zero-pad width; 0 = unpadded)
    Empty,
}

impl TokVal {
    fn write_to(&self, dst: &mut Vec<u8>) {
        match self {
            TokVal::Text(b) => dst.extend_from_slice(b),
            TokVal::Num(v, w) => {
                if *w > 0 {
                    let s = format!("{:0width$}", v, width = *w as usize);
                    dst.extend_from_slice(s.as_bytes());
                } else {
                    dst.extend_from_slice(v.to_string().as_bytes());
                }
            }
            TokVal::Empty => {}
        }
    }
}

pub(super) struct TokStreams {
    bufs: Vec<(Vec<u8>, usize)>,
    map: HashMap<(u8, u8), usize>,
}

impl TokStreams {
    fn new() -> Self {
        Self { bufs: Vec::new(), map: HashMap::new() }
    }

    fn get_mut(&mut self, col: u8, ty: u8) -> Result<(&[u8], &mut usize), String> {
        let &idx = self.map.get(&(col, ty)).ok_or_else(|| format!("CRAM tok3: missing stream col={col} type={ty}"))?;
        let (buf, pos) = &mut self.bufs[idx];
        Ok((buf.as_slice(), pos))
    }

    fn read_u8(&mut self, col: u8, ty: u8) -> Result<u8, String> {
        let (buf, pos) = self.get_mut(col, ty)?;
        read_u8(buf, pos)
    }

    fn read_u32_le(&mut self, col: u8, ty: u8) -> Result<u32, String> {
        let (buf, pos) = self.get_mut(col, ty)?;
        read_u32_le(buf, pos)
    }

    fn read_var_u32(&mut self, col: u8, ty: u8) -> Result<u32, String> {
        let (buf, pos) = self.get_mut(col, ty)?;
        read_var_u32(buf, pos)
    }

    fn read_cstr(&mut self, col: u8, ty: u8) -> Result<Vec<u8>, String> {
        let (buf, pos) = self.get_mut(col, ty)?;
        let rest = buf.get(*pos..).ok_or("CRAM tok3: truncated string stream")?;
        let nul = rest.iter().position(|&b| b == 0).ok_or("CRAM tok3: missing NUL terminator in string stream")?;
        let s = rest[..nul].to_vec();
        *pos += nul + 1;
        Ok(s)
    }
}

/// Decompress a CRAM v3.1 Method 8 (**tok3 Name Tokeniser**) block payload over rANS Nx16 or
/// adaptive arithmetic token sub-streams (supporting multi-block concatenated token streams).
pub fn tok3_decompress(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut pos = 0usize;
    let out_sz = read_u32_le(data, &mut pos)? as usize;
    let nreads = read_u32_le(data, &mut pos)? as usize;
    let use_arith = read_u8(data, &mut pos)?;
    if out_sz > MAX_BLOCK_BYTES {
        return Err(format!("CRAM tok3: uncompressed size {out_sz} exceeds limit"));
    }
    if nreads > MAX_RECORDS || nreads > out_sz.saturating_add(1) {
        return Err(format!("CRAM tok3: read count {nreads} exceeds limit"));
    }
    if nreads == 0 || out_sz == 0 {
        return Ok(Vec::new());
    }

    let mut streams = TokStreams::new();
    let mut total_stream_bytes = 0usize;
    while pos < data.len() {
        let t_raw = read_u8(data, &mut pos)?;
        let t_type = t_raw & 0x7f;
        let t_col = read_u8(data, &mut pos)?;
        if t_raw & 0x80 != 0 {
            let src_type = read_u8(data, &mut pos)?;
            let src_col = read_u8(data, &mut pos)?;
            let &src_idx = streams.map.get(&(src_col, src_type)).ok_or("CRAM tok3: duplicate stream refers to missing source")?;
            streams.map.insert((t_col, t_type), src_idx);
        } else {
            let clen = read_var_u32(data, &mut pos)? as usize;
            let sub = slice_checked(data, &mut pos, clen, "CRAM tok3: truncated sub-stream")?;
            let decoded = if use_arith != 0 {
                arith_decompress(sub, None)?.0
            } else {
                rans_nx16_decompress(sub, None)?.0
            };
            total_stream_bytes = total_stream_bytes.saturating_add(decoded.len());
            if total_stream_bytes > MAX_BLOCK_BYTES.saturating_mul(2) {
                return Err("CRAM tok3: total decoded sub-stream bytes exceed limit".into());
            }
            // Multi-block tok3: subsequent chunks for the same (col, type) append to the stream.
            if let Some(&existing_idx) = streams.map.get(&(t_col, t_type)) {
                streams.bufs[existing_idx].0.extend_from_slice(&decoded);
            } else {
                let idx = streams.bufs.len();
                streams.bufs.push((decoded, 0));
                streams.map.insert((t_col, t_type), idx);
            }
        }
    }

    let mut out = Vec::with_capacity(out_sz.min(65_536));
    let mut prev_names: Vec<Vec<u8>> = Vec::with_capacity(nreads.min(65_536));
    let mut prev_tokens: Vec<Vec<TokVal>> = Vec::with_capacity(nreads.min(65_536));

    for i in 0..nreads {
        let mut base = i.saturating_sub(1);
        let mut col = 0u8;
        let mut name = Vec::new();
        let mut toks: Vec<TokVal> = Vec::new();

        loop {
            let tt = streams.read_u8(col, TOK_TYPE)?;
            match tt {
                TOK_END => break,
                TOK_NOP => {
                    toks.push(TokVal::Empty);
                }
                TOK_DUP => {
                    let dist = streams.read_var_u32(col, TOK_DUP)? as usize;
                    if dist == 0 || dist > i {
                        return Err(format!("CRAM tok3: invalid DUP distance {dist} at read {i}"));
                    }
                    let src = i - dist;
                    name = prev_names[src].clone();
                    toks = prev_tokens[src].clone();
                    break;
                }
                TOK_DIFF => {
                    let dist = streams.read_var_u32(col, TOK_DIFF)? as usize;
                    if dist == 0 || dist > i {
                        return Err(format!("CRAM tok3: invalid DIFF distance {dist} at read {i}"));
                    }
                    base = i - dist;
                    toks.push(TokVal::Empty);
                }
                TOK_STRING => {
                    let s = streams.read_cstr(col, TOK_STRING)?;
                    name.extend_from_slice(&s);
                    toks.push(TokVal::Text(s));
                }
                TOK_ALPHA => {
                    let s = streams.read_cstr(col, TOK_ALPHA)?;
                    name.extend_from_slice(&s);
                    toks.push(TokVal::Text(s));
                }
                TOK_CHAR => {
                    let c = streams.read_u8(col, TOK_CHAR)?;
                    name.push(c);
                    toks.push(TokVal::Text(vec![c]));
                }
                TOK_DIGITS => {
                    let v = streams.read_u32_le(col, TOK_DIGITS)?;
                    let tv = TokVal::Num(v, 0);
                    tv.write_to(&mut name);
                    toks.push(tv);
                }
                TOK_DIGITS0 => {
                    let v = streams.read_u32_le(col, TOK_DIGITS0)?;
                    let w = streams.read_u8(col, TOK_DZLEN)?;
                    let tv = TokVal::Num(v, w);
                    tv.write_to(&mut name);
                    toks.push(tv);
                }
                TOK_DDELTA => {
                    let d = streams.read_u8(col, TOK_DDELTA)? as u32;
                    let pv = match prev_tokens.get(base).and_then(|t| t.get(col as usize)) {
                        Some(TokVal::Num(v, _)) => *v,
                        _ => return Err(format!("CRAM tok3: DDELTA without numeric base at read {i} col {col}")),
                    };
                    let tv = TokVal::Num(pv.wrapping_add(d), 0);
                    tv.write_to(&mut name);
                    toks.push(tv);
                }
                TOK_DDELTA0 => {
                    let d = streams.read_u8(col, TOK_DDELTA0)? as u32;
                    let (pv, pw) = match prev_tokens.get(base).and_then(|t| t.get(col as usize)) {
                        Some(TokVal::Num(v, w)) => (*v, *w),
                        _ => return Err(format!("CRAM tok3: DDELTA0 without numeric base at read {i} col {col}")),
                    };
                    let tv = TokVal::Num(pv.wrapping_add(d), pw);
                    tv.write_to(&mut name);
                    toks.push(tv);
                }
                TOK_MATCH => {
                    let tv = prev_tokens
                        .get(base)
                        .and_then(|t| t.get(col as usize))
                        .ok_or_else(|| format!("CRAM tok3: MATCH missing base token at read {i} col {col}"))?
                        .clone();
                    tv.write_to(&mut name);
                    toks.push(tv);
                }
                other => return Err(format!("CRAM tok3: unknown token type {other}")),
            }
            col = col.checked_add(1).ok_or("CRAM tok3: column count overflow (>255)")?;
        }

        if out.len().saturating_add(name.len()) > out_sz {
            return Err("CRAM tok3: decoded output exceeds expected size".into());
        }
        out.extend_from_slice(&name);
        if out.len() < out_sz {
            out.push(0);
        }
        prev_names.push(name);
        prev_tokens.push(toks);
    }

    if out.len() != out_sz {
        return Err(format!("CRAM tok3: decoded {} B, expected {out_sz} B", out.len()));
    }
    Ok(out)
}

