//! LZMA decompression: `.xz` containers (LZMA2 chunks, as `.tar.xz` and joblib `compress='xz'`
//! write) and legacy `.lzma` "LZMA alone" files (joblib `compress='lzma'`).
//!
//! Untrusted input: every read is bounds-checked, distances are checked against the bytes decoded
//! so far, and the output is capped by the caller's `limit`.

use crate::{bail, Error, Result};

struct Range<'a> {
    data: &'a [u8],
    pos: usize,
    range: u32,
    code: u32,
}

impl<'a> Range<'a> {
    fn new(data: &'a [u8]) -> Result<Range<'a>> {
        if data.len() < 5 || data[0] != 0 {
            bail!("Corrupt LZMA data (bad range coder start)");
        }
        let code = u32::from_be_bytes([data[1], data[2], data[3], data[4]]);
        Ok(Range { data, pos: 5, range: 0xffff_ffff, code })
    }

    fn normalize(&mut self) -> Result<()> {
        if self.range < 1 << 24 {
            let b = *self.data.get(self.pos).ok_or_else(|| Error::new("LZMA data ends early"))?;
            self.pos += 1;
            self.range <<= 8;
            self.code = (self.code << 8) | b as u32;
        }
        Ok(())
    }

    fn bit(&mut self, p: &mut u16) -> Result<u32> {
        self.normalize()?;
        let bound = (self.range >> 11) * *p as u32;
        if self.code < bound {
            self.range = bound;
            *p += (2048 - *p) >> 5;
            Ok(0)
        } else {
            self.range -= bound;
            self.code -= bound;
            *p -= *p >> 5;
            Ok(1)
        }
    }

    fn direct(&mut self, n: u32) -> Result<u32> {
        let mut r = 0u32;
        for _ in 0..n {
            self.normalize()?;
            self.range >>= 1;
            let b = if self.code >= self.range {
                self.code -= self.range;
                1
            } else {
                0
            };
            r = (r << 1) | b;
        }
        Ok(r)
    }

    fn tree(&mut self, probs: &mut [u16], n: u32) -> Result<u32> {
        let mut m = 1usize;
        for _ in 0..n {
            m = (m << 1) | self.bit(&mut probs[m])? as usize;
        }
        Ok(m as u32 - (1 << n))
    }

    fn reverse(&mut self, probs: &mut [u16], n: u32) -> Result<u32> {
        let mut m = 1usize;
        let mut r = 0u32;
        for i in 0..n {
            let b = self.bit(&mut probs[m])?;
            m = (m << 1) | b as usize;
            r |= b << i;
        }
        Ok(r)
    }
}

const INIT: u16 = 1024;

struct Len {
    choice: u16,
    choice2: u16,
    low: [[u16; 8]; 16],
    mid: [[u16; 8]; 16],
    high: [u16; 256],
}

impl Len {
    fn new() -> Len {
        Len { choice: INIT, choice2: INIT, low: [[INIT; 8]; 16], mid: [[INIT; 8]; 16], high: [INIT; 256] }
    }

    fn decode(&mut self, rc: &mut Range, pos_state: usize) -> Result<usize> {
        Ok(if rc.bit(&mut self.choice)? == 0 {
            rc.tree(&mut self.low[pos_state], 3)? as usize
        } else if rc.bit(&mut self.choice2)? == 0 {
            8 + rc.tree(&mut self.mid[pos_state], 3)? as usize
        } else {
            16 + rc.tree(&mut self.high, 8)? as usize
        })
    }
}

struct Lzma {
    lc: u32,
    lp: u32,
    pb: u32,
    literal: Vec<u16>,
    is_match: [u16; 192],
    is_rep: [u16; 12],
    is_rep0: [u16; 12],
    is_rep1: [u16; 12],
    is_rep2: [u16; 12],
    is_rep0_long: [u16; 192],
    pos_slot: [[u16; 64]; 4],
    special: [u16; 116],
    align: [u16; 16],
    len: Len,
    rep_len: Len,
    state: usize,
    reps: [usize; 4],
}

impl Lzma {
    fn new(props: u8) -> Result<Lzma> {
        Self::new_with_cap(props, 12)
    }

    fn new_with_cap(props: u8, max_lclp: u32) -> Result<Lzma> {
        let mut d = props as u32;
        if d >= 9 * 5 * 5 {
            bail!("Corrupt LZMA properties");
        }
        let lc = d % 9;
        d /= 9;
        let lp = d % 5;
        let pb = d / 5;
        if lc + lp > max_lclp {
            bail!("Corrupt LZMA properties (lc + lp exceeds {max_lclp})");
        }
        Ok(Lzma {
            lc,
            lp,
            pb,
            literal: vec![INIT; 0x300 << (lc + lp)],
            is_match: [INIT; 192],
            is_rep: [INIT; 12],
            is_rep0: [INIT; 12],
            is_rep1: [INIT; 12],
            is_rep2: [INIT; 12],
            is_rep0_long: [INIT; 192],
            pos_slot: [[INIT; 64]; 4],
            special: [INIT; 116],
            align: [INIT; 16],
            len: Len::new(),
            rep_len: Len::new(),
            state: 0,
            reps: [0; 4],
        })
    }

    fn reset_state(&mut self) -> Result<()> {
        let props = ((self.pb * 5 + self.lp) * 9 + self.lc) as u8;
        *self = Lzma::new(props)?;
        Ok(())
    }

    /// Decode symbols into `out` (whose bytes from `dict_start` are the dictionary) until it holds
    /// `target` bytes, or an end marker when `target` is None. Returns whether an end marker was seen.
    fn run(&mut self, rc: &mut Range, out: &mut Vec<u8>, dict_start: usize, target: Option<usize>, limit: usize) -> Result<bool> {
        let pb_mask = (1usize << self.pb) - 1;
        let lp_mask = (1usize << self.lp) - 1;
        while target.is_none_or(|t| out.len() < t) {
            if out.len() >= limit {
                bail!("LZMA data expands past {limit} bytes");
            }
            let pos = out.len() - dict_start;
            let ps = pos & pb_mask;
            let st = self.state;
            if rc.bit(&mut self.is_match[(st << 4) + ps])? == 0 {
                let prev = if pos > 0 { out[out.len() - 1] as usize } else { 0 };
                let ls = ((pos & lp_mask) << self.lc) + (prev >> (8 - self.lc));
                let probs = &mut self.literal[0x300 * ls..0x300 * ls + 0x300];
                let mut sym = 1usize;
                if st >= 7 {
                    let d = self.reps[0] + 1;
                    if d > pos {
                        bail!("Corrupt LZMA data (distance too far)");
                    }
                    let mut mb = out[out.len() - d] as usize;
                    while sym < 0x100 {
                        let m = (mb >> 7) & 1;
                        mb <<= 1;
                        let b = rc.bit(&mut probs[0x100 + (m << 8) + sym])? as usize;
                        sym = (sym << 1) | b;
                        if m != b {
                            break;
                        }
                    }
                }
                while sym < 0x100 {
                    sym = (sym << 1) | rc.bit(&mut probs[sym])? as usize;
                }
                out.push(sym as u8);
                self.state = if st < 4 { 0 } else if st < 10 { st - 3 } else { st - 6 };
                continue;
            }
            let len;
            if rc.bit(&mut self.is_rep[st])? == 1 {
                if pos == 0 {
                    bail!("Corrupt LZMA data (repeat before any data)");
                }
                if rc.bit(&mut self.is_rep0[st])? == 0 {
                    if rc.bit(&mut self.is_rep0_long[(st << 4) + ps])? == 0 {
                        self.state = if st < 7 { 9 } else { 11 };
                        let d = self.reps[0] + 1;
                        if d > pos {
                            bail!("Corrupt LZMA data (distance too far)");
                        }
                        out.push(out[out.len() - d]);
                        continue;
                    }
                } else {
                    let dist;
                    if rc.bit(&mut self.is_rep1[st])? == 0 {
                        dist = self.reps[1];
                    } else {
                        if rc.bit(&mut self.is_rep2[st])? == 0 {
                            dist = self.reps[2];
                        } else {
                            dist = self.reps[3];
                            self.reps[3] = self.reps[2];
                        }
                        self.reps[2] = self.reps[1];
                    }
                    self.reps[1] = self.reps[0];
                    self.reps[0] = dist;
                }
                len = self.rep_len.decode(rc, ps)?;
                self.state = if st < 7 { 8 } else { 11 };
            } else {
                self.reps[3] = self.reps[2];
                self.reps[2] = self.reps[1];
                self.reps[1] = self.reps[0];
                len = self.len.decode(rc, ps)?;
                self.state = if st < 7 { 7 } else { 10 };
                let slot = rc.tree(&mut self.pos_slot[len.min(3)], 6)? as usize;
                let dist = if slot < 4 {
                    slot
                } else {
                    let direct = (slot >> 1) as u32 - 1;
                    let base = (2 | (slot & 1)) << direct;
                    if slot < 14 {
                        let off = base - slot;
                        base + rc.reverse(&mut self.special[off..], direct)? as usize
                    } else {
                        let hi = (rc.direct(direct - 4)? as usize) << 4;
                        base + hi + rc.reverse(&mut self.align, 4)? as usize
                    }
                };
                if dist == 0xffff_ffff {
                    return Ok(true);
                }
                self.reps[0] = dist;
            }
            let n = len + 2;
            let d = self.reps[0] + 1;
            if d > pos {
                bail!("Corrupt LZMA data (distance too far)");
            }
            if target.is_some_and(|t| out.len() + n > t) || out.len() + n > limit {
                bail!("Corrupt LZMA data (match runs past the end)");
            }
            let from = out.len() - d;
            for k in 0..n {
                let b = out[from + k];
                out.push(b);
            }
        }
        Ok(false)
    }
}

/// Raw LZMA2 chunks (the xz filter 0x21), appending to `out`. Returns the bytes consumed.
pub fn lzma2(data: &[u8], out: &mut Vec<u8>, limit: usize) -> Result<usize> {
    let mut pos = 0;
    let mut dec: Option<Lzma> = None;
    let mut dict_start = out.len();
    loop {
        let control = *data.get(pos).ok_or_else(|| Error::new("LZMA2 data ends early"))?;
        pos += 1;
        if control == 0 {
            return Ok(pos);
        }
        let h = data.get(pos..pos + 2).ok_or_else(|| Error::new("LZMA2 data ends early"))?;
        if control == 1 || control == 2 {
            let n = u16::from_be_bytes([h[0], h[1]]) as usize + 1;
            pos += 2;
            if control == 1 {
                dict_start = out.len();
            }
            let chunk = data.get(pos..pos + n).ok_or_else(|| Error::new("LZMA2 data ends early"))?;
            if out.len() + n > limit {
                bail!("LZMA2 data expands past {limit} bytes");
            }
            out.extend_from_slice(chunk);
            pos += n;
            continue;
        }
        if control < 0x80 {
            bail!("Corrupt LZMA2 data (bad chunk type)");
        }
        let h = data.get(pos..pos + 4).ok_or_else(|| Error::new("LZMA2 data ends early"))?;
        let unpacked = (((control & 0x1f) as usize) << 16) + u16::from_be_bytes([h[0], h[1]]) as usize + 1;
        let packed = u16::from_be_bytes([h[2], h[3]]) as usize + 1;
        pos += 4;
        let reset = (control >> 5) & 3;
        if reset == 3 {
            dict_start = out.len();
        }
        if reset >= 2 {
            let p = *data.get(pos).ok_or_else(|| Error::new("LZMA2 data ends early"))?;
            pos += 1;
            dec = Some(Lzma::new_with_cap(p, 4)?);
        } else if reset == 1 {
            dec.as_mut().ok_or_else(|| Error::new("Corrupt LZMA2 data (no properties)"))?.reset_state()?;
        }
        let d = dec.as_mut().ok_or_else(|| Error::new("Corrupt LZMA2 data (no properties)"))?;
        let chunk_end = pos.checked_add(packed).ok_or_else(|| Error::new("LZMA2 offset overflow"))?;
        let chunk = data.get(pos..chunk_end).ok_or_else(|| Error::new("LZMA2 data ends early"))?;
        let mut rc = Range::new(chunk)?;
        let target = out.len().checked_add(unpacked).filter(|&t| t <= limit).ok_or_else(|| Error::new(format!("LZMA2 data expands past {limit} bytes")))?;
        d.run(&mut rc, out, dict_start, Some(target), limit)?;
        pos = chunk_end;
    }
}

fn varint(data: &[u8], pos: &mut usize) -> Result<u64> {
    let mut v = 0u64;
    for i in 0..9 {
        let b = *data.get(*pos).ok_or_else(|| Error::new("xz data ends early"))?;
        *pos += 1;
        v |= ((b & 0x7f) as u64) << (7 * i);
        if b & 0x80 == 0 {
            return Ok(v);
        }
    }
    bail!("Corrupt xz data (bad number)")
}

pub fn sniff_xz(data: &[u8]) -> bool {
    data.starts_with(&[0xfd, b'7', b'z', b'X', b'Z', 0])
}

/// Whether bytes look like an "LZMA alone" header (props, dictionary size, size).
pub fn sniff_lzma(data: &[u8]) -> bool {
    data.len() >= 13 && data[0] < 225 && {
        let dict = u32::from_le_bytes([data[1], data[2], data[3], data[4]]);
        dict.is_power_of_two() && dict >= 4096 || dict == 0xffff_ffff
    } && data[5..13] == [0xff; 8]
        || data.len() >= 13 && data[0] == 0x5d && data[1..5] == [0, 0, 0x80, 0]
}

/// ECMA-182 CRC-64 (reflected polynomial `0xC96C5795D7870F42`), the default `.xz` integrity check.
pub fn crc64(data: &[u8]) -> u64 {
    static T: std::sync::OnceLock<[u64; 256]> = std::sync::OnceLock::new();
    let t = T.get_or_init(|| {
        let mut tbl = [0u64; 256];
        for (i, slot) in tbl.iter_mut().enumerate() {
            let mut c = i as u64;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xc96c_5795_d787_0f42 ^ (c >> 1) } else { c >> 1 };
            }
            *slot = c;
        }
        tbl
    });
    let mut c = u64::MAX;
    for &b in data {
        c = t[((c ^ b as u64) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

/// Decompress an `.xz` file (every stream it holds), at most `limit` bytes.
pub fn decompress_xz(data: &[u8], limit: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < data.len() {
        // Stream padding between streams is zero words.
        if data[pos..].iter().take(4).all(|&b| b == 0) && pos > 0 {
            pos += 4;
            continue;
        }
        if !sniff_xz(&data[pos..]) || data.len().saturating_sub(pos) < 12 {
            if pos == 0 {
                bail!("Not xz data");
            }
            break;
        }
        let check = (data[pos + 7] & 0x0f) as usize;
        let check_len = match check {
            0 => 0,
            1..=3 => 4,
            4..=6 => 8,
            7..=9 => 16,
            10..=12 => 32,
            _ => 64,
        };
        pos += 12;
        // Blocks until the index (which starts with a zero byte).
        loop {
            let size_byte = *data.get(pos).ok_or_else(|| Error::new("xz data ends early"))?;
            if size_byte == 0 {
                break;
            }
            let header_len = (size_byte as usize + 1) * 4;
            let header_end = pos.checked_add(header_len).ok_or_else(|| Error::new("xz block header overflow"))?;
            let header = data.get(pos..header_end).ok_or_else(|| Error::new("xz data ends early"))?;
            let flags = header[1];
            let mut h = 2usize;
            if flags & 0x40 != 0 {
                varint(header, &mut h)?;
            }
            if flags & 0x80 != 0 {
                varint(header, &mut h)?;
            }
            let filters = (flags & 3) as usize + 1;
            let mut lzma2_seen = false;
            for _ in 0..filters {
                let id = varint(header, &mut h)?;
                let props = usize::try_from(varint(header, &mut h)?).map_err(|_| Error::new("Corrupt xz block header"))?;
                h = h.checked_add(props).filter(|&end| end <= header_len).ok_or_else(|| Error::new("Corrupt xz block header"))?;
                if id == 0x21 {
                    lzma2_seen = true;
                } else {
                    bail!("This xz file uses filter {id:#x} (only LZMA2 is supported)");
                }
            }
            if !lzma2_seen || h > header_len {
                bail!("Corrupt xz block header");
            }
            pos = header_end;
            let start = out.len();
            let used = lzma2(data.get(pos..).unwrap_or(&[]), &mut out, limit)?;
            pos = pos.checked_add(used).ok_or_else(|| Error::new("xz offset overflow"))?;
            pos = pos.div_ceil(4).checked_mul(4).ok_or_else(|| Error::new("xz offset overflow"))?;
            let check_end = pos.checked_add(check_len).ok_or_else(|| Error::new("xz checksum overflow"))?;
            let stored = data.get(pos..check_end).ok_or_else(|| Error::new("xz data ends early"))?;
            match check {
                1 if crate::readers::zip::crc32(&out[start..]).to_le_bytes() != stored => {
                    bail!("Corrupt xz data (CRC32 checksum mismatch)");
                }
                4 if crc64(&out[start..]).to_le_bytes() != stored => {
                    bail!("Corrupt xz data (CRC64 checksum mismatch)");
                }
                10 if crate::remote::local_copy::sha256(&out[start..]).as_slice() != stored => {
                    bail!("Corrupt xz data (SHA-256 checksum mismatch)");
                }
                _ => {}
            }
            pos = check_end;
        }
        // Index: indicator, count, records, padding, CRC32; then the 12-byte footer.
        pos += 1;
        let records = varint(data, &mut pos)?;
        for _ in 0..records.min(1 << 20) {
            varint(data, &mut pos)?;
            varint(data, &mut pos)?;
        }
        pos = pos.div_ceil(4).saturating_mul(4).saturating_add(4 + 12);
    }
    Ok(out)
}

/// Decompress a legacy `.lzma` ("LZMA alone") file, at most `limit` bytes.
pub fn decompress_lzma(data: &[u8], limit: usize) -> Result<Vec<u8>> {
    if data.len() < 13 {
        bail!("Not LZMA data");
    }
    let size = u64::from_le_bytes(data[5..13].try_into().map_err(|_| Error::new("Not LZMA data"))?);
    let target = if size == u64::MAX { None } else { Some(usize::try_from(size).map_err(|_| Error::new("LZMA size too large"))?) };
    if target.is_some_and(|t| t > limit) {
        bail!("LZMA data expands past {limit} bytes");
    }
    let mut d = Lzma::new(data[0])?;
    let mut rc = Range::new(&data[13..])?;
    let mut out = Vec::with_capacity(target.unwrap_or(0).min(1 << 26));
    d.run(&mut rc, &mut out, 0, target, limit)?;
    Ok(out)
}
