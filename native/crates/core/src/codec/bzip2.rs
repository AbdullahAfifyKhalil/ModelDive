//! bzip2 decompression (`.bz2`, `.tar.bz2`, joblib `compress='bz2'`).
//!
//! The whole format: block magic, Huffman-coded MTF/RLE2 symbols, the inverse Burrows-Wheeler
//! transform and the final RLE1 pass, with each block's CRC checked. Untrusted input: every read
//! is bounds-checked and the output is capped by the caller's `limit`.

use crate::{bail, Error, Result};

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    count: u32,
}

impl Bits<'_> {
    fn get(&mut self, n: u32) -> Result<u32> {
        while self.count < n {
            let b = *self.data.get(self.pos).ok_or_else(|| Error::new("bzip2 data ends early"))?;
            self.pos += 1;
            self.buf = (self.buf << 8) | b as u64;
            self.count += 8;
        }
        self.count -= n;
        Ok(((self.buf >> self.count) & ((1u64 << n) - 1)) as u32)
    }

    fn bit(&mut self) -> Result<bool> {
        Ok(self.get(1)? == 1)
    }

    fn get48(&mut self) -> Result<u64> {
        Ok(((self.get(24)? as u64) << 24) | self.get(24)? as u64)
    }

    fn align(&mut self) {
        self.count -= self.count % 8;
    }

    fn at_end(&self) -> bool {
        self.pos >= self.data.len() && self.count < 8
    }
}

/// A canonical Huffman table over at most 258 symbols with code lengths 1..=20.
struct Table {
    perm: Vec<u16>,
    first: [u32; 21],
    count: [u32; 21],
    offset: [u32; 21],
}

impl Table {
    fn new(lengths: &[u8]) -> Table {
        let mut perm = Vec::with_capacity(lengths.len());
        let mut count = [0u32; 21];
        let mut first = [0u32; 21];
        let mut offset = [0u32; 21];
        let mut code = 0u32;
        for len in 1..=20u8 {
            offset[len as usize] = perm.len() as u32;
            for (s, &l) in lengths.iter().enumerate() {
                if l == len {
                    perm.push(s as u16);
                }
            }
            count[len as usize] = perm.len() as u32 - offset[len as usize];
            first[len as usize] = code;
            code = (code + count[len as usize]) << 1;
        }
        Table { perm, first, count, offset }
    }

    fn decode(&self, bits: &mut Bits) -> Result<u16> {
        let mut code = 0u32;
        for len in 1..=20 {
            code = (code << 1) | bits.get(1)?;
            if code >= self.first[len] && code - self.first[len] < self.count[len] {
                let i = (self.offset[len] + code - self.first[len]) as usize;
                return self.perm.get(i).copied().ok_or_else(|| Error::new("Corrupt bzip2 data"));
            }
        }
        bail!("Corrupt bzip2 data (bad Huffman code)")
    }
}

fn crc_table() -> &'static [u32; 256] {
    static T: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, e) in t.iter_mut().enumerate() {
            let mut c = (i as u32) << 24;
            for _ in 0..8 {
                c = if c & 0x8000_0000 != 0 { (c << 1) ^ 0x04c1_1db7 } else { c << 1 };
            }
            *e = c;
        }
        t
    })
}

/// Whether bytes start like a bzip2 stream.
pub fn sniff(data: &[u8]) -> bool {
    data.len() >= 10 && &data[..3] == b"BZh" && (b'1'..=b'9').contains(&data[3]) && data[4..10] == [0x31, 0x41, 0x59, 0x26, 0x53, 0x59]
}

/// Decompress one or more concatenated bzip2 streams, refusing to produce more than `limit` bytes.
pub fn decompress(data: &[u8], limit: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut bits = Bits { data, pos: 0, buf: 0, count: 0 };
    let mut streams = 0;
    loop {
        if bits.at_end() && streams > 0 {
            return Ok(out);
        }
        if bits.get(24)? != 0x425a68 {
            if streams > 0 {
                // Trailing garbage after a complete stream (padding): keep what was decoded.
                return Ok(out);
            }
            bail!("Not bzip2 data");
        }
        let level = bits.get(8)?;
        if !(b'1' as u32..=b'9' as u32).contains(&level) {
            bail!("Corrupt bzip2 header");
        }
        let max_block = (level - b'0' as u32) as usize * 100_000;
        let mut combined_crc = 0u32;
        loop {
            let magic = bits.get48()?;
            if magic == 0x1772_4538_5090 {
                let stored_combined = bits.get(32)?;
                if stored_combined != combined_crc {
                    bail!("Corrupt bzip2 data (stream checksum mismatch)");
                }
                bits.align();
                break;
            }
            if magic != 0x3141_5926_5359 {
                bail!("Corrupt bzip2 data (bad block magic)");
            }
            let crc = bits.get(32)?;
            let start = out.len();
            block(&mut bits, max_block, &mut out, limit)?;
            let mut c = 0xffff_ffffu32;
            let t = crc_table();
            for &b in &out[start..] {
                c = (c << 8) ^ t[((c >> 24) as u8 ^ b) as usize];
            }
            if !c != crc {
                bail!("Corrupt bzip2 data (block checksum mismatch)");
            }
            combined_crc = combined_crc.rotate_left(1) ^ crc;
        }
        streams += 1;
    }
}

fn block(bits: &mut Bits, max_block: usize, out: &mut Vec<u8>, limit: usize) -> Result<()> {
    if bits.bit()? {
        bail!("Randomised bzip2 blocks (bzip2 0.9.0) are not supported");
    }
    let orig_ptr = bits.get(24)? as usize;
    // Which byte values occur.
    let used = bits.get(16)?;
    let mut seq: Vec<u8> = Vec::with_capacity(256);
    for i in 0..16 {
        if used & (0x8000 >> i) != 0 {
            let row = bits.get(16)?;
            for j in 0..16 {
                if row & (0x8000 >> j) != 0 {
                    seq.push((i * 16 + j) as u8);
                }
            }
        }
    }
    if seq.is_empty() {
        bail!("Corrupt bzip2 data (no symbols)");
    }
    let alpha = seq.len() + 2;
    let groups = bits.get(3)? as usize;
    if !(2..=6).contains(&groups) {
        bail!("Corrupt bzip2 data (bad table count)");
    }
    let selectors = bits.get(15)? as usize;
    if selectors == 0 {
        bail!("Corrupt bzip2 data (no selectors)");
    }
    let mut mtf_groups: Vec<u8> = (0..groups as u8).collect();
    let mut sel = Vec::with_capacity(selectors);
    for _ in 0..selectors {
        let mut j = 0;
        while bits.bit()? {
            j += 1;
            if j >= groups {
                bail!("Corrupt bzip2 data (bad selector)");
            }
        }
        let g = mtf_groups[j];
        mtf_groups.copy_within(0..j, 1);
        mtf_groups[0] = g;
        sel.push(g);
    }
    let mut tables = Vec::with_capacity(groups);
    for _ in 0..groups {
        let mut len = bits.get(5)? as i32;
        let mut lengths = vec![0u8; alpha];
        for l in lengths.iter_mut() {
            loop {
                if !(1..=20).contains(&len) {
                    bail!("Corrupt bzip2 data (bad code length)");
                }
                if !bits.bit()? {
                    break;
                }
                len += if bits.bit()? { -1 } else { 1 };
            }
            *l = len as u8;
        }
        tables.push(Table::new(&lengths));
    }
    // Symbols: MTF indices with RUNA/RUNB run lengths of the front byte.
    let eob = (seq.len() + 1) as u16;
    let mut mtf = seq.clone();
    let mut block: Vec<u8> = Vec::with_capacity(max_block.min(1 << 20));
    let (mut run, mut run_pow) = (0usize, 1usize);
    let (mut group, mut left) = (0usize, 0usize);
    loop {
        if left == 0 {
            if group >= sel.len() {
                bail!("Corrupt bzip2 data (ran out of selectors)");
            }
            group += 1;
            left = 50;
        }
        left -= 1;
        let sym = tables[sel[group - 1] as usize].decode(bits)?;
        if sym <= 1 {
            if run_pow > max_block {
                bail!("Corrupt bzip2 data (run too long)");
            }
            run += run_pow << sym;
            run_pow <<= 1;
            continue;
        }
        if run > 0 {
            if block.len() + run > max_block {
                bail!("Corrupt bzip2 data (block too long)");
            }
            block.resize(block.len() + run, mtf[0]);
            run = 0;
            run_pow = 1;
        }
        if sym == eob {
            break;
        }
        let i = sym as usize - 1;
        if i >= mtf.len() {
            bail!("Corrupt bzip2 data");
        }
        let b = mtf[i];
        mtf.copy_within(0..i, 1);
        mtf[0] = b;
        if block.len() >= max_block {
            bail!("Corrupt bzip2 data (block too long)");
        }
        block.push(b);
    }
    let n = block.len();
    if orig_ptr >= n {
        bail!("Corrupt bzip2 data (bad origin pointer)");
    }
    // Inverse BWT.
    let mut start = [0usize; 256];
    for &b in &block {
        start[b as usize] += 1;
    }
    let mut sum = 0;
    for s in start.iter_mut() {
        let c = *s;
        *s = sum;
        sum += c;
    }
    let mut t = vec![0u32; n];
    for (i, &b) in block.iter().enumerate() {
        t[start[b as usize]] = i as u32;
        start[b as usize] += 1;
    }
    // Undo RLE1 while walking the transform.
    let mut pos = t[orig_ptr] as usize;
    let mut last: Option<u8> = None;
    let mut same = 0;
    for _ in 0..n {
        let b = block[pos];
        pos = t[pos] as usize;
        if same == 4 {
            if let Some(l) = last {
                if out.len() + b as usize > limit {
                    bail!("bzip2 data expands past {limit} bytes");
                }
                out.resize(out.len() + b as usize, l);
            }
            same = 0;
            last = None;
            continue;
        }
        if Some(b) == last {
            same += 1;
        } else {
            same = 1;
            last = Some(b);
        }
        if out.len() >= limit {
            bail!("bzip2 data expands past {limit} bytes");
        }
        out.push(b);
    }
    Ok(())
}
