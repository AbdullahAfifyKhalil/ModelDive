//! DEFLATE decompression (RFC 1951), for compressed entries in zip archives.

use crate::{bail, Result};

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    bit: u32,
    count: u32,
}

impl Bits<'_> {
    fn need(&mut self, n: u32) -> Result<()> {
        while self.count < n {
            let Some(&byte) = self.data.get(self.pos) else { bail!("Compressed data ends early") };
            self.pos += 1;
            self.bit |= (byte as u32) << self.count;
            self.count += 8;
        }
        Ok(())
    }

    fn get(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.need(n)?;
        let v = self.bit & ((1u32 << n) - 1);
        self.bit >>= n;
        self.count -= n;
        Ok(v)
    }

    fn align(&mut self) {
        self.bit = 0;
        self.count = 0;
    }
}

/// A canonical Huffman code: counts per length and symbols in code order.
struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huffman {
    fn new(lengths: &[u8]) -> Huffman {
        let mut counts = [0u16; 16];
        for &l in lengths {
            counts[l as usize] += 1;
        }
        counts[0] = 0;
        let mut offsets = [0u16; 16];
        for i in 1..16 {
            offsets[i] = offsets[i - 1] + counts[i - 1];
        }
        let mut symbols = vec![0u16; lengths.len()];
        for (symbol, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbols[offsets[l as usize] as usize] = symbol as u16;
                offsets[l as usize] += 1;
            }
        }
        Huffman { counts, symbols }
    }

    fn decode(&self, bits: &mut Bits) -> Result<u16> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= bits.get(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return self.symbols.get((index + (code - first)) as usize).copied().ok_or_else(|| crate::Error::new("Corrupt compressed data"));
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        bail!("Corrupt compressed data")
    }
}

const LENGTH_BASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LENGTH_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

pub fn inflate(data: &[u8], expected: usize) -> Result<Vec<u8>> {
    inflate_max(data, expected, usize::MAX)
}

/// `inflate` that refuses to produce more than `limit` bytes (a small file can expand a
/// thousandfold, so untrusted streams without a stated size use this).
pub fn inflate_max(data: &[u8], expected: usize, limit: usize) -> Result<Vec<u8>> {
    inflate_used(data, expected, limit).map(|x| x.0)
}

/// `inflate_max` that also returns how many input bytes the stream used (for concatenated
/// streams such as multi-member gzip).
pub fn inflate_used(data: &[u8], expected: usize, limit: usize) -> Result<(Vec<u8>, usize)> {
    // DEFLATE expands at most ~1032:1; a header's stated size (zip, gzip trailer) is not trusted
    // beyond that for the up-front reservation.
    let mut out = Vec::with_capacity(expected.min(limit).min(data.len().saturating_mul(1032).saturating_add(1024)).min(1 << 28));
    let mut bits = Bits { data, pos: 0, bit: 0, count: 0 };
    loop {
        let last = bits.get(1)? == 1;
        match bits.get(2)? {
            0 => {
                bits.align();
                let header = bits.pos.checked_add(4).and_then(|e| data.get(bits.pos..e)).ok_or_else(|| crate::Error::new("Compressed data ends early"))?;
                let len_u16 = u16::from_le_bytes([header[0], header[1]]);
                let nlen_u16 = u16::from_le_bytes([header[2], header[3]]);
                if len_u16 != !nlen_u16 {
                    bail!("Corrupt stored DEFLATE block (LEN/NLEN mismatch)");
                }
                let len = len_u16 as usize;
                bits.pos += 4;
                if out.len().saturating_add(len) > limit {
                    bail!("Compressed data expands past {limit} bytes");
                }
                let block = bits.pos.checked_add(len).and_then(|e| data.get(bits.pos..e)).ok_or_else(|| crate::Error::new("Compressed data ends early"))?;
                out.extend_from_slice(block);
                bits.pos += len;
            }
            1 => {
                let mut lengths = [0u8; 288];
                lengths[..144].fill(8);
                lengths[144..256].fill(9);
                lengths[256..280].fill(7);
                lengths[280..].fill(8);
                let lit = Huffman::new(&lengths);
                let dist = Huffman::new(&[5u8; 30]);
                block(&mut bits, &lit, &dist, &mut out, limit)?;
            }
            2 => {
                let nlen = bits.get(5)? as usize + 257;
                let ndist = bits.get(5)? as usize + 1;
                let ncode = bits.get(4)? as usize + 4;
                const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                let mut code_lengths = [0u8; 19];
                for &i in ORDER.iter().take(ncode) {
                    code_lengths[i] = bits.get(3)? as u8;
                }
                let code = Huffman::new(&code_lengths);
                let mut lengths = vec![0u8; nlen + ndist];
                let mut i = 0;
                while i < nlen + ndist {
                    let symbol = code.decode(&mut bits)?;
                    let (value, repeat) = match symbol {
                        0..=15 => (symbol as u8, 1),
                        16 => {
                            if i == 0 {
                                bail!("Corrupt compressed data");
                            }
                            (lengths[i - 1], 3 + bits.get(2)? as usize)
                        }
                        17 => (0, 3 + bits.get(3)? as usize),
                        _ => (0, 11 + bits.get(7)? as usize),
                    };
                    if i + repeat > lengths.len() {
                        bail!("Corrupt compressed data");
                    }
                    lengths[i..i + repeat].fill(value);
                    i += repeat;
                }
                let lit = Huffman::new(&lengths[..nlen]);
                let dist = Huffman::new(&lengths[nlen..]);
                block(&mut bits, &lit, &dist, &mut out, limit)?;
            }
            _ => bail!("Corrupt compressed data"),
        }
        if last {
            return Ok((out, bits.pos - (bits.count / 8) as usize));
        }
    }
}

fn block(bits: &mut Bits, lit: &Huffman, dist: &Huffman, out: &mut Vec<u8>, limit: usize) -> Result<()> {
    loop {
        let symbol = lit.decode(bits)? as usize;
        match symbol {
            0..=255 => {
                if out.len() >= limit {
                    bail!("Compressed data expands past {limit} bytes");
                }
                out.push(symbol as u8);
            }
            256 => return Ok(()),
            257..=285 => {
                let i = symbol - 257;
                let len = LENGTH_BASE[i] as usize + bits.get(LENGTH_EXTRA[i] as u32)? as usize;
                let d = dist.decode(bits)? as usize;
                if d >= 30 {
                    bail!("Corrupt compressed data");
                }
                let distance = DIST_BASE[d] as usize + bits.get(DIST_EXTRA[d] as u32)? as usize;
                if distance > out.len() {
                    bail!("Corrupt compressed data");
                }
                if out.len().saturating_add(len) > limit {
                    bail!("Compressed data expands past {limit} bytes");
                }
                let from = out.len() - distance;
                for k in 0..len {
                    let byte = out[from + k];
                    out.push(byte);
                }
            }
            _ => bail!("Corrupt compressed data"),
        }
    }
}
