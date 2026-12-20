//! Native GA4GH CRAM v3.0 / v3.1 reader & `.crai` indexed streamer (ROADMAP 6v rounds four & five,
//! zero external crates).
//!
//! Implements the CRAM v3.0 & v3.1 binary container/block/slice format:
//! - 26-byte file definition (`CRAM` magic, version 3.0 or 3.1, file ID) and EOF container detection
//! - ITF-8 & LTF-8 variable-length integers, LEB128 varints, and IEEE 802.3 CRC32 verification
//! - All 9 CRAM v3.0 + v3.1 block compression methods:
//!   - `0` raw, `1` gzip, `2` bzip2, `3` LZMA/XZ, `4` **rANS 4x8** (O0/O1)
//!   - `5` **rANS Nx16** (4-way & 32-way 16-bit renormalised rANS, O0/O1, `STRIPE`, `PACK`, `RLE`, `CAT`, `NOSZ`)
//!   - `6` **Adaptive Arithmetic Coder** (Subbotin 32-bit carryless range coder, O0/O1, `EXT`, `STRIPE`, `PACK`, `RLE`, `CAT`, `NOSZ`)
//!   - `7` **FQZcomp** (quality score context-model arithmetic decoder: multi-param, selector table, `QMAP`/`QTAB`/`PTAB`/`DTAB`, dedup, variable length, rev, pos, delta)
//!   - `8` **Name Tokeniser (`tok3`)** (multi-column read name decoder over rANS Nx16 / arithmetic streams)
//! - SAM header (`FILE_HEADER`), compression header (preservation map `RN`/`AP`/`RR`/`SM`/`TD`,
//!   data series encoding map, tag encoding map), slice header (single-ref, multi-ref, unmapped,
//!   and embedded reference blocks)
//! - Data series codecs: `NULL`, `EXTERNAL`, `GOLOMB`, `HUFFMAN` (canonical), `BYTE_ARRAY_LEN`,
//!   `BYTE_ARRAY_STOP`, `BETA`, `SUBEXP`, `GOLOMB_RICE`, and `GAMMA`
//! - `.crai` index parser, writer, streaming builder, and [`IndexedCram`] slice-level random-access fetcher.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use crate::bio::{crc32, gunzip, gzip_stored, ref_span, MateInfo, Sam, SamRec};

const MAX_BLOCK_BYTES: usize = 256 << 20;
const MAX_RECORDS: usize = 2_000_000;
const MAX_READ_LEN: usize = 16_000_000;
const MAX_FEATS: usize = 1_000_000;
const MAX_HUFF_SYMS: usize = 65_536;
const MAX_MAP_ENTRIES: usize = 65_536;
const MAX_ENCODING_DEPTH: u8 = 16;
const RANS_BYTE_L: u32 = 1 << 23;
const RANS_TOTFREQ_BITS: u32 = 12;
const RANS_TOTFREQ: usize = 1 << RANS_TOTFREQ_BITS;
const RANS_MASK: u32 = (RANS_TOTFREQ as u32) - 1;

// CRAM v3.1 Method 5 (rANS Nx16) flags (htscodecs rANS_static.h)
const RANS_ORDER_1: u8 = 0x01;
const RANS_ORDER_X32: u8 = 0x04;
const RANS_ORDER_STRIPE: u8 = 0x08;
const RANS_ORDER_NOSZ: u8 = 0x10;
const RANS_ORDER_CAT: u8 = 0x20;
const RANS_ORDER_RLE: u8 = 0x40;
const RANS_ORDER_PACK: u8 = 0x80;
const RANS16_L: u32 = 1 << 15;

// CRAM v3.1 Method 6 (Adaptive Arithmetic) flags (htscodecs arith_dynamic.h)
const ARITH_O1: u8 = 0x01;
const ARITH_EXT: u8 = 0x04;
const ARITH_STRIPE: u8 = 0x08;
const ARITH_NOSZ: u8 = 0x10;
const ARITH_CAT: u8 = 0x20;
const ARITH_RLE: u8 = 0x40;
const ARITH_PACK: u8 = 0x80;
const RC_TOP: u32 = 1 << 24;
const RC_BOT: u32 = 1 << 16;

// CRAM v3.1 Method 7 (FQZcomp) flags (htscodecs fqzcomp_qual.c)
const FQZ_GFLAG_MULTI_PARAM: u8 = 0x01;
const FQZ_GFLAG_HAVE_SFLAG: u8 = 0x02;
const FQZ_GFLAG_DO_REV: u8 = 0x04;

const FQZ_PFLAG_DO_POS: u8 = 0x01;
const FQZ_PFLAG_DO_DEDUP: u8 = 0x02;
const FQZ_PFLAG_DO_LEN: u8 = 0x04;
const FQZ_PFLAG_DO_SEL: u8 = 0x08;
const FQZ_PFLAG_HAVE_QMAP: u8 = 0x10;
const FQZ_PFLAG_HAVE_QTAB: u8 = 0x20;
const FQZ_PFLAG_HAVE_PTAB: u8 = 0x40;
const FQZ_PFLAG_HAVE_DTAB: u8 = 0x80;

// CRAM v3.1 Method 8 (tok3 Name Tokeniser) token types (htscodecs tokenise_name3.c)
const TOK_TYPE: u8 = 0;
const TOK_STRING: u8 = 1;
const TOK_ALPHA: u8 = 2;
const TOK_CHAR: u8 = 3;
const TOK_DIGITS0: u8 = 4;
const TOK_DZLEN: u8 = 5;
const TOK_DUP: u8 = 6;
const TOK_DIFF: u8 = 7;
const TOK_DIGITS: u8 = 8;
const TOK_DDELTA: u8 = 9;
const TOK_DDELTA0: u8 = 10;
const TOK_MATCH: u8 = 11;
const TOK_NOP: u8 = 12;
const TOK_END: u8 = 13;

/// Result of decoding a CRAM v3.0 / v3.1 stream.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CramRead {
    pub sam: Sam,
    /// Per-record mate-pair info (`RNEXT`, `PNEXT`, `TLEN`), aligned with `sam.recs`.
    pub mates: Vec<MateInfo>,
    pub major: u8,
    pub minor: u8,
    /// Number of reference-compressed slices whose reference contig was absent (reference-matched
    /// bases filled with `'N'` so coordinates, CIGAR, tags and variants remain inspectable).
    pub missing_ref_slices: usize,
    /// True if at least one slice carried an embedded reference block.
    pub used_embedded_ref: bool,
    /// Distinct block compression methods encountered (`raw`, `gzip`, `bzip2`, `lzma`, `rans0`,
    /// `rans1`, `rans_nx16`, `arith`, `fqzcomp`, `tok3`).
    pub codecs_used: Vec<String>,
}

/// Read a CRAM v3.0 / v3.1 file without an external FASTA reference (works directly for
/// reference-free `RR=0`, unmapped, and embedded-reference CRAMs; reference-compressed slices fill
/// missing reference bases with `'N'`).
pub fn read_cram(data: &[u8]) -> Result<Sam, String> {
    Ok(read_cram_with_refs(data, &[])?.sam)
}

/// Read a CRAM v3.0 / v3.1 file using optional external reference sequences `(contig_name, bases)`.
pub fn read_cram_with_refs(data: &[u8], ext_refs: &[(String, String)]) -> Result<CramRead, String> {
    if data.len() < 26 || &data[0..4] != b"CRAM" {
        return Err("CRAM: bad magic (expected 'CRAM')".into());
    }
    let major = data[4];
    let minor = data[5];
    if major != 3 || (minor != 0 && minor != 1) {
        return Err(format!("CRAM v{major}.{minor} is not supported (CRAM v3.0 or v3.1 required)"));
    }

    let ref_map: HashMap<&str, &[u8]> = ext_refs.iter().map(|(k, v)| (k.as_str(), v.as_bytes())).collect();
    let mut out = CramRead { major, minor, ..Default::default() };
    let mut codecs_seen = BTreeSet::<String>::new();
    let mut rg_ids: Vec<String> = Vec::new();
    let mut pos = 26usize;

    while pos < data.len() {
        let ch = read_container_header(data, &mut pos)?;
        // CRAM v3.0 EOF container: ref_seq_id == -1, starting_pos == 0x00454f46 ("EOF"), 0 records.
        if ch.ref_seq_id == -1 && ch.starting_pos == 0x0045_4f46 && ch.num_records == 0 {
            break;
        }
        let body_len = usize::try_from(ch.length).map_err(|_| "CRAM: negative container length")?;
        let body_end = pos.checked_add(body_len).ok_or("CRAM: container length overflow")?;
        let body = data.get(pos..body_end).ok_or("CRAM: truncated container body")?;
        pos = body_end;

        if body.is_empty() {
            continue;
        }

        // Parse all blocks in this container.
        let mut bpos = 0usize;
        let mut blocks = Vec::new();
        while bpos < body.len() {
            let blk = read_block(body, &mut bpos, &mut codecs_seen)?;
            blocks.push(blk);
        }
        if blocks.is_empty() {
            continue;
        }

        // SAM header container (FILE_HEADER block, content_type == 0).
        if blocks[0].content_type == 0 {
            parse_sam_header(&blocks[0].data, &mut out.sam, &mut rg_ids)?;
            continue;
        }

        // Data container: block 0 is COMPRESSION_HEADER (content_type == 1).
        if blocks[0].content_type != 1 {
            return Err(format!("CRAM: expected compression header block (type 1), got {}", blocks[0].content_type));
        }
        let comp = parse_compression_header(&blocks[0].data)?;

        // Group remaining blocks into slices (each starts with MAPPED_SLICE, content_type == 2).
        let mut i = 1usize;
        while i < blocks.len() {
            if blocks[i].content_type != 2 {
                i += 1;
                continue;
            }
            let slice_hdr = parse_slice_header(&blocks[i].data)?;
            i += 1;
            let mut core_data: &[u8] = &[];
            let mut ext_blocks: HashMap<i32, &[u8]> = HashMap::new();
            let take = (slice_hdr.num_blocks.max(0) as usize).min(blocks.len() - i);
            for blk in &blocks[i..i + take] {
                match blk.content_type {
                    5 => core_data = &blk.data,
                    4 => {
                        ext_blocks.insert(blk.content_id, &blk.data);
                    }
                    _ => {}
                }
            }
            i += take;

            let embedded_ref = if slice_hdr.embedded_ref_block_id >= 0 {
                ext_blocks.get(&slice_hdr.embedded_ref_block_id).copied()
            } else {
                None
            };
            if embedded_ref.is_some() {
                out.used_embedded_ref = true;
            }

            let mut slice_missing_ref = false;
            decode_slice(
                &comp,
                &slice_hdr,
                core_data,
                &ext_blocks,
                embedded_ref,
                &ref_map,
                &out.sam.refs,
                &rg_ids,
                &mut out.sam.recs,
                &mut out.mates,
                &mut slice_missing_ref,
            )?;
            if slice_missing_ref {
                out.missing_ref_slices += 1;
            }
        }
    }

    out.codecs_used = codecs_seen.into_iter().collect();
    Ok(out)
}

// ---------------------------------------------------------------- primitives (ITF-8, LTF-8, bitstream)

fn read_u8(data: &[u8], pos: &mut usize) -> Result<u8, String> {
    let b = *data.get(*pos).ok_or("CRAM: unexpected EOF")?;
    *pos += 1;
    Ok(b)
}

fn read_u16_le(data: &[u8], pos: &mut usize) -> Result<u16, String> {
    let end = pos.checked_add(2).ok_or("CRAM: unexpected EOF (u16)")?;
    let s = data.get(*pos..end).ok_or("CRAM: unexpected EOF (u16)")?;
    *pos = end;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_i32_le(data: &[u8], pos: &mut usize) -> Result<i32, String> {
    let end = pos.checked_add(4).ok_or("CRAM: unexpected EOF (i32)")?;
    let s = data.get(*pos..end).ok_or("CRAM: unexpected EOF (i32)")?;
    *pos = end;
    Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u32_le(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    let end = pos.checked_add(4).ok_or("CRAM: unexpected EOF (u32)")?;
    let s = data.get(*pos..end).ok_or("CRAM: unexpected EOF (u32)")?;
    *pos = end;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn slice_checked<'a>(data: &'a [u8], pos: &mut usize, len: usize, msg: &str) -> Result<&'a [u8], String> {
    let end = pos.checked_add(len).ok_or_else(|| msg.to_string())?;
    let s = data.get(*pos..end).ok_or_else(|| msg.to_string())?;
    *pos = end;
    Ok(s)
}

/// RFC 1321 MD5 digest (used to verify CRAM slice reference MD5 checksums).
fn md5(data: &[u8]) -> [u8; 16] {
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

fn adler32(data: &[u8]) -> u32 {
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

fn zlib_decompress(data: &[u8], expected: usize) -> Result<Vec<u8>, String> {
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

fn read_uint7_freq(data: &[u8], pos: &mut usize) -> Result<u32, String> {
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
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, buf: 0, bits: 0 }
    }

    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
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

    fn read_bit(&mut self) -> Result<u32, String> {
        self.read_bits(1)
    }
}

// ---------------------------------------------------------------- rANS 4x8 (order-0 & order-1)

struct RansTable {
    freq: [u32; 256],
    cum: [u32; 256],
    lookup: [u8; RANS_TOTFREQ],
}

fn read_rans_freq_table(buf: &[u8], pos: &mut usize) -> Result<RansTable, String> {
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
fn rans_step(state: &mut u32, tab: &RansTable, buf: &[u8], pos: &mut usize) -> Result<u8, String> {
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

fn unpack_bytes(packed: &[u8], pmap: &[u8], out_sz: usize) -> Result<Vec<u8>, String> {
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

fn unrle_bytes(lit: &[u8], rle_meta: &[u8], out_sz: usize) -> Result<Vec<u8>, String> {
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

struct Rans16Table {
    freq: [u32; 256],
    cum: [u32; 256],
    lookup: Vec<u8>,
    shift: u32,
    mask: u32,
}

fn build_rans16_table(freq: [u32; 256], shift: u32) -> Result<Option<Rans16Table>, String> {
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

fn read_rans16_freq0(buf: &[u8], pos: &mut usize) -> Result<Rans16Table, String> {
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

fn read_rans16_alphabet(buf: &[u8], pos: &mut usize) -> Result<Vec<u8>, String> {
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

fn parse_rans16_o1_tables(buf: &[u8], pos: &mut usize, shift: u32) -> Result<Vec<Option<Box<Rans16Table>>>, String> {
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
fn rans16_step(state: &mut u32, tab: &Rans16Table, buf: &[u8], pos: &mut usize) -> Result<u8, String> {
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

fn decode_rans16_o0_raw(buf: &[u8], out_sz: usize, n_lanes: usize) -> Result<Vec<u8>, String> {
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

fn decode_rans16_o1_raw(buf: &[u8], out_sz: usize, n_lanes: usize) -> Result<Vec<u8>, String> {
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

fn rans_nx16_decompress_inner(data: &[u8], expected_size: Option<usize>, depth: u8) -> Result<(Vec<u8>, u8), String> {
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
struct RangeDecoder<'a> {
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
struct SimpleModel {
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

fn decode_arith_o0_raw(buf: &[u8], out_sz: usize) -> Result<Vec<u8>, String> {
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

fn decode_arith_o1_raw(buf: &[u8], out_sz: usize) -> Result<Vec<u8>, String> {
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

fn arith_decompress_inner(data: &[u8], expected_size: Option<usize>, depth: u8) -> Result<(Vec<u8>, u8), String> {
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

struct FqzParam {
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
fn fqz_read_array(data: &[u8], pos: &mut usize, len: usize) -> Result<Vec<u8>, String> {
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

fn fqzcomp_decompress_inner(data: &[u8], rle_stab: bool, countdown_ptab: bool) -> Result<Vec<u8>, String> {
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
enum TokVal {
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

struct TokStreams {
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

// ---------------------------------------------------------------- containers & blocks

struct ContainerHeader {
    length: i32,
    ref_seq_id: i32,
    starting_pos: i32,
    num_records: i32,
}

fn read_container_header(data: &[u8], pos: &mut usize) -> Result<ContainerHeader, String> {
    let start = *pos;
    let length = read_i32_le(data, pos)?;
    let ref_seq_id = read_itf8(data, pos)?;
    let starting_pos = read_itf8(data, pos)?;
    let _alignment_span = read_itf8(data, pos)?;
    let num_records = read_itf8(data, pos)?;
    let _record_counter = read_ltf8(data, pos)?;
    let _bases = read_ltf8(data, pos)?;
    let _num_blocks = read_itf8(data, pos)?;
    let num_landmarks = read_itf8(data, pos)?;
    if !(0..=1_000_000).contains(&num_landmarks) {
        return Err(format!("CRAM: invalid landmark count {num_landmarks}"));
    }
    for _ in 0..num_landmarks {
        let _ = read_itf8(data, pos)?;
    }
    let header_end = *pos;
    let stored_crc = read_u32_le(data, pos)?;
    let computed_crc = crc32(&data[start..header_end]);
    if stored_crc != computed_crc {
        return Err(format!("CRAM: container header CRC32 mismatch (expected {stored_crc:#010x}, got {computed_crc:#010x})"));
    }
    Ok(ContainerHeader { length, ref_seq_id, starting_pos, num_records })
}

struct Block {
    content_type: u8,
    content_id: i32,
    data: Vec<u8>,
}

fn read_block(data: &[u8], pos: &mut usize, codecs_seen: &mut BTreeSet<String>) -> Result<Block, String> {
    let start = *pos;
    let method = read_u8(data, pos)?;
    let content_type = read_u8(data, pos)?;
    let content_id = read_itf8(data, pos)?;
    let comp_size = usize::try_from(read_itf8(data, pos)?).map_err(|_| "CRAM: negative block compressed size")?;
    let raw_size = usize::try_from(read_itf8(data, pos)?).map_err(|_| "CRAM: negative block raw size")?;
    if raw_size > MAX_BLOCK_BYTES || comp_size > MAX_BLOCK_BYTES {
        return Err(format!("CRAM: block size ({comp_size}/{raw_size}) exceeds limit"));
    }
    let payload = slice_checked(data, pos, comp_size, "CRAM: truncated block payload")?;
    let block_end = *pos;
    let stored_crc = read_u32_le(data, pos)?;
    let computed_crc = crc32(&data[start..block_end]);
    if stored_crc != computed_crc {
        return Err(format!("CRAM: block CRC32 mismatch (expected {stored_crc:#010x}, got {computed_crc:#010x})"));
    }

    let raw = match method {
        0 => {
            codecs_seen.insert("raw".into());
            payload.to_vec()
        }
        1 => {
            codecs_seen.insert("gzip".into());
            gunzip(payload)?
        }
        2 => {
            codecs_seen.insert("bzip2".into());
            crate::codec::bzip2::decompress(payload, raw_size.saturating_add(1)).map_err(|e| format!("CRAM bzip2: {e}"))?
        }
        3 => {
            codecs_seen.insert("lzma".into());
            let lim = raw_size.saturating_add(1);
            if crate::codec::xz::sniff_xz(payload) {
                crate::codec::xz::decompress_xz(payload, lim).map_err(|e| format!("CRAM xz: {e}"))?
            } else {
                crate::codec::xz::decompress_lzma(payload, lim).map_err(|e| format!("CRAM lzma: {e}"))?
            }
        }
        4 => {
            let (out, order) = rans4x8_decompress(payload)?;
            codecs_seen.insert(if order == 0 { "rans0".into() } else { "rans1".into() });
            out
        }
        5 => {
            let (out, _) = rans_nx16_decompress(payload, Some(raw_size))?;
            codecs_seen.insert("rans_nx16".into());
            out
        }
        6 => {
            let (out, _) = arith_decompress(payload, Some(raw_size))?;
            codecs_seen.insert("arith".into());
            out
        }
        7 => {
            let out = fqzcomp_decompress(payload)?;
            codecs_seen.insert("fqzcomp".into());
            out
        }
        8 => {
            let out = tok3_decompress(payload)?;
            codecs_seen.insert("tok3".into());
            out
        }
        _ => return Err(format!("CRAM: unsupported block compression method {method}")),
    };
    if raw.len() != raw_size {
        return Err(format!("CRAM: block decompressed to {} B, expected {raw_size} B", raw.len()));
    }
    Ok(Block { content_type, content_id, data: raw })
}

fn parse_sam_header(data: &[u8], sam: &mut Sam, rg_ids: &mut Vec<String>) -> Result<(), String> {
    if data.len() < 4 {
        return Err("CRAM: SAM header block too short".into());
    }
    let len = i32::from_le_bytes([data[0], data[1], data[2], data[3]]).max(0) as usize;
    let text_bytes = data.get(4..4 + len).ok_or("CRAM: SAM header length exceeds block")?;
    let text = String::from_utf8_lossy(text_bytes);
    for line in text.lines() {
        let line = line.trim_end_matches('\0');
        if line.is_empty() {
            continue;
        }
        if line.starts_with("@SQ") {
            let field = |k: &str| line.split('\t').find_map(|x| x.strip_prefix(k)).unwrap_or("");
            sam.refs.push((field("SN:").into(), field("LN:").parse().unwrap_or(0)));
        } else if line.starts_with("@RG") {
            let id = line.split('\t').find_map(|x| x.strip_prefix("ID:")).unwrap_or("");
            rg_ids.push(id.into());
        }
        sam.header.push(line.into());
    }
    Ok(())
}

// ---------------------------------------------------------------- compression header & codecs

#[derive(Clone, Debug)]
struct HuffmanEntry {
    sym: i32,
    len: u32,
    code: u32,
}

#[derive(Clone, Debug)]
enum Encoding {
    Null,
    External(i32),
    Golomb { offset: i32, m: i32 },
    Huffman { entries: Vec<HuffmanEntry>, max_len: u32 },
    ByteArrayLen { len: Box<Encoding>, val: Box<Encoding> },
    ByteArrayStop { stop: u8, ext_id: i32 },
    Beta { offset: i32, len: u32 },
    Subexp { offset: i32, k: u32 },
    GolombRice { offset: i32, log2_m: u32 },
    Gamma { offset: i32 },
}

fn parse_encoding(data: &[u8], pos: &mut usize) -> Result<Encoding, String> {
    parse_encoding_depth(data, pos, 0)
}

fn parse_encoding_depth(data: &[u8], pos: &mut usize, depth: u8) -> Result<Encoding, String> {
    if depth > MAX_ENCODING_DEPTH {
        return Err("CRAM: encoding nesting depth exceeded".into());
    }
    let codec_id = read_itf8(data, pos)?;
    let plen = usize::try_from(read_itf8(data, pos)?).map_err(|_| "CRAM: negative encoding params length")?;
    let pdata = slice_checked(data, pos, plen, "CRAM: truncated encoding params")?;
    let mut pp = 0usize;
    match codec_id {
        0 => Ok(Encoding::Null),
        1 => Ok(Encoding::External(read_itf8(pdata, &mut pp)?)),
        2 => {
            let offset = read_itf8(pdata, &mut pp)?;
            let m = read_itf8(pdata, &mut pp)?;
            if m <= 0 {
                return Err(format!("CRAM: invalid Golomb M={m}"));
            }
            Ok(Encoding::Golomb { offset, m })
        }
        3 => {
            let nsym = usize::try_from(read_itf8(pdata, &mut pp)?).map_err(|_| "CRAM Huffman: negative symbol count")?;
            if nsym > MAX_HUFF_SYMS {
                return Err(format!("CRAM Huffman: symbol count {nsym} exceeds limit"));
            }
            let mut syms = Vec::with_capacity(nsym.min(4096));
            for _ in 0..nsym {
                syms.push(read_itf8(pdata, &mut pp)?);
            }
            let nlen = usize::try_from(read_itf8(pdata, &mut pp)?).map_err(|_| "CRAM Huffman: negative length count")?;
            if nlen != nsym {
                return Err(format!("CRAM Huffman: symbol count {nsym} != bit-length count {nlen}"));
            }
            let mut pairs = Vec::with_capacity(nsym.min(4096));
            for sym in syms {
                let len = u32::try_from(read_itf8(pdata, &mut pp)?).map_err(|_| "CRAM Huffman: negative bit length")?;
                if len >= 32 {
                    return Err(format!("CRAM Huffman: bit length {len} >= 32"));
                }
                pairs.push((len, sym));
            }
            if pairs.len() > 1 && pairs.iter().any(|&(len, _)| len == 0) {
                return Err("CRAM Huffman: zero bit length in multi-symbol alphabet".into());
            }
            // Canonical Huffman (CRAM v3.0 §11.3): sort by (bit_len, symbol) ascending.
            pairs.sort_by_key(|&(len, sym)| (len, sym));
            let mut entries = Vec::with_capacity(pairs.len());
            let mut code = 0u32;
            let mut prev_len = 0u32;
            let mut max_len = 0u32;
            for (len, sym) in pairs {
                if len > 0 {
                    code = code.checked_shl(len - prev_len).ok_or("CRAM Huffman: canonical code overflow")?;
                    entries.push(HuffmanEntry { sym, len, code });
                    code = code.checked_add(1).ok_or("CRAM Huffman: canonical code overflow")?;
                    prev_len = len;
                    max_len = max_len.max(len);
                } else {
                    entries.push(HuffmanEntry { sym, len: 0, code: 0 });
                }
            }
            Ok(Encoding::Huffman { entries, max_len })
        }
        4 => {
            let len = Box::new(parse_encoding_depth(pdata, &mut pp, depth + 1)?);
            let val = Box::new(parse_encoding_depth(pdata, &mut pp, depth + 1)?);
            Ok(Encoding::ByteArrayLen { len, val })
        }
        5 => {
            let stop = read_u8(pdata, &mut pp)?;
            let ext_id = read_itf8(pdata, &mut pp)?;
            Ok(Encoding::ByteArrayStop { stop, ext_id })
        }
        6 => {
            let offset = read_itf8(pdata, &mut pp)?;
            let len = u32::try_from(read_itf8(pdata, &mut pp)?).map_err(|_| "CRAM BETA: negative bit length")?;
            if len > 32 {
                return Err(format!("CRAM BETA: bit length {len} > 32"));
            }
            Ok(Encoding::Beta { offset, len })
        }
        7 => {
            let offset = read_itf8(pdata, &mut pp)?;
            let k = u32::try_from(read_itf8(pdata, &mut pp)?).map_err(|_| "CRAM SUBEXP: negative k")?;
            if k > 31 {
                return Err(format!("CRAM SUBEXP: invalid k={k}"));
            }
            Ok(Encoding::Subexp { offset, k })
        }
        8 => {
            let offset = read_itf8(pdata, &mut pp)?;
            let log2_m = u32::try_from(read_itf8(pdata, &mut pp)?).map_err(|_| "CRAM GOLOMB_RICE: negative log2_m")?;
            if log2_m > 31 {
                return Err(format!("CRAM GOLOMB_RICE: invalid log2_m={log2_m}"));
            }
            Ok(Encoding::GolombRice { offset, log2_m })
        }
        9 => Ok(Encoding::Gamma { offset: read_itf8(pdata, &mut pp)? }),
        _ => Err(format!("CRAM: unsupported encoding codec {codec_id}")),
    }
}

struct ExtStreams<'a> {
    streams: HashMap<i32, (&'a [u8], usize)>,
}

impl<'a> ExtStreams<'a> {
    fn new(blocks: &HashMap<i32, &'a [u8]>) -> Self {
        Self { streams: blocks.iter().map(|(&id, &b)| (id, (b, 0))).collect() }
    }

    fn read_itf8(&mut self, id: i32) -> Result<i32, String> {
        let (buf, pos) = self.streams.get_mut(&id).ok_or_else(|| format!("CRAM: missing external block {id}"))?;
        read_itf8(buf, pos)
    }

    fn read_u8(&mut self, id: i32) -> Result<u8, String> {
        let (buf, pos) = self.streams.get_mut(&id).ok_or_else(|| format!("CRAM: missing external block {id}"))?;
        read_u8(buf, pos)
    }

    fn read_bytes(&mut self, id: i32, len: usize) -> Result<Vec<u8>, String> {
        if len > MAX_BLOCK_BYTES {
            return Err(format!("CRAM: external read length {len} exceeds limit"));
        }
        let (buf, pos) = self.streams.get_mut(&id).ok_or_else(|| format!("CRAM: missing external block {id}"))?;
        let end = pos.checked_add(len).ok_or_else(|| format!("CRAM: external block {id} length overflow"))?;
        let s = buf.get(*pos..end).ok_or_else(|| format!("CRAM: external block {id} truncated"))?;
        *pos = end;
        Ok(s.to_vec())
    }

    fn read_until(&mut self, id: i32, stop: u8) -> Result<Vec<u8>, String> {
        let (buf, pos) = self.streams.get_mut(&id).ok_or_else(|| format!("CRAM: missing external block {id}"))?;
        let rest = buf.get(*pos..).ok_or_else(|| format!("CRAM: external block {id} truncated"))?;
        let rel = rest.iter().position(|&b| b == stop).ok_or_else(|| format!("CRAM: stop byte {stop:#04x} missing in external block {id}"))?;
        let out = rest[..rel].to_vec();
        *pos += rel + 1;
        Ok(out)
    }
}

impl Encoding {
    fn read_int(&self, core: &mut BitReader, exts: &mut ExtStreams) -> Result<i32, String> {
        match self {
            Encoding::Null => Ok(0),
            Encoding::External(id) => exts.read_itf8(*id),
            Encoding::Beta { offset, len } => {
                let bits = core.read_bits(*len)? as i64;
                Ok((bits - *offset as i64) as i32)
            }
            Encoding::Huffman { entries, max_len } => {
                if entries.is_empty() {
                    return Err("CRAM Huffman: empty table".into());
                }
                if entries.len() == 1 && entries[0].len == 0 {
                    return Ok(entries[0].sym);
                }
                let mut code = 0u32;
                for len in 1..=*max_len {
                    code = (code << 1) | core.read_bit()?;
                    if let Some(e) = entries.iter().find(|e| e.len == len && e.code == code) {
                        return Ok(e.sym);
                    }
                }
                Err("CRAM Huffman: invalid codeword".into())
            }
            Encoding::Subexp { offset, k } => {
                let mut u = 0u32;
                while core.read_bit()? == 1 {
                    u += 1;
                    if u > 31 {
                        return Err("CRAM SUBEXP: unary overflow".into());
                    }
                }
                let n = if u == 0 {
                    core.read_bits(*k)? as i64
                } else {
                    let b = u + *k - 1;
                    if b >= 32 {
                        return Err("CRAM SUBEXP: width overflow".into());
                    }
                    let tail = core.read_bits(b)? as i64;
                    (1i64 << b) | tail
                };
                Ok((n - *offset as i64) as i32)
            }
            Encoding::Golomb { offset, m } => {
                let mut q = 0i64;
                while core.read_bit()? == 1 {
                    q += 1;
                    if q > 1 << 24 {
                        return Err("CRAM GOLOMB: unary overflow".into());
                    }
                }
                let m64 = *m as i64;
                let b = (32 - (*m as u32).leading_zeros()).saturating_sub(1);
                let thresh = (1i64 << (b + 1)) - m64;
                let mut r = core.read_bits(b)? as i64;
                if r >= thresh {
                    r = (r << 1) + core.read_bit()? as i64 - thresh;
                }
                Ok((q * m64 + r - *offset as i64) as i32)
            }
            Encoding::GolombRice { offset, log2_m } => {
                let mut q = 0i64;
                while core.read_bit()? == 1 {
                    q += 1;
                    if q > 1 << 24 {
                        return Err("CRAM GOLOMB_RICE: unary overflow".into());
                    }
                }
                let r = core.read_bits(*log2_m)? as i64;
                Ok(((q << *log2_m) | r) as i32 - *offset)
            }
            Encoding::Gamma { offset } => {
                let mut n = 0u32;
                while core.read_bit()? == 0 {
                    n += 1;
                    if n > 31 {
                        return Err("CRAM GAMMA: overflow".into());
                    }
                }
                let tail = core.read_bits(n)? as i64;
                Ok((((1i64 << n) | tail) - *offset as i64) as i32)
            }
            Encoding::ByteArrayLen { .. } | Encoding::ByteArrayStop { .. } => Err("CRAM: byte-array codec used for integer series".into()),
        }
    }

    fn read_byte(&self, core: &mut BitReader, exts: &mut ExtStreams) -> Result<u8, String> {
        match self {
            Encoding::Null => Ok(0),
            Encoding::External(id) => exts.read_u8(*id),
            _ => Ok(self.read_int(core, exts)? as u8),
        }
    }

    fn read_byte_array(&self, core: &mut BitReader, exts: &mut ExtStreams) -> Result<Vec<u8>, String> {
        match self {
            Encoding::Null => Ok(Vec::new()),
            Encoding::ByteArrayStop { stop, ext_id } => exts.read_until(*ext_id, *stop),
            Encoding::ByteArrayLen { len, val } => {
                let n = usize::try_from(len.read_int(core, exts)?).map_err(|_| "CRAM: negative byte array length")?;
                if n > MAX_READ_LEN {
                    return Err(format!("CRAM: byte array length {n} exceeds limit"));
                }
                match val.as_ref() {
                    Encoding::External(id) => exts.read_bytes(*id, n),
                    other => {
                        let mut v = Vec::with_capacity(n.min(4096));
                        for _ in 0..n {
                            v.push(other.read_byte(core, exts)?);
                        }
                        Ok(v)
                    }
                }
            }
            _ => Err("CRAM: non-byte-array codec used for byte-array series".into()),
        }
    }
}

struct CompressionHeader {
    rn_preserved: bool,
    ap_delta: bool,
    rr_required: bool,
    /// Substitution lookup: `sub_matrix[ref_base_idx][code_0..4] -> substituted ASCII base`.
    sub_matrix: [[u8; 4]; 5],
    /// Tag dictionary: each entry is a list of `(key0, key1, val_type)` triplets.
    td: Vec<Vec<[u8; 3]>>,
    ds: HashMap<[u8; 2], Encoding>,
    tags: HashMap<i32, Encoding>,
}

fn decode_sub_matrix(sm: &[u8; 5]) -> [[u8; 4]; 5] {
    const ALTS: [[u8; 4]; 5] = [
        *b"CGTN", // ref A
        *b"AGTN", // ref C
        *b"ACTN", // ref G
        *b"ACGN", // ref T
        *b"ACGT", // ref N
    ];
    let mut out = ALTS;
    for r in 0..5 {
        let b = sm[r];
        let codes = [(b >> 6) & 3, (b >> 4) & 3, (b >> 2) & 3, b & 3];
        for k in 0..4 {
            out[r][codes[k] as usize] = ALTS[r][k];
        }
    }
    out
}

fn parse_compression_header(data: &[u8]) -> Result<CompressionHeader, String> {
    let mut pos = 0usize;
    let mut ch = CompressionHeader {
        rn_preserved: true,
        ap_delta: true,
        rr_required: true,
        sub_matrix: decode_sub_matrix(&[0x1b; 5]),
        td: Vec::new(),
        ds: HashMap::new(),
        tags: HashMap::new(),
    };

    // 1. Preservation map.
    let pmap_len = usize::try_from(read_itf8(data, &mut pos)?).map_err(|_| "CRAM: bad preservation map size")?;
    let pmap = slice_checked(data, &mut pos, pmap_len, "CRAM: truncated preservation map")?;
    let mut pp = 0usize;
    let pcount = usize::try_from(read_itf8(pmap, &mut pp)?).map_err(|_| "CRAM: bad preservation map count")?;
    if pcount > MAX_MAP_ENTRIES {
        return Err("CRAM: preservation map entry count exceeds limit".into());
    }
    for _ in 0..pcount {
        let key = [read_u8(pmap, &mut pp)?, read_u8(pmap, &mut pp)?];
        match &key {
            b"RN" => ch.rn_preserved = read_u8(pmap, &mut pp)? != 0,
            b"AP" => ch.ap_delta = read_u8(pmap, &mut pp)? != 0,
            b"RR" => ch.rr_required = read_u8(pmap, &mut pp)? != 0,
            b"SM" => {
                let s = slice_checked(pmap, &mut pp, 5, "CRAM: truncated SM")?;
                ch.sub_matrix = decode_sub_matrix(&[s[0], s[1], s[2], s[3], s[4]]);
            }
            b"TD" => {
                let td_len = usize::try_from(read_itf8(pmap, &mut pp)?).map_err(|_| "CRAM: bad TD length")?;
                let td_bytes = slice_checked(pmap, &mut pp, td_len, "CRAM: truncated TD")?;
                let mut start = 0usize;
                for (idx, &b) in td_bytes.iter().enumerate() {
                    if b == 0 {
                        let entry = &td_bytes[start..idx];
                        let mut trips = Vec::with_capacity(entry.len() / 3);
                        for c in entry.chunks_exact(3) {
                            trips.push([c[0], c[1], c[2]]);
                        }
                        ch.td.push(trips);
                        start = idx + 1;
                    }
                }
            }
            _ => {
                // Unknown 1-byte boolean preservation flag (e.g. MD/NM flags).
                let _ = read_u8(pmap, &mut pp)?;
            }
        }
    }

    // 2. Data series encoding map.
    let ds_len = usize::try_from(read_itf8(data, &mut pos)?).map_err(|_| "CRAM: bad DS map size")?;
    let ds_buf = slice_checked(data, &mut pos, ds_len, "CRAM: truncated DS map")?;
    let mut dp = 0usize;
    let dcount = usize::try_from(read_itf8(ds_buf, &mut dp)?).map_err(|_| "CRAM: bad DS map count")?;
    if dcount > MAX_MAP_ENTRIES {
        return Err("CRAM: DS map entry count exceeds limit".into());
    }
    for _ in 0..dcount {
        let key = [read_u8(ds_buf, &mut dp)?, read_u8(ds_buf, &mut dp)?];
        let enc = parse_encoding(ds_buf, &mut dp)?;
        ch.ds.insert(key, enc);
    }

    // 3. Tag encoding map.
    let tag_len = usize::try_from(read_itf8(data, &mut pos)?).map_err(|_| "CRAM: bad tag map size")?;
    let tag_buf = slice_checked(data, &mut pos, tag_len, "CRAM: truncated tag map")?;
    let mut tp = 0usize;
    let tcount = usize::try_from(read_itf8(tag_buf, &mut tp)?).map_err(|_| "CRAM: bad tag map count")?;
    if tcount > MAX_MAP_ENTRIES {
        return Err("CRAM: tag map entry count exceeds limit".into());
    }
    for _ in 0..tcount {
        let key = read_itf8(tag_buf, &mut tp)?;
        let enc = parse_encoding(tag_buf, &mut tp)?;
        ch.tags.insert(key, enc);
    }

    Ok(ch)
}

impl CompressionHeader {
    fn enc(&self, key: &[u8; 2]) -> Result<&Encoding, String> {
        self.ds.get(key).ok_or_else(|| format!("CRAM: missing encoding for data series '{}{}'", key[0] as char, key[1] as char))
    }
}

// ---------------------------------------------------------------- slice header & record decoding

struct SliceHeader {
    ref_seq_id: i32,
    alignment_start: i32,
    alignment_span: i32,
    num_records: i32,
    record_counter: i64,
    num_blocks: i32,
    embedded_ref_block_id: i32,
    ref_md5: [u8; 16],
}

fn parse_slice_header(data: &[u8]) -> Result<SliceHeader, String> {
    let mut pos = 0usize;
    let ref_seq_id = read_itf8(data, &mut pos)?;
    let alignment_start = read_itf8(data, &mut pos)?;
    let alignment_span = read_itf8(data, &mut pos)?;
    let num_records = read_itf8(data, &mut pos)?;
    let record_counter = read_ltf8(data, &mut pos)?;
    let num_blocks = read_itf8(data, &mut pos)?;
    let n_cids = usize::try_from(read_itf8(data, &mut pos)?).map_err(|_| "CRAM: bad slice content_ids count")?;
    if n_cids > MAX_MAP_ENTRIES {
        return Err("CRAM: slice content_ids count exceeds limit".into());
    }
    for _ in 0..n_cids {
        let _ = read_itf8(data, &mut pos)?;
    }
    let embedded_ref_block_id = read_itf8(data, &mut pos)?;
    // 16-byte reference MD5 (followed by optional slice tags).
    let md5_slice = slice_checked(data, &mut pos, 16, "CRAM: slice header truncated before ref MD5")?;
    let mut ref_md5 = [0u8; 16];
    ref_md5.copy_from_slice(md5_slice);
    Ok(SliceHeader { ref_seq_id, alignment_start, alignment_span, num_records, record_counter, num_blocks, embedded_ref_block_id, ref_md5 })
}

fn base_to_sm_idx(b: u8) -> usize {
    match b.to_ascii_uppercase() {
        b'A' => 0,
        b'C' => 1,
        b'G' => 2,
        b'T' | b'U' => 3,
        _ => 4,
    }
}

fn push_cigar(cigar: &mut Vec<(u32, char)>, len: u32, op: char) {
    if len == 0 {
        return;
    }
    if let Some(last) = cigar.last_mut() {
        if last.1 == op {
            last.0 += len;
            return;
        }
    }
    cigar.push((len, op));
}

fn decode_cram_tag(k0: u8, k1: u8, ty: u8, val: &[u8]) -> Result<String, String> {
    let mut raw = Vec::with_capacity(3 + val.len() + 1);
    raw.extend_from_slice(&[k0, k1, ty]);
    raw.extend_from_slice(val);
    if matches!(ty, b'Z' | b'H') && val.last() != Some(&0) {
        raw.push(0);
    }
    let mut decoded = crate::bio_bin::decode_aux(&raw)?;
    decoded.pop().ok_or_else(|| format!("CRAM: failed to decode aux tag {}{}", k0 as char, k1 as char))
}

#[allow(clippy::too_many_arguments)]
fn decode_slice(
    comp: &CompressionHeader,
    slice: &SliceHeader,
    core_data: &[u8],
    ext_blocks: &HashMap<i32, &[u8]>,
    embedded_ref: Option<&[u8]>,
    ref_map: &HashMap<&str, &[u8]>,
    sam_refs: &[(String, u64)],
    rg_ids: &[String],
    out_recs: &mut Vec<SamRec>,
    out_mates: &mut Vec<MateInfo>,
    slice_missing_ref: &mut bool,
) -> Result<(), String> {
    let nrec = usize::try_from(slice.num_records).map_err(|_| "CRAM: negative record count")?;
    if nrec > MAX_RECORDS {
        return Err(format!("CRAM: slice record count {nrec} exceeds limit ({MAX_RECORDS})"));
    }

    // Verify slice reference MD5 (CRAM v3.0 §8.5) whenever a reference sequence is available.
    if slice.ref_seq_id >= 0 && slice.alignment_start >= 1 && slice.alignment_span > 0 && slice.ref_md5 != [0u8; 16] {
        let span = slice.alignment_span as usize;
        let start0 = (slice.alignment_start - 1) as usize;
        let check_md5 = |rs: &[u8]| -> bool {
            let upper: Vec<u8> = rs.iter().map(|b| b.to_ascii_uppercase()).collect();
            md5(&upper) == slice.ref_md5
        };
        if let Some(emb) = embedded_ref {
            let end = span.min(emb.len());
            if !check_md5(&emb[..end]) && !(end + 1 == emb.len() && check_md5(emb)) {
                return Err("CRAM: slice reference MD5 mismatch (embedded reference does not match CRAM)".into());
            }
        } else if let Some(r) = sam_refs
            .get(slice.ref_seq_id as usize)
            .and_then(|(name, _)| ref_map.get(name.as_str()).copied())
        {
            if start0 < r.len() {
                let end = start0.saturating_add(span).min(r.len());
                let matched = check_md5(&r[start0..end]) || (end + 1 == r.len() && check_md5(&r[start0..r.len()]));
                if !matched {
                    return Err("CRAM: slice reference MD5 mismatch (reference sequence does not match CRAM)".into());
                }
            }
        }
    }

    let mut core = BitReader::new(core_data);
    let mut exts = ExtStreams::new(ext_blocks);

    let mut prev_pos = slice.alignment_start;
    let mut recs: Vec<SamRec> = Vec::with_capacity(nrec.min(65_536));
    let mut mates: Vec<MateInfo> = Vec::with_capacity(nrec.min(65_536));
    // Track in-slice downstream mate links: (rec_idx, nf_distance).
    let mut mate_links: Vec<(usize, usize)> = Vec::new();
    let mut has_explicit_name: Vec<bool> = Vec::with_capacity(nrec.min(65_536));
    let mut total_slice_bases = 0usize;

    for rec_i in 0..nrec {
        let bf = comp.enc(b"BF")?.read_int(&mut core, &mut exts)? as u16;
        let cf = comp.enc(b"CF")?.read_int(&mut core, &mut exts)?;
        let ref_id = if slice.ref_seq_id == -2 {
            comp.enc(b"RI")?.read_int(&mut core, &mut exts)?
        } else {
            slice.ref_seq_id
        };
        let rl = usize::try_from(comp.enc(b"RL")?.read_int(&mut core, &mut exts)?).map_err(|_| "CRAM: negative read length")?;
        if rl > MAX_READ_LEN {
            return Err(format!("CRAM: read length {rl} exceeds limit"));
        }
        total_slice_bases = total_slice_bases.saturating_add(rl);
        if total_slice_bases > MAX_BLOCK_BYTES {
            return Err("CRAM: total slice read bases exceed limit".into());
        }
        let ap = comp.enc(b"AP")?.read_int(&mut core, &mut exts)?;
        let align_pos = if comp.ap_delta && slice.ref_seq_id != -2 {
            prev_pos = prev_pos.wrapping_add(ap);
            prev_pos
        } else {
            ap
        };
        let rg = comp.enc(b"RG")?.read_int(&mut core, &mut exts)?;

        let mut qname = if comp.rn_preserved {
            let rn_bytes = comp.enc(b"RN")?.read_byte_array(&mut core, &mut exts)?;
            has_explicit_name.push(true);
            String::from_utf8_lossy(&rn_bytes).trim_end_matches('\0').to_string()
        } else {
            has_explicit_name.push(false);
            format!("r{}", slice.record_counter + rec_i as i64)
        };

        let mut flag = bf;
        let mut mate = MateInfo::default();
        if cf & 0x02 != 0 {
            // Detached mate: preserve RNEXT (NS), PNEXT (NP), and TLEN (TS).
            let mf = comp.enc(b"MF")?.read_int(&mut core, &mut exts)?;
            if mf & 0x01 != 0 {
                flag |= 0x20;
            }
            if mf & 0x02 != 0 {
                flag |= 0x08;
            }
            if !comp.rn_preserved {
                let rn_bytes = comp.enc(b"RN")?.read_byte_array(&mut core, &mut exts)?;
                qname = String::from_utf8_lossy(&rn_bytes).trim_end_matches('\0').to_string();
                *has_explicit_name.last_mut().unwrap() = true;
            }
            let ns = comp.enc(b"NS")?.read_int(&mut core, &mut exts)?;
            let np = comp.enc(b"NP")?.read_int(&mut core, &mut exts)?;
            let ts = comp.enc(b"TS")?.read_int(&mut core, &mut exts)?;
            mate.rnext = if ns >= 0 {
                sam_refs.get(ns as usize).map(|r| r.0.clone()).unwrap_or_else(|| "*".into())
            } else {
                "*".into()
            };
            mate.pnext = if np <= 0 { 0 } else { np as u64 };
            mate.tlen = ts as i64;
        } else if cf & 0x04 != 0 {
            let nf = comp.enc(b"NF")?.read_int(&mut core, &mut exts)?;
            if nf >= 0 {
                mate_links.push((rec_i, nf as usize));
            }
        }

        // Auxiliary tags via TD / TL.
        let mut tags = Vec::new();
        if rg >= 0 {
            if let Some(id) = rg_ids.get(rg as usize) {
                tags.push(format!("RG:Z:{id}"));
            }
        }
        let tl = comp.enc(b"TL")?.read_int(&mut core, &mut exts)?;
        if tl >= 0 {
            if let Some(tag_list) = comp.td.get(tl as usize) {
                for &[k0, k1, ty] in tag_list {
                    let key = ((k0 as i32) << 16) | ((k1 as i32) << 8) | (ty as i32);
                    let enc = comp.tags.get(&key).ok_or_else(|| format!("CRAM: missing tag encoding for {}{}:{}", k0 as char, k1 as char, ty as char))?;
                    let val = enc.read_byte_array(&mut core, &mut exts)?;
                    tags.push(decode_cram_tag(k0, k1, ty, &val)?);
                }
            }
        }

        let rname = if ref_id >= 0 {
            sam_refs.get(ref_id as usize).map(|r| r.0.clone()).unwrap_or_else(|| "*".into())
        } else {
            "*".into()
        };

        let mut cigar = Vec::new();
        let mut seq_bytes = Vec::with_capacity(rl.min(65_536));
        let mut qual = Vec::new();
        let mapq: u8;

        if flag & 0x04 == 0 {
            // Mapped read.
            let fn_count = usize::try_from(comp.enc(b"FN")?.read_int(&mut core, &mut exts)?).map_err(|_| "CRAM: negative feature count")?;
            if fn_count > MAX_FEATS {
                return Err(format!("CRAM: read feature count {fn_count} exceeds limit"));
            }
            enum Feat {
                Sub(u8),
                BaseQual(u8, u8),
                Ins(Vec<u8>),
                Ins1(u8),
                Del(u32),
                Skip(u32),
                SoftClip(Vec<u8>),
                HardClip(u32),
                Pad(u32),
                Bases(Vec<u8>),
                Qual(u8),
                Quals(Vec<u8>),
            }
            let mut feats = Vec::with_capacity(fn_count.min(4096));
            let mut fpos = 0i32;
            for _ in 0..fn_count {
                let fc = comp.enc(b"FC")?.read_byte(&mut core, &mut exts)?;
                let fp = comp.enc(b"FP")?.read_int(&mut core, &mut exts)?;
                fpos = fpos.wrapping_add(fp);
                let kind = match fc {
                    b'X' => Feat::Sub(comp.enc(b"BS")?.read_byte(&mut core, &mut exts)?),
                    b'B' => {
                        let ba = comp.enc(b"BA")?.read_byte(&mut core, &mut exts)?;
                        let qs = comp.enc(b"QS")?.read_byte(&mut core, &mut exts)?;
                        Feat::BaseQual(ba, qs)
                    }
                    b'I' => Feat::Ins(comp.enc(b"IN")?.read_byte_array(&mut core, &mut exts)?),
                    b'i' => Feat::Ins1(comp.enc(b"BA")?.read_byte(&mut core, &mut exts)?),
                    b'D' => Feat::Del(comp.enc(b"DL")?.read_int(&mut core, &mut exts)?.max(0) as u32),
                    b'N' => Feat::Skip(comp.enc(b"RS")?.read_int(&mut core, &mut exts)?.max(0) as u32),
                    b'S' => Feat::SoftClip(comp.enc(b"SC")?.read_byte_array(&mut core, &mut exts)?),
                    b'H' => Feat::HardClip(comp.enc(b"HC")?.read_int(&mut core, &mut exts)?.max(0) as u32),
                    b'P' => Feat::Pad(comp.enc(b"PD")?.read_int(&mut core, &mut exts)?.max(0) as u32),
                    b'b' => Feat::Bases(comp.enc(b"BB")?.read_byte_array(&mut core, &mut exts)?),
                    b'Q' => Feat::Qual(comp.enc(b"QS")?.read_byte(&mut core, &mut exts)?),
                    b'q' => Feat::Quals(comp.enc(b"QQ")?.read_byte_array(&mut core, &mut exts)?),
                    _ => return Err(format!("CRAM: unknown read feature code '{}' ({fc})", fc as char)),
                };
                feats.push((fpos, kind));
            }
            mapq = comp.enc(b"MQ")?.read_int(&mut core, &mut exts)?.clamp(0, 255) as u8;

            // Resolve reference base at 0-based coordinate `rp`.
            let ext_ref_slice = if ref_id >= 0 { ref_map.get(rname.as_str()).copied() } else { None };
            let emb_offset = slice.alignment_start.max(1) as usize - 1;
            let mut ref_base = |rp: usize| -> u8 {
                if let Some(emb) = embedded_ref {
                    if rp >= emb_offset {
                        if let Some(&b) = emb.get(rp - emb_offset) {
                            return b.to_ascii_uppercase();
                        }
                    }
                }
                if let Some(rf) = ext_ref_slice {
                    if let Some(&b) = rf.get(rp) {
                        return b.to_ascii_uppercase();
                    }
                }
                if comp.rr_required {
                    *slice_missing_ref = true;
                }
                b'N'
            };

            let mut qpos = 0usize;
            let mut rpos = align_pos.max(1) as usize - 1;
            let mut qual_overrides: Vec<(usize, u8)> = Vec::new();

            let advance_matches = |target: usize, qpos: &mut usize, rpos: &mut usize, seq_bytes: &mut Vec<u8>, cigar: &mut Vec<(u32, char)>, ref_base: &mut dyn FnMut(usize) -> u8| {
                if target > *qpos {
                    let m = target - *qpos;
                    push_cigar(cigar, m as u32, 'M');
                    for _ in 0..m {
                        seq_bytes.push(ref_base(*rpos));
                        *rpos += 1;
                    }
                    *qpos = target;
                }
            };

            for (fp, feat) in feats {
                let target = fp.max(1) as usize - 1;
                match feat {
                    Feat::Qual(q) => {
                        qual_overrides.push((target, q));
                    }
                    Feat::Quals(qs) => {
                        for (k, q) in qs.into_iter().enumerate() {
                            qual_overrides.push((target + k, q));
                        }
                    }
                    Feat::Sub(bs) => {
                        advance_matches(target, &mut qpos, &mut rpos, &mut seq_bytes, &mut cigar, &mut ref_base);
                        let rb = ref_base(rpos);
                        let sub = comp.sub_matrix[base_to_sm_idx(rb)][(bs & 3) as usize];
                        seq_bytes.push(sub);
                        push_cigar(&mut cigar, 1, 'M');
                        qpos += 1;
                        rpos += 1;
                    }
                    Feat::BaseQual(ba, qs) => {
                        advance_matches(target, &mut qpos, &mut rpos, &mut seq_bytes, &mut cigar, &mut ref_base);
                        seq_bytes.push(ba.to_ascii_uppercase());
                        qual_overrides.push((qpos, qs));
                        push_cigar(&mut cigar, 1, 'M');
                        qpos += 1;
                        rpos += 1;
                    }
                    Feat::Bases(bb) => {
                        advance_matches(target, &mut qpos, &mut rpos, &mut seq_bytes, &mut cigar, &mut ref_base);
                        let n = bb.len();
                        seq_bytes.extend(bb.into_iter().map(|b| b.to_ascii_uppercase()));
                        push_cigar(&mut cigar, n as u32, 'M');
                        qpos += n;
                        rpos += n;
                    }
                    Feat::Ins(ins) => {
                        advance_matches(target, &mut qpos, &mut rpos, &mut seq_bytes, &mut cigar, &mut ref_base);
                        let n = ins.len();
                        seq_bytes.extend(ins.into_iter().map(|b| b.to_ascii_uppercase()));
                        push_cigar(&mut cigar, n as u32, 'I');
                        qpos += n;
                    }
                    Feat::Ins1(ba) => {
                        advance_matches(target, &mut qpos, &mut rpos, &mut seq_bytes, &mut cigar, &mut ref_base);
                        seq_bytes.push(ba.to_ascii_uppercase());
                        push_cigar(&mut cigar, 1, 'I');
                        qpos += 1;
                    }
                    Feat::Del(dl) => {
                        advance_matches(target, &mut qpos, &mut rpos, &mut seq_bytes, &mut cigar, &mut ref_base);
                        push_cigar(&mut cigar, dl, 'D');
                        rpos += dl as usize;
                    }
                    Feat::Skip(rs) => {
                        advance_matches(target, &mut qpos, &mut rpos, &mut seq_bytes, &mut cigar, &mut ref_base);
                        push_cigar(&mut cigar, rs, 'N');
                        rpos += rs as usize;
                    }
                    Feat::SoftClip(sc) => {
                        advance_matches(target, &mut qpos, &mut rpos, &mut seq_bytes, &mut cigar, &mut ref_base);
                        let n = sc.len();
                        seq_bytes.extend(sc.into_iter().map(|b| b.to_ascii_uppercase()));
                        push_cigar(&mut cigar, n as u32, 'S');
                        qpos += n;
                    }
                    Feat::HardClip(hc) => {
                        advance_matches(target, &mut qpos, &mut rpos, &mut seq_bytes, &mut cigar, &mut ref_base);
                        push_cigar(&mut cigar, hc, 'H');
                    }
                    Feat::Pad(pd) => {
                        advance_matches(target, &mut qpos, &mut rpos, &mut seq_bytes, &mut cigar, &mut ref_base);
                        push_cigar(&mut cigar, pd, 'P');
                    }
                }
            }
            advance_matches(rl, &mut qpos, &mut rpos, &mut seq_bytes, &mut cigar, &mut ref_base);

            if cf & 0x01 != 0 {
                let qs_enc = comp.enc(b"QS")?;
                qual = Vec::with_capacity(rl.min(65_536));
                for _ in 0..rl {
                    qual.push(qs_enc.read_byte(&mut core, &mut exts)?);
                }
            } else if !qual_overrides.is_empty() {
                if rl > 4 * 1024 * 1024 {
                    return Err("CRAM quality array exceeds 4 MiB limit".into());
                }
                qual = vec![30u8; rl];
                for (idx, q) in qual_overrides {
                    if idx < rl {
                        qual[idx] = q;
                    }
                }
            }
            if cf & 0x08 != 0 {
                seq_bytes.clear();
            }
        } else {
            // Unmapped read.
            mapq = 0;
            if cf & 0x08 == 0 {
                let ba_enc = comp.enc(b"BA")?;
                for _ in 0..rl {
                    seq_bytes.push(ba_enc.read_byte(&mut core, &mut exts)?.to_ascii_uppercase());
                }
            }
            if cf & 0x01 != 0 {
                let qs_enc = comp.enc(b"QS")?;
                qual = Vec::with_capacity(rl.min(65_536));
                for _ in 0..rl {
                    qual.push(qs_enc.read_byte(&mut core, &mut exts)?);
                }
            }
        }

        // All-255 quality array means missing qualities (`*` in SAM).
        if !qual.is_empty() && qual.iter().all(|&q| q == 255) {
            qual.clear();
        }

        recs.push(SamRec {
            qname,
            flag,
            rname,
            pos: if flag & 0x04 != 0 && align_pos <= 0 { 0 } else { align_pos.max(0) as u64 },
            mapq,
            cigar,
            seq: String::from_utf8_lossy(&seq_bytes).into_owned(),
            qual,
            tags,
        });
        mates.push(mate);
    }

    // Resolve in-slice downstream mate links (`NF`).
    for (i, dist) in mate_links {
        let Some(j) = i.checked_add(dist).and_then(|v| v.checked_add(1)) else {
            continue;
        };
        if j < recs.len() {
            let fi = recs[i].flag;
            let fj = recs[j].flag;
            if fj & 0x10 != 0 {
                recs[i].flag |= 0x20;
            }
            if fj & 0x04 != 0 {
                recs[i].flag |= 0x08;
            }
            if fi & 0x10 != 0 {
                recs[j].flag |= 0x20;
            }
            if fi & 0x04 != 0 {
                recs[j].flag |= 0x08;
            }
            if !has_explicit_name[j] {
                recs[j].qname = recs[i].qname.clone();
            }
            mates[i].rnext = recs[j].rname.clone();
            mates[i].pnext = recs[j].pos;
            mates[j].rnext = recs[i].rname.clone();
            mates[j].pnext = recs[i].pos;
            if (fi & 0x04) == 0 && (fj & 0x04) == 0 && recs[i].rname == recs[j].rname && recs[i].rname != "*" {
                let s1 = recs[i].pos as i64;
                let e1 = s1 + ref_span(&recs[i].cigar).max(1) as i64 - 1;
                let s2 = recs[j].pos as i64;
                let e2 = s2 + ref_span(&recs[j].cigar).max(1) as i64 - 1;
                let left = s1.min(s2);
                let right = e1.max(e2);
                let tlen = right - left + 1;
                mates[i].tlen = if s1 <= s2 { tlen } else { -tlen };
                mates[j].tlen = -mates[i].tlen;
            }
        }
    }

    out_recs.extend(recs);
    out_mates.extend(mates);
    Ok(())
}

// ---------------------------------------------------------------- .crai index & IndexedCram streaming

/// One row of a GA4GH CRAM `.crai` index (6 tab-separated columns).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CraiEntry {
    /// Reference sequence ID (`>= 0` contig index, `-1` unmapped, `-2` multi-ref slice).
    pub ref_id: i32,
    /// 1-based alignment start coordinate (`0` for unmapped).
    pub align_start: i64,
    /// Alignment span on reference (`0` for unmapped).
    pub align_span: i64,
    /// Byte offset of the container header from the start of the `.cram` file.
    pub container_offset: u64,
    /// Byte offset of the slice header block relative to the container body start.
    pub slice_offset: u64,
    /// Byte size of the slice (slice header block + all its data blocks, including CRC32s).
    pub slice_size: u64,
}

/// Parsed or built CRAM `.crai` index.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Crai {
    pub entries: Vec<CraiEntry>,
}

/// Parse a `.crai` index (gzip-compressed as `samtools index` writes it, or plain TSV).
pub fn read_crai(data: &[u8]) -> Result<Crai, String> {
    let raw = gunzip(data)?;
    let text = String::from_utf8_lossy(&raw);
    let mut entries = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 6 {
            return Err(format!("CRAI line {}: expected 6 tab-separated columns, got {}", idx + 1, cols.len()));
        }
        let p_i32 = |c: &str, name: &str| c.parse::<i32>().map_err(|_| format!("CRAI line {}: bad {name} '{c}'", idx + 1));
        let p_i64 = |c: &str, name: &str| c.parse::<i64>().map_err(|_| format!("CRAI line {}: bad {name} '{c}'", idx + 1));
        let p_u64 = |c: &str, name: &str| c.parse::<u64>().map_err(|_| format!("CRAI line {}: bad {name} '{c}'", idx + 1));
        entries.push(CraiEntry {
            ref_id: p_i32(cols[0], "ref_id")?,
            align_start: p_i64(cols[1], "align_start")?,
            align_span: p_i64(cols[2], "align_span")?,
            container_offset: p_u64(cols[3], "container_offset")?,
            slice_offset: p_u64(cols[4], "slice_offset")?,
            slice_size: p_u64(cols[5], "slice_size")?,
        });
    }
    Ok(Crai { entries })
}

/// Serialize a `.crai` index as gzip-compressed 6-column TSV (matching `samtools index`).
pub fn write_crai(crai: &Crai) -> Vec<u8> {
    let mut tsv = String::new();
    for e in &crai.entries {
        tsv.push_str(&format!("{}\t{}\t{}\t{}\t{}\t{}\n", e.ref_id, e.align_start, e.align_span, e.container_offset, e.slice_offset, e.slice_size));
    }
    gzip_stored(tsv.as_bytes())
}

fn read_file_exact<const N: usize>(file: &mut File) -> Result<[u8; N], String> {
    let mut buf = [0u8; N];
    file.read_exact(&mut buf).map_err(|e| format!("CRAM: unexpected EOF ({e})"))?;
    Ok(buf)
}

fn read_file_itf8(file: &mut File, crc_buf: &mut Vec<u8>) -> Result<i32, String> {
    let b0 = read_file_exact::<1>(file)?[0];
    let extra = if b0 & 0x80 == 0 {
        0
    } else if b0 & 0x40 == 0 {
        1
    } else if b0 & 0x20 == 0 {
        2
    } else if b0 & 0x10 == 0 {
        3
    } else {
        4
    };
    let mut raw = [0u8; 5];
    raw[0] = b0;
    if extra > 0 {
        file.read_exact(&mut raw[1..1 + extra]).map_err(|e| format!("CRAM: truncated ITF-8 ({e})"))?;
    }
    crc_buf.extend_from_slice(&raw[..1 + extra]);
    let mut p = 0;
    read_itf8(&raw[..1 + extra], &mut p)
}

fn read_file_ltf8(file: &mut File, crc_buf: &mut Vec<u8>) -> Result<i64, String> {
    let b0 = read_file_exact::<1>(file)?[0];
    let extra = (!b0).leading_zeros() as usize;
    let mut raw = [0u8; 9];
    raw[0] = b0;
    if extra > 0 {
        file.read_exact(&mut raw[1..1 + extra]).map_err(|e| format!("CRAM: truncated LTF-8 ({e})"))?;
    }
    crc_buf.extend_from_slice(&raw[..1 + extra]);
    let mut p = 0;
    read_ltf8(&raw[..1 + extra], &mut p)
}

fn read_container_header_file(file: &mut File) -> Result<ContainerHeader, String> {
    let mut crc_buf = Vec::with_capacity(64);
    let len_bytes = read_file_exact::<4>(file)?;
    crc_buf.extend_from_slice(&len_bytes);
    let length = i32::from_le_bytes(len_bytes);
    let ref_seq_id = read_file_itf8(file, &mut crc_buf)?;
    let starting_pos = read_file_itf8(file, &mut crc_buf)?;
    let _alignment_span = read_file_itf8(file, &mut crc_buf)?;
    let num_records = read_file_itf8(file, &mut crc_buf)?;
    let _record_counter = read_file_ltf8(file, &mut crc_buf)?;
    let _bases = read_file_ltf8(file, &mut crc_buf)?;
    let _num_blocks = read_file_itf8(file, &mut crc_buf)?;
    let num_landmarks = read_file_itf8(file, &mut crc_buf)?;
    if !(0..=1_000_000).contains(&num_landmarks) {
        return Err(format!("CRAM: invalid landmark count {num_landmarks}"));
    }
    for _ in 0..num_landmarks {
        let _ = read_file_itf8(file, &mut crc_buf)?;
    }
    let stored_crc = u32::from_le_bytes(read_file_exact::<4>(file)?);
    let computed_crc = crc32(&crc_buf);
    if stored_crc != computed_crc {
        return Err(format!("CRAM: container header CRC32 mismatch (expected {stored_crc:#010x}, got {computed_crc:#010x})"));
    }
    Ok(ContainerHeader { length, ref_seq_id, starting_pos, num_records })
}

struct BlockHeaderRaw {
    content_type: u8,
    comp_size: usize,
    raw_bytes: Vec<u8>,
}

fn read_block_header_file(file: &mut File) -> Result<BlockHeaderRaw, String> {
    let mut raw_bytes = Vec::with_capacity(24);
    let mc = read_file_exact::<2>(file)?;
    raw_bytes.extend_from_slice(&mc);
    let content_type = mc[1];
    let _content_id = read_file_itf8(file, &mut raw_bytes)?;
    let comp_size = usize::try_from(read_file_itf8(file, &mut raw_bytes)?).map_err(|_| "CRAM: negative block compressed size")?;
    let raw_size = usize::try_from(read_file_itf8(file, &mut raw_bytes)?).map_err(|_| "CRAM: negative block raw size")?;
    if raw_size > MAX_BLOCK_BYTES || comp_size > MAX_BLOCK_BYTES {
        return Err(format!("CRAM: block size ({comp_size}/{raw_size}) exceeds limit"));
    }
    Ok(BlockHeaderRaw { content_type, comp_size, raw_bytes })
}

fn finish_read_block_file(file: &mut File, mut hdr: BlockHeaderRaw, codecs_seen: &mut BTreeSet<String>) -> Result<Block, String> {
    let old = hdr.raw_bytes.len();
    hdr.raw_bytes.resize(old + hdr.comp_size + 4, 0);
    file.read_exact(&mut hdr.raw_bytes[old..]).map_err(|e| format!("CRAM: truncated block payload ({e})"))?;
    let mut pos = 0usize;
    read_block(&hdr.raw_bytes, &mut pos, codecs_seen)
}

/// Build a `.crai` index in a single streaming pass over a CRAM v3.0 / v3.1 file on disk without
/// decompressing `CORE_DATA` or `EXTERNAL_DATA` blocks (seeks over payloads after reading headers).
pub fn build_crai_from_file(path: &str) -> Result<Crai, String> {
    let mut file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let def = read_file_exact::<26>(&mut file)?;
    if &def[0..4] != b"CRAM" {
        return Err("CRAM: bad magic (expected 'CRAM')".into());
    }
    let (major, minor) = (def[4], def[5]);
    if major != 3 || (minor != 0 && minor != 1) {
        return Err(format!("CRAM v{major}.{minor} is not supported (CRAM v3.0 or v3.1 required)"));
    }

    let mut entries = Vec::new();
    let mut dummy_codecs = BTreeSet::new();

    loop {
        let container_offset = file.stream_position().map_err(|e| e.to_string())?;
        if container_offset >= file_len {
            break;
        }
        let ch = read_container_header_file(&mut file)?;
        if ch.ref_seq_id == -1 && ch.starting_pos == 0x0045_4f46 && ch.num_records == 0 {
            break;
        }
        let body_start = file.stream_position().map_err(|e| e.to_string())?;
        let body_len = u64::try_from(ch.length).map_err(|_| "CRAM: negative container length")?;
        let body_end = body_start.checked_add(body_len).ok_or("CRAM: container end overflow")?;
        if body_len == 0 {
            continue;
        }

        // First block of container: FILE_HEADER (0) or COMPRESSION_HEADER (1).
        let b0 = read_block_header_file(&mut file)?;
        if b0.content_type == 0 {
            file.seek(SeekFrom::Start(body_end)).map_err(|e| e.to_string())?;
            continue;
        }
        // Skip COMPRESSION_HEADER payload + CRC32 (no need to decompress it to build CRAI).
        file.seek(SeekFrom::Current((b0.comp_size + 4) as i64)).map_err(|e| e.to_string())?;

        while file.stream_position().map_err(|e| e.to_string())? < body_end {
            let slice_start = file.stream_position().map_err(|e| e.to_string())?;
            let sh_raw = read_block_header_file(&mut file)?;
            if sh_raw.content_type != 2 {
                file.seek(SeekFrom::Current((sh_raw.comp_size + 4) as i64)).map_err(|e| e.to_string())?;
                continue;
            }
            let sh_blk = finish_read_block_file(&mut file, sh_raw, &mut dummy_codecs)?;
            let slice_hdr = parse_slice_header(&sh_blk.data)?;
            let nblocks = slice_hdr.num_blocks.max(0) as usize;
            for _ in 0..nblocks {
                if file.stream_position().map_err(|e| e.to_string())? >= body_end {
                    break;
                }
                let db = read_block_header_file(&mut file)?;
                file.seek(SeekFrom::Current((db.comp_size + 4) as i64)).map_err(|e| e.to_string())?;
            }
            let slice_end = file.stream_position().map_err(|e| e.to_string())?;
            entries.push(CraiEntry {
                ref_id: slice_hdr.ref_seq_id,
                align_start: slice_hdr.alignment_start as i64,
                align_span: slice_hdr.alignment_span as i64,
                container_offset,
                slice_offset: slice_start - body_start,
                slice_size: slice_end - slice_start,
            });
        }
        file.seek(SeekFrom::Start(body_end)).map_err(|e| e.to_string())?;
    }

    Ok(Crai { entries })
}

/// Slice-level random-access CRAM v3.0 / v3.1 reader backed by `.crai`.
///
/// Opening a CRAM with an adjacent `.crai` reads ONLY the SAM file header container; each
/// [`IndexedCram::fetch`] seeks directly to the overlapping container's compression header and
/// only the overlapping slices, leaving all non-overlapping slices untouched on disk.
pub struct IndexedCram {
    pub path: String,
    pub major: u8,
    pub minor: u8,
    pub header: Sam,
    pub rg_ids: Vec<String>,
    pub crai: Crai,
    /// True if the `.crai` index was loaded from disk (false = built by streaming headers).
    pub from_file: bool,
    pub refs: Vec<(String, String)>,
    pub missing_ref_slices: usize,
    pub used_embedded_ref: bool,
    pub codecs_used: BTreeSet<String>,
    /// Cumulative number of slices decoded via `fetch` (proves non-overlapping slices stay uninflated).
    pub slices_decoded: usize,
    file: File,
}

impl IndexedCram {
    /// Open a CRAM v3.0 / v3.1 file using optional external FASTA references `(contig_name, bases)`.
    /// Loads `{path}.crai` (or `{stem}.crai`) when present, else builds the index in one streaming
    /// header-only pass.
    pub fn open(path: &str, fasta_refs: &[(String, String)]) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
        let def = read_file_exact::<26>(&mut file)?;
        if &def[0..4] != b"CRAM" {
            return Err("CRAM: bad magic (expected 'CRAM')".into());
        }
        let (major, minor) = (def[4], def[5]);
        if major != 3 || (minor != 0 && minor != 1) {
            return Err(format!("CRAM v{major}.{minor} is not supported (CRAM v3.0 or v3.1 required)"));
        }

        // Read ONLY the SAM FILE_HEADER container(s) at the start of the file.
        let mut header = Sam::default();
        let mut rg_ids = Vec::new();
        let mut codecs_used = BTreeSet::new();
        loop {
            let pos = file.stream_position().map_err(|e| e.to_string())?;
            if pos >= file_len {
                break;
            }
            let ch = read_container_header_file(&mut file)?;
            if ch.ref_seq_id == -1 && ch.starting_pos == 0x0045_4f46 && ch.num_records == 0 {
                break;
            }
            let body_start = file.stream_position().map_err(|e| e.to_string())?;
            let body_len = u64::try_from(ch.length).map_err(|_| "CRAM: negative container length")?;
            if body_len == 0 {
                continue;
            }
            let b0 = read_block_header_file(&mut file)?;
            if b0.content_type == 0 {
                let blk = finish_read_block_file(&mut file, b0, &mut codecs_used)?;
                parse_sam_header(&blk.data, &mut header, &mut rg_ids)?;
                file.seek(SeekFrom::Start(body_start + body_len)).map_err(|e| e.to_string())?;
                break;
            } else {
                // No SAM header container found before first data container.
                break;
            }
        }

        let mut cands = vec![format!("{path}.crai")];
        if let Some(stem) = path.strip_suffix(".cram") {
            cands.push(format!("{stem}.crai"));
        }
        let (crai, from_file) = match cands.iter().find_map(|c| std::fs::read(c).ok()) {
            Some(bytes) => (read_crai(&bytes)?, true),
            None => (build_crai_from_file(path)?, false),
        };

        Ok(Self {
            path: path.into(),
            major,
            minor,
            header,
            rg_ids,
            crai,
            from_file,
            refs: fasta_refs.to_vec(),
            missing_ref_slices: 0,
            used_embedded_ref: false,
            codecs_used,
            slices_decoded: 0,
            file,
        })
    }

    /// Replace external FASTA references (e.g. when a user opens the matching FASTA afterwards).
    pub fn set_refs(&mut self, fasta_refs: &[(String, String)]) {
        self.refs = fasta_refs.to_vec();
        self.missing_ref_slices = 0;
    }

    /// Fetch alignments overlapping `chrom:[beg, end)` (0-based half-open, matching `IndexedBam`
    /// and `Tabix`), capped at `cap` records. Returns `(records, slices_decoded_this_fetch)`.
    pub fn fetch(&mut self, chrom: &str, beg: i64, end: i64, cap: usize) -> Result<(Vec<SamRec>, usize), String> {
        let rid = self.header.refs.iter().position(|r| r.0 == chrom).ok_or_else(|| format!("no reference {chrom}"))? as i32;
        let mut by_container: BTreeMap<u64, Vec<CraiEntry>> = BTreeMap::new();
        for e in &self.crai.entries {
            let hit = if e.ref_id == -2 {
                true
            } else if e.ref_id == rid {
                let s = e.align_start - 1;
                let span = e.align_span.max(1);
                s < end && s + span > beg
            } else {
                false
            };
            if hit {
                by_container.entry(e.container_offset).or_default().push(e.clone());
            }
        }

        let ref_map: HashMap<&str, &[u8]> = self.refs.iter().map(|(k, v)| (k.as_str(), v.as_bytes())).collect();
        let mut out = Vec::new();
        let mut decoded_here = 0usize;
        self.missing_ref_slices = 0;

        'outer: for (container_offset, entries) in by_container {
            self.file.seek(SeekFrom::Start(container_offset)).map_err(|e| e.to_string())?;
            let _ch = read_container_header_file(&mut self.file)?;
            let body_start = self.file.stream_position().map_err(|e| e.to_string())?;
            let b0_hdr = read_block_header_file(&mut self.file)?;
            if b0_hdr.content_type != 1 {
                return Err(format!("CRAM: expected compression header block (type 1), got {}", b0_hdr.content_type));
            }
            let comp_blk = finish_read_block_file(&mut self.file, b0_hdr, &mut self.codecs_used)?;
            let comp = parse_compression_header(&comp_blk.data)?;

            for e in entries {
                let slice_pos = body_start.checked_add(e.slice_offset).ok_or("CRAM: slice offset overflow")?;
                let slice_sz = usize::try_from(e.slice_size).map_err(|_| "CRAM: slice size overflow")?;
                if slice_sz > MAX_BLOCK_BYTES {
                    return Err(format!("CRAM: slice size {slice_sz} exceeds limit"));
                }
                self.file.seek(SeekFrom::Start(slice_pos)).map_err(|err| err.to_string())?;
                let mut slice_buf = vec![0u8; slice_sz];
                self.file.read_exact(&mut slice_buf).map_err(|err| format!("CRAM: truncated slice ({err})"))?;

                let mut spos = 0usize;
                let mut blocks = Vec::new();
                while spos < slice_buf.len() {
                    blocks.push(read_block(&slice_buf, &mut spos, &mut self.codecs_used)?);
                }
                if blocks.is_empty() || blocks[0].content_type != 2 {
                    return Err("CRAM: CRAI slice offset does not point to MAPPED_SLICE block".into());
                }
                let slice_hdr = parse_slice_header(&blocks[0].data)?;
                let mut core_data: &[u8] = &[];
                let mut ext_blocks: HashMap<i32, &[u8]> = HashMap::new();
                for blk in &blocks[1..] {
                    match blk.content_type {
                        5 => core_data = &blk.data,
                        4 => {
                            ext_blocks.insert(blk.content_id, &blk.data);
                        }
                        _ => {}
                    }
                }
                let embedded_ref = if slice_hdr.embedded_ref_block_id >= 0 {
                    ext_blocks.get(&slice_hdr.embedded_ref_block_id).copied()
                } else {
                    None
                };
                if embedded_ref.is_some() {
                    self.used_embedded_ref = true;
                }

                let mut slice_missing_ref = false;
                let mut slice_recs = Vec::new();
                let mut slice_mates = Vec::new();
                decode_slice(
                    &comp,
                    &slice_hdr,
                    core_data,
                    &ext_blocks,
                    embedded_ref,
                    &ref_map,
                    &self.header.refs,
                    &self.rg_ids,
                    &mut slice_recs,
                    &mut slice_mates,
                    &mut slice_missing_ref,
                )?;
                self.slices_decoded += 1;
                decoded_here += 1;
                if slice_missing_ref {
                    self.missing_ref_slices += 1;
                }

                for r in slice_recs {
                    if r.rname == chrom && r.pos > 0 && r.flag & 4 == 0 {
                        let s = r.pos as i64 - 1;
                        let epos = s + ref_span(&r.cigar).max(1) as i64;
                        if s < end && epos > beg {
                            out.push(r);
                            if out.len() >= cap {
                                break 'outer;
                            }
                        }
                    }
                }
            }
        }

        out.sort_by_key(|r| r.pos);
        Ok((out, decoded_here))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn itf8_and_ltf8_boundaries() {
        // 1-byte (0, 127), 2-byte (128), 3-byte (16384), 4-byte (0x00454f46 "EOF"), 5-byte (-1, i32::MIN).
        let cases: &[(&[u8], i32)] = &[
            (&[0x00], 0),
            (&[0x7f], 127),
            (&[0x80, 0x80], 128),
            (&[0xc0, 0x40, 0x00], 16384),
            (&[0xe0, 0x45, 0x4f, 0x46], 0x0045_4f46),
            (&[0xff, 0xff, 0xff, 0xff, 0x0f], -1),
            (&[0xf8, 0x00, 0x00, 0x00, 0x00], i32::MIN),
        ];
        for &(bytes, want) in cases {
            let mut p = 0;
            assert_eq!(read_itf8(bytes, &mut p).unwrap(), want);
            assert_eq!(p, bytes.len());
        }
        let lcases: &[(&[u8], i64)] = &[
            (&[0x00], 0),
            (&[0x7f], 127),
            (&[0x80, 0x80], 128),
            (&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff], -1),
            (&[0xff, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef], 0x0123_4567_89ab_cdef),
        ];
        for &(bytes, want) in lcases {
            let mut p = 0;
            assert_eq!(read_ltf8(bytes, &mut p).unwrap(), want);
            assert_eq!(p, bytes.len());
        }
    }

    #[test]
    fn sub_matrix_decoding() {
        // Default SM [0x1b; 5] maps 0..3 -> C,G,T,N for ref A.
        let m = decode_sub_matrix(&[0x1b; 5]);
        assert_eq!(m[0], [b'C', b'G', b'T', b'N']);
        // Custom permutation for ref A: T=0, C=1, G=2, N=3 -> (1<<6)|(2<<4)|(0<<2)|3 = 0x63.
        let m2 = decode_sub_matrix(&[0x63, 0x1b, 0x1b, 0x1b, 0x1b]);
        assert_eq!(m2[0], [b'T', b'C', b'G', b'N']);
    }

    #[test]
    fn rejects_corrupt_and_wrong_version() {
        assert!(read_cram(b"NOTCRAM").is_err());
        let mut v2 = vec![0u8; 26];
        v2[..4].copy_from_slice(b"CRAM");
        v2[4] = 2;
        v2[5] = 1;
        assert!(read_cram(&v2).unwrap_err().contains("v2.1"));
    }

    #[test]
    fn interop_python_cram3_all_codecs_and_features() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.work/closing_bio/fixtures");
        if !dir.join("expect.json").exists() {
            return;
        }
        let expect = crate::Json::parse(&std::fs::read_to_string(dir.join("expect.json")).unwrap()).unwrap();
        let ref_fa = crate::bio::read_fasta(&std::fs::read(dir.join("ref.fa")).unwrap()).unwrap();
        let refs: Vec<(String, String)> = ref_fa.into_iter().map(|r| (r.id, r.seq)).collect();

        let check_recs = |got: &[SamRec], want_arr: &crate::Json, label: &str| {
            let want = want_arr.as_array().unwrap();
            assert_eq!(got.len(), want.len(), "{label}: record count");
            for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                assert_eq!(g.qname, w.get("qname").and_then(crate::Json::as_str).unwrap(), "{label}[{i}] qname");
                assert_eq!(g.flag as i64, w.get("flag").and_then(crate::Json::as_i64).unwrap(), "{label}[{i}] flag");
                assert_eq!(g.rname, w.get("rname").and_then(crate::Json::as_str).unwrap(), "{label}[{i}] rname");
                assert_eq!(g.pos as i64, w.get("pos").and_then(crate::Json::as_i64).unwrap(), "{label}[{i}] pos");
                assert_eq!(g.mapq as i64, w.get("mapq").and_then(crate::Json::as_i64).unwrap(), "{label}[{i}] mapq");
                assert_eq!(crate::bio::cigar_string(&g.cigar), w.get("cigar").and_then(crate::Json::as_str).unwrap(), "{label}[{i}] cigar");
                assert_eq!(g.seq, w.get("seq").and_then(crate::Json::as_str).unwrap(), "{label}[{i}] seq");
                let wq: Vec<u8> = w.get("qual").and_then(crate::Json::as_array).unwrap().iter().map(|v| v.as_i64().unwrap() as u8).collect();
                assert_eq!(g.qual, wq, "{label}[{i}] qual");
                let wt: Vec<String> = w.get("tags").and_then(crate::Json::as_array).unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
                assert_eq!(g.tags, wt, "{label}[{i}] tags");
            }
        };

        // 1. Full feature & all-codec (raw, gzip, bzip2, lzma, rans0, rans1) reference-compressed CRAM v3.0.
        let full_bytes = std::fs::read(dir.join("reads_full.cram")).unwrap();
        let full = read_cram_with_refs(&full_bytes, &refs).unwrap();
        assert_eq!((full.major, full.minor), (3, 0));
        assert_eq!(full.missing_ref_slices, 0);
        for c in ["raw", "gzip", "bzip2", "lzma", "rans0", "rans1"] {
            assert!(full.codecs_used.iter().any(|x| x == c), "missing codec {c} in {:?}", full.codecs_used);
        }
        check_recs(&full.sam.recs, expect.get("reads_full").unwrap(), "reads_full");

        // Without external FASTA: gracefully flags missing_ref_slices while preserving coordinates, CIGAR, tags, qualities.
        let no_fa = read_cram_with_refs(&full_bytes, &[]).unwrap();
        assert_eq!(no_fa.missing_ref_slices, 1);
        assert_eq!(no_fa.sam.recs.len(), full.sam.recs.len());
        assert_eq!(no_fa.sam.recs[1].cigar, full.sam.recs[1].cigar);
        assert_eq!(no_fa.sam.recs[0].tags, full.sam.recs[0].tags);

        // summarize() works on CRAM v3.0 directly.
        let sum = crate::bio::summarize("reads_full.cram", &full_bytes).unwrap();
        assert_eq!(sum.get("format").and_then(crate::Json::as_str), Some("CRAM"));
        assert_eq!(sum.get("records").and_then(crate::Json::as_i64), Some(8));
        assert_eq!(sum.get("mapped").and_then(crate::Json::as_i64), Some(6));
        assert_eq!(sum.get("missing_reference").and_then(crate::Json::as_bool), Some(true));

        // Corrupting a byte inside a container/block must fail CRC32 verification.
        let mut tampered = full_bytes.clone();
        tampered[40] ^= 0x01;
        assert!(read_cram(&tampered).is_err(), "tampered CRAM must fail CRC32");

        // 2. Embedded-reference CRAM (no external FASTA needed!).
        let emb_bytes = std::fs::read(dir.join("reads_embedded.cram")).unwrap();
        let emb = read_cram_with_refs(&emb_bytes, &[]).unwrap();
        assert!(emb.used_embedded_ref);
        assert_eq!(emb.missing_ref_slices, 0);
        check_recs(&emb.sam.recs, expect.get("reads_embedded").unwrap(), "reads_embedded");

        // 3. Reference-free CRAM (RR=0, auto-generated read names RN=0, rANS O0 + O1).
        let nr_bytes = std::fs::read(dir.join("reads_noref.cram")).unwrap();
        let nr = read_cram_with_refs(&nr_bytes, &[]).unwrap();
        assert_eq!(nr.missing_ref_slices, 0);
        check_recs(&nr.sam.recs, expect.get("reads_noref").unwrap(), "reads_noref");

        // 4. Genome browser fixture (48 reads + ref_browser.fa).
        let br_fa = crate::bio::read_fasta(&std::fs::read(dir.join("ref_browser.fa")).unwrap()).unwrap();
        let br_refs: Vec<(String, String)> = br_fa.into_iter().map(|r| (r.id, r.seq)).collect();
        let br = read_cram_with_refs(&std::fs::read(dir.join("reads_browser.cram")).unwrap(), &br_refs).unwrap();
        assert_eq!(br.missing_ref_slices, 0);
        assert_eq!(br.sam.recs.len(), 48);

        // 5. rANS 4x8 order-0 & order-1 edge cases (empty, 1..7 B, all 256 byte values, 0x00/0xff runs, RLE wrap).
        if dir.join("rans_edges.json").exists() {
            let rows = crate::Json::parse(&std::fs::read_to_string(dir.join("rans_edges.json")).unwrap()).unwrap();
            for (i, row) in rows.as_array().unwrap().iter().enumerate() {
                let bytes_of = |k: &str| -> Vec<u8> { row.get(k).unwrap().as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as u8).collect() };
                let raw = bytes_of("raw");
                let (d0, o0) = rans4x8_decompress(&bytes_of("o0")).unwrap();
                assert_eq!((o0, d0), (0, raw.clone()), "rANS O0 edge case {i}");
                let (d1, o1) = rans4x8_decompress(&bytes_of("o1")).unwrap();
                assert_eq!((o1, d1), (1, raw), "rANS O1 edge case {i}");
            }
        }
    }

    #[test]
    fn cram31_all_codecs_and_edge_vectors() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.work/final_bio/fixtures");
        if !dir.join("expect_cram31.json").exists() {
            return;
        }
        let bytes_of = |obj: &crate::Json, k: &str| -> Vec<u8> {
            obj.get(k).unwrap().as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as u8).collect()
        };

        // 1. Standalone codec edge cases (Method 5 rANS Nx16, Method 6 Arith, Method 7 FQZcomp, Method 8 tok3).
        let edges = crate::Json::parse(&std::fs::read_to_string(dir.join("codec_edges.json")).unwrap()).unwrap();
        for row in edges.get("streams").unwrap().as_array().unwrap() {
            let label = row.get("label").and_then(crate::Json::as_str).unwrap();
            let raw = bytes_of(row, "raw");
            for key in [
                "rans16_o0_4",
                "rans16_o1_4",
                "rans16_o1_10b_comp",
                "rans16_o0_32",
                "rans16_o1_32",
                "rans16_stripe4",
                "rans16_rle_comp",
                "rans16_rle_raw",
                "rans16_cat_nosz",
                "rans16_pack",
                "rans16_pack_rle",
            ] {
                if row.get(key).is_some() {
                    let comp = bytes_of(row, key);
                    let (dec, _) = rans_nx16_decompress(&comp, Some(raw.len())).unwrap_or_else(|e| panic!("{label}/{key}: {e}"));
                    assert_eq!(dec, raw, "rANS Nx16 mismatch on {label}/{key}");
                }
            }
            for key in [
                "arith_o0",
                "arith_o1",
                "arith_stripe4",
                "arith_rle_comp",
                "arith_rle_raw",
                "arith_cat_nosz",
                "arith_ext_bz2",
                "arith_ext_rans",
                "arith_pack",
                "arith_pack_rle",
            ] {
                if row.get(key).is_some() {
                    let comp = bytes_of(row, key);
                    let (dec, _) = arith_decompress(&comp, Some(raw.len())).unwrap_or_else(|e| panic!("{label}/{key}: {e}"));
                    assert_eq!(dec, raw, "Arith mismatch on {label}/{key}");
                }
            }
        }

        let fqz = edges.get("fqz").unwrap();
        assert_eq!(fqzcomp_decompress(&bytes_of(fqz, "comp")).unwrap(), bytes_of(fqz, "raw"), "FQZcomp standalone edge vector");

        let tok3 = edges.get("tok3").unwrap();
        let tok3_want = bytes_of(tok3, "raw");
        assert_eq!(tok3_decompress(&bytes_of(tok3, "rans")).unwrap(), tok3_want, "tok3 (rANS Nx16) standalone");
        assert_eq!(tok3_decompress(&bytes_of(tok3, "arith")).unwrap(), tok3_want, "tok3 (Arith) standalone");

        // 2. Full CRAM v3.1 file exercising all 4 new codecs in real CRAM v3.1 containers/slices.
        let expect = crate::Json::parse(&std::fs::read_to_string(dir.join("expect_cram31.json")).unwrap()).unwrap();
        let ref_fa = crate::bio::read_fasta(&std::fs::read(dir.join("ref31.fa")).unwrap()).unwrap();
        let refs: Vec<(String, String)> = ref_fa.into_iter().map(|r| (r.id, r.seq)).collect();
        let cram_bytes = std::fs::read(dir.join("cram31_all_codecs.cram")).unwrap();
        let cr = read_cram_with_refs(&cram_bytes, &refs).unwrap();
        assert_eq!((cr.major, cr.minor), (3, 1));
        assert_eq!(cr.missing_ref_slices, 0);
        for c in ["rans_nx16", "arith", "fqzcomp", "tok3"] {
            assert!(cr.codecs_used.iter().any(|x| x == c), "missing CRAM v3.1 codec {c} in {:?}", cr.codecs_used);
        }

        let want = expect.get("cram31_all").unwrap().as_array().unwrap();
        assert_eq!(cr.sam.recs.len(), want.len());
        for (i, (g, w)) in cr.sam.recs.iter().zip(want.iter()).enumerate() {
            assert_eq!(g.qname, w.get("qname").and_then(crate::Json::as_str).unwrap(), "rec[{i}] qname");
            assert_eq!(g.flag as i64, w.get("flag").and_then(crate::Json::as_i64).unwrap(), "rec[{i}] flag");
            assert_eq!(g.rname, w.get("rname").and_then(crate::Json::as_str).unwrap(), "rec[{i}] rname");
            assert_eq!(g.pos as i64, w.get("pos").and_then(crate::Json::as_i64).unwrap(), "rec[{i}] pos");
            assert_eq!(g.mapq as i64, w.get("mapq").and_then(crate::Json::as_i64).unwrap(), "rec[{i}] mapq");
            assert_eq!(crate::bio::cigar_string(&g.cigar), w.get("cigar").and_then(crate::Json::as_str).unwrap(), "rec[{i}] cigar");
            assert_eq!(g.seq, w.get("seq").and_then(crate::Json::as_str).unwrap(), "rec[{i}] seq");
            let wq: Vec<u8> = w.get("qual").and_then(crate::Json::as_array).unwrap().iter().map(|v| v.as_i64().unwrap() as u8).collect();
            assert_eq!(g.qual, wq, "rec[{i}] qual");
        }

        // summarize() reports version 3.1 and all 4 new codecs.
        let sum = crate::bio::summarize("cram31_all_codecs.cram", &cram_bytes).unwrap();
        assert_eq!(sum.get("version").and_then(crate::Json::as_str), Some("3.1"));
        assert_eq!(sum.get("records").and_then(crate::Json::as_i64), Some(want.len() as i64));
    }

    #[test]
    fn crai_indexed_cram_slice_level_streaming() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.work/final_bio/fixtures");
        if !dir.join("multi_slice_v31.cram").exists() {
            return;
        }
        let expect = crate::Json::parse(&std::fs::read_to_string(dir.join("expect_cram31.json")).unwrap()).unwrap();
        let ref_fa = crate::bio::read_fasta(&std::fs::read(dir.join("ref_multi.fa")).unwrap()).unwrap();
        let refs: Vec<(String, String)> = ref_fa.into_iter().map(|r| (r.id, r.seq)).collect();
        let cram_path = dir.join("multi_slice_v31.cram").to_string_lossy().into_owned();
        let total_slices = expect.get("multi_total_slices").and_then(crate::Json::as_i64).unwrap() as usize;

        // 1. Streaming CRAI builder agrees entry-for-entry with Python-written .crai, and write/read round-trips.
        let disk_crai = read_crai(&std::fs::read(format!("{cram_path}.crai")).unwrap()).unwrap();
        let built_crai = build_crai_from_file(&cram_path).unwrap();
        assert_eq!(built_crai, disk_crai, "streaming built .crai must match spec-written .crai");
        assert_eq!(read_crai(&write_crai(&built_crai)).unwrap(), built_crai);
        assert_eq!(built_crai.entries.len(), total_slices);

        // 2. IndexedCram::open reads ONLY SAM header container and .crai (0 slices decoded on open!).
        let mut ic = IndexedCram::open(&cram_path, &refs).unwrap();
        assert!(ic.from_file);
        assert_eq!((ic.major, ic.minor), (3, 1));
        assert_eq!(ic.slices_decoded, 0);

        let full = read_cram_with_refs(&std::fs::read(&cram_path).unwrap(), &refs).unwrap();
        assert_eq!(full.sam.recs.len(), expect.get("multi_total_recs").and_then(crate::Json::as_i64).unwrap() as usize);

        for q in expect.get("queries").unwrap().as_array().unwrap() {
            let chrom = q.get("chrom").and_then(crate::Json::as_str).unwrap();
            let beg = q.get("beg").and_then(crate::Json::as_i64).unwrap();
            let end = q.get("end").and_then(crate::Json::as_i64).unwrap();
            let max_sl = q.get("max_slices").and_then(crate::Json::as_i64).unwrap() as usize;
            let want: Vec<String> = q.get("names").unwrap().as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
            let (recs, decoded_now) = ic.fetch(chrom, beg, end, usize::MAX).unwrap();
            let mut got: Vec<String> = recs.iter().map(|r| r.qname.clone()).collect();
            got.sort();
            assert_eq!(got, want, "CRAI fetch {chrom}:{beg}-{end}");
            assert!(decoded_now <= max_sl && decoded_now < total_slices, "decoded {decoded_now} slices (max {max_sl} of {total_slices})");
            // Verify every fetched record matches the full in-memory CRAM decode byte-for-byte!
            for r in &recs {
                let full_rec = full.sam.recs.iter().find(|x| x.qname == r.qname).unwrap();
                assert_eq!(r, full_rec, "record mismatch for {}", r.qname);
            }
        }
        assert!(ic.slices_decoded < total_slices, "total slices decoded ({}) must stay < total slices ({total_slices})", ic.slices_decoded);

        // 3. Opening without .crai on disk builds index by streaming headers without decoding data blocks.
        let copy_path = std::env::temp_dir().join(format!("md_crai_nofile_{}.cram", std::process::id())).to_string_lossy().into_owned();
        std::fs::copy(&cram_path, &copy_path).unwrap();
        let mut ic2 = IndexedCram::open(&copy_path, &[]).unwrap();
        assert!(!ic2.from_file);
        assert_eq!(ic2.crai, disk_crai);
        let (r_nofa, sl1) = ic2.fetch("chr1", 10150, 10400, usize::MAX).unwrap();
        assert_eq!(sl1, 1);
        assert!(ic2.missing_ref_slices > 0 && !r_nofa.is_empty());
        ic2.set_refs(&refs);
        let (r_fa, sl2) = ic2.fetch("chr1", 10150, 10400, usize::MAX).unwrap();
        assert_eq!(sl2, 1);
        assert_eq!(ic2.missing_ref_slices, 0);
        assert!(!r_fa[0].seq.contains('N'));
        let _ = std::fs::remove_file(&copy_path);
    }
}
