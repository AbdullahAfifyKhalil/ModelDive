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


mod codecs;
mod index;
#[cfg(test)]
mod tests;

pub use codecs::*;
pub use index::*;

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

