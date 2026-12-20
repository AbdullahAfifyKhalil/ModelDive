//! Bioinformatics rounds three & five: random access to big files without loading them (ROADMAP 6v).
//! `Bgzf` reads BGZF blocks from a file at a compressed offset and keeps a virtual offset
//! (SAMv1 §4.1.1: coffset << 16 | uoffset) while streaming; `IndexedBam` opens a BAM's header,
//! loads its `.bai` or `.csi` (for >512 Mb chromosomes) or builds one in a single streaming pass,
//! and fetches a region by inflating only the blocks its chunks cover; `Tabix` does the same for
//! bgzip-compressed text (VCF, GFF, BED) via `.tbi` or `.csi` (with SAMv1 CSI Tabix `aux` metadata);
//! `IndexedCram` (re-exported from `bio::cram`) provides `.crai` slice-level random access for CRAM
//! v3.0/v3.1. `bgzf_text` writes a text as BGZF (stored blocks) for fixtures.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use crate::bio::{crc32, ref_span, Sam, SamRec};
use crate::bio_bin::{bai_chunks, read_bai, reg2bin, Bai};
use crate::readers::inflate::inflate_max;

const MAX_IDX_ITEMS: usize = 1_000_000;
const MAX_BGZF_READ: usize = 256 << 20;

pub use crate::bio::cram::{build_crai_from_file, read_crai, write_crai, Crai, CraiEntry, IndexedCram};

/// Maximum coordinate addressable by standard BAI / TBI (2^29 = 512 Mb).
pub const BAI_MAX_COORD: u64 = 1u64 << 29;

/// A BGZF file read block by block.
pub struct Bgzf {
    f: File,
    /// Compressed offset of the block in `buf`, and of the next block.
    coff: u64,
    next: u64,
    buf: Vec<u8>,
    pos: usize,
    /// Blocks inflated since opening (the "only what the region needs" evidence).
    pub inflated: usize,
    pub len: u64,
}

impl Bgzf {
    pub fn open(path: &str) -> Result<Bgzf, String> {
        let f = File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let len = f.metadata().map(|m| m.len()).unwrap_or(0);
        let mut b = Bgzf { f, coff: 0, next: 0, buf: Vec::new(), pos: 0, inflated: 0, len };
        b.load(0)?;
        Ok(b)
    }

    /// Load the block at compressed offset `c` (empty buffer at end of file).
    fn load(&mut self, c: u64) -> Result<(), String> {
        self.coff = c;
        self.buf.clear();
        self.pos = 0;
        if c + 18 > self.len {
            self.next = self.len;
            return Ok(());
        }
        self.f.seek(SeekFrom::Start(c)).map_err(|e| e.to_string())?;
        let mut h = [0u8; 12];
        self.f.read_exact(&mut h).map_err(|e| e.to_string())?;
        if h[0] != 0x1f || h[1] != 0x8b || h[3] & 4 == 0 {
            return Err(format!("not BGZF at offset {c}"));
        }
        let xlen = u16::from_le_bytes([h[10], h[11]]) as usize;
        let mut x = vec![0u8; xlen];
        self.f.read_exact(&mut x).map_err(|e| e.to_string())?;
        let mut q = 0;
        let mut bs = None;
        while q + 4 <= xlen {
            let sl = u16::from_le_bytes([x[q + 2], x[q + 3]]) as usize;
            if x[q] == b'B' && x[q + 1] == b'C' && sl == 2 && q + 6 <= xlen {
                bs = Some(u16::from_le_bytes([x[q + 4], x[q + 5]]) as usize + 1);
            }
            q += 4 + sl;
        }
        let bs = bs.ok_or("BGZF block without BC field")?;
        let rest = bs.checked_sub(12 + xlen).ok_or("bad BGZF block size")?;
        if rest < 8 {
            return Err("bad BGZF block size (too small for trailer)".into());
        }
        let next = c.checked_add(bs as u64).filter(|&e| e <= self.len).ok_or("truncated BGZF block")?;
        let mut body = vec![0u8; rest];
        self.f.read_exact(&mut body).map_err(|e| format!("truncated BGZF block: {e}"))?;
        let expected_crc = u32::from_le_bytes(body[rest - 8..rest - 4].try_into().unwrap());
        let isize = u32::from_le_bytes(body[rest - 4..].try_into().unwrap()) as usize;
        self.next = next;
        if isize > 0 {
            let block = inflate_max(&body[..rest - 8], isize, 1 << 17).map_err(|e| e.to_string())?;
            if block.len() != isize {
                return Err("BGZF block size mismatch".into());
            }
            if crc32(&block) != expected_crc {
                return Err("BGZF block CRC32 mismatch".into());
            }
            self.buf = block;
            self.inflated += 1;
        } else if expected_crc != 0 {
            return Err("BGZF empty block CRC32 mismatch".into());
        }
        Ok(())
    }

    /// Current virtual offset (at a block's end it is the next block's start, as samtools does).
    pub fn voffset(&self) -> u64 {
        if self.pos >= self.buf.len() && self.next < self.len {
            self.next << 16
        } else {
            (self.coff << 16) | self.pos as u64
        }
    }

    pub fn seek(&mut self, v: u64) -> Result<(), String> {
        if v >> 16 != self.coff || self.buf.is_empty() {
            self.load(v >> 16)?;
        }
        self.pos = (v & 0xffff) as usize;
        Ok(())
    }

    /// Read exactly `n` bytes (None at a clean end of file).
    pub fn read(&mut self, n: usize) -> Result<Option<Vec<u8>>, String> {
        if n > MAX_BGZF_READ {
            return Err(format!("BGZF read of {n} bytes exceeds limit"));
        }
        let mut out = Vec::with_capacity(n.min(65_536));
        while out.len() < n {
            if self.pos >= self.buf.len() {
                if self.next >= self.len {
                    return if out.is_empty() { Ok(None) } else { Err("BGZF ends inside a record".into()) };
                }
                let nx = self.next;
                self.load(nx)?;
                continue;
            }
            let k = (n - out.len()).min(self.buf.len() - self.pos);
            out.extend_from_slice(&self.buf[self.pos..self.pos + k]);
            self.pos += k;
        }
        Ok(Some(out))
    }

    /// One text line without its newline (None at the end).
    pub fn line(&mut self) -> Result<Option<String>, String> {
        let mut out = Vec::new();
        loop {
            if self.pos >= self.buf.len() {
                if self.next >= self.len {
                    return Ok(if out.is_empty() { None } else { Some(String::from_utf8_lossy(&out).into_owned()) });
                }
                let nx = self.next;
                self.load(nx)?;
                continue;
            }
            match self.buf[self.pos..].iter().position(|&b| b == b'\n') {
                Some(k) => {
                    out.extend_from_slice(&self.buf[self.pos..self.pos + k]);
                    self.pos += k + 1;
                    if out.last() == Some(&b'\r') {
                        out.pop();
                    }
                    return Ok(Some(String::from_utf8_lossy(&out).into_owned()));
                }
                None => {
                    out.extend_from_slice(&self.buf[self.pos..]);
                    self.pos = self.buf.len();
                }
            }
        }
    }
}

type Bins = std::collections::HashMap<u32, Vec<(u64, u64)>>;

/// Add one record [beg, end) at virtual offsets [v0, v1) to a reference's bins + linear index.
fn index_add(r: &mut (Bins, Vec<u64>), beg: i64, end: i64, v0: u64, v1: u64) {
    let end = end.max(beg + 1);
    let ch = r.0.entry(reg2bin(beg, end)).or_default();
    match ch.last_mut() {
        Some(c) if c.1 >> 16 == v0 >> 16 || c.1 == v0 => c.1 = v1,
        _ => ch.push((v0, v1)),
    }
    for w in (beg >> 14)..=((end - 1) >> 14) {
        let w = w as usize;
        if r.1.len() <= w {
            r.1.resize(w + 1, 0);
        }
        if r.1[w] == 0 {
            r.1[w] = v0;
        }
    }
}

fn index_finish(refs: Vec<(Bins, Vec<u64>)>) -> Bai {
    let mut out = Vec::with_capacity(refs.len());
    for (bins, mut lin) in refs {
        let mut b: Vec<(u32, Vec<(u64, u64)>)> = bins.into_iter().collect();
        b.sort_by_key(|x| x.0);
        for i in 1..lin.len() {
            if lin[i] == 0 {
                lin[i] = lin[i - 1];
            }
        }
        out.push((b, lin));
    }
    Bai { refs: out }
}

// ---------------------------------------------------------------- CSIv1 index (>512 Mb BAM / VCF / GFF / BED)

/// Number of regular bins in a CSI index of `depth` (metadata pseudo-bin is `csi_bin_limit(depth) + 1`).
pub fn csi_bin_limit(depth: i32) -> u32 {
    if depth < 0 {
        return 0;
    }
    (((1u64 << (3 * (depth + 1) as u32)) - 1) / 7) as u32
}

/// Smallest CSI `depth` (in `5..=10`) whose coordinate span `2^(min_shift + 3*depth)` covers `max_len`.
pub fn csi_depth_for_len(max_len: u64, min_shift: i32) -> i32 {
    let ms = min_shift.clamp(0, 30) as u32;
    for d in 5..=10i32 {
        let shift = ms + 3 * d as u32;
        if shift >= 63 || (1u64 << shift) >= max_len.max(1) {
            return d;
        }
    }
    10
}

/// CSIv1 §3 `reg2bin`: smallest bin containing `[beg, end)` (0-based half-open) for `(min_shift, depth)`.
pub fn reg2bin_csi(beg: i64, end: i64, min_shift: i32, depth: i32) -> u32 {
    let beg = beg.max(0);
    let end = (end - 1).max(beg);
    let mut l = depth;
    let mut s = min_shift;
    let mut t = ((1i64 << (depth * 3)) - 1) / 7;
    while l > 0 {
        if (beg >> s) == (end >> s) {
            return (t + (beg >> s)) as u32;
        }
        l -= 1;
        s += 3;
        t -= 1i64 << (l * 3);
    }
    0
}

/// CSIv1 §3 `reg2bins`: every bin that may overlap `[beg, end)` (0-based half-open) for `(min_shift, depth)`.
pub fn reg2bins_csi(beg: i64, end: i64, min_shift: i32, depth: i32) -> Vec<u32> {
    let beg = beg.max(0);
    let max_pos = 1i64.checked_shl((min_shift + depth * 3) as u32).map(|m| m - 1).unwrap_or(i64::MAX);
    let end = (end - 1).clamp(beg, max_pos);
    let mut bins = Vec::new();
    let mut l = 0i32;
    let mut t = 0i64;
    let mut s = min_shift + depth * 3;
    while l <= depth {
        let b0 = t + (beg >> s);
        let b1 = t + (end >> s);
        for k in b0..=b1 {
            bins.push(k as u32);
        }
        t += 1i64 << (l * 3);
        l += 1;
        s -= 3;
    }
    bins
}

/// One populated bin in a CSIv1 index (`bin`, linear-index `loffset`, and BGZF virtual-offset chunks).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CsiBin {
    pub bin: u32,
    pub loffset: u64,
    pub chunks: Vec<(u64, u64)>,
}

/// SAMv1 / CSIv1 coordinate-sorted index supporting chromosomes >512 Mb (`min_shift`, `depth`,
/// optional Tabix `aux` metadata, and per-reference bins).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Csi {
    pub min_shift: i32,
    pub depth: i32,
    pub aux: Vec<u8>,
    pub refs: Vec<Vec<CsiBin>>,
    pub n_no_coor: Option<u64>,
}

/// Starting `min_shift`-window index covered by CSI bin `bin` at `depth`.
fn csi_bin_start_window(bin: u32, depth: i32) -> Option<u64> {
    let b = bin as u64;
    for l in 0..=depth {
        let t0 = ((1u64 << (3 * l as u32)) - 1) / 7;
        let t1 = ((1u64 << (3 * (l + 1) as u32)) - 1) / 7;
        if b >= t0 && b < t1 {
            return Some((b - t0) << (3 * (depth - l) as u32));
        }
    }
    None
}

/// Upper-bound genomic coordinate covered by any regular bin of reference `rid` in a CSI index.
pub fn csi_ref_max_coord(csi: &Csi, rid: usize) -> u64 {
    let Some(bins) = csi.refs.get(rid) else { return 0 };
    let limit = csi_bin_limit(csi.depth);
    let mut best = 0u64;
    for cb in bins {
        if cb.bin >= limit {
            continue;
        }
        let b = cb.bin as u64;
        for l in 0..=csi.depth {
            let t0 = ((1u64 << (3 * l as u32)) - 1) / 7;
            let t1 = ((1u64 << (3 * (l + 1) as u32)) - 1) / 7;
            if b >= t0 && b < t1 {
                let shift = (csi.min_shift + 3 * (csi.depth - l)) as u32;
                let end = (b - t0 + 1).checked_shl(shift).unwrap_or(u64::MAX);
                best = best.max(end);
                break;
            }
        }
    }
    best
}

/// Encode Tabix metadata into a CSI `aux` byte buffer (SAMv1 CSIv1 §2.1: identical to `.tbi`
/// fields after `TBI\x01` and `n_ref`).
pub fn encode_csi_tabix_aux(conf: &TbiConf, names: &[String]) -> Vec<u8> {
    let mut o = Vec::new();
    for v in [conf.format, conf.col_seq, conf.col_beg, conf.col_end, conf.meta as i32, conf.skip] {
        o.extend(v.to_le_bytes());
    }
    let nm: Vec<u8> = names.iter().flat_map(|n| n.bytes().chain([0])).collect();
    o.extend((nm.len() as i32).to_le_bytes());
    o.extend(nm);
    o
}

/// Parse Tabix metadata (`TbiConf` + sequence names) from a CSI `aux` byte buffer.
pub fn decode_csi_tabix_aux(aux: &[u8]) -> Result<(TbiConf, Vec<String>), String> {
    if aux.len() < 28 {
        return Err("CSI aux: too short for tabix metadata".into());
    }
    let rd = |k: usize| i32::from_le_bytes(aux[4 * k..4 * k + 4].try_into().unwrap());
    let conf = TbiConf { format: rd(0), col_seq: rd(1), col_beg: rd(2), col_end: rd(3), meta: rd(4) as u8, skip: rd(5) };
    let l_nm = rd(6).max(0) as usize;
    let nm = aux.get(28..28 + l_nm).ok_or("CSI aux: truncated sequence names")?;
    let names = nm.split(|&b| b == 0).filter(|s| !s.is_empty()).map(|s| String::from_utf8_lossy(s).into_owned()).collect();
    Ok((conf, names))
}

/// Read a CSIv1 `.csi` file (BGZF/gzip-compressed as `samtools`/`tabix --csi` writes it, or raw).
pub fn read_csi(data: &[u8]) -> Result<Csi, String> {
    let raw;
    let d = if data.starts_with(&[0x1f, 0x8b]) {
        raw = crate::bio::gunzip(data)?;
        &raw[..]
    } else {
        data
    };
    if d.get(..4) != Some(b"CSI\x01") {
        return Err("not a CSI index".into());
    }
    let mut p = 4usize;
    let mut rd = |n: usize| -> Result<&[u8], String> {
        let end = p.checked_add(n).ok_or("CSI index ends early")?;
        let s = d.get(p..end).ok_or("CSI index ends early")?;
        p = end;
        Ok(s)
    };
    let i32_ = |b: &[u8]| i32::from_le_bytes(b.try_into().unwrap());
    let u32_ = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
    let u64_ = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap());

    let min_shift = i32_(rd(4)?);
    let depth = i32_(rd(4)?);
    if !(0..=30).contains(&min_shift) || !(0..=10).contains(&depth) {
        return Err(format!("CSI: invalid parameters min_shift={min_shift}, depth={depth}"));
    }
    let l_aux = i32_(rd(4)?).max(0) as usize;
    let aux = rd(l_aux)?.to_vec();
    let n_ref = i32_(rd(4)?).max(0) as usize;
    if n_ref > MAX_IDX_ITEMS {
        return Err("CSI: too many references".into());
    }

    let mut refs = Vec::with_capacity(n_ref.min(4096));
    for _ in 0..n_ref {
        let n_bin = i32_(rd(4)?).max(0) as usize;
        if n_bin > MAX_IDX_ITEMS {
            return Err("CSI: too many bins".into());
        }
        let mut bins = Vec::with_capacity(n_bin.min(4096));
        for _ in 0..n_bin {
            let bin = u32_(rd(4)?);
            let loffset = u64_(rd(8)?);
            let n_chunk = i32_(rd(4)?).max(0) as usize;
            if n_chunk > MAX_IDX_ITEMS {
                return Err("CSI: too many chunks".into());
            }
            let mut chunks = Vec::with_capacity(n_chunk.min(4096));
            for _ in 0..n_chunk {
                chunks.push((u64_(rd(8)?), u64_(rd(8)?)));
            }
            bins.push(CsiBin { bin, loffset, chunks });
        }
        bins.sort_by_key(|b| b.bin);
        refs.push(bins);
    }
    let n_no_coor = rd(8).ok().map(u64_);
    Ok(Csi { min_shift, depth, aux, refs, n_no_coor })
}

/// Serialize a CSIv1 `.csi` index as BGZF-compressed bytes (matching `samtools`/`tabix --csi`).
pub fn write_csi(csi: &Csi) -> Vec<u8> {
    let mut o = b"CSI\x01".to_vec();
    o.extend(csi.min_shift.to_le_bytes());
    o.extend(csi.depth.to_le_bytes());
    o.extend((csi.aux.len() as i32).to_le_bytes());
    o.extend(&csi.aux);
    o.extend((csi.refs.len() as i32).to_le_bytes());
    for bins in &csi.refs {
        o.extend((bins.len() as i32).to_le_bytes());
        for cb in bins {
            o.extend(cb.bin.to_le_bytes());
            o.extend(cb.loffset.to_le_bytes());
            o.extend((cb.chunks.len() as i32).to_le_bytes());
            for &(a, z) in &cb.chunks {
                o.extend(a.to_le_bytes());
                o.extend(z.to_le_bytes());
            }
        }
    }
    if let Some(n) = csi.n_no_coor {
        o.extend(n.to_le_bytes());
    }
    bgzf_text(&o)
}

/// Merged BGZF virtual-offset chunks that may hold records overlapping `[beg, end)` (0-based)
/// on reference `rid` in a CSIv1 index.
pub fn csi_chunks(csi: &Csi, rid: usize, beg: i64, end: i64) -> Vec<(u64, u64)> {
    let Some(bins) = csi.refs.get(rid) else { return vec![] };
    let limit = csi_bin_limit(csi.depth);
    let beg = beg.max(0);

    // Find `min_off` from the deepest populated ancestor bin covering `beg`.
    let mut min_off = 0u64;
    for l in (0..=csi.depth).rev() {
        let t_l = ((1i64 << (3 * l)) - 1) / 7;
        let shift = csi.min_shift + 3 * (csi.depth - l);
        let anc = (t_l + (beg >> shift)) as u32;
        if let Ok(idx) = bins.binary_search_by_key(&anc, |b| b.bin) {
            min_off = bins[idx].loffset;
            break;
        }
    }

    let mut ch = Vec::new();
    for b in reg2bins_csi(beg, end, csi.min_shift, csi.depth) {
        if b >= limit {
            continue;
        }
        if let Ok(idx) = bins.binary_search_by_key(&b, |x| x.bin) {
            for &c in &bins[idx].chunks {
                if c.1 > min_off {
                    ch.push(c);
                }
            }
        }
    }
    ch.sort();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for c in ch {
        match out.last_mut() {
            Some(l) if c.0 <= l.1 => l.1 = l.1.max(c.1),
            _ => out.push(c),
        }
    }
    out
}

/// Sparse streaming per-reference CSI builder (memory scales with populated bins/windows, not
/// chromosome length, so 2 Gb+ contigs use kilobytes instead of gigabytes).
#[derive(Default, Clone)]
struct CsiRefBuilder {
    bins: HashMap<u32, Vec<(u64, u64)>>,
    lin: BTreeMap<u64, u64>,
}

impl CsiRefBuilder {
    fn add(&mut self, beg: i64, end: i64, v0: u64, v1: u64, min_shift: i32, depth: i32) {
        let beg = beg.max(0);
        let end = end.max(beg + 1);
        let bin = reg2bin_csi(beg, end, min_shift, depth);
        let ch = self.bins.entry(bin).or_default();
        match ch.last_mut() {
            Some(c) if c.1 >> 16 == v0 >> 16 || c.1 == v0 => c.1 = v1,
            _ => ch.push((v0, v1)),
        }
        let w0 = (beg >> min_shift) as u64;
        let w1 = ((end - 1) >> min_shift) as u64;
        for w in w0..=w1 {
            self.lin.entry(w).or_insert(v0);
        }
    }

    fn finish(self, depth: i32) -> Vec<CsiBin> {
        let mut pairs: Vec<(u32, Vec<(u64, u64)>)> = self.bins.into_iter().collect();
        pairs.sort_by_key(|x| x.0);
        pairs
            .into_iter()
            .map(|(bin, chunks)| {
                let w0 = csi_bin_start_window(bin, depth).unwrap_or(0);
                let loffset = self.lin.range(..=w0).next_back().map(|(_, &v)| v).unwrap_or(0);
                CsiBin { bin, loffset, chunks }
            })
            .collect()
    }
}

/// A BAM on disk with its index (`.bai` or `.csi`); only the header and the index stay in memory.
pub struct IndexedBam {
    pub path: String,
    pub header: Sam,
    pub bai: Bai,
    /// CSIv1 index when loaded from `.csi` or streaming-built for a >512 Mb chromosome.
    pub csi: Option<Csi>,
    /// Whether the index was read from a `.bai`/`.csi` file (false = built by streaming).
    pub from_file: bool,
    bg: Bgzf,
    first: u64,
}

impl IndexedBam {
    pub fn open(path: &str) -> Result<IndexedBam, String> {
        let mut bg = Bgzf::open(path)?;
        let rd_i32 = |bg: &mut Bgzf| -> Result<i32, String> { Ok(i32::from_le_bytes(bg.read(4)?.ok_or("BAM ends early")?.try_into().unwrap())) };
        let rd_u32 = |bg: &mut Bgzf| -> Result<u32, String> { Ok(u32::from_le_bytes(bg.read(4)?.ok_or("BAM ends early")?.try_into().unwrap())) };
        if bg.read(4)?.as_deref() != Some(b"BAM\x01") {
            return Err("not a BAM file".into());
        }
        let lt = rd_i32(&mut bg)?.max(0) as usize;
        let text = bg.read(lt)?.ok_or("BAM ends early")?;
        let mut header = Sam { header: String::from_utf8_lossy(&text).lines().filter(|l| !l.trim_matches('\0').is_empty()).map(|l| l.trim_end_matches('\0').to_string()).collect(), ..Default::default() };
        let n = rd_i32(&mut bg)?.max(0) as usize;
        for _ in 0..n {
            let ln = rd_i32(&mut bg)?.max(0) as usize;
            let name = bg.read(ln)?.ok_or("BAM ends early")?;
            let l = rd_u32(&mut bg)? as u64;
            header.refs.push((String::from_utf8_lossy(&name).trim_end_matches('\0').to_string(), l));
        }
        let first = bg.voffset();
        let max_ref_len = header.refs.iter().map(|(_, l)| *l).max().unwrap_or(0);
        let prefer_csi = max_ref_len > BAI_MAX_COORD;

        let mut bai_cands = vec![format!("{path}.bai")];
        let mut csi_cands = vec![format!("{path}.csi")];
        if let Some(p) = path.strip_suffix(".bam") {
            bai_cands.push(format!("{p}.bai"));
            csi_cands.push(format!("{p}.csi"));
        }

        let mut me = IndexedBam { path: path.into(), header, bai: Bai::default(), csi: None, from_file: false, bg, first };
        let csi_bytes = csi_cands.iter().find_map(|c| std::fs::read(c).ok());
        let bai_bytes = bai_cands.iter().find_map(|c| std::fs::read(c).ok());

        if prefer_csi {
            if let Some(d) = csi_bytes {
                me.csi = Some(read_csi(&d)?);
                me.from_file = true;
            } else if let Some(d) = bai_bytes {
                me.bai = read_bai(&d)?;
                me.from_file = true;
            } else {
                let depth = csi_depth_for_len(max_ref_len, 14);
                me.csi = Some(me.build_csi_index(14, depth)?);
            }
        } else if let Some(d) = bai_bytes {
            me.bai = read_bai(&d)?;
            me.from_file = true;
        } else if let Some(d) = csi_bytes {
            me.csi = Some(read_csi(&d)?);
            me.from_file = true;
        } else {
            me.bai = me.build_index()?;
        }
        Ok(me)
    }

    /// One streaming pass over the records (coordinate-sorted BAM) building a CSIv1 index
    /// supporting chromosomes >512 Mb (`min_shift = 14`, `depth >= 6`).
    pub fn build_csi_index(&mut self, min_shift: i32, depth: i32) -> Result<Csi, String> {
        let nref = self.header.refs.len();
        let mut refs: Vec<CsiRefBuilder> = vec![CsiRefBuilder::default(); nref];
        let mut n_no_coor = 0u64;
        self.bg.seek(self.first)?;
        loop {
            let v0 = self.bg.voffset();
            let Some(l) = self.bg.read(4)? else { break };
            let bs = i32::from_le_bytes(l.try_into().unwrap()).max(0) as usize;
            let b = self.bg.read(bs)?.ok_or("BAM ends inside a record")?;
            let v1 = self.bg.voffset();
            if b.len() < 32 {
                return Err("BAM record too short".into());
            }
            let rid = i32::from_le_bytes(b[0..4].try_into().unwrap());
            let pos = i32::from_le_bytes(b[4..8].try_into().unwrap()) as i64;
            if rid < 0 || rid as usize >= nref || pos < 0 {
                n_no_coor += 1;
                continue;
            }
            let (lrn, ncig) = (b[8] as usize, u16::from_le_bytes([b[12], b[13]]) as usize);
            let mut span = 0i64;
            for k in 0..ncig {
                let o = 32 + lrn + 4 * k;
                let x = u32::from_le_bytes(b.get(o..o + 4).ok_or("bad CIGAR")?.try_into().unwrap());
                if matches!(x & 15, 0 | 2 | 3 | 7 | 8) {
                    span += (x >> 4) as i64;
                }
            }
            refs[rid as usize].add(pos, pos + span.max(1), v0, v1, min_shift, depth);
        }
        Ok(Csi { min_shift, depth, aux: Vec::new(), refs: refs.into_iter().map(|r| r.finish(depth)).collect(), n_no_coor: Some(n_no_coor) })
    }

    /// One streaming pass over the records (coordinate-sorted BAM) building the BAI.
    pub fn build_index(&mut self) -> Result<Bai, String> {
        let nref = self.header.refs.len();
        let mut refs: Vec<(Bins, Vec<u64>)> = vec![(Bins::new(), Vec::new()); nref];
        self.bg.seek(self.first)?;
        loop {
            let v0 = self.bg.voffset();
            let Some(l) = self.bg.read(4)? else { break };
            let bs = i32::from_le_bytes(l.try_into().unwrap()).max(0) as usize;
            let b = self.bg.read(bs)?.ok_or("BAM ends inside a record")?;
            let v1 = self.bg.voffset();
            if b.len() < 32 {
                return Err("BAM record too short".into());
            }
            let rid = i32::from_le_bytes(b[0..4].try_into().unwrap());
            let pos = i32::from_le_bytes(b[4..8].try_into().unwrap()) as i64;
            if rid < 0 || rid as usize >= nref || pos < 0 {
                continue;
            }
            let (lrn, ncig) = (b[8] as usize, u16::from_le_bytes([b[12], b[13]]) as usize);
            let mut span = 0i64;
            for k in 0..ncig {
                let o = 32 + lrn + 4 * k;
                let x = u32::from_le_bytes(b.get(o..o + 4).ok_or("bad CIGAR")?.try_into().unwrap());
                if matches!(x & 15, 0 | 2 | 3 | 7 | 8) {
                    span = span.saturating_add((x >> 4) as i64);
                }
            }
            index_add(&mut refs[rid as usize], pos, pos.saturating_add(span.max(1)), v0, v1);
        }
        Ok(index_finish(refs))
    }

    /// Records overlapping `rname:[beg, end)` (0-based), at most `cap`; returns them and the
    /// number of BGZF blocks inflated for this query.
    pub fn fetch(&mut self, rname: &str, beg: i64, end: i64, cap: usize) -> Result<(Vec<SamRec>, usize), String> {
        let rid = self.header.refs.iter().position(|r| r.0 == rname).ok_or_else(|| format!("no reference {rname}"))?;
        let before = self.bg.inflated;
        let mut out = Vec::new();
        let chunks = if let Some(csi) = &self.csi { csi_chunks(csi, rid, beg, end) } else { bai_chunks(&self.bai, rid, beg, end) };
        'c: for (a, z) in chunks {
            self.bg.seek(a)?;
            while self.bg.voffset() < z {
                let Some(l) = self.bg.read(4)? else { break };
                let bs_i32 = i32::from_le_bytes(l[..4].try_into().unwrap());
                let Ok(bs) = usize::try_from(bs_i32) else {
                    return Err("BAM record has negative length".into());
                };
                if bs < 32 {
                    return Err("BAM record shorter than 32-byte header".into());
                }
                let mut rec = l;
                rec.extend(self.bg.read(bs)?.ok_or("BAM ends inside a record")?);
                if rec.len() < 12 {
                    return Err("BAM record truncated".into());
                }
                let rid2 = i32::from_le_bytes(rec[4..8].try_into().unwrap());
                let pos = i32::from_le_bytes(rec[8..12].try_into().unwrap()) as i64;
                // Sorted input: the first record past the region ends the whole query (as htslib).
                if rid2 < 0 || rid2 as usize > rid || (rid2 as usize == rid && pos >= end) {
                    break 'c;
                }
                if rid2 as usize != rid {
                    continue;
                }
                for r in crate::bio_bin::single_record_bam(&self.header, &rec)? {
                    let s = r.pos as i64 - 1;
                    if s < end && s + (ref_span(&r.cigar).max(1) as i64) > beg {
                        out.push(r);
                        if out.len() >= cap {
                            break 'c;
                        }
                    }
                }
            }
        }
        out.sort_by_key(|r| r.pos);
        out.dedup_by(|a, b| a.qname == b.qname && a.pos == b.pos && a.flag == b.flag);
        Ok((out, self.bg.inflated - before))
    }
}

/// Column preset of a tabix index.
#[derive(Clone, Debug, PartialEq)]
pub struct TbiConf {
    /// 0 generic, 1 SAM, 2 VCF; | 0x10000 = zero-based half-open (BED).
    pub format: i32,
    pub col_seq: i32,
    pub col_beg: i32,
    /// 0 = end from the begin (VCF: begin + length of REF).
    pub col_end: i32,
    pub meta: u8,
    pub skip: i32,
}

impl TbiConf {
    pub fn vcf() -> TbiConf {
        TbiConf { format: 2, col_seq: 1, col_beg: 2, col_end: 0, meta: b'#', skip: 0 }
    }
    pub fn gff() -> TbiConf {
        TbiConf { format: 0, col_seq: 1, col_beg: 4, col_end: 5, meta: b'#', skip: 0 }
    }
    pub fn bed() -> TbiConf {
        TbiConf { format: 0x10000, col_seq: 1, col_beg: 2, col_end: 3, meta: b'#', skip: 0 }
    }
    /// (seq, beg0, end0) of a data line, None for meta / malformed lines.
    pub fn span<'a>(&self, line: &'a str) -> Option<(&'a str, i64, i64)> {
        if line.as_bytes().first() == Some(&self.meta) || line.is_empty() {
            return None;
        }
        let f: Vec<&str> = line.split('\t').collect();
        let g = |c: i32| f.get((c - 1).max(0) as usize).copied();
        let seq = g(self.col_seq)?;
        let b: i64 = g(self.col_beg)?.trim().parse().ok()?;
        let beg = if self.format & 0x10000 != 0 { b } else { b - 1 };
        let end = if self.col_end > 0 {
            let e: i64 = g(self.col_end)?.trim().parse().ok()?;
            e
        } else if self.format & 0xffff == 2 {
            let ref_end = beg.saturating_add(f.get(3).map(|r| r.len() as i64).unwrap_or(1).max(1));
            // VCFv4.3 / tabix: honor INFO/END=<1-based-inclusive> for symbolic SVs (<DEL>, <INV>, gVCF blocks).
            let info_end = f
                .get(7)
                .and_then(|info| info.split(';').find_map(|kv| kv.strip_prefix("END=")))
                .and_then(|v| v.trim().parse::<i64>().ok())
                .unwrap_or(ref_end);
            ref_end.max(info_end)
        } else {
            beg + 1
        };
        Some((seq, beg, end.max(beg + 1)))
    }
}

/// A tabix index (sequence names + BAI-style bins / linear index per sequence).
#[derive(Clone, Debug, PartialEq)]
pub struct Tbi {
    pub conf: TbiConf,
    pub names: Vec<String>,
    pub bai: Bai,
}

/// A tabix index as tabix writes it: the TBI bytes BGZF-compressed (here: stored blocks).
pub fn write_tbi(t: &Tbi) -> Vec<u8> {
    bgzf_text(&tbi_bytes(t))
}

fn tbi_bytes(t: &Tbi) -> Vec<u8> {
    let mut o = b"TBI\x01".to_vec();
    for v in [t.names.len() as i32, t.conf.format, t.conf.col_seq, t.conf.col_beg, t.conf.col_end, t.conf.meta as i32, t.conf.skip] {
        o.extend(v.to_le_bytes());
    }
    let nm: Vec<u8> = t.names.iter().flat_map(|n| n.bytes().chain([0])).collect();
    o.extend((nm.len() as i32).to_le_bytes());
    o.extend(nm);
    // The per-sequence part is byte-identical to a BAI after its magic and n_ref.
    o.extend(&crate::bio_bin::write_bai(&t.bai)[8..]);
    o
}

/// Read a `.tbi` (BGZF-compressed as tabix writes it, or raw).
pub fn read_tbi(d: &[u8]) -> Result<Tbi, String> {
    let raw;
    let d = if d.starts_with(&[0x1f, 0x8b]) {
        raw = crate::bio::gunzip(d)?;
        &raw[..]
    } else {
        d
    };
    if d.get(..4) != Some(b"TBI\x01") {
        return Err("not a tabix index".into());
    }
    let i = |k: usize| d.get(4 + 4 * k..8 + 4 * k).map(|b| i32::from_le_bytes(b.try_into().unwrap())).ok_or("tabix index ends early");
    let n = i(0)?.max(0);
    let conf = TbiConf { format: i(1)?, col_seq: i(2)?, col_beg: i(3)?, col_end: i(4)?, meta: i(5)? as u8, skip: i(6)? };
    let l = i(7)?.max(0) as usize;
    let nm = d.get(36..36 + l).ok_or("tabix index ends early")?;
    let names: Vec<String> = nm.split(|&b| b == 0).filter(|s| !s.is_empty()).map(|s| String::from_utf8_lossy(s).into_owned()).collect();
    let mut b = b"BAI\x01".to_vec();
    b.extend(n.to_le_bytes());
    b.extend(&d[36 + l..]);
    let bai = read_bai(&b)?;
    Ok(Tbi { conf, names, bai })
}

/// A bgzip-compressed text file with its tabix (`.tbi`) or CSIv1 (`.csi`) index.
pub struct Tabix {
    pub path: String,
    pub tbi: Tbi,
    /// CSIv1 index when loaded from `.csi` or streaming-built for coordinates >512 Mb.
    pub csi: Option<Csi>,
    /// Meta lines (`#…`) from the top of the file, so fetched lines can be parsed as a file.
    pub meta: Vec<String>,
    pub from_file: bool,
    bg: Bgzf,
}

impl Tabix {
    /// Open `path` (BGZF text); read `path.csi` or `path.tbi` (scanning only leading meta lines),
    /// else build the index with `conf` in one streaming pass (automatically switching to CSIv1 if
    /// any coordinate exceeds 512 Mb).
    pub fn open(path: &str, conf: TbiConf) -> Result<Tabix, String> {
        let bg = Bgzf::open(path)?;
        let mut me = Tabix { path: path.into(), tbi: Tbi { conf: conf.clone(), names: vec![], bai: Bai::default() }, csi: None, meta: vec![], from_file: false, bg };
        let tbi_bytes = std::fs::read(format!("{path}.tbi")).ok();
        let csi_bytes = std::fs::read(format!("{path}.csi")).ok();
        let loaded_csi = match (tbi_bytes.as_ref(), csi_bytes.as_ref()) {
            (None, Some(d)) => Some(read_csi(d)?),
            (Some(_), Some(d)) => {
                let c = read_csi(d)?;
                if c.depth > 5 { Some(c) } else { None }
            }
            _ => None,
        };
        if let Some(csi) = loaded_csi {
            let (aux_conf, names) = decode_csi_tabix_aux(&csi.aux)?;
            me.tbi = Tbi { conf: aux_conf, names, bai: Bai::default() };
            me.csi = Some(csi);
            me.from_file = true;
            me.read_meta()?;
        } else if let Some(d) = tbi_bytes {
            me.tbi = read_tbi(&d)?;
            me.from_file = true;
            me.read_meta()?;
        } else {
            // Check header for >512 Mb contig lengths; if present, streaming-build CSI directly.
            me.read_meta()?;
            let max_hdr = me
                .meta
                .iter()
                .filter_map(|m| {
                    m.strip_prefix("##contig=")
                        .and_then(|rest| rest.split(['<', ',', '>']).find_map(|x| x.strip_prefix("length=")))
                        .and_then(|v| v.parse::<u64>().ok())
                })
                .max()
                .unwrap_or(0);
            if max_hdr > BAI_MAX_COORD {
                let depth = csi_depth_for_len(max_hdr, 14);
                let (names, csi) = me.build_csi(conf.clone(), 14, depth)?;
                me.tbi = Tbi { conf, names, bai: Bai::default() };
                me.csi = Some(csi);
            } else {
                // Build TBI; if a coordinate exceeds 512 Mb mid-stream, upgrade to CSI.
                match me.build_checked(conf.clone())? {
                    Ok(tbi) => me.tbi = tbi,
                    Err(max_coord) => {
                        let depth = csi_depth_for_len(max_coord, 14);
                        let (names, csi) = me.build_csi(conf.clone(), 14, depth)?;
                        me.tbi = Tbi { conf, names, bai: Bai::default() };
                        me.csi = Some(csi);
                    }
                }
            }
        }
        Ok(me)
    }

    /// Read only the leading meta lines (stopping at the first data line after `skip`) so opening a
    /// big tabix-indexed file touches only the header blocks.
    fn read_meta(&mut self) -> Result<(), String> {
        self.bg.seek(0)?;
        self.meta.clear();
        let mut skipped = 0;
        while let Some(line) = self.bg.line()? {
            if skipped < self.tbi.conf.skip {
                skipped += 1;
                continue;
            }
            if line.as_bytes().first() == Some(&self.tbi.conf.meta) {
                self.meta.push(line);
            } else {
                break;
            }
        }
        Ok(())
    }

    /// One streaming pass: meta lines and the index (input sorted by sequence, then begin).
    pub fn build(&mut self, conf: TbiConf) -> Result<Tbi, String> {
        self.bg.seek(0)?;
        self.meta.clear();
        let mut names: Vec<String> = Vec::new();
        let mut refs: Vec<(Bins, Vec<u64>)> = Vec::new();
        let mut skipped = 0;
        loop {
            let v0 = self.bg.voffset();
            let Some(line) = self.bg.line()? else { break };
            let v1 = self.bg.voffset();
            if skipped < conf.skip {
                skipped += 1;
                continue;
            }
            if line.as_bytes().first() == Some(&conf.meta) {
                if names.is_empty() {
                    self.meta.push(line);
                }
                continue;
            }
            let Some((seq, b, e)) = conf.span(&line) else { continue };
            let k = match names.iter().position(|n| n == seq) {
                Some(k) => k,
                None => {
                    names.push(seq.to_string());
                    refs.push((Bins::new(), Vec::new()));
                    names.len() - 1
                }
            };
            index_add(&mut refs[k], b, e, v0, v1);
        }
        Ok(Tbi { conf, names, bai: index_finish(refs) })
    }

    /// Streaming TBI build that aborts early and returns `Err(max_coord)` if any record exceeds 512 Mb.
    fn build_checked(&mut self, conf: TbiConf) -> Result<Result<Tbi, u64>, String> {
        self.bg.seek(0)?;
        self.meta.clear();
        let mut names: Vec<String> = Vec::new();
        let mut refs: Vec<(Bins, Vec<u64>)> = Vec::new();
        let mut skipped = 0;
        let mut overflow_max = 0u64;
        loop {
            let v0 = self.bg.voffset();
            let Some(line) = self.bg.line()? else { break };
            let v1 = self.bg.voffset();
            if skipped < conf.skip {
                skipped += 1;
                continue;
            }
            if line.as_bytes().first() == Some(&conf.meta) {
                if names.is_empty() {
                    self.meta.push(line);
                }
                continue;
            }
            let Some((seq, b, e)) = conf.span(&line) else { continue };
            if e > BAI_MAX_COORD as i64 {
                overflow_max = overflow_max.max(e as u64);
                continue;
            }
            if overflow_max > 0 {
                continue;
            }
            let k = match names.iter().position(|n| n == seq) {
                Some(k) => k,
                None => {
                    names.push(seq.to_string());
                    refs.push((Bins::new(), Vec::new()));
                    names.len() - 1
                }
            };
            index_add(&mut refs[k], b, e, v0, v1);
        }
        if overflow_max > 0 {
            return Ok(Err(overflow_max));
        }
        Ok(Ok(Tbi { conf, names, bai: index_finish(refs) }))
    }

    /// One streaming pass building a CSIv1 index with embedded Tabix `aux` metadata (supports >512 Mb).
    pub fn build_csi(&mut self, conf: TbiConf, min_shift: i32, depth: i32) -> Result<(Vec<String>, Csi), String> {
        self.bg.seek(0)?;
        self.meta.clear();
        let mut names: Vec<String> = Vec::new();
        let mut refs: Vec<CsiRefBuilder> = Vec::new();
        let mut skipped = 0;
        loop {
            let v0 = self.bg.voffset();
            let Some(line) = self.bg.line()? else { break };
            let v1 = self.bg.voffset();
            if skipped < conf.skip {
                skipped += 1;
                continue;
            }
            if line.as_bytes().first() == Some(&conf.meta) {
                if names.is_empty() {
                    self.meta.push(line);
                }
                continue;
            }
            let Some((seq, b, e)) = conf.span(&line) else { continue };
            let k = match names.iter().position(|n| n == seq) {
                Some(k) => k,
                None => {
                    names.push(seq.to_string());
                    refs.push(CsiRefBuilder::default());
                    names.len() - 1
                }
            };
            refs[k].add(b, e, v0, v1, min_shift, depth);
        }
        let aux = encode_csi_tabix_aux(&conf, &names);
        let csi = Csi { min_shift, depth, aux, refs: refs.into_iter().map(|r| r.finish(depth)).collect(), n_no_coor: Some(0) };
        Ok((names, csi))
    }

    /// Data lines overlapping `seq:[beg, end)` (0-based), at most `cap`, and blocks inflated.
    pub fn fetch(&mut self, seq: &str, beg: i64, end: i64, cap: usize) -> Result<(Vec<String>, usize), String> {
        let Some(rid) = self.tbi.names.iter().position(|n| n == seq) else { return Ok((vec![], 0)) };
        let before = self.bg.inflated;
        let mut out = Vec::new();
        let mut seen_voff: HashSet<u64> = HashSet::new();
        let chunks = if let Some(csi) = &self.csi { csi_chunks(csi, rid, beg, end) } else { bai_chunks(&self.tbi.bai, rid, beg, end) };
        let mut seen_seq = false;
        'c: for (a, z) in chunks {
            self.bg.seek(a)?;
            while self.bg.voffset() < z {
                let v0 = self.bg.voffset();
                let Some(line) = self.bg.line()? else { break };
                if let Some((s, b, e)) = self.tbi.conf.span(&line) {
                    if s != seq {
                        let s_rid = self.tbi.names.iter().position(|n| n == s);
                        if seen_seq || s_rid.is_some_and(|r| r > rid) {
                            break 'c;
                        }
                        // Still scanning tail of an earlier contig inside the same BGZF block.
                        continue;
                    }
                    seen_seq = true;
                    if b >= end {
                        break 'c;
                    }
                    if e > beg && seen_voff.insert(v0) {
                        out.push(line);
                        if out.len() >= cap {
                            break 'c;
                        }
                    }
                }
            }
        }
        Ok((out, self.bg.inflated - before))
    }
}

/// A text as BGZF (stored blocks of at most 60 000 bytes + the EOF block), as bgzip would frame it.
pub fn bgzf_text(t: &[u8]) -> Vec<u8> {
    let mut o = Vec::new();
    for c in t.chunks(60000) {
        o.extend(crate::bio::bgzf_block_pub(c));
    }
    o.extend(crate::bio::bgzf_block_pub(&[]));
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bio::{write_bam, SamRec};

    fn tmp(name: &str) -> String {
        let d = std::env::temp_dir().join(format!("md_bioidx_{}_{name}", std::process::id()));
        d.to_string_lossy().into_owned()
    }

    #[test]
    fn indexed_bam_matches_in_memory_fetch() {
        let mut s = Sam { refs: vec![("chr1".into(), 2_000_000), ("chr2".into(), 50_000)], ..Default::default() };
        for i in 0..40_000u64 {
            let (c, p) = if i < 36_000 { ("chr1", 1 + i * 50) } else { ("chr2", 1 + (i - 36_000) * 10) };
            s.recs.push(SamRec { qname: format!("r{i}"), flag: 0, rname: c.into(), pos: p, mapq: 60, cigar: vec![(100, 'M')], seq: "ACGT".repeat(25), qual: vec![30; 100], tags: vec![] });
        }
        let bam = write_bam(&s);
        let path = tmp("a.bam");
        std::fs::write(&path, &bam).unwrap();
        let mut ib = IndexedBam::open(&path).unwrap();
        assert!(!ib.from_file);
        assert_eq!(ib.bai, crate::bio_bin::build_bai(&bam).unwrap(), "streaming index equals in-memory index");
        let (a, blocks) = ib.fetch("chr1", 1_000_000, 1_001_000, usize::MAX).unwrap();
        let (b, _) = crate::bio_bin::bam_fetch(&bam, &ib.bai, "chr1", 1_000_000, 1_001_000).unwrap();
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len(), 21); // 0-based starts 999 950 … 1 000 950 overlap
        let total = crate::bio_bin::bgzf_blocks(&bam).unwrap().len();
        assert!(blocks <= 3 && total > 100, "{blocks} of {total}");
        let (c, _) = ib.fetch("chr2", 0, 100, usize::MAX).unwrap();
        assert_eq!(c.len(), 10);
        // With a .bai file next to it.
        std::fs::write(format!("{path}.bai"), crate::bio_bin::write_bai(&ib.bai)).unwrap();
        let ib2 = IndexedBam::open(&path).unwrap();
        assert!(ib2.from_file && ib2.bai == ib.bai);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(format!("{path}.bai"));
    }

    #[test]
    fn tabix_vcf_and_bed_round_trip() {
        let mut t = String::from("##fileformat=VCFv4.3\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n");
        for c in ["chr1", "chr2"] {
            for p in (1..200_000).step_by(37) {
                t += &format!("{c}\t{p}\t.\tAC\tA\t50\tPASS\tDP=10\n");
            }
        }
        let path = tmp("v.vcf.gz");
        std::fs::write(&path, bgzf_text(t.as_bytes())).unwrap();
        let mut tb = Tabix::open(&path, TbiConf::vcf()).unwrap();
        assert_eq!(tb.tbi.names, vec!["chr1", "chr2"]);
        assert_eq!(tb.meta.len(), 2);
        let (l, blocks) = tb.fetch("chr2", 99_999, 100_400, 1000).unwrap();
        let want = (1..200_000).step_by(37).filter(|p| p + 1 > 99_999 && (*p as i64 - 1) < 100_400).count();
        assert_eq!(l.len(), want);
        assert!(blocks <= 2, "{blocks}");
        let tbi = write_tbi(&tb.tbi);
        assert_eq!(read_tbi(&tbi).unwrap(), tb.tbi);
        let mut vcf = tb.meta.join("\n") + "\n";
        vcf += &l.join("\n");
        assert_eq!(crate::bio::read_vcf(vcf.as_bytes()).unwrap().vars.len(), want);
        let _ = std::fs::remove_file(&path);
        assert_eq!(TbiConf::bed().span("c\t10\t20"), Some(("c", 10, 20)));
        assert_eq!(TbiConf::gff().span("c\ts\tgene\t10\t20\t.\t+\t.\tID=a"), Some(("c", 9, 20)));
    }

    /// Independent Python stdlib (real zlib deflate level 6) fixtures written straight from
    /// SAMv1 / tabix / VCFv4.3 §6 (`native/.work/bio3/scripts/mk_interop.py`); skipped when absent.
    #[test]
    fn interop_python_bam_bai_tbi_bcf() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.work/bio3/interop");
        let Ok(exp_txt) = std::fs::read_to_string(dir.join("expect.json")) else {
            eprintln!("skipping: no bio3 interop fixtures");
            return;
        };
        let exp = crate::Json::parse(&exp_txt).unwrap();
        // 1. BAM + BAI (deflate level 6)
        let bam_path = dir.join("py.bam").to_string_lossy().into_owned();
        let bam_bytes = std::fs::read(&bam_path).unwrap();
        let full = crate::bio::read_bam(&bam_bytes).unwrap();
        let b_exp = exp.get("bam").unwrap();
        assert_eq!(full.recs.len() as i64, b_exp.get("n").and_then(crate::Json::as_i64).unwrap());
        let first = b_exp.get("first").unwrap();
        let r0 = &full.recs[0];
        assert_eq!(r0.qname, first.get("name").and_then(crate::Json::as_str).unwrap());
        assert_eq!(r0.pos as i64, first.get("pos1").and_then(crate::Json::as_i64).unwrap());
        assert_eq!(r0.flag as i64, first.get("flag").and_then(crate::Json::as_i64).unwrap());
        assert_eq!(r0.mapq as i64, first.get("mapq").and_then(crate::Json::as_i64).unwrap());
        assert_eq!(r0.seq, first.get("seq").and_then(crate::Json::as_str).unwrap());
        assert_eq!(crate::bio::cigar_string(&r0.cigar), first.get("cigar").and_then(crate::Json::as_str).unwrap());
        let nm = format!("NM:i:{}", first.get("nm").and_then(crate::Json::as_i64).unwrap());
        assert!(r0.tags.contains(&nm), "{:?}", r0.tags);
        assert!(r0.tags.contains(&"RG:Z:grp1".to_string()), "{:?}", r0.tags);
        let total_blocks = crate::bio_bin::bgzf_blocks(&bam_bytes).unwrap().len();
        let mut ib = IndexedBam::open(&bam_path).unwrap();
        assert!(ib.from_file, "py.bam.bai should be loaded from disk");
        let rebuilt = ib.build_index().unwrap();
        for q in b_exp.get("queries").and_then(crate::Json::as_array).unwrap() {
            let rname = q.get("ref").and_then(crate::Json::as_str).unwrap();
            let beg = q.get("beg").and_then(crate::Json::as_i64).unwrap();
            let end = q.get("end").and_then(crate::Json::as_i64).unwrap();
            let want: Vec<String> = q.get("names").and_then(crate::Json::as_array).unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
            let (recs, used) = ib.fetch(rname, beg, end, usize::MAX).unwrap();
            let mut got: Vec<String> = recs.iter().map(|r| r.qname.clone()).collect();
            got.sort();
            assert_eq!(got, want, "BAI query {rname}:{beg}-{end}");
            assert!(used < total_blocks, "inflated {used} of {total_blocks} blocks");
            // Streaming-rebuilt BAI agrees with the Python-written .bai.
            let (recs2, _) = crate::bio_bin::bam_fetch(&bam_bytes, &rebuilt, rname, beg, end).unwrap();
            let mut got2: Vec<String> = recs2.iter().map(|r| r.qname.clone()).collect();
            got2.sort();
            assert_eq!(got2, want, "rebuilt BAI {rname}:{beg}-{end}");
        }
        // 2. bgzip VCF + TBI (deflate level 6)
        let vcf_path = dir.join("py.vcf.gz").to_string_lossy().into_owned();
        let mut tb = Tabix::open(&vcf_path, TbiConf::vcf()).unwrap();
        assert!(tb.from_file, "py.vcf.gz.tbi should be loaded from disk");
        assert!(tb.bg.inflated <= 2, "Tabix::open with .tbi should only inflate header blocks, inflated {}", tb.bg.inflated);
        let v_exp = exp.get("vcf").unwrap();
        let v_full = crate::bio::read_vcf(&std::fs::read(&vcf_path).unwrap()).unwrap();
        assert_eq!(v_full.vars.len() as i64, v_exp.get("n").and_then(crate::Json::as_i64).unwrap());
        let vq = v_exp.get("query").unwrap();
        let (lines, used) = tb.fetch(vq.get("ref").and_then(crate::Json::as_str).unwrap(), vq.get("beg").and_then(crate::Json::as_i64).unwrap(), vq.get("end").and_then(crate::Json::as_i64).unwrap(), usize::MAX).unwrap();
        let mut text = tb.meta.join("\n") + "\n";
        text += &lines.join("\n");
        let parsed = crate::bio::read_vcf(text.as_bytes()).unwrap();
        let mut got_pos: Vec<i64> = parsed.vars.iter().map(|v| v.pos as i64).collect();
        got_pos.sort();
        let want_pos: Vec<i64> = vq.get("pos").and_then(crate::Json::as_array).unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        assert_eq!(got_pos, want_pos);
        assert!(used <= 2, "TBI query inflated {used} blocks");
        // 3. BCF 2.2 (deflate level 6)
        let bcf = crate::bio_bin::read_bcf(&std::fs::read(dir.join("py.bcf")).unwrap()).unwrap();
        let bvars = exp.get("bcf").and_then(crate::Json::as_array).unwrap();
        assert_eq!(bcf.vars.len(), bvars.len());
        assert_eq!(bcf.samples, vec!["s1", "s2"]);
        for (got, want) in bcf.vars.iter().zip(bvars) {
            assert_eq!(got.chrom, want.get("chrom").and_then(crate::Json::as_str).unwrap());
            assert_eq!(got.pos as i64, want.get("pos").and_then(crate::Json::as_i64).unwrap());
            assert_eq!(got.id, want.get("id").and_then(crate::Json::as_str).unwrap());
            assert_eq!(got.filter, want.get("filter").and_then(crate::Json::as_str).unwrap());
            assert!((got.qual.unwrap() - want.get("qual").and_then(crate::Json::as_f64).unwrap()).abs() < 1e-4);
            let dp = got.info.iter().find(|(k, _)| k == "DP").unwrap().1.parse::<i64>().unwrap();
            assert_eq!(dp, want.get("dp").and_then(crate::Json::as_i64).unwrap());
            let af = got.info.iter().find(|(k, _)| k == "AF").unwrap().1.parse::<f64>().unwrap();
            assert!((af - want.get("af").and_then(crate::Json::as_f64).unwrap()).abs() < 1e-3);
            let gts: Vec<String> = want.get("gt").and_then(crate::Json::as_array).unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
            let gqs: Vec<i64> = want.get("gq").and_then(crate::Json::as_array).unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
            for s in 0..2 {
                assert_eq!(got.samples[s], format!("{}:{}", gts[s], gqs[s]));
            }
        }
    }

    /// Scale benchmark on `native/.work/bio3/big.bam` (~915 MB, 2 Gb chr1); run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn big_bam_scale_benchmark() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.work/bio3");
        let path = dir.join("big.bam").to_string_lossy().into_owned();
        let meta = std::fs::metadata(&path).expect("big.bam missing");
        let bai_path = format!("{path}.bai");
        let _ = std::fs::remove_file(&bai_path);
        let t0 = std::time::Instant::now();
        let ib = IndexedBam::open(&path).unwrap();
        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(!ib.from_file);
        let total_blocks = ib.bg.inflated;
        let bai_bytes = crate::bio_bin::write_bai(&ib.bai);
        std::fs::write(&bai_path, &bai_bytes).unwrap();
        let t1 = std::time::Instant::now();
        let mut ib2 = IndexedBam::open(&path).unwrap();
        let open_bai_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert!(ib2.from_file);
        println!("big.bam: {} bytes ({:.1} MB), {} BGZF blocks, bai {} bytes", meta.len(), meta.len() as f64 / 1e6, total_blocks, bai_bytes.len());
        println!("stream-build BAI: {:.1} ms; open with .bai: {:.2} ms", build_ms, open_bai_ms);
        for (beg, end) in [(100_000i64, 120_000), (500_000_000, 500_020_000), (1_000_000_000, 1_000_020_000), (1_995_000_000, 1_995_020_000)] {
            let tq = std::time::Instant::now();
            let (recs, used) = ib2.fetch("chr1", beg, end, usize::MAX).unwrap();
            let qms = tq.elapsed().as_secs_f64() * 1000.0;
            println!("query chr1:{beg}-{end}: {} reads, {} blocks inflated, {:.3} ms", recs.len(), used, qms);
            assert!(!recs.is_empty());
            assert!(used <= 3, "inflated {used} blocks");
        }
    }

    #[test]
    fn csi_binning_and_roundtrip_past_512mb() {
        // At (min_shift=14, depth=5), CSI binning matches BAI reg2bin/reg2bins identically.
        for (b, e) in [(0i64, 1), (0, 1 << 26), (100_000, 100_100), (500_000_000, 500_020_000), (16_383, 16_385)] {
            assert_eq!(reg2bin_csi(b, e, 14, 5), reg2bin(b, e), "reg2bin_csi({b},{e})");
            assert_eq!(reg2bins_csi(b, e, 14, 5), crate::bio_bin::reg2bins(b, e), "reg2bins_csi({b},{e})");
        }
        assert_eq!(csi_bin_limit(5), 37449);
        assert_eq!(csi_bin_limit(6), 299593);
        assert_eq!(csi_depth_for_len(500_000_000, 14), 5);
        assert_eq!(csi_depth_for_len(2_000_000_000, 14), 6);
        assert_eq!(csi_depth_for_len(10_000_000_000, 14), 7);

        // Coordinates well past 512 Mb (1.5 Gb & 2.5 Gb) map cleanly into valid depth=6 bins.
        for (b, e) in [(1_500_000_000i64, 1_500_000_100), (2_500_000_000, 2_500_050_000)] {
            let bin = reg2bin_csi(b, e, 14, 6);
            assert!(bin < csi_bin_limit(6), "bin {bin} must be < limit");
            let bins = reg2bins_csi(b, e, 14, 6);
            assert!(bins.contains(&bin), "reg2bins_csi must contain reg2bin_csi({b},{e})={bin}");
        }

        // CSI write/read and Tabix aux round-trip.
        let aux = encode_csi_tabix_aux(&TbiConf::vcf(), &["chrGiant".into(), "chrHuge".into()]);
        let (c2, n2) = decode_csi_tabix_aux(&aux).unwrap();
        assert_eq!(c2, TbiConf::vcf());
        assert_eq!(n2, vec!["chrGiant", "chrHuge"]);
        let csi = Csi {
            min_shift: 14,
            depth: 6,
            aux,
            refs: vec![vec![CsiBin { bin: reg2bin_csi(1_500_000_000, 1_500_000_100, 14, 6), loffset: 1234 << 16, chunks: vec![(1234 << 16, 1500 << 16)] }], vec![]],
            n_no_coor: Some(0),
        };
        assert_eq!(read_csi(&write_csi(&csi)).unwrap(), csi);
    }

    #[test]
    fn interop_python_csi_bam_vcf_bed_past_512mb() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.work/final_bio/fixtures");
        if !dir.join("expect_csi.json").exists() {
            return;
        }
        let exp = crate::Json::parse(&std::fs::read_to_string(dir.join("expect_csi.json")).unwrap()).unwrap();

        // 1. BAM + .csi at 1.5 Gb .. 1.95 Gb
        let bam_path = dir.join("big_coord.bam").to_string_lossy().into_owned();
        let bam_exp = exp.get("bam").unwrap();
        let bam_total_blocks = bam_exp.get("total_blocks").and_then(crate::Json::as_i64).unwrap() as usize;
        let mut ib = IndexedBam::open(&bam_path).unwrap();
        assert!(ib.from_file, "big_coord.bam.csi should be auto-loaded");
        let csi = ib.csi.clone().expect("BAM >512 Mb must use CSI");
        assert_eq!((csi.min_shift, csi.depth), (14, 6));
        let rebuilt_csi = ib.build_csi_index(14, 6).unwrap();
        // Verify bin numbers, loffsets, and chunk starts match identically (final chunk end may point to EOF block start vs pre-flush block end).
        assert_eq!((rebuilt_csi.min_shift, rebuilt_csi.depth, rebuilt_csi.refs.len()), (csi.min_shift, csi.depth, csi.refs.len()));
        for (rb, db) in rebuilt_csi.refs.iter().zip(csi.refs.iter()) {
            assert_eq!(rb.len(), db.len());
            for (a, b) in rb.iter().zip(db.iter()) {
                assert_eq!((a.bin, a.loffset, a.chunks.len()), (b.bin, b.loffset, b.chunks.len()));
                for (ca, cb) in a.chunks.iter().zip(b.chunks.iter()) {
                    assert_eq!(ca.0, cb.0, "chunk start mismatch for bin {}", a.bin);
                    assert!(ca.1 >= cb.1, "chunk end mismatch for bin {}", a.bin);
                }
            }
        }

        for q in bam_exp.get("queries").unwrap().as_array().unwrap() {
            let rname = q.get("ref").and_then(crate::Json::as_str).unwrap();
            let beg = q.get("beg").and_then(crate::Json::as_i64).unwrap();
            let end = q.get("end").and_then(crate::Json::as_i64).unwrap();
            let want: Vec<String> = q.get("names").unwrap().as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
            let (recs, used) = ib.fetch(rname, beg, end, usize::MAX).unwrap();
            let mut got: Vec<String> = recs.iter().map(|r| r.qname.clone()).collect();
            got.sort();
            assert_eq!(got, want, "BAM+CSI query {rname}:{beg}-{end}");
            assert!(used <= 8 && used * 4 < bam_total_blocks, "BAM+CSI inflated {used} of {bam_total_blocks} blocks");
        }

        // Also verify BAM >512 Mb without .csi on disk automatically streaming-builds CSI!
        let bam_copy = tmp("nocsi_big.bam");
        std::fs::copy(&bam_path, &bam_copy).unwrap();
        let mut ib_nofile = IndexedBam::open(&bam_copy).unwrap();
        assert!(!ib_nofile.from_file && ib_nofile.csi.is_some());
        let (recs_nf, used_nf) = ib_nofile.fetch("chrGiant", 1_500_000_500, 1_500_001_500, usize::MAX).unwrap();
        assert!(!recs_nf.is_empty() && used_nf <= 8 && used_nf * 4 < bam_total_blocks);
        let _ = std::fs::remove_file(&bam_copy);

        // 2. bgzip VCF + .csi (Tabix aux) at 1.5 Gb .. 1.65 Gb
        let vcf_path = dir.join("big_coord.vcf.gz").to_string_lossy().into_owned();
        let vcf_exp = exp.get("vcf").unwrap();
        let vcf_total_blocks = vcf_exp.get("total_blocks").and_then(crate::Json::as_i64).unwrap() as usize;
        let mut tb = Tabix::open(&vcf_path, TbiConf::vcf()).unwrap();
        assert!(tb.from_file && tb.csi.is_some(), "big_coord.vcf.gz.csi should be auto-loaded");
        assert!(tb.bg.inflated <= 2, "Tabix::open with .csi should only touch header blocks (inflated {})", tb.bg.inflated);
        assert_eq!(tb.tbi.names, vec!["chrGiant", "chrHuge"]);

        for q in vcf_exp.get("queries").unwrap().as_array().unwrap() {
            let rname = q.get("ref").and_then(crate::Json::as_str).unwrap();
            let beg = q.get("beg").and_then(crate::Json::as_i64).unwrap();
            let end = q.get("end").and_then(crate::Json::as_i64).unwrap();
            let want_pos: Vec<i64> = q.get("pos").unwrap().as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
            let (lines, used) = tb.fetch(rname, beg, end, usize::MAX).unwrap();
            let mut text = tb.meta.join("\n") + "\n";
            text += &lines.join("\n");
            let parsed = crate::bio::read_vcf(text.as_bytes()).unwrap();
            let mut got_pos: Vec<i64> = parsed.vars.iter().map(|v| v.pos as i64).collect();
            got_pos.sort();
            assert_eq!(got_pos, want_pos, "VCF+CSI query {rname}:{beg}-{end}");
            assert!(used <= 3 && used < vcf_total_blocks, "VCF+CSI inflated {used} of {vcf_total_blocks} blocks");
        }

        // Verify VCF >512 Mb without .csi on disk automatically builds CSI!
        let vcf_copy = tmp("nocsi_big.vcf.gz");
        std::fs::copy(&vcf_path, &vcf_copy).unwrap();
        let mut tb_nf = Tabix::open(&vcf_copy, TbiConf::vcf()).unwrap();
        assert!(!tb_nf.from_file && tb_nf.csi.is_some());
        let (lines_nf, used_v_nf) = tb_nf.fetch("chrGiant", 1_500_000_300, 1_500_001_800, usize::MAX).unwrap();
        assert!(!lines_nf.is_empty() && used_v_nf <= 3);
        let _ = std::fs::remove_file(&vcf_copy);

        // 3. bgzip BED + .csi (Tabix aux, 0-based format 0x10000) at 1.5 Gb
        let bed_path = dir.join("big_coord.bed.gz").to_string_lossy().into_owned();
        let bed_q = exp.get("bed").unwrap().get("query").unwrap();
        let mut tbed = Tabix::open(&bed_path, TbiConf::bed()).unwrap();
        assert!(tbed.from_file && tbed.csi.is_some());
        let (blines, bused) = tbed
            .fetch(
                bed_q.get("ref").and_then(crate::Json::as_str).unwrap(),
                bed_q.get("beg").and_then(crate::Json::as_i64).unwrap(),
                bed_q.get("end").and_then(crate::Json::as_i64).unwrap(),
                usize::MAX,
            )
            .unwrap();
        let mut got_names: Vec<String> = blines.iter().filter_map(|l| l.split('\t').nth(3).map(String::from)).collect();
        got_names.sort();
        let want_names: Vec<String> = bed_q.get("names").unwrap().as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
        assert_eq!(got_names, want_names);
        assert!(bused <= 2);
    }
}
