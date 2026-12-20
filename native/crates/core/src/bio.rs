//! Bioinformatics file formats (ROADMAP 6v): native readers (and writers where useful) for
//! FASTA, FASTQ, SAM, BAM (BGZF), CRAM v3.0/v3.1, VCF, GFF3/GTF, BED, PDB, mmCIF and Newick, plus
//! read QC. Gzip and BGZF input are decompressed with our own inflate. Everything is in-memory
//! and meant for viewer-sized files; nothing here contacts a database.

#[path = "bio_cram/mod.rs"]
pub mod cram;
pub use cram::{build_crai_from_file, read_cram, read_cram_with_refs, read_crai, write_crai, Crai, CraiEntry, CramRead, IndexedCram};

use crate::readers::inflate::{inflate_max, inflate_used};
use crate::{obj, Json};

const LIMIT: usize = 1 << 31;

/// Gzip / BGZF: decompress every member (BGZF blocks carry their size in the `BC` extra field;
/// a plain gzip file is read as one member). Data that is not gzip is returned as is.
pub fn gunzip(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.len() < 18 || data[0] != 0x1f || data[1] != 0x8b {
        return Ok(data.to_vec());
    }
    let mut out = Vec::new();
    let mut pos = 0;
    while pos + 18 <= data.len() && data[pos] == 0x1f && data[pos + 1] == 0x8b {
        let flg = data[pos + 3];
        let mut p = pos + 10;
        let mut bsize = None;
        if flg & 4 != 0 {
            if p + 2 > data.len() {
                return Err("truncated gzip extra header".into());
            }
            let xlen = u16::from_le_bytes([data[p], data[p + 1]]) as usize;
            let xend = p.checked_add(2).and_then(|x| x.checked_add(xlen)).filter(|&e| e <= data.len()).ok_or("truncated gzip extra field")?;
            let mut q = p + 2;
            while q + 4 <= xend {
                let (si1, si2, sl) = (data[q], data[q + 1], u16::from_le_bytes([data[q + 2], data[q + 3]]) as usize);
                if si1 == b'B' && si2 == b'C' && sl == 2 && q + 6 <= xend {
                    bsize = Some(u16::from_le_bytes([data[q + 4], data[q + 5]]) as usize + 1);
                }
                q = q.saturating_add(4).saturating_add(sl);
            }
            p = xend;
        }
        for bit in [8u8, 16] {
            if flg & bit != 0 {
                while p < data.len() && data[p] != 0 {
                    p += 1;
                }
                if p >= data.len() {
                    return Err("truncated gzip string header".into());
                }
                p += 1;
            }
        }
        if flg & 2 != 0 {
            if p + 2 > data.len() {
                return Err("truncated gzip CRC16".into());
            }
            p += 2;
        }
        let Some(bs) = bsize else {
            // Plain gzip member: inflate until the stream ends, skip the 8-byte trailer, and go on
            // to the next member if one follows (multi-member gzip, e.g. `cat a.gz b.gz`).
            if p >= data.len() {
                return Err("truncated gzip member".into());
            }
            let (o, used) = inflate_used(&data[p..], 0, LIMIT.saturating_sub(out.len())).map_err(|e| e.to_string())?;
            let end = p.checked_add(used).and_then(|e| e.checked_add(8)).filter(|&e| e <= data.len()).ok_or("truncated gzip member")?;
            if crc32(&o) != u32::from_le_bytes([data[end - 8], data[end - 7], data[end - 6], data[end - 5]]) {
                return Err("gzip member CRC mismatch".into());
            }
            out.extend(o);
            pos = end;
            continue;
        };
        let end = pos.checked_add(bs).filter(|&e| e <= data.len()).ok_or("truncated BGZF block")?;
        if bs < 18 || p.checked_add(8).is_none_or(|e| e > end) {
            return Err("truncated BGZF block".into());
        }
        let expected_crc = u32::from_le_bytes([data[end - 8], data[end - 7], data[end - 6], data[end - 5]]);
        let isize = u32::from_le_bytes([data[end - 4], data[end - 3], data[end - 2], data[end - 1]]) as usize;
        if isize > 0 {
            let budget = LIMIT.saturating_sub(out.len());
            if isize > budget {
                return Err("BGZF stream exceeds decompression limit".into());
            }
            let block = inflate_max(&data[p..end - 8], isize, budget).map_err(|e| e.to_string())?;
            if block.len() != isize {
                return Err("BGZF block size mismatch".into());
            }
            if crc32(&block) != expected_crc {
                return Err("BGZF block CRC32 mismatch".into());
            }
            out.extend(block);
        } else if expected_crc != 0 {
            return Err("BGZF empty block CRC32 mismatch".into());
        }
        pos = end;
    }
    Ok(out)
}

/// Stored-block gzip writer (valid gzip, no compression) — for round-trip tests and exports.
pub fn gzip_stored(data: &[u8]) -> Vec<u8> {
    let mut o = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 255];
    let chunks: Vec<&[u8]> = if data.is_empty() { vec![&[][..]] } else { data.chunks(65535).collect() };
    for (i, c) in chunks.iter().enumerate() {
        o.push(u8::from(i + 1 == chunks.len()));
        o.extend((c.len() as u16).to_le_bytes());
        o.extend((!(c.len() as u16)).to_le_bytes());
        o.extend(*c);
    }
    o.extend(crc32(data).to_le_bytes());
    o.extend((data.len() as u32).to_le_bytes());
    o
}

pub fn crc32(d: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in d {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
    }
    !c
}

fn text(data: &[u8]) -> Result<String, String> {
    let d = gunzip(data)?;
    Ok(String::from_utf8_lossy(&d).into_owned())
}

// ---------------------------------------------------------------- sequences

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Record {
    pub id: String,
    pub desc: String,
    pub seq: String,
    /// Phred+33 qualities (FASTQ only).
    pub qual: Vec<u8>,
}

pub fn read_fasta(data: &[u8]) -> Result<Vec<Record>, String> {
    let t = text(data)?;
    let mut v: Vec<Record> = Vec::new();
    for line in t.lines() {
        let line = line.trim_end();
        if let Some(h) = line.strip_prefix('>') {
            let mut it = h.splitn(2, char::is_whitespace);
            v.push(Record { id: it.next().unwrap_or("").into(), desc: it.next().unwrap_or("").trim().into(), ..Default::default() });
        } else if !line.is_empty() && !line.starts_with(';') {
            v.last_mut().ok_or("FASTA: sequence before the first '>' header")?.seq.push_str(line.trim());
        }
    }
    Ok(v)
}

pub fn write_fasta(recs: &[Record], width: usize) -> String {
    let mut s = String::new();
    for r in recs {
        s.push('>');
        s.push_str(&r.id);
        if !r.desc.is_empty() {
            s.push(' ');
            s.push_str(&r.desc);
        }
        s.push('\n');
        for c in r.seq.as_bytes().chunks(width.max(1)) {
            s.push_str(&String::from_utf8_lossy(c));
            s.push('\n');
        }
    }
    s
}

pub fn read_fastq(data: &[u8]) -> Result<Vec<Record>, String> {
    let t = text(data)?;
    let lines: Vec<&str> = t.lines().filter(|l| !l.trim().is_empty()).collect();
    if !lines.len().is_multiple_of(4) {
        return Err(format!("FASTQ: {} lines is not a multiple of 4", lines.len()));
    }
    lines
        .chunks(4)
        .enumerate()
        .map(|(i, c)| {
            let h = c[0].strip_prefix('@').ok_or(format!("FASTQ record {i}: header must start with '@'"))?;
            if !c[2].starts_with('+') {
                return Err(format!("FASTQ record {i}: third line must start with '+'"));
            }
            if c[1].len() != c[3].len() {
                return Err(format!("FASTQ record {i}: sequence and quality lengths differ"));
            }
            let mut it = h.splitn(2, char::is_whitespace);
            Ok(Record { id: it.next().unwrap_or("").into(), desc: it.next().unwrap_or("").trim().into(), seq: c[1].trim().into(), qual: c[3].trim().bytes().map(|b| b.saturating_sub(33)).collect() })
        })
        .collect()
}

pub fn write_fastq(recs: &[Record]) -> String {
    let mut s = String::new();
    for r in recs {
        let seq_len = r.seq.len();
        let mut qstr = String::with_capacity(seq_len);
        for i in 0..seq_len {
            let q = r.qual.get(i).copied().unwrap_or(0).min(93);
            qstr.push((q + 33) as char);
        }
        s.push_str(&format!(
            "@{}{}{}\n{}\n+\n{}\n",
            r.id,
            if r.desc.is_empty() { "" } else { " " },
            r.desc,
            r.seq,
            qstr
        ));
    }
    s
}

/// Read QC (FastQC-style basics).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Qc {
    pub reads: usize,
    pub bases: usize,
    pub min_len: usize,
    pub max_len: usize,
    pub gc: f64,
    pub n_frac: f64,
    /// Mean quality per position (empty without qualities).
    pub per_base_q: Vec<f64>,
    /// Histogram of per-read GC percentage (0..=100).
    pub gc_hist: Vec<usize>,
    pub length_hist: Vec<(usize, usize)>,
    /// Fraction of reads whose exact sequence appeared before.
    pub dup_frac: f64,
    /// Most over-represented k-mers (k = 8) near read ends: adapter candidates.
    pub top_kmers: Vec<(String, usize)>,
}

pub fn qc(recs: &[Record]) -> Qc {
    let mut q = Qc { reads: recs.len(), min_len: usize::MAX, gc_hist: vec![0; 101], ..Default::default() };
    let (mut gc, mut n) = (0usize, 0usize);
    let mut qsum: Vec<(f64, usize)> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut dups = 0;
    let mut lens = std::collections::BTreeMap::new();
    let mut km: std::collections::HashMap<&[u8], usize> = std::collections::HashMap::new();
    for r in recs {
        let s = r.seq.as_bytes();
        q.bases += s.len();
        q.min_len = q.min_len.min(s.len());
        q.max_len = q.max_len.max(s.len());
        *lens.entry(s.len()).or_insert(0) += 1;
        let g = s.iter().filter(|b| matches!(b.to_ascii_uppercase(), b'G' | b'C')).count();
        gc += g;
        n += s.iter().filter(|b| b.eq_ignore_ascii_case(&b'N')).count();
        if !s.is_empty() {
            q.gc_hist[(100 * g + s.len() / 2) / s.len()] += 1;
        }
        if !seen.insert(s) {
            dups += 1;
        }
        for (i, &x) in r.qual.iter().enumerate() {
            if qsum.len() <= i {
                qsum.push((0.0, 0));
            }
            qsum[i].0 += x as f64;
            qsum[i].1 += 1;
        }
        let tail = &s[s.len().saturating_sub(24)..];
        for w in tail.windows(8) {
            *km.entry(w).or_insert(0) += 1;
        }
    }
    if q.reads == 0 {
        q.min_len = 0;
    }
    q.gc = gc as f64 / q.bases.max(1) as f64;
    q.n_frac = n as f64 / q.bases.max(1) as f64;
    q.per_base_q = qsum.iter().map(|(s, c)| s / *c as f64).collect();
    q.length_hist = lens.into_iter().collect();
    q.dup_frac = dups as f64 / q.reads.max(1) as f64;
    let mut k: Vec<(String, usize)> = km.into_iter().filter(|x| x.1 > 1).map(|(k, v)| (String::from_utf8_lossy(k).into_owned(), v)).collect();
    k.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    k.truncate(10);
    q.top_kmers = k;
    q
}

impl Qc {
    pub fn to_json(&self) -> Json {
        obj! {
            "reads" => self.reads, "bases" => self.bases, "min_len" => self.min_len, "max_len" => self.max_len,
            "gc" => self.gc, "n_frac" => self.n_frac, "dup_frac" => self.dup_frac,
            "per_base_quality" => Json::Array(self.per_base_q.iter().map(|&x| x.into()).collect()),
            "gc_hist" => Json::Array(self.gc_hist.iter().map(|&x| x.into()).collect()),
            "length_hist" => Json::Array(self.length_hist.iter().map(|&(l, c)| Json::Array(vec![l.into(), c.into()])).collect()),
            "top_kmers" => Json::Array(self.top_kmers.iter().map(|(k, c)| Json::Array(vec![k.as_str().into(), (*c).into()])).collect()),
        }
    }
}

pub fn revcomp(s: &str) -> String {
    s.bytes()
        .rev()
        .map(|b| match b {
            b'A' => 'T',
            b'T' | b'U' => 'A',
            b'C' => 'G',
            b'G' => 'C',
            b'a' => 't',
            b't' | b'u' => 'a',
            b'c' => 'g',
            b'g' => 'c',
            _ => 'N',
        })
        .collect()
}

// ---------------------------------------------------------------- alignments

/// Mate-pair fields (`RNEXT`, `PNEXT`, `TLEN`) for a SAM / BAM / CRAM alignment record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MateInfo {
    /// Reference sequence name of the mate/next read (`"*"` when unavailable).
    pub rnext: String,
    /// 1-based leftmost position of the mate/next read (`0` when unavailable).
    pub pnext: u64,
    /// Observed signed template length (`TLEN` / `TS`).
    pub tlen: i64,
}

impl Default for MateInfo {
    fn default() -> Self {
        Self { rnext: "*".into(), pnext: 0, tlen: 0 }
    }
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct SamRec {
    pub qname: String,
    pub flag: u16,
    pub rname: String,
    /// 1-based leftmost position (0 = unmapped).
    pub pos: u64,
    pub mapq: u8,
    pub cigar: Vec<(u32, char)>,
    pub seq: String,
    pub qual: Vec<u8>,
    /// Optional fields as SAM text (`NM:i:1`, `MD:Z:…`); BAM aux tags are decoded to this form.
    pub tags: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Sam {
    pub header: Vec<String>,
    /// Reference names and lengths.
    pub refs: Vec<(String, u64)>,
    pub recs: Vec<SamRec>,
}

pub fn parse_cigar(s: &str) -> Result<Vec<(u32, char)>, String> {
    if s == "*" {
        return Ok(Vec::new());
    }
    let mut v = Vec::new();
    let mut n = 0u32;
    for c in s.chars() {
        if let Some(d) = c.to_digit(10) {
            n = n.checked_mul(10).and_then(|x| x.checked_add(d)).ok_or("CIGAR length overflow")?;
        } else if "MIDNSHP=X".contains(c) {
            v.push((n, c));
            n = 0;
        } else {
            return Err(format!("bad CIGAR op '{c}'"));
        }
    }
    Ok(v)
}

pub fn cigar_string(c: &[(u32, char)]) -> String {
    if c.is_empty() {
        return "*".into();
    }
    c.iter().map(|(n, o)| format!("{n}{o}")).collect()
}

/// Bases of the reference an alignment covers.
pub fn ref_span(c: &[(u32, char)]) -> u64 {
    c.iter().filter(|x| "MDN=X".contains(x.1)).map(|x| x.0 as u64).sum()
}

pub fn read_sam(data: &[u8]) -> Result<Sam, String> {
    Ok(read_sam_with_mates(data)?.0)
}

/// Read SAM text while also preserving per-record `RNEXT`, `PNEXT`, and `TLEN` mate fields.
pub fn read_sam_with_mates(data: &[u8]) -> Result<(Sam, Vec<MateInfo>), String> {
    let t = text(data)?;
    let mut s = Sam::default();
    let mut mates = Vec::new();
    for (i, line) in t.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        if line.starts_with('@') {
            if line.starts_with("@SQ") {
                let f = |k: &str| line.split('\t').find_map(|x| x.strip_prefix(k)).unwrap_or("");
                s.refs.push((f("SN:").into(), f("LN:").parse().unwrap_or(0)));
            }
            s.header.push(line.into());
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 11 {
            return Err(format!("SAM line {}: {} fields, need 11", i + 1, f.len()));
        }
        let num = |x: &str, w: &str| x.parse::<u64>().map_err(|_| format!("SAM line {}: bad {w} '{x}'", i + 1));
        let rname = f[2].to_string();
        let rnext = if f[6] == "=" { rname.clone() } else { f[6].to_string() };
        let pnext = num(f[7], "PNEXT")?;
        let tlen = f[8].parse::<i64>().map_err(|_| format!("SAM line {}: bad TLEN '{}'", i + 1, f[8]))?;
        s.recs.push(SamRec {
            qname: f[0].into(),
            flag: num(f[1], "FLAG")? as u16,
            rname,
            pos: num(f[3], "POS")?,
            mapq: num(f[4], "MAPQ")?.min(255) as u8,
            cigar: parse_cigar(f[5]).map_err(|e| format!("SAM line {}: {e}", i + 1))?,
            seq: if f[9] == "*" { String::new() } else { f[9].into() },
            qual: if f[10] == "*" { Vec::new() } else { f[10].bytes().map(|b| b.saturating_sub(33)).collect() },
            tags: f[11..].iter().map(|x| x.to_string()).collect(),
        });
        mates.push(MateInfo { rnext, pnext, tlen });
    }
    Ok((s, mates))
}

pub fn write_sam(s: &Sam) -> String {
    write_sam_with_mates(s, &[])
}

/// Write SAM text, optionally emitting `RNEXT`, `PNEXT`, and `TLEN` from `mates`.
pub fn write_sam_with_mates(s: &Sam, mates: &[MateInfo]) -> String {
    let mut o = String::new();
    for h in &s.header {
        o.push_str(h);
        o.push('\n');
    }
    for (idx, r) in s.recs.iter().enumerate() {
        let (rnext, pnext, tlen) = match mates.get(idx) {
            Some(m) => {
                let rn = if m.rnext.is_empty() || m.rnext == "*" {
                    "*"
                } else if m.rnext == r.rname && r.rname != "*" {
                    "="
                } else {
                    m.rnext.as_str()
                };
                (rn, m.pnext, m.tlen)
            }
            None => ("*", 0u64, 0i64),
        };
        let qstr = if r.qual.is_empty() || r.qual.iter().all(|&q| q == 255) {
            "*".to_string()
        } else {
            r.qual.iter().map(|&q| (q.min(93) + 33) as char).collect()
        };
        o.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}{}\n",
            r.qname,
            r.flag,
            r.rname,
            r.pos,
            r.mapq,
            cigar_string(&r.cigar),
            rnext,
            pnext,
            tlen,
            if r.seq.is_empty() { "*" } else { &r.seq },
            qstr,
            r.tags.iter().map(|t| format!("\t{t}")).collect::<String>()
        ));
    }
    o
}

/// BAM (BGZF-compressed binary SAM): header, references and the core fields of each record.
pub fn read_bam(data: &[u8]) -> Result<Sam, String> {
    Ok(read_bam_with_mates(data)?.0)
}

/// Read BAM while also preserving per-record `RNEXT`, `PNEXT`, and `TLEN` mate fields and
/// resolving SAMv1 §4.2.2 `CG:B,I` long CIGARs (>65,535 operations).
pub fn read_bam_with_mates(data: &[u8]) -> Result<(Sam, Vec<MateInfo>), String> {
    let d = gunzip(data)?;
    let mut p = 0usize;
    let get = |p: &mut usize, n: usize| -> Result<&[u8], String> {
        let end = p.checked_add(n).ok_or("BAM: size overflow")?;
        let s = d.get(*p..end).ok_or("BAM: ends early")?;
        *p = end;
        Ok(s)
    };
    let i32_ = |b: &[u8]| i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    if get(&mut p, 4)? != b"BAM\x01" {
        return Err("not a BAM file (magic)".into());
    }
    let lt = i32_(get(&mut p, 4)?).max(0) as usize;
    let htext = String::from_utf8_lossy(get(&mut p, lt)?).trim_end_matches('\0').to_string();
    let mut s = Sam { header: htext.lines().map(String::from).collect(), ..Default::default() };
    let nref = i32_(get(&mut p, 4)?).max(0) as usize;
    if nref > 1_000_000 {
        return Err(format!("BAM: reference count {nref} exceeds limit"));
    }
    for _ in 0..nref {
        let ln = i32_(get(&mut p, 4)?).max(0) as usize;
        let name = String::from_utf8_lossy(get(&mut p, ln)?).trim_end_matches('\0').to_string();
        let lb = get(&mut p, 4)?;
        let l = u32::from_le_bytes([lb[0], lb[1], lb[2], lb[3]]) as u64;
        s.refs.push((name, l));
    }
    let mut mates = Vec::new();
    while p + 4 <= d.len() {
        let bs = i32_(get(&mut p, 4)?).max(0) as usize;
        let b = get(&mut p, bs)?;
        if b.len() < 32 {
            return Err("BAM: record too short".into());
        }
        let refid = i32_(&b[0..4]);
        let pos = i32_(&b[4..8]);
        let lrn = b[8] as usize;
        let mapq = b[9];
        let ncig = u16::from_le_bytes([b[12], b[13]]) as usize;
        let flag = u16::from_le_bytes([b[14], b[15]]);
        let lseq = i32_(&b[16..20]).max(0) as usize;
        let next_refid = i32_(&b[20..24]);
        let next_pos = i32_(&b[24..28]);
        let tlen = i32_(&b[28..32]) as i64;
        let mut q = 32usize;
        let need = q
            .checked_add(lrn)
            .and_then(|v| v.checked_add(ncig.checked_mul(4)?))
            .and_then(|v| v.checked_add(lseq.div_ceil(2)))
            .and_then(|v| v.checked_add(lseq))
            .ok_or("BAM: record field size overflow")?;
        if b.len() < need {
            return Err("BAM: record fields exceed block size".into());
        }
        let qname = String::from_utf8_lossy(&b[q..q + lrn]).trim_end_matches('\0').to_string();
        q += lrn;
        let mut cigar = Vec::with_capacity(ncig);
        for k in 0..ncig {
            let x = u32::from_le_bytes([b[q + 4 * k], b[q + 4 * k + 1], b[q + 4 * k + 2], b[q + 4 * k + 3]]);
            cigar.push((x >> 4, *b"MIDNSHP=X".get((x & 15) as usize).unwrap_or(&b'?') as char));
        }
        q += 4 * ncig;
        let seq: String = (0..lseq).map(|k| b"=ACMGRSVTWYHKDBN"[((b[q + k / 2] >> if k % 2 == 0 { 4 } else { 0 }) & 15) as usize] as char).collect();
        q += lseq.div_ceil(2);
        let qual: Vec<u8> = if lseq > 0 && b[q..q + lseq].iter().all(|&x| x == 255) {
            Vec::new()
        } else {
            b[q..q + lseq].to_vec()
        };
        let mut tags = crate::bio_bin::decode_aux(&b[q + lseq..])?;
        // SAMv1 §4.2.2: resolve long CIGAR stored in `CG:B,I` (when core CIGAR is `<l_seq>S<spanN>`).
        if cigar.len() == 2 && cigar[0] == (lseq as u32, 'S') && cigar[1].1 == 'N' {
            if let Some(cg_idx) = tags.iter().position(|t| t.starts_with("CG:B:I,") || t.starts_with("CG:B:i,")) {
                let mut long_cig = Vec::new();
                let body = &tags[cg_idx][7..];
                let mut ok = true;
                for part in body.split(',') {
                    if let Ok(x) = part.parse::<i64>() {
                        let u = x as u32;
                        long_cig.push((u >> 4, *b"MIDNSHP=X".get((u & 15) as usize).unwrap_or(&b'?') as char));
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && !long_cig.is_empty() {
                    cigar = long_cig;
                    tags.remove(cg_idx);
                }
            }
        }
        let rname = if refid >= 0 {
            s.refs.get(refid as usize).map(|r| r.0.clone()).unwrap_or_else(|| "*".into())
        } else {
            "*".into()
        };
        let rnext = if next_refid >= 0 {
            s.refs.get(next_refid as usize).map(|r| r.0.clone()).unwrap_or_else(|| "*".into())
        } else {
            "*".into()
        };
        let pnext = if next_pos < 0 { 0 } else { (next_pos as i64 + 1) as u64 };
        s.recs.push(SamRec {
            qname,
            flag,
            rname,
            pos: if pos < 0 { 0 } else { (pos as i64 + 1) as u64 },
            mapq,
            cigar,
            seq,
            qual,
            tags,
        });
        mates.push(MateInfo { rnext, pnext, tlen });
    }
    Ok((s, mates))
}

/// BAM writer (core fields; BGZF with stored blocks + EOF marker) — used for round-trip tests.
pub fn write_bam(s: &Sam) -> Vec<u8> {
    write_bam_with_mates(s, &[])
}

/// Write BAM with per-record `RNEXT`/`PNEXT`/`TLEN` mate fields and SAMv1 §4.2.2 `CG:B,I` support.
pub fn write_bam_with_mates(s: &Sam, mates: &[MateInfo]) -> Vec<u8> {
    let mut d = b"BAM\x01".to_vec();
    let h = s.header.join("\n") + if s.header.is_empty() { "" } else { "\n" };
    d.extend((h.len() as i32).to_le_bytes());
    d.extend(h.as_bytes());
    d.extend((s.refs.len() as i32).to_le_bytes());
    for (n, l) in &s.refs {
        d.extend((n.len() as i32 + 1).to_le_bytes());
        d.extend(n.as_bytes());
        d.push(0);
        d.extend((*l as i32).to_le_bytes());
    }
    for (idx, r) in s.recs.iter().enumerate() {
        let mut b = Vec::new();
        let rid = s.refs.iter().position(|x| x.0 == r.rname).map(|i| i as i32).unwrap_or(-1);
        let pos0 = if r.pos == 0 { -1i32 } else { (r.pos - 1).min(i32::MAX as u64) as i32 };
        let qn_bytes = &r.qname.as_bytes()[..r.qname.len().min(254)];
        let (next_rid, next_pos0, tlen) = match mates.get(idx) {
            Some(m) => {
                let nrid = if m.rnext.is_empty() || m.rnext == "*" {
                    -1
                } else if m.rnext == "=" {
                    rid
                } else {
                    s.refs.iter().position(|x| x.0 == m.rnext).map(|i| i as i32).unwrap_or(-1)
                };
                let npos = if m.pnext == 0 { -1i32 } else { (m.pnext - 1).min(i32::MAX as u64) as i32 };
                (nrid, npos, m.tlen.clamp(i32::MIN as i64, i32::MAX as i64) as i32)
            }
            None => (-1i32, -1i32, 0i32),
        };
        let long_cigar = r.cigar.len() > u16::MAX as usize;
        let core_cigar: Vec<(u32, char)> = if long_cigar {
            vec![(r.seq.len() as u32, 'S'), (ref_span(&r.cigar).min(u32::MAX as u64) as u32, 'N')]
        } else {
            r.cigar.clone()
        };
        b.extend(rid.to_le_bytes());
        b.extend(pos0.to_le_bytes());
        b.push(qn_bytes.len() as u8 + 1);
        b.push(r.mapq);
        b.extend(4680u16.to_le_bytes());
        b.extend((core_cigar.len() as u16).to_le_bytes());
        b.extend(r.flag.to_le_bytes());
        b.extend((r.seq.len() as i32).to_le_bytes());
        b.extend(next_rid.to_le_bytes());
        b.extend(next_pos0.to_le_bytes());
        b.extend(tlen.to_le_bytes());
        b.extend(qn_bytes);
        b.push(0);
        for (n, o) in &core_cigar {
            b.extend((n << 4 | "MIDNSHP=X".find(*o).unwrap_or(0) as u32).to_le_bytes());
        }
        let code = |c: u8| b"=ACMGRSVTWYHKDBN".iter().position(|&x| x == c.to_ascii_uppercase()).unwrap_or(15) as u8;
        for c in r.seq.as_bytes().chunks(2) {
            b.push(code(c[0]) << 4 | c.get(1).map(|&x| code(x)).unwrap_or(0));
        }
        if r.qual.is_empty() {
            b.extend(std::iter::repeat_n(255u8, r.seq.len()));
        } else {
            for k in 0..r.seq.len() {
                b.push(r.qual.get(k).copied().unwrap_or(255));
            }
        }
        b.extend(crate::bio_bin::encode_aux(&r.tags));
        if long_cigar {
            // Encode full CIGAR as BAM `CG:B:I` auxiliary array (SAMv1 §4.2.2).
            b.extend_from_slice(b"CGBI");
            b.extend((r.cigar.len() as u32).to_le_bytes());
            for (n, o) in &r.cigar {
                b.extend((n << 4 | "MIDNSHP=X".find(*o).unwrap_or(0) as u32).to_le_bytes());
            }
        }
        d.extend((b.len() as i32).to_le_bytes());
        d.extend(b);
    }
    let mut o = Vec::new();
    for c in d.chunks(60000) {
        o.extend(bgzf_block(c));
    }
    o.extend(bgzf_block(&[]));
    o
}

/// One BGZF block with stored (uncompressed) deflate data.
pub fn bgzf_block_pub(c: &[u8]) -> Vec<u8> {
    bgzf_block(c)
}

fn bgzf_block(c: &[u8]) -> Vec<u8> {
    let mut body = vec![1u8];
    body.extend((c.len() as u16).to_le_bytes());
    body.extend((!(c.len() as u16)).to_le_bytes());
    body.extend(c);
    let mut o = vec![0x1f, 0x8b, 8, 4, 0, 0, 0, 0, 0, 255, 6, 0, b'B', b'C', 2, 0];
    let bsize = (o.len() + 2 + body.len() + 8 - 1) as u16;
    o.extend(bsize.to_le_bytes());
    o.extend(body);
    o.extend(crc32(c).to_le_bytes());
    o.extend((c.len() as u32).to_le_bytes());
    o
}

/// Per-position depth over one reference from aligned records.
pub fn coverage(s: &Sam, rname: &str, len: usize) -> Vec<u32> {
    let mut cov = vec![0u32; len];
    for r in s.recs.iter().filter(|r| r.rname == rname && r.pos > 0 && r.flag & 4 == 0) {
        let mut x = r.pos as usize - 1;
        for &(n, o) in &r.cigar {
            if "M=X".contains(o) {
                for c in cov.iter_mut().skip(x).take(n as usize) {
                    *c += 1;
                }
            }
            if "MDN=X".contains(o) {
                x += n as usize;
            }
        }
    }
    cov
}

// ---------------------------------------------------------------- variants and features

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Variant {
    pub chrom: String,
    pub pos: u64,
    pub id: String,
    pub reff: String,
    pub alt: Vec<String>,
    pub qual: Option<f64>,
    pub filter: String,
    pub info: Vec<(String, String)>,
    /// The FORMAT column (`GT:GQ`), empty when there are no samples.
    pub format: String,
    pub samples: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Vcf {
    pub meta: Vec<String>,
    pub samples: Vec<String>,
    pub vars: Vec<Variant>,
}

pub fn read_vcf(data: &[u8]) -> Result<Vcf, String> {
    let t = text(data)?;
    let mut v = Vcf::default();
    for (i, line) in t.lines().enumerate() {
        if let Some(m) = line.strip_prefix("##") {
            v.meta.push(m.into());
        } else if let Some(h) = line.strip_prefix('#') {
            v.samples = h.split('\t').skip(9).map(String::from).collect();
        } else if !line.trim().is_empty() {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 8 {
                return Err(format!("VCF line {}: {} fields, need 8", i + 1, f.len()));
            }
            v.vars.push(Variant {
                chrom: f[0].into(),
                pos: f[1].parse().map_err(|_| format!("VCF line {}: bad POS", i + 1))?,
                id: f[2].into(),
                reff: f[3].into(),
                alt: f[4].split(',').map(String::from).collect(),
                qual: f[5].parse().ok(),
                filter: f[6].into(),
                info: if f[7] == "." { vec![] } else { f[7].split(';').map(|kv| kv.split_once('=').map(|(a, b)| (a.into(), b.into())).unwrap_or((kv.into(), String::new()))).collect() },
                format: f.get(8).map(|x| x.to_string()).unwrap_or_default(),
                samples: f.iter().skip(9).map(|s| s.to_string()).collect(),
            });
        }
    }
    Ok(v)
}

impl Variant {
    /// SNV, insertion, deletion, MNV or other.
    pub fn kind(&self) -> &'static str {
        let a = self.alt.first().map(String::as_str).unwrap_or(".");
        match (self.reff.len(), a.len()) {
            _ if a.starts_with('<') || a == "." => "other",
            (1, 1) => "SNV",
            (r, a) if r < a => "insertion",
            (r, a) if r > a => "deletion",
            _ => "MNV",
        }
    }
}

/// A GFF3, GTF or BED feature (1-based closed coordinates for all three).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Feature {
    pub seqid: String,
    pub source: String,
    pub kind: String,
    pub start: u64,
    pub end: u64,
    pub score: Option<f64>,
    pub strand: char,
    pub attrs: Vec<(String, String)>,
}

impl Feature {
    pub fn attr(&self, k: &str) -> Option<&str> {
        self.attrs.iter().find(|a| a.0 == k).map(|a| a.1.as_str())
    }
}

/// GFF3 (`key=value;`) or GTF (`key "value";`), detected per line.
pub fn read_gff(data: &[u8]) -> Result<Vec<Feature>, String> {
    let t = text(data)?;
    let mut v = Vec::new();
    for (i, line) in t.lines().enumerate() {
        if line.starts_with('#') || line.trim().is_empty() {
            if line.starts_with("##FASTA") {
                break;
            }
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 8 {
            return Err(format!("GFF line {}: {} fields, need 8+", i + 1, f.len()));
        }
        let n = |x: &str| x.parse::<u64>().map_err(|_| format!("GFF line {}: bad coordinate '{x}'", i + 1));
        let attrs = f.get(8).map(|a| {
            a.split(';')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|kv| match kv.split_once('=') {
                    Some((k, v)) => (k.trim().to_string(), v.trim().to_string()),
                    None => {
                        let (k, v) = kv.split_once(' ').unwrap_or((kv, ""));
                        (k.to_string(), v.trim().trim_matches('"').to_string())
                    }
                })
                .collect()
        });
        v.push(Feature { seqid: f[0].into(), source: f[1].into(), kind: f[2].into(), start: n(f[3])?, end: n(f[4])?, score: f[5].parse().ok(), strand: f[6].chars().next().unwrap_or('.'), attrs: attrs.unwrap_or_default() });
    }
    Ok(v)
}

/// BED (0-based half-open on disk; converted to 1-based closed). BED3..BED6 columns used.
pub fn read_bed(data: &[u8]) -> Result<Vec<Feature>, String> {
    let t = text(data)?;
    let mut v = Vec::new();
    for (i, line) in t.lines().enumerate() {
        if line.trim().is_empty() || line.starts_with('#') || line.starts_with("track") || line.starts_with("browser") {
            continue;
        }
        let f: Vec<&str> = line.split(['\t', ' ']).filter(|s| !s.is_empty()).collect();
        if f.len() < 3 {
            return Err(format!("BED line {}: need 3+ fields", i + 1));
        }
        let n = |x: &str| x.parse::<u64>().map_err(|_| format!("BED line {}: bad coordinate '{x}'", i + 1));
        let mut ft = Feature { seqid: f[0].into(), source: "bed".into(), kind: "region".into(), start: n(f[1])? + 1, end: n(f[2])?, strand: '.', ..Default::default() };
        if let Some(name) = f.get(3) {
            ft.attrs.push(("Name".into(), name.to_string()));
        }
        ft.score = f.get(4).and_then(|s| s.parse().ok());
        if let Some(s) = f.get(5) {
            ft.strand = s.chars().next().unwrap_or('.');
        }
        v.push(ft);
    }
    Ok(v)
}

pub fn write_bed(fs: &[Feature]) -> String {
    fs.iter()
        .map(|f| {
            let beg = f.start.saturating_sub(1);
            let end = f.end.max(beg);
            format!(
                "{}\t{}\t{}\t{}\t{}\t{}\n",
                f.seqid,
                beg,
                end,
                f.attr("Name").or(f.attr("ID")).unwrap_or("."),
                f.score.map(|s| s.to_string()).unwrap_or_else(|| "0".into()),
                f.strand
            )
        })
        .collect()
}

// ---------------------------------------------------------------- structures

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Atom {
    pub serial: u32,
    pub name: String,
    pub res_name: String,
    pub chain: String,
    pub res_seq: i32,
    pub xyz: [f64; 3],
    pub b: f64,
    pub element: String,
    pub hetero: bool,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Structure {
    pub title: String,
    pub atoms: Vec<Atom>,
    /// Helix / strand ranges: (chain, start, end, 'H' | 'E').
    pub ss: Vec<(String, i32, i32, char)>,
    /// Per-atom PDB/mmCIF alternate location indicator (`' '` when absent), aligned with `atoms`.
    pub atom_alt_loc: Vec<char>,
    /// Per-atom PDB/mmCIF residue insertion code (`' '` when absent), aligned with `atoms`.
    pub atom_icode: Vec<char>,
}

/// Backbone atoms (N, CA, C, O) and B-factor / pLDDT for one residue.
#[derive(Clone, Debug, PartialEq)]
pub struct BackboneRes {
    pub chain: String,
    pub res_seq: i32,
    pub res_name: String,
    pub n: Option<[f64; 3]>,
    pub ca: [f64; 3],
    pub c: Option<[f64; 3]>,
    pub o: Option<[f64; 3]>,
    pub plddt: f64,
}

/// PDB (fixed columns; first model only).
pub fn read_pdb(data: &[u8]) -> Result<Structure, String> {
    let t = text(data)?;
    let mut s = Structure::default();
    for line in t.lines() {
        let col = |a: usize, b: usize| line.get(a..b.min(line.len())).unwrap_or("").trim();
        match col(0, 6) {
            "TITLE" => s.title = format!("{} {}", s.title, col(10, 80)).trim().into(),
            "ENDMDL" => break,
            "HELIX" => s.ss.push((col(19, 20).into(), col(21, 25).parse().unwrap_or(0), col(33, 37).parse().unwrap_or(0), 'H')),
            "SHEET" => s.ss.push((col(21, 22).into(), col(22, 26).parse().unwrap_or(0), col(33, 37).parse().unwrap_or(0), 'E')),
            r @ ("ATOM" | "HETATM") => {
                let f = |a, b| col(a, b).parse::<f64>().map_err(|_| format!("PDB: bad coordinate in '{line}'"));
                let name = col(12, 16).to_string();
                let el = col(76, 78);
                let alt = line.as_bytes().get(16).map(|&b| b as char).unwrap_or(' ');
                let icode = line.as_bytes().get(26).map(|&b| b as char).unwrap_or(' ');
                s.atoms.push(Atom {
                    serial: col(6, 11).parse().unwrap_or(0),
                    element: if el.is_empty() { name.chars().find(|c| c.is_ascii_alphabetic()).map(String::from).unwrap_or_default() } else { el.into() },
                    name,
                    res_name: col(17, 20).into(),
                    chain: col(21, 22).into(),
                    res_seq: col(22, 26).parse().unwrap_or(0),
                    xyz: [f(30, 38)?, f(38, 46)?, f(46, 54)?],
                    b: col(60, 66).parse().unwrap_or(0.0),
                    hetero: r == "HETATM",
                });
                s.atom_alt_loc.push(alt);
                s.atom_icode.push(icode);
            }
            _ => {}
        }
    }
    Ok(s)
}

pub fn write_pdb(s: &Structure) -> String {
    let mut o = String::new();
    for (idx, a) in s.atoms.iter().enumerate() {
        let nm = if a.name.len() < 4 { format!(" {:<3}", a.name) } else { a.name.clone() };
        let alt = s.alt_loc(idx);
        let icode = s.icode(idx);
        o.push_str(&format!(
            "{:<6}{:>5} {}{}{:>3} {:1}{:>4}{}   {:>8.3}{:>8.3}{:>8.3}{:>6.2}{:>6.2}          {:>2}\n",
            if a.hetero { "HETATM" } else { "ATOM" },
            a.serial,
            nm,
            alt,
            a.res_name,
            a.chain,
            a.res_seq,
            icode,
            a.xyz[0],
            a.xyz[1],
            a.xyz[2],
            1.0,
            a.b,
            a.element
        ));
    }
    o.push_str("END\n");
    o
}

enum CifTok {
    Keyword(String),
    Tag(String),
    Val(String),
}

fn cif_tokenize(text: &str) -> Vec<CifTok> {
    let mut out = Vec::new();
    let b = text.as_bytes();
    let n = b.len();
    let mut i = 0usize;
    while i < n {
        // Semicolon-delimited multiline text field at column 0.
        if b[i] == b';' && (i == 0 || b[i - 1] == b'\n') {
            i += 1;
            let start = i;
            let mut end = n;
            while i < n {
                if b[i] == b'\n' && b.get(i + 1) == Some(&b';') {
                    end = if i > start && b[i - 1] == b'\r' { i - 1 } else { i };
                    i += 2;
                    break;
                }
                i += 1;
            }
            out.push(CifTok::Val(text[start..end].to_string()));
            continue;
        }
        if b[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b[i] == b'#' {
            while i < n && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b[i] == b'\'' || b[i] == b'"' {
            let q = b[i];
            i += 1;
            let start = i;
            while i < n && !(b[i] == q && (i + 1 == n || b[i + 1].is_ascii_whitespace())) {
                i += 1;
            }
            out.push(CifTok::Val(text[start..i].to_string()));
            if i < n {
                i += 1;
            }
            continue;
        }
        let start = i;
        while i < n && !b[i].is_ascii_whitespace() {
            i += 1;
        }
        let tok = &text[start..i];
        let lower = tok.to_ascii_lowercase();
        if lower == "loop_" || lower.starts_with("data_") || lower.starts_with("save_") || lower == "stop_" || lower == "global_" {
            out.push(CifTok::Keyword(lower));
        } else if tok.starts_with('_') {
            out.push(CifTok::Tag(tok.to_string()));
        } else {
            out.push(CifTok::Val(tok.to_string()));
        }
    }
    out
}

/// mmCIF: the `_atom_site` loop (first model), supporting quoted tokens, `;...;` multiline fields,
/// wrapped multi-line rows, `label_alt_id` (`altLoc`), and `pdbx_PDB_ins_code` (`iCode`).
pub fn read_mmcif(data: &[u8]) -> Result<Structure, String> {
    let t = text(data)?;
    let mut s = Structure::default();
    let toks = cif_tokenize(&t);
    let mut i = 0usize;
    let cif_char = |v: &str| -> char {
        if v.is_empty() || v == "." || v == "?" {
            ' '
        } else {
            v.chars().next().unwrap_or(' ')
        }
    };
    while i < toks.len() {
        match &toks[i] {
            CifTok::Tag(tag) if tag == "_struct.title" => {
                i += 1;
                if let Some(CifTok::Val(v)) = toks.get(i) {
                    s.title = v.trim().to_string();
                    i += 1;
                }
            }
            CifTok::Keyword(kw) if kw == "loop_" => {
                i += 1;
                let mut tags = Vec::new();
                while let Some(CifTok::Tag(tag)) = toks.get(i) {
                    tags.push(tag.as_str());
                    i += 1;
                }
                if tags.is_empty() {
                    continue;
                }
                let ncols = tags.len();
                let mut vals: Vec<&str> = Vec::new();
                while let Some(CifTok::Val(v)) = toks.get(i) {
                    vals.push(v.as_str());
                    i += 1;
                }
                if tags[0].starts_with("_atom_site.") {
                    let cols: Vec<&str> = tags.iter().map(|t| t.trim_start_matches("_atom_site.")).collect();
                    let ix = |k: &str| cols.iter().position(|&c| c == k);
                    let (x, y, z) = (
                        ix("Cartn_x").ok_or("mmCIF: no Cartn_x")?,
                        ix("Cartn_y").ok_or("mmCIF: no Cartn_y")?,
                        ix("Cartn_z").ok_or("mmCIF: no Cartn_z")?,
                    );
                    let mut model0: Option<String> = None;
                    for row in vals.chunks_exact(ncols) {
                        let g = |k: &str| ix(k).map(|j| row[j]).unwrap_or("");
                        let m = g("pdbx_PDB_model_num").to_string();
                        if *model0.get_or_insert(m.clone()) != m {
                            continue;
                        }
                        let f = |j: usize| row[j].parse::<f64>().map_err(|_| format!("mmCIF: bad coordinate '{}'", row[j]));
                        let pick = |a: &str, b: &str| {
                            let va = g(a);
                            if va.is_empty() || va == "?" || va == "." { g(b).to_string() } else { va.to_string() }
                        };
                        let alt = cif_char(g("label_alt_id"));
                        let icode = cif_char(g("pdbx_PDB_ins_code"));
                        s.atoms.push(Atom {
                            serial: g("id").parse().unwrap_or(0),
                            name: pick("auth_atom_id", "label_atom_id").trim_matches('"').into(),
                            res_name: pick("auth_comp_id", "label_comp_id"),
                            chain: pick("auth_asym_id", "label_asym_id"),
                            res_seq: pick("auth_seq_id", "label_seq_id").parse().unwrap_or(0),
                            xyz: [f(x)?, f(y)?, f(z)?],
                            b: g("B_iso_or_equiv").parse().unwrap_or(0.0),
                            element: g("type_symbol").into(),
                            hetero: g("group_PDB") == "HETATM",
                        });
                        s.atom_alt_loc.push(alt);
                        s.atom_icode.push(icode);
                    }
                } else if tags[0].starts_with("_struct_conf.") {
                    let cols: Vec<&str> = tags.iter().map(|t| t.trim_start_matches("_struct_conf.")).collect();
                    let ix = |k: &str| cols.iter().position(|&c| c == k);
                    for row in vals.chunks_exact(ncols) {
                        let g = |k: &str| ix(k).map(|j| row[j]).unwrap_or("");
                        let pick = |a: &str, b: &str| {
                            let va = g(a);
                            if va.is_empty() || va == "?" || va == "." { g(b) } else { va }
                        };
                        if g("conf_type_id").starts_with("HELX") {
                            let ch = pick("beg_auth_asym_id", "beg_label_asym_id").to_string();
                            if let (Ok(a), Ok(b)) = (pick("beg_auth_seq_id", "beg_label_seq_id").parse::<i32>(), pick("end_auth_seq_id", "end_label_seq_id").parse::<i32>()) {
                                s.ss.push((ch, a, b, 'H'));
                            }
                        }
                    }
                } else if tags[0].starts_with("_struct_sheet_range.") {
                    let cols: Vec<&str> = tags.iter().map(|t| t.trim_start_matches("_struct_sheet_range.")).collect();
                    let ix = |k: &str| cols.iter().position(|&c| c == k);
                    for row in vals.chunks_exact(ncols) {
                        let g = |k: &str| ix(k).map(|j| row[j]).unwrap_or("");
                        let pick = |a: &str, b: &str| {
                            let va = g(a);
                            if va.is_empty() || va == "?" || va == "." { g(b) } else { va }
                        };
                        let ch = pick("beg_auth_asym_id", "beg_label_asym_id").to_string();
                        if let (Ok(a), Ok(b)) = (pick("beg_auth_seq_id", "beg_label_seq_id").parse::<i32>(), pick("end_auth_seq_id", "end_label_seq_id").parse::<i32>()) {
                            s.ss.push((ch, a, b, 'E'));
                        }
                    }
                }
            }
            _ => i += 1,
        }
    }
    if s.atoms.is_empty() {
        return Err("mmCIF: no _atom_site loop".into());
    }
    Ok(s)
}

impl Structure {
    /// Alternate location indicator (`altLoc` / `label_alt_id`) for atom `idx`, or `' '`.
    pub fn alt_loc(&self, idx: usize) -> char {
        self.atom_alt_loc.get(idx).copied().unwrap_or(' ')
    }
    /// Insertion code (`iCode` / `pdbx_PDB_ins_code`) for atom `idx`, or `' '`.
    pub fn icode(&self, idx: usize) -> char {
        self.atom_icode.get(idx).copied().unwrap_or(' ')
    }
    fn primary_indices(&self) -> Vec<usize> {
        use std::collections::HashMap;
        // For each `(chain, res_seq, icode, atom_name)`, prefer blank altLoc, then `'A'`, then first seen.
        let mut chosen: HashMap<(&str, i32, char, &str), (usize, u8)> = HashMap::new();
        for (idx, a) in self.atoms.iter().enumerate() {
            if a.hetero {
                continue;
            }
            let alt = self.alt_loc(idx);
            let prio = match alt {
                ' ' => 2u8,
                'A' => 1u8,
                _ => 0u8,
            };
            let key = (a.chain.as_str(), a.res_seq, self.icode(idx), a.name.as_str());
            match chosen.get_mut(&key) {
                Some(entry) => {
                    if prio > entry.1 {
                        *entry = (idx, prio);
                    }
                }
                None => {
                    chosen.insert(key, (idx, prio));
                }
            }
        }
        let mut keep: Vec<usize> = chosen.into_values().map(|(i, _)| i).collect();
        keep.sort_unstable();
        keep
    }
    /// C-alpha trace: (chain, residue number, residue name, xyz).
    pub fn ca(&self) -> Vec<(&str, i32, &str, [f64; 3])> {
        self.primary_indices()
            .into_iter()
            .map(|i| &self.atoms[i])
            .filter(|a| a.name == "CA")
            .map(|a| (a.chain.as_str(), a.res_seq, a.res_name.as_str(), a.xyz))
            .collect()
    }
    /// Per-residue B-factor / AlphaFold pLDDT on each C-alpha atom (same order as [`Self::ca`]).
    pub fn ca_plddt(&self) -> Vec<f64> {
        self.primary_indices()
            .into_iter()
            .map(|i| &self.atoms[i])
            .filter(|a| a.name == "CA")
            .map(|a| a.b)
            .collect()
    }
    /// Heuristic check: true when the title names AlphaFold or C-alpha B-factors look like 0–100 pLDDT scores.
    pub fn looks_like_alphafold(&self) -> bool {
        if self.title.to_ascii_lowercase().contains("alphafold") {
            return true;
        }
        let p = self.ca_plddt();
        if p.len() < 10 {
            return false;
        }
        let all_in_range = p.iter().all(|&v| (0.0..=100.0).contains(&v));
        let high_share = p.iter().filter(|&&v| v >= 50.0).count() * 2 >= p.len();
        let min_v = p.iter().copied().fold(f64::INFINITY, f64::min);
        let max_v = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        all_in_range && high_share && (max_v - min_v > 1.0 || max_v >= 70.0)
    }
    /// Ordered backbone residues (N, CA, C, O + B-factor/pLDDT) along the C-alpha trace.
    pub fn backbone(&self) -> Vec<BackboneRes> {
        use std::collections::HashMap;
        let primary = self.primary_indices();
        let mut out = Vec::new();
        let mut idx: HashMap<(&str, i32, char), usize> = HashMap::new();
        for &ai in &primary {
            let a = &self.atoms[ai];
            if a.name == "CA" {
                let k = out.len();
                idx.insert((a.chain.as_str(), a.res_seq, self.icode(ai)), k);
                out.push(BackboneRes {
                    chain: a.chain.clone(),
                    res_seq: a.res_seq,
                    res_name: a.res_name.clone(),
                    n: None,
                    ca: a.xyz,
                    c: None,
                    o: None,
                    plddt: a.b,
                });
            }
        }
        for &ai in &primary {
            let a = &self.atoms[ai];
            if let Some(&k) = idx.get(&(a.chain.as_str(), a.res_seq, self.icode(ai))) {
                match a.name.as_str() {
                    "N" => out[k].n = Some(a.xyz),
                    "C" => out[k].c = Some(a.xyz),
                    "O" => out[k].o = Some(a.xyz),
                    _ => {}
                }
            }
        }
        out
    }
    /// One-letter sequence of the C-alpha trace.
    pub fn sequence(&self) -> String {
        self.ca().iter().map(|c| three_to_one(c.2)).collect()
    }
    /// Residue pairs (i < j, |i - j| >= `min_sep`) with C-alpha distance below `cut` Å.
    pub fn contacts(&self, cut: f64, min_sep: usize) -> Vec<(usize, usize, f64)> {
        let ca = self.ca();
        let mut v = Vec::new();
        for i in 0..ca.len() {
            for j in i + min_sep..ca.len() {
                let d = dist(ca[i].3, ca[j].3);
                if d < cut {
                    v.push((i, j, d));
                }
            }
        }
        v
    }
}

pub fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

pub fn three_to_one(r: &str) -> char {
    const T: [(&str, char); 22] = [
        ("ALA", 'A'), ("ARG", 'R'), ("ASN", 'N'), ("ASP", 'D'), ("CYS", 'C'), ("GLN", 'Q'), ("GLU", 'E'), ("GLY", 'G'), ("HIS", 'H'), ("ILE", 'I'), ("LEU", 'L'),
        ("LYS", 'K'), ("MET", 'M'), ("PHE", 'F'), ("PRO", 'P'), ("SER", 'S'), ("THR", 'T'), ("TRP", 'W'), ("TYR", 'Y'), ("VAL", 'V'), ("SEC", 'U'), ("PYL", 'O'),
    ];
    T.iter().find(|x| x.0 == r).map(|x| x.1).unwrap_or('X')
}

// ---------------------------------------------------------------- trees

/// A rooted tree: nodes with name, branch length and parent; node 0 is the root.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Tree {
    pub nodes: Vec<(String, f64, Option<usize>)>,
}

impl Tree {
    pub fn children(&self, i: usize) -> Vec<usize> {
        (0..self.nodes.len()).filter(|&j| self.nodes[j].2 == Some(i)).collect()
    }
    pub fn leaves(&self) -> Vec<String> {
        (0..self.nodes.len()).filter(|&i| self.children(i).is_empty()).map(|i| self.nodes[i].0.clone()).collect()
    }
    pub fn to_newick(&self) -> String {
        fn push_label(name: &str, s: &mut String) {
            if name.is_empty() {
                return;
            }
            let needs_quote = name.chars().any(|c| c.is_whitespace() || matches!(c, '(' | ')' | ',' | ':' | ';' | '[' | ']' | '\''));
            if needs_quote {
                s.push('\'');
                for c in name.chars() {
                    if c == '\'' {
                        s.push_str("''");
                    } else {
                        s.push(c);
                    }
                }
                s.push('\'');
            } else {
                s.push_str(name);
            }
        }
        fn go(t: &Tree, i: usize, s: &mut String, depth: usize) {
            if depth > 4096 || i >= t.nodes.len() {
                return;
            }
            let ch = t.children(i);
            if !ch.is_empty() {
                s.push('(');
                for (k, &c) in ch.iter().enumerate() {
                    if k > 0 {
                        s.push(',');
                    }
                    go(t, c, s, depth + 1);
                }
                s.push(')');
            }
            push_label(&t.nodes[i].0, s);
            if t.nodes[i].2.is_some() {
                s.push_str(&format!(":{}", fmt_len(t.nodes[i].1)));
            }
        }
        let mut s = String::new();
        if !self.nodes.is_empty() {
            go(self, 0, &mut s, 0);
        }
        s.push(';');
        s
    }
    /// Distance from the root to each node (for the tree viewer's x axis).
    pub fn depths(&self) -> Vec<f64> {
        let mut d = vec![0.0; self.nodes.len()];
        for i in 0..self.nodes.len() {
            d[i] = self.nodes[i].2.map(|p| d[p]).unwrap_or(0.0) + if self.nodes[i].2.is_some() { self.nodes[i].1 } else { 0.0 };
        }
        d
    }
}

fn fmt_len(x: f64) -> String {
    let s = format!("{x:.6}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

pub fn read_newick(s: &str) -> Result<Tree, String> {
    let b: Vec<char> = s.trim().chars().collect();
    let mut t = Tree { nodes: vec![(String::new(), 0.0, None)] };
    let mut stack: Vec<usize> = Vec::new();
    let mut cur = 0usize;
    let mut i = 0;
    let label = |i: &mut usize| -> Result<String, String> {
        if b.get(*i) == Some(&'\'') {
            *i += 1;
            let mut out = String::new();
            while *i < b.len() {
                if b[*i] == '\'' {
                    if b.get(*i + 1) == Some(&'\'') {
                        out.push('\'');
                        *i += 2;
                        continue;
                    }
                    *i += 1;
                    return Ok(out);
                }
                out.push(b[*i]);
                *i += 1;
            }
            return Err("Newick: unterminated quoted label".into());
        }
        let st = *i;
        while *i < b.len() && !"(),:;".contains(b[*i]) {
            *i += 1;
        }
        Ok(b[st..*i].iter().collect::<String>().trim().to_string())
    };
    while i < b.len() {
        match b[i] {
            '(' => {
                stack.push(cur);
                t.nodes.push((String::new(), 0.0, Some(cur)));
                cur = t.nodes.len() - 1;
                i += 1;
            }
            ',' => {
                let p = *stack.last().ok_or("Newick: unbalanced")?;
                t.nodes.push((String::new(), 0.0, Some(p)));
                cur = t.nodes.len() - 1;
                i += 1;
            }
            ')' => {
                cur = stack.pop().ok_or("Newick: unbalanced ')'")?;
                i += 1;
            }
            ':' => {
                i += 1;
                let st = i;
                while i < b.len() && !"(),;".contains(b[i]) {
                    i += 1;
                }
                t.nodes[cur].1 = b[st..i].iter().collect::<String>().trim().parse().map_err(|_| "Newick: bad branch length")?;
            }
            ';' => break,
            c if c.is_whitespace() => i += 1,
            _ => t.nodes[cur].0 = label(&mut i)?,
        }
    }
    if !stack.is_empty() {
        return Err("Newick: unbalanced '('".into());
    }
    Ok(t)
}

/// Sniff a bio format from name and first bytes.
pub fn sniff(name: &str, head: &[u8]) -> Option<&'static str> {
    let n = name.to_ascii_lowercase();
    let n = n.trim_end_matches(".gz");
    let ext = |e: &[&str]| e.iter().any(|x| n.ends_with(x));
    if ext(&[".bam"]) {
        return Some("bam");
    }
    if ext(&[".cram"]) || head.starts_with(b"CRAM") {
        return Some("cram");
    }
    if ext(&[".bcf"]) || head.starts_with(b"BCF\x02") {
        return Some("bcf");
    }
    if ext(&[".h5ad"]) {
        return Some("h5ad");
    }
    if ext(&[".mzml"]) || String::from_utf8_lossy(&head[..head.len().min(400)]).contains("<mzML") {
        return Some("mzml");
    }
    if ext(&[".fa", ".fasta", ".fna", ".faa", ".fas"]) || head.first() == Some(&b'>') {
        return Some("fasta");
    }
    if ext(&[".fq", ".fastq"]) {
        return Some("fastq");
    }
    for (e, k) in [(".sam", "sam"), (".vcf", "vcf"), (".gff", "gff"), (".gff3", "gff"), (".gtf", "gff"), (".bed", "bed"), (".pdb", "pdb"), (".ent", "pdb"), (".cif", "mmcif"), (".mmcif", "mmcif"), (".nwk", "newick"), (".newick", "newick"), (".tree", "newick")] {
        if n.ends_with(e) {
            return Some(k);
        }
    }
    let h = String::from_utf8_lossy(&head[..head.len().min(64)]).to_string();
    if h.starts_with("##fileformat=VCF") {
        Some("vcf")
    } else if h.starts_with("##gff-version") {
        Some("gff")
    } else if h.starts_with("@HD") || h.starts_with("@SQ") {
        Some("sam")
    } else if h.starts_with("data_") {
        Some("mmcif")
    } else if h.starts_with('@') {
        Some("fastq")
    } else if h.starts_with("HEADER") || h.starts_with("ATOM  ") {
        Some("pdb")
    } else {
        None
    }
}

/// Open any supported bio file into a JSON summary (CLI / API / MCP / assistant use this).
pub fn summarize(name: &str, data: &[u8]) -> Result<Json, String> {
    let raw = gunzip(data)?;
    let kind = sniff(name, &raw).ok_or("not a recognised bioinformatics format")?;
    Ok(match kind {
        "fasta" => {
            let r = read_fasta(&raw)?;
            let q = qc(&r);
            obj! { "format" => "FASTA", "records" => r.len(), "ids" => Json::Array(r.iter().take(20).map(|x| x.id.as_str().into()).collect()), "qc" => q.to_json() }
        }
        "fastq" => {
            let r = read_fastq(&raw)?;
            obj! { "format" => "FASTQ", "records" => r.len(), "qc" => qc(&r).to_json() }
        }
        "sam" | "bam" => {
            let s = if kind == "bam" { read_bam(data)? } else { read_sam(&raw)? };
            let mapped = s.recs.iter().filter(|r| r.flag & 4 == 0).count();
            obj! { "format" => if kind == "bam" { "BAM" } else { "SAM" }, "references" => Json::Array(s.refs.iter().map(|(n, l)| obj! { "name" => n.as_str(), "length" => *l }).collect()), "records" => s.recs.len(), "mapped" => mapped }
        }
        "cram" => {
            let c = read_cram_with_refs(data, &[])?;
            let mapped = c.sam.recs.iter().filter(|r| r.flag & 4 == 0).count();
            obj! {
                "format" => "CRAM",
                "version" => format!("{}.{}", c.major, c.minor),
                "references" => Json::Array(c.sam.refs.iter().map(|(n, l)| obj! { "name" => n.as_str(), "length" => *l }).collect()),
                "records" => c.sam.recs.len(),
                "mapped" => mapped,
                "missing_reference" => c.missing_ref_slices > 0,
                "embedded_reference" => c.used_embedded_ref,
                "codecs" => Json::Array(c.codecs_used.iter().map(|x| Json::from(x.as_str())).collect()),
            }
        }
        "h5ad" => crate::bio_h5ad::read_h5ad(data)?.summary(),
        "mzml" => crate::bio_mzml::summary(&crate::bio_mzml::read_mzml(&raw)?),
        "vcf" | "bcf" => {
            let v = if kind == "bcf" { crate::bio_bin::read_bcf(data)? } else { read_vcf(&raw)? };
            let c = |k: &str| v.vars.iter().filter(|x| x.kind() == k).count();
            obj! { "format" => if kind == "bcf" { "BCF" } else { "VCF" }, "variants" => v.vars.len(), "samples" => v.samples.len(), "snv" => c("SNV"), "insertions" => c("insertion"), "deletions" => c("deletion") }
        }
        "gff" | "bed" => {
            let f = if kind == "bed" { read_bed(&raw)? } else { read_gff(&raw)? };
            let mut kinds = std::collections::BTreeMap::new();
            for x in &f {
                *kinds.entry(x.kind.clone()).or_insert(0usize) += 1;
            }
            obj! { "format" => if kind == "bed" { "BED" } else { "GFF/GTF" }, "features" => f.len(), "kinds" => Json::Object(kinds.into_iter().map(|(k, v)| (k, Json::from(v))).collect()) }
        }
        "pdb" | "mmcif" => {
            let s = if kind == "pdb" { read_pdb(&raw)? } else { read_mmcif(&raw)? };
            obj! { "format" => if kind == "pdb" { "PDB" } else { "mmCIF" }, "title" => s.title.as_str(), "atoms" => s.atoms.len(), "residues" => s.ca().len(), "sequence" => s.sequence(), "contacts_8A" => s.contacts(8.0, 3).len() }
        }
        _ => {
            let t = read_newick(&String::from_utf8_lossy(&raw))?;
            obj! { "format" => "Newick", "nodes" => t.nodes.len(), "leaves" => Json::Array(t.leaves().iter().map(|x| x.as_str().into()).collect()) }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fasta_fastq_roundtrip_gzip() {
        let fa = ">s1 first\nACGT\nGGCC\n>s2\nNNAT\n";
        let r = read_fasta(fa.as_bytes()).unwrap();
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].seq, "ACGTGGCC");
        assert_eq!(r[0].desc, "first");
        assert_eq!(read_fasta(write_fasta(&r, 3).as_bytes()).unwrap(), r);
        assert_eq!(read_fasta(&gzip_stored(fa.as_bytes())).unwrap(), r);
        let fq = "@r1\nACGTAC\n+\nIIII#!\n@r2\nACGTAC\n+\n!!!!!!\n";
        let q = read_fastq(fq.as_bytes()).unwrap();
        assert_eq!(q[0].qual, vec![40, 40, 40, 40, 2, 0]);
        assert_eq!(write_fastq(&q), fq);
        let s = qc(&q);
        assert_eq!(s.reads, 2);
        assert!((s.gc - 0.5).abs() < 1e-9);
        assert_eq!(s.dup_frac, 0.5);
        assert_eq!(s.per_base_q[0], 20.0);
        assert!(read_fastq(b"@r\nAC\n+\nI\n").is_err());
    }

    #[test]
    fn real_deflate_gzip_from_python() {
        // Python: gzip.compress(b">x desc\n" + b"ACGT" * 50 + b"\n", mtime=0) (dynamic/fixed Huffman, real deflate).
        let gz = [31u8, 139, 8, 0, 0, 0, 0, 0, 2, 19, 179, 171, 80, 72, 73, 45, 78, 230, 114, 116, 118, 15, 25, 14, 152, 11, 0, 15, 36, 18, 100, 209, 0, 0, 0];
        let r = read_fasta(&gz).unwrap();
        assert_eq!(r[0].seq, "ACGT".repeat(50));
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn multi_member_gzip() {
        // Two plain gzip members back to back (`cat a.gz b.gz`): one real deflate, one stored.
        let gz = [31u8, 139, 8, 0, 0, 0, 0, 0, 2, 19, 179, 171, 80, 72, 73, 45, 78, 230, 114, 116, 118, 15, 25, 14, 152, 11, 0, 15, 36, 18, 100, 209, 0, 0, 0];
        let two = [gz.to_vec(), gzip_stored(b">y\nTTGA\n"), gz.to_vec()].concat();
        let r = read_fasta(&two).unwrap();
        assert_eq!(r.len(), 3);
        assert_eq!(r[1].seq, "TTGA");
        assert_eq!(r[2].seq, "ACGT".repeat(50));
        let mut bad = two.clone();
        let n = gz.len();
        bad[n - 6] ^= 1;
        assert!(gunzip(&bad).is_err(), "CRC must be checked");
    }

    #[test]
    fn sam_bam_roundtrip_and_coverage() {
        let sam = "@HD\tVN:1.6\n@SQ\tSN:chr1\tLN:20\nr1\t0\tchr1\t3\t60\t4M1D2M\t*\t0\t0\tACGTAC\tIIIIII\nr2\t4\t*\t0\t0\t*\t*\t0\t0\tAC\t*\n";
        let s = read_sam(sam.as_bytes()).unwrap();
        assert_eq!(s.refs, vec![("chr1".into(), 20)]);
        assert_eq!(ref_span(&s.recs[0].cigar), 7);
        let b = read_bam(&write_bam(&s)).unwrap();
        assert_eq!(b.recs, s.recs);
        assert_eq!(b.refs, s.refs);
        let c = coverage(&s, "chr1", 20);
        assert_eq!(&c[0..10], &[0, 0, 1, 1, 1, 1, 0, 1, 1, 0]);
        assert_eq!(read_sam(write_sam(&s).as_bytes()).unwrap().recs, s.recs);
    }

    #[test]
    fn vcf_gff_bed() {
        let v = read_vcf(b"##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\nchr1\t5\trs1\tA\tG\t50\tPASS\tDP=10;SOMATIC\tGT\t0/1\nchr1\t9\t.\tAT\tA\t.\t.\t.\n").unwrap();
        assert_eq!(v.samples, vec!["S1"]);
        assert_eq!(v.vars[0].kind(), "SNV");
        assert_eq!(v.vars[1].kind(), "deletion");
        assert_eq!(v.vars[0].info[1], ("SOMATIC".into(), String::new()));
        let g = read_gff(b"##gff-version 3\nchr1\tsrc\tgene\t10\t50\t.\t+\t.\tID=g1;Name=A\nchr1\tsrc\texon\t10\t20\t.\t+\t.\tgene_id \"g1\"; transcript_id \"t1\";\n").unwrap();
        assert_eq!(g[0].attr("Name"), Some("A"));
        assert_eq!(g[1].attr("transcript_id"), Some("t1"));
        let b = read_bed(b"track name=x\nchr1\t0\t100\tpeak\t5\t-\n").unwrap();
        assert_eq!((b[0].start, b[0].end, b[0].strand), (1, 100, '-'));
        assert_eq!(write_bed(&b), "chr1\t0\t100\tpeak\t5\t-\n");
    }

    fn helix_pdb() -> Structure {
        // Synthetic ideal alpha helix: 1.5 Å rise, 100° per residue, radius 2.3 Å.
        let mut s = Structure { title: "synthetic helix".into(), ..Default::default() };
        for i in 0..12 {
            let a = (i as f64 * 100f64).to_radians();
            s.atoms.push(Atom { serial: i + 1, name: "CA".into(), res_name: "ALA".into(), chain: "A".into(), res_seq: i as i32 + 1, xyz: [2.3 * a.cos(), 2.3 * a.sin(), 1.5 * i as f64], b: 10.0, element: "C".into(), hetero: false });
        }
        s
    }

    #[test]
    fn pdb_mmcif_contacts() {
        let s = helix_pdb();
        let back = read_pdb(write_pdb(&s).as_bytes()).unwrap();
        assert_eq!(back.atoms.len(), 12);
        assert!((back.atoms[3].xyz[2] - 4.5).abs() < 1e-3);
        assert_eq!(back.sequence(), "AAAAAAAAAAAA");
        // i, i+3 and i, i+4 in a helix are ~5-6 Å apart.
        let c = back.contacts(6.5, 3);
        assert!(c.iter().any(|&(i, j, _)| i == 0 && j == 3));
        let cif = "data_x\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n_atom_site.pdbx_PDB_model_num\nATOM 1 C CA GLY A 1 1.0 2.0 3.0 5.0 1\nATOM 2 O \"O5'\" GLY A 1 1.5 2.0 3.0 5.0 1\nATOM 3 C CA GLY A 1 9 9 9 5.0 2\n#\n";
        let m = read_mmcif(cif.as_bytes()).unwrap();
        assert_eq!(m.atoms.len(), 2);
        assert_eq!(m.atoms[1].name, "O5'");
        assert_eq!(m.sequence(), "G");
    }

    #[test]
    fn newick() {
        let t = read_newick("((A:0.1,B:0.2)AB:0.3,'C d':0.4);").unwrap();
        assert_eq!(t.leaves(), vec!["A", "B", "C d"]);
        assert_eq!(t.to_newick(), "((A:0.1,B:0.2)AB:0.3,'C d':0.4);");
        assert_eq!(read_newick(&t.to_newick()).unwrap(), t);
        let d = t.depths();
        let b = t.nodes.iter().position(|n| n.0 == "B").unwrap();
        assert!((d[b] - 0.5).abs() < 1e-12);
        assert!(read_newick("((A,B);").is_err());
    }

    #[test]
    fn sniff_and_summary() {
        assert_eq!(sniff("x.fq.gz", b"@r"), Some("fastq"));
        assert_eq!(sniff("x", b"##fileformat=VCFv4.2"), Some("vcf"));
        assert_eq!(sniff("x.cram", b"CRAM\x03\x00"), Some("cram"));
        assert!(summarize("x.cram", b"CRAM\x03\x00").is_err());
        let j = summarize("t.nwk", b"(A,B);").unwrap();
        assert_eq!(j.get("format").and_then(Json::as_str), Some("Newick"));
    }
}
