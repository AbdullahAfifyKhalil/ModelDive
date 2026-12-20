//! Binary bioinformatics formats beyond the core BAM fields (ROADMAP 6v round two): BAM auxiliary
//! tags (typed, written back as SAM text `TAG:TYPE:VALUE`), BAI index (build, read, region query
//! with virtual offsets, region fetch that inflates only the BGZF blocks a query touches), and
//! BCF 2.2 (read, plus a writer for round-trip tests). Specs: SAMv1 §4.2 / §5.2, VCFv4.3 §6.

use crate::bio::{crc32, gunzip, read_bam, Sam, SamRec, Variant, Vcf};
use crate::readers::inflate::inflate_max;

const MAX_BCF_DICT_IDX: usize = 1_000_000;
const MAX_INDEX_ENTRIES: usize = 1_000_000;
const MAX_BCF_DEPTH: u8 = 4;

// ---------------------------------------------------------------- BAM aux tags

fn rd_i(b: &[u8], t: u8) -> Option<(i64, usize)> {
    Some(match t {
        b'c' => (*b.first()? as i8 as i64, 1),
        b'C' => (*b.first()? as i64, 1),
        b's' => (i16::from_le_bytes(b.get(..2)?.try_into().ok()?) as i64, 2),
        b'S' => (u16::from_le_bytes(b.get(..2)?.try_into().ok()?) as i64, 2),
        b'i' => (i32::from_le_bytes(b.get(..4)?.try_into().ok()?) as i64, 4),
        b'I' => (u32::from_le_bytes(b.get(..4)?.try_into().ok()?) as i64, 4),
        _ => return None,
    })
}

/// Decode the aux block of a BAM record into SAM-text tags (`NM:i:1`, `MD:Z:4^A2`, `XB:B:c,1,-2`).
pub fn decode_aux(mut b: &[u8]) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    while b.len() >= 3 {
        let tag = String::from_utf8_lossy(&b[..2]).to_string();
        let ty = b[2];
        b = &b[3..];
        let bad = || format!("BAM aux tag {tag}: truncated");
        match ty {
            b'A' => {
                out.push(format!("{tag}:A:{}", *b.first().ok_or_else(bad)? as char));
                b = &b[1..];
            }
            b'c' | b'C' | b's' | b'S' | b'i' | b'I' => {
                let (v, n) = rd_i(b, ty).ok_or_else(bad)?;
                out.push(format!("{tag}:i:{v}"));
                b = &b[n..];
            }
            b'f' => {
                let v = f32::from_le_bytes(b.get(..4).ok_or_else(bad)?.try_into().unwrap());
                out.push(format!("{tag}:f:{v}"));
                b = &b[4..];
            }
            b'Z' | b'H' => {
                let e = b.iter().position(|&c| c == 0).ok_or_else(bad)?;
                out.push(format!("{tag}:{}:{}", ty as char, String::from_utf8_lossy(&b[..e])));
                b = &b[e + 1..];
            }
            b'B' => {
                let sub = *b.first().ok_or_else(bad)?;
                let n = u32::from_le_bytes(b.get(1..5).ok_or_else(bad)?.try_into().unwrap()) as usize;
                b = &b[5..];
                let elem_sz = match sub {
                    b'c' | b'C' => 1usize,
                    b's' | b'S' => 2,
                    b'i' | b'I' | b'f' => 4,
                    _ => return Err(format!("BAM aux tag {tag}: unknown array subtype '{}'", sub as char)),
                };
                let need = n.checked_mul(elem_sz).ok_or_else(bad)?;
                if need > b.len() {
                    return Err(bad());
                }
                let mut s = format!("{tag}:B:{}", sub as char);
                for _ in 0..n {
                    if sub == b'f' {
                        let v = f32::from_le_bytes(b.get(..4).ok_or_else(bad)?.try_into().unwrap());
                        s += &format!(",{v}");
                        b = &b[4..];
                    } else {
                        let (v, k) = rd_i(b, sub).ok_or_else(bad)?;
                        s += &format!(",{v}");
                        b = &b[k..];
                    }
                }
                out.push(s);
            }
            _ => return Err(format!("BAM aux tag {tag}: unknown type '{}'", ty as char)),
        }
    }
    Ok(out)
}

/// Encode SAM-text tags into a BAM aux block (integers take the smallest fitting type, as
/// samtools does).
pub fn encode_aux(tags: &[String]) -> Vec<u8> {
    let mut o = Vec::new();
    for t in tags {
        let mut p = t.splitn(3, ':');
        let (Some(tag), Some(ty), Some(v)) = (p.next(), p.next(), p.next()) else { continue };
        if tag.len() != 2 {
            continue;
        }
        o.extend(tag.as_bytes());
        match ty {
            "A" => {
                o.push(b'A');
                o.push(*v.as_bytes().first().unwrap_or(&b' '));
            }
            "i" => {
                let x: i64 = v.parse().unwrap_or(0);
                if (0..=255).contains(&x) {
                    o.extend([b'C', x as u8]);
                } else if (-128..0).contains(&x) {
                    o.extend([b'c', x as i8 as u8]);
                } else if (0..=65535).contains(&x) {
                    o.push(b'S');
                    o.extend((x as u16).to_le_bytes());
                } else if (-32768..0).contains(&x) {
                    o.push(b's');
                    o.extend((x as i16).to_le_bytes());
                } else if x >= 0 && x <= u32::MAX as i64 && x > i32::MAX as i64 {
                    o.push(b'I');
                    o.extend((x as u32).to_le_bytes());
                } else {
                    o.push(b'i');
                    o.extend((x as i32).to_le_bytes());
                }
            }
            "f" => {
                o.push(b'f');
                o.extend(v.parse::<f32>().unwrap_or(0.0).to_le_bytes());
            }
            "Z" | "H" => {
                o.push(ty.as_bytes()[0]);
                o.extend(v.as_bytes());
                o.push(0);
            }
            "B" => {
                let mut it = v.split(',');
                let Some(&sub) = it.next().and_then(|s| s.as_bytes().first()) else {
                    o.truncate(o.len() - 2);
                    continue;
                };
                let vals: Vec<&str> = it.collect();
                o.extend([b'B', sub]);
                o.extend((vals.len() as u32).to_le_bytes());
                for x in vals {
                    match sub {
                        b'f' => o.extend(x.parse::<f32>().unwrap_or(0.0).to_le_bytes()),
                        b'c' => o.push(x.parse::<i8>().unwrap_or(0) as u8),
                        b'C' => o.push(x.parse::<u8>().unwrap_or(0)),
                        b's' => o.extend(x.parse::<i16>().unwrap_or(0).to_le_bytes()),
                        b'S' => o.extend(x.parse::<u16>().unwrap_or(0).to_le_bytes()),
                        b'I' => o.extend(x.parse::<u32>().unwrap_or(0).to_le_bytes()),
                        _ => o.extend(x.parse::<i32>().unwrap_or(0).to_le_bytes()),
                    }
                }
            }
            _ => {
                o.truncate(o.len() - 2);
            }
        }
    }
    o
}

// ---------------------------------------------------------------- BGZF blocks and BAI

/// BGZF blocks: (compressed offset, block size in the file, uncompressed size).
pub fn bgzf_blocks(data: &[u8]) -> Result<Vec<(u64, usize, usize)>, String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 18 <= data.len() {
        if data[pos] != 0x1f || data[pos + 1] != 0x8b || data[pos + 3] & 4 == 0 {
            return Err("not BGZF".into());
        }
        let xlen = u16::from_le_bytes([data[pos + 10], data[pos + 11]]) as usize;
        let xend = pos.checked_add(12).and_then(|v| v.checked_add(xlen)).filter(|&e| e <= data.len()).ok_or("truncated BGZF extra field")?;
        let mut q = pos + 12;
        let mut bs = None;
        while q + 4 <= xend {
            let sl = u16::from_le_bytes([data[q + 2], data[q + 3]]) as usize;
            if data[q] == b'B' && data[q + 1] == b'C' && sl == 2 && q + 6 <= xend {
                bs = Some(u16::from_le_bytes([data[q + 4], data[q + 5]]) as usize + 1);
            }
            q = q.saturating_add(4).saturating_add(sl);
        }
        let bs = bs.ok_or("BGZF block without BC field")?;
        let min_bs = 12usize.checked_add(xlen).and_then(|v| v.checked_add(8)).ok_or("bad BGZF block size")?;
        if bs < min_bs {
            return Err("bad BGZF block size (too small for header + trailer)".into());
        }
        let end = pos.checked_add(bs).filter(|&e| e <= data.len()).ok_or("truncated BGZF block")?;
        let isize = u32::from_le_bytes(data[end - 4..end].try_into().unwrap()) as usize;
        out.push((pos as u64, bs, isize));
        pos = end;
    }
    Ok(out)
}

/// The UCSC binning scheme bin of [beg, end) (0-based, end exclusive). SAMv1 §5.3.
pub fn reg2bin(beg: i64, end: i64) -> u32 {
    let end = end - 1;
    for (sh, off) in [(14, 4681), (17, 585), (20, 73), (23, 9), (26, 1)] {
        if beg >> sh == end >> sh {
            return (off + (beg >> sh)) as u32;
        }
    }
    0
}

/// Every bin that may overlap [beg, end).
pub fn reg2bins(beg: i64, end: i64) -> Vec<u32> {
    let end = end - 1;
    let mut v = vec![0u32];
    for (sh, off) in [(26, 1), (23, 9), (20, 73), (17, 585), (14, 4681)] {
        for k in (off + (beg >> sh))..=(off + (end >> sh)) {
            v.push(k as u32);
        }
    }
    v
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bai {
    /// Per reference: bins (bin → chunks of virtual offsets [beg, end)) and the 16 kb linear index.
    pub refs: Vec<(Vec<(u32, Vec<(u64, u64)>)>, Vec<u64>)>,
}

fn voff(blocks: &[(u64, usize, usize)], starts: &[usize], u: usize) -> u64 {
    if blocks.is_empty() || starts.is_empty() {
        return 0;
    }
    // The block holding uncompressed offset u (a record never starts at a block's very end).
    let k = match starts.binary_search(&u) {
        Ok(k) => k,
        Err(k) => k.saturating_sub(1),
    };
    let k = if k < blocks.len() && u.saturating_sub(starts[k]) == blocks[k].2 && k + 1 < blocks.len() { k + 1 } else { k };
    (blocks[k].0 << 16) | (u.saturating_sub(starts[k])) as u64
}

/// Build a BAI for a coordinate-sorted BAM held in memory.
pub fn build_bai(bam: &[u8]) -> Result<Bai, String> {
    let blocks = bgzf_blocks(bam)?;
    let mut starts = Vec::with_capacity(blocks.len());
    let mut acc = 0usize;
    for b in &blocks {
        starts.push(acc);
        acc = acc.saturating_add(b.2);
    }
    let d = gunzip(bam)?;
    let rd_i32 = |p: usize| -> Result<i32, String> {
        let s = d.get(p..p.checked_add(4).ok_or("BAM: offset overflow")?).ok_or("BAM: truncated header")?;
        Ok(i32::from_le_bytes(s.try_into().unwrap()))
    };
    if d.get(..4) != Some(b"BAM\x01") {
        return Err("not a BAM file".into());
    }
    let lt = rd_i32(4)?.max(0) as usize;
    let mut p = 8usize.checked_add(lt).ok_or("BAM: header length overflow")?;
    let nref = rd_i32(p)?.max(0) as usize;
    if nref > MAX_INDEX_ENTRIES {
        return Err(format!("BAM: reference count {nref} exceeds limit"));
    }
    p = p.checked_add(4).ok_or("BAM: offset overflow")?;
    for _ in 0..nref {
        let ln = rd_i32(p)?.max(0) as usize;
        p = p.checked_add(8).and_then(|v| v.checked_add(ln)).filter(|&e| e <= d.len()).ok_or("BAM: truncated reference table")?;
    }
    let mut bai = Bai { refs: vec![(Vec::new(), Vec::new()); nref] };
    while p + 4 <= d.len() {
        let bs = rd_i32(p)?.max(0) as usize;
        let start = p;
        let end = p.checked_add(4).and_then(|v| v.checked_add(bs)).filter(|&e| e <= d.len()).ok_or("BAM: truncated record")?;
        let b = &d[p + 4..end];
        p = end;
        if b.len() < 32 {
            return Err("BAM: record too short".into());
        }
        let refid = i32::from_le_bytes(b[0..4].try_into().unwrap());
        let pos = i32::from_le_bytes(b[4..8].try_into().unwrap()) as i64;
        if refid < 0 || refid as usize >= nref || pos < 0 {
            continue;
        }
        let lrn = b[8] as usize;
        let ncig = u16::from_le_bytes([b[12], b[13]]) as usize;
        let cig_end = 32usize.checked_add(lrn).and_then(|v| v.checked_add(ncig.checked_mul(4)?)).filter(|&e| e <= b.len()).ok_or("BAM: truncated CIGAR")?;
        let _ = cig_end;
        let mut span = 0i64;
        for k in 0..ncig {
            let o = 32 + lrn + 4 * k;
            let x = u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
            if matches!(x & 15, 0 | 2 | 3 | 7 | 8) {
                span = span.saturating_add((x >> 4) as i64);
            }
        }
        let rend = pos.saturating_add(span.max(1));
        if rend > (1i64 << 29) {
            return Err("BAM coordinate exceeds BAI 512 Mb limit (use CSI index)".into());
        }
        let bin = reg2bin(pos, rend);
        let (v0, v1) = (voff(&blocks, &starts, start), voff(&blocks, &starts, end));
        let r = &mut bai.refs[refid as usize];
        match r.0.iter_mut().find(|x| x.0 == bin) {
            Some(x) => match x.1.last_mut() {
                Some(c) if c.1 >> 16 == v0 >> 16 || c.1 == v0 => c.1 = v1,
                _ => x.1.push((v0, v1)),
            },
            None => r.0.push((bin, vec![(v0, v1)])),
        }
        for w in (pos >> 14)..=((rend - 1) >> 14) {
            let w = w as usize;
            if r.1.len() <= w {
                r.1.resize(w + 1, 0);
            }
            if r.1[w] == 0 {
                r.1[w] = v0;
            }
        }
    }
    for r in bai.refs.iter_mut() {
        r.0.sort_by_key(|x| x.0);
        // Fill linear-index holes from the left (as samtools does).
        for i in 1..r.1.len() {
            if r.1[i] == 0 {
                r.1[i] = r.1[i - 1];
            }
        }
    }
    Ok(bai)
}

pub fn write_bai(b: &Bai) -> Vec<u8> {
    let mut o = b"BAI\x01".to_vec();
    o.extend((b.refs.len() as i32).to_le_bytes());
    for (bins, lin) in &b.refs {
        o.extend((bins.len() as i32).to_le_bytes());
        for (bin, ch) in bins {
            o.extend(bin.to_le_bytes());
            o.extend((ch.len() as i32).to_le_bytes());
            for (a, z) in ch {
                o.extend(a.to_le_bytes());
                o.extend(z.to_le_bytes());
            }
        }
        o.extend((lin.len() as i32).to_le_bytes());
        for x in lin {
            o.extend(x.to_le_bytes());
        }
    }
    o
}

pub fn read_bai(d: &[u8]) -> Result<Bai, String> {
    if d.get(..4) != Some(b"BAI\x01") {
        return Err("not a BAI index".into());
    }
    let mut p = 4usize;
    let mut rd = |n: usize| -> Result<&[u8], String> {
        let end = p.checked_add(n).ok_or("BAI ends early")?;
        let s = d.get(p..end).ok_or("BAI ends early")?;
        p = end;
        Ok(s)
    };
    let i32_ = |b: &[u8]| i32::from_le_bytes(b.try_into().unwrap());
    let u64_ = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap());
    let nref = i32_(rd(4)?).max(0) as usize;
    if nref > MAX_INDEX_ENTRIES {
        return Err("BAI: too many references".into());
    }
    let mut bai = Bai::default();
    for _ in 0..nref {
        let nbin = i32_(rd(4)?).max(0) as usize;
        if nbin > MAX_INDEX_ENTRIES {
            return Err("BAI: too many bins".into());
        }
        let mut bins = Vec::new();
        for _ in 0..nbin {
            let bin = u32::from_le_bytes(rd(4)?.try_into().unwrap());
            let nch = i32_(rd(4)?).max(0) as usize;
            if nch > MAX_INDEX_ENTRIES {
                return Err("BAI: too many chunks".into());
            }
            let mut ch = Vec::new();
            for _ in 0..nch {
                ch.push((u64_(rd(8)?), u64_(rd(8)?)));
            }
            bins.push((bin, ch));
        }
        let nint = i32_(rd(4)?).max(0) as usize;
        if nint > MAX_INDEX_ENTRIES {
            return Err("BAI: too many linear index intervals".into());
        }
        let mut lin = Vec::new();
        for _ in 0..nint {
            lin.push(u64_(rd(8)?));
        }
        bai.refs.push((bins, lin));
    }
    Ok(bai)
}

/// Merged chunks of virtual offsets that may hold reads overlapping [beg, end) (0-based).
pub fn bai_chunks(bai: &Bai, rid: usize, beg: i64, end: i64) -> Vec<(u64, u64)> {
    let Some((bins, lin)) = bai.refs.get(rid) else { return vec![] };
    let minoff = lin.get((beg >> 14) as usize).copied().or(lin.last().copied()).unwrap_or(0);
    let want = reg2bins(beg, end);
    let mut ch: Vec<(u64, u64)> = bins.iter().filter(|b| want.contains(&b.0) && b.0 != 37450).flat_map(|b| b.1.iter().copied()).filter(|c| c.1 > minoff).collect();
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

/// Fetch the records overlapping `rname:[beg, end)` (0-based) through the index, inflating only
/// the BGZF blocks the chunks cover. Returns the records and how many blocks were inflated.
pub fn bam_fetch(bam: &[u8], bai: &Bai, rname: &str, beg: i64, end: i64) -> Result<(Vec<SamRec>, usize), String> {
    // The header (refs) from the first blocks.
    let hdr = read_bam_header(bam)?;
    let rid = hdr.refs.iter().position(|r| r.0 == rname).ok_or_else(|| format!("no reference {rname}"))?;
    let blocks = bgzf_blocks(bam)?;
    let mut used = 0usize;
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for (a, z) in bai_chunks(bai, rid, beg, end) {
        // Inflate the blocks from a's block through z's block.
        let (c0, c1) = (a >> 16, z >> 16);
        let mut buf = Vec::new();
        for b in blocks.iter().filter(|b| b.0 >= c0 && b.0 <= c1) {
            buf.extend(inflate_block(bam, *b)?);
            used += 1;
        }
        let mut p = (a & 0xffff) as usize;
        let last_start: usize = blocks.iter().filter(|b| b.0 >= c0 && b.0 < c1).map(|b| b.2).sum::<usize>() + (z & 0xffff) as usize;
        while p + 4 <= buf.len() && p < last_start {
            let bs_i32 = i32::from_le_bytes(buf[p..p + 4].try_into().unwrap());
            let Ok(bs) = usize::try_from(bs_i32) else {
                break;
            };
            let Some(rec_end) = p.checked_add(4).and_then(|v| v.checked_add(bs)) else {
                break;
            };
            if rec_end > buf.len() {
                break;
            }
            let one = single_record_bam(&hdr, &buf[p..rec_end])?;
            let key = (c0, p);
            p = rec_end;
            for r in one {
                let s = r.pos as i64 - 1;
                let e = s + crate::bio::ref_span(&r.cigar).max(1) as i64;
                if r.rname == rname && s < end && e > beg && seen.insert(key) {
                    out.push(r);
                }
            }
        }
    }
    out.sort_by_key(|r| r.pos);
    Ok((out, used))
}

fn inflate_block(bam: &[u8], b: (u64, usize, usize)) -> Result<Vec<u8>, String> {
    let s = usize::try_from(b.0).map_err(|_| "BGZF offset overflow")?;
    let xlen_bytes = bam.get(s.checked_add(10).ok_or("BGZF offset overflow")?..s.checked_add(12).ok_or("BGZF offset overflow")?).ok_or("truncated BGZF header")?;
    let xlen = u16::from_le_bytes([xlen_bytes[0], xlen_bytes[1]]) as usize;
    let start = s.checked_add(12).and_then(|v| v.checked_add(xlen)).ok_or("BGZF header overflow")?;
    let block_end = s.checked_add(b.1).filter(|&e| e <= bam.len()).ok_or("truncated BGZF block")?;
    let data_end = block_end.checked_sub(8).filter(|&e| e >= start).ok_or("bad BGZF block size")?;
    let expected_crc = u32::from_le_bytes(bam[data_end..data_end + 4].try_into().unwrap());
    if b.2 == 0 {
        if expected_crc != 0 {
            return Err("BGZF empty block CRC32 mismatch".into());
        }
        return Ok(vec![]);
    }
    let out = inflate_max(&bam[start..data_end], b.2, 1 << 17).map_err(|e| e.to_string())?;
    if out.len() != b.2 {
        return Err("BGZF block size mismatch".into());
    }
    if crc32(&out) != expected_crc {
        return Err("BGZF block CRC32 mismatch".into());
    }
    Ok(out)
}

fn read_bam_header(bam: &[u8]) -> Result<Sam, String> {
    // Inflate blocks until the header is complete.
    let blocks = bgzf_blocks(bam)?;
    let mut d = Vec::new();
    for b in &blocks {
        d.extend(inflate_block(bam, *b)?);
        if d.len() >= 12 {
            let lt_i32 = i32::from_le_bytes(d[4..8].try_into().unwrap());
            let Ok(lt) = usize::try_from(lt_i32) else {
                return Err("BAM header text length negative".into());
            };
            let Some(mut p) = 8usize.checked_add(lt) else {
                return Err("BAM header text length overflow".into());
            };
            if p.checked_add(4).is_some_and(|e| d.len() >= e) {
                let n_i32 = i32::from_le_bytes(d[p..p + 4].try_into().unwrap());
                let Ok(n) = usize::try_from(n_i32) else {
                    return Err("BAM reference count negative".into());
                };
                p += 4;
                let mut ok = true;
                for _ in 0..n {
                    if p.checked_add(4).is_none_or(|e| d.len() < e) {
                        ok = false;
                        break;
                    }
                    let ln_i32 = i32::from_le_bytes(d[p..p + 4].try_into().unwrap());
                    let Ok(ln) = usize::try_from(ln_i32) else {
                        return Err("BAM reference name length negative".into());
                    };
                    let Some(next_p) = p.checked_add(8).and_then(|v| v.checked_add(ln)) else {
                        return Err("BAM reference header overflow".into());
                    };
                    p = next_p;
                    if d.len() < p {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    d.truncate(p);
                    let mut s = read_bam(&d)?;
                    s.recs.clear();
                    return Ok(s);
                }
            }
        }
    }
    Err("BAM header incomplete".into())
}

pub(crate) fn single_record_bam(hdr: &Sam, rec: &[u8]) -> Result<Vec<SamRec>, String> {
    // Reuse the BAM reader on a synthetic stream: header with the same refs + one record.
    let mut d = b"BAM\x01".to_vec();
    d.extend(0i32.to_le_bytes());
    d.extend((hdr.refs.len() as i32).to_le_bytes());
    for (n, l) in &hdr.refs {
        d.extend((n.len() as i32 + 1).to_le_bytes());
        d.extend(n.as_bytes());
        d.push(0);
        d.extend((*l as u32).to_le_bytes());
    }
    d.extend(rec);
    Ok(read_bam(&d)?.recs)
}

// ---------------------------------------------------------------- BCF 2.2

#[derive(Clone, Copy, PartialEq, Eq)]
enum BcfInt {
    Val(i64),
    Missing,
    EndOfVec,
}

fn typed_get(b: &[u8], p: &mut usize, depth: u8) -> Result<(u8, usize), String> {
    if depth > MAX_BCF_DEPTH {
        return Err("BCF: typed descriptor recursion limit exceeded".into());
    }
    let d = *b.get(*p).ok_or("BCF: ends early")?;
    *p += 1;
    let mut n = (d >> 4) as usize;
    if n == 15 {
        let (t, cnt) = typed_get(b, p, depth + 1)?;
        if cnt != 1 {
            return Err("BCF: overflow length must be a scalar integer".into());
        }
        n = match int_at_kind(b, p, t)? {
            BcfInt::Val(v) if v >= 0 => usize::try_from(v).map_err(|_| "BCF: vector length overflow")?,
            _ => return Err("BCF: missing or negative count".into()),
        };
    }
    Ok((d & 15, n))
}

fn int_at_kind(b: &[u8], p: &mut usize, t: u8) -> Result<BcfInt, String> {
    let (v, w, miss) = match t {
        1 => (b.get(*p).map(|&x| x as i8 as i64), 1usize, i8::MIN as i64),
        2 => {
            let end = p.checked_add(2).ok_or("BCF: ends early")?;
            (b.get(*p..end).map(|x| i16::from_le_bytes(x.try_into().unwrap()) as i64), 2, i16::MIN as i64)
        }
        3 => {
            let end = p.checked_add(4).ok_or("BCF: ends early")?;
            (b.get(*p..end).map(|x| i32::from_le_bytes(x.try_into().unwrap()) as i64), 4, i32::MIN as i64)
        }
        _ => return Err(format!("BCF: type {t} is not an integer")),
    };
    let v = v.ok_or("BCF: ends early")?;
    *p += w;
    if v == miss {
        Ok(BcfInt::Missing)
    } else if v == miss + 1 {
        Ok(BcfInt::EndOfVec)
    } else {
        Ok(BcfInt::Val(v))
    }
}

fn int_at(b: &[u8], p: &mut usize, t: u8) -> Result<Option<i64>, String> {
    Ok(match int_at_kind(b, p, t)? {
        BcfInt::Val(v) => Some(v),
        BcfInt::Missing | BcfInt::EndOfVec => None,
    })
}

/// A typed value as VCF text (comma-separated vector; '.' for missing; stops at BCF end-of-vector sentinel).
fn typed_text(b: &[u8], p: &mut usize, t: u8, n: usize) -> Result<String, String> {
    match t {
        0 => Ok(String::new()),
        1..=3 => {
            let w = match t { 1 => 1usize, 2 => 2, _ => 4 };
            let total = n.checked_mul(w).ok_or("BCF: integer vector overflow")?;
            let end_pos = p.checked_add(total).filter(|&e| e <= b.len()).ok_or("BCF: ends early")?;
            let mut v = Vec::new();
            let mut any_non_missing = false;
            for _ in 0..n {
                match int_at_kind(b, p, t)? {
                    BcfInt::Val(x) => {
                        any_non_missing = true;
                        v.push(x.to_string());
                    }
                    BcfInt::Missing => v.push(".".into()),
                    BcfInt::EndOfVec => break,
                }
            }
            *p = end_pos;
            Ok(if v.is_empty() && n > 0 || (v.len() == 1 && !any_non_missing) {
                ".".into()
            } else {
                v.join(",")
            })
        }
        5 => {
            let total = n.checked_mul(4).ok_or("BCF: float vector overflow")?;
            let end_pos = p.checked_add(total).filter(|&e| e <= b.len()).ok_or("BCF: ends early")?;
            let mut v = Vec::new();
            let mut any_non_missing = false;
            for _ in 0..n {
                let x = &b[*p..*p + 4];
                *p += 4;
                let bits = u32::from_le_bytes(x.try_into().unwrap());
                if bits == 0x7F80_0002 {
                    break; // BCF end-of-vector sentinel
                } else if bits == 0x7F80_0001 {
                    v.push(".".into()); // BCF missing value sentinel
                } else {
                    any_non_missing = true;
                    v.push(fmt_f(f32::from_bits(bits)));
                }
            }
            *p = end_pos;
            Ok(if v.is_empty() && n > 0 || (v.len() == 1 && !any_non_missing) {
                ".".into()
            } else {
                v.join(",")
            })
        }
        7 => {
            let end_pos = p.checked_add(n).filter(|&e| e <= b.len()).ok_or("BCF: ends early")?;
            let s = &b[*p..end_pos];
            *p = end_pos;
            // In BCF string vectors, NUL terminates early padding.
            let nul = s.iter().position(|&c| c == 0).unwrap_or(s.len());
            Ok(String::from_utf8_lossy(&s[..nul]).to_string())
        }
        _ => Err(format!("BCF: unknown type {t}")),
    }
}

fn fmt_f(x: f32) -> String {
    let s = format!("{x}");
    s
}

/// The header dictionaries: strings (FILTER/INFO/FORMAT IDs, PASS first; honours IDX=) and contigs.
fn bcf_dicts(meta: &[String]) -> Result<(Vec<String>, Vec<String>), String> {
    let mut strs: Vec<Option<String>> = vec![Some("PASS".into())];
    let mut ctg = Vec::new();
    for m in meta {
        let field = |k: &str| m.split(['<', ',', '>']).find_map(|x| x.strip_prefix(k)).map(String::from);
        if m.starts_with("contig=") {
            if let Some(id) = field("ID=") {
                ctg.push(id);
            }
        } else if m.starts_with("FILTER=") || m.starts_with("INFO=") || m.starts_with("FORMAT=") {
            let Some(id) = field("ID=") else { continue };
            if let Some(ix) = field("IDX=").and_then(|x| x.parse::<usize>().ok()) {
                if ix > MAX_BCF_DICT_IDX {
                    return Err(format!("BCF header IDX={ix} exceeds limit ({MAX_BCF_DICT_IDX})"));
                }
                if strs.len() <= ix {
                    strs.resize(ix + 1, None);
                }
                strs[ix] = Some(id);
            } else if !strs.iter().flatten().any(|s| *s == id) {
                strs.push(Some(id));
            }
        }
    }
    Ok((strs.into_iter().map(|s| s.unwrap_or_default()).collect(), ctg))
}

/// Read a BCF 2.x file (BGZF-compressed or plain) into the same [`Vcf`] as the text reader.
/// FORMAT values become VCF text per sample (GT decoded to `0/1`, `1|1`…).
pub fn read_bcf(data: &[u8]) -> Result<Vcf, String> {
    let d = gunzip(data)?;
    if d.get(..3) != Some(b"BCF") {
        return Err("not a BCF file (magic)".into());
    }
    let lt = u32::from_le_bytes(d.get(5..9).ok_or("BCF: ends early")?.try_into().unwrap()) as usize;
    let hdr_end = 9usize.checked_add(lt).filter(|&e| e <= d.len()).ok_or("BCF: header ends early")?;
    let text = String::from_utf8_lossy(&d[9..hdr_end]).trim_end_matches('\0').to_string();
    let mut v = crate::bio::read_vcf(text.as_bytes())?;
    let (strs, ctg) = bcf_dicts(&v.meta)?;
    let ns = v.samples.len();
    if ns > MAX_INDEX_ENTRIES {
        return Err(format!("BCF: sample count {ns} exceeds limit"));
    }
    let mut p = hdr_end;
    while p + 8 <= d.len() {
        let ls = u32::from_le_bytes(d[p..p + 4].try_into().unwrap()) as usize;
        let li = u32::from_le_bytes(d[p + 4..p + 8].try_into().unwrap()) as usize;
        p += 8;
        let rec_len = ls.checked_add(li).ok_or("BCF: record size overflow")?;
        let rec_end = p.checked_add(rec_len).filter(|&e| e <= d.len()).ok_or("BCF: record ends early")?;
        let b = &d[p..rec_end];
        p = rec_end;
        if b.len() < 24 || ls < 24 {
            return Err("BCF: record too short".into());
        }
        let i32_ = |o: usize| i32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let chrom = ctg.get(i32_(0) as usize).cloned().unwrap_or_else(|| i32_(0).to_string());
        let pos = (i32_(4) as i64).saturating_add(1).max(0);
        let qb = u32::from_le_bytes(b[12..16].try_into().unwrap());
        let ninfo = u16::from_le_bytes([b[16], b[17]]) as usize;
        let nall = u16::from_le_bytes([b[18], b[19]]) as usize;
        let nfmt = b[23] as usize;
        let mut q = 24usize;
        let (t, n) = typed_get(b, &mut q, 0)?;
        let id = typed_text(b, &mut q, t, n)?;
        let mut alleles = Vec::with_capacity(nall.min(64));
        for _ in 0..nall {
            let (t, n) = typed_get(b, &mut q, 0)?;
            alleles.push(typed_text(b, &mut q, t, n)?);
        }
        let (t, n) = typed_get(b, &mut q, 0)?;
        let mut filters = Vec::new();
        if t != 0 {
            let w = match t { 1 => 1usize, 2 => 2, 3 => 4, _ => return Err(format!("BCF: bad filter type {t}")) };
            let end_pos = q.checked_add(n.checked_mul(w).ok_or("BCF: filter vector overflow")?).filter(|&e| e <= ls).ok_or("BCF: ends early")?;
            for _ in 0..n {
                match int_at_kind(b, &mut q, t)? {
                    BcfInt::Val(k) => filters.push(strs.get(k as usize).cloned().unwrap_or_default()),
                    BcfInt::Missing => {}
                    BcfInt::EndOfVec => break,
                }
            }
            q = end_pos;
        }
        let mut info = Vec::with_capacity(ninfo.min(64));
        for _ in 0..ninfo {
            let (kt, _) = typed_get(b, &mut q, 0)?;
            let key = int_at(b, &mut q, kt)?.unwrap_or(0);
            let (t, n) = typed_get(b, &mut q, 0)?;
            let val = typed_text(b, &mut q, t, n)?;
            info.push((strs.get(key as usize).cloned().unwrap_or_default(), if t == 0 { String::new() } else { val }));
        }
        let mut q = ls;
        let mut cols: Vec<Vec<String>> = vec![Vec::new(); ns];
        let mut keys = Vec::new();
        for _ in 0..nfmt {
            let (kt, _) = typed_get(b, &mut q, 0)?;
            let key = strs.get(int_at(b, &mut q, kt)?.unwrap_or(0) as usize).cloned().unwrap_or_default();
            let (t, n) = typed_get(b, &mut q, 0)?;
            for col in cols.iter_mut() {
                if key == "GT" && (1..=3).contains(&t) {
                    let w = match t { 1 => 1usize, 2 => 2, _ => 4 };
                    let end_pos = q.checked_add(n.checked_mul(w).ok_or("BCF: GT vector overflow")?).filter(|&e| e <= b.len()).ok_or("BCF: ends early")?;
                    let mut s = String::new();
                    let mut emitted = 0usize;
                    for _ in 0..n {
                        match int_at_kind(b, &mut q, t)? {
                            BcfInt::EndOfVec => break,
                            BcfInt::Missing => {
                                if emitted > 0 {
                                    s.push('/');
                                }
                                s.push('.');
                                emitted += 1;
                            }
                            BcfInt::Val(x) => {
                                if emitted > 0 {
                                    s.push(if x & 1 == 1 { '|' } else { '/' });
                                }
                                let a = (x >> 1) - 1;
                                s += &if a < 0 { ".".to_string() } else { a.to_string() };
                                emitted += 1;
                            }
                        }
                    }
                    q = end_pos;
                    col.push(if s.is_empty() { ".".into() } else { s });
                } else {
                    col.push(typed_text(b, &mut q, t, n)?);
                }
            }
            keys.push(key);
        }
        v.vars.push(Variant {
            chrom,
            pos: pos as u64,
            id: if id.is_empty() { ".".into() } else { id },
            reff: alleles.first().cloned().unwrap_or_default(),
            alt: if alleles.len() > 1 { alleles[1..].to_vec() } else { vec![".".into()] },
            qual: if qb == 0x7F80_0001 { None } else { Some(f32::from_bits(qb) as f64) },
            filter: if filters.is_empty() { ".".into() } else { filters.join(";") },
            info,
            format: keys.join(":"),
            samples: if keys.is_empty() { vec![] } else { cols.into_iter().map(|c| c.join(":")).collect() },
        });
    }
    Ok(v)
}

fn put_typed_int(o: &mut Vec<u8>, v: &[i32]) {
    put_desc(o, 3, v.len());
    for x in v {
        o.extend(x.to_le_bytes());
    }
}
fn put_desc(o: &mut Vec<u8>, t: u8, n: usize) {
    if n < 15 {
        o.push((n as u8) << 4 | t);
    } else {
        o.push(0xF0 | t);
        o.push(0x13);
        o.extend((n as i32).to_le_bytes());
    }
}
fn put_str(o: &mut Vec<u8>, s: &str) {
    put_desc(o, 7, s.len());
    o.extend(s.as_bytes());
}

/// BCF writer (uncompressed BCF inside BGZF stored blocks): integers as int32, floats as float,
/// strings as char; FORMAT GT encoded per spec, other FORMAT keys as strings. For round trips.
pub fn write_bcf(v: &Vcf, header_text: &str) -> Vec<u8> {
    let (strs, ctg) = bcf_dicts(&v.meta).unwrap_or_else(|_| (vec!["PASS".into()], Vec::new()));
    let sidx = |k: &str| strs.iter().position(|s| s == k).unwrap_or(0) as i32;
    let mut d = b"BCF\x02\x02".to_vec();
    let h = format!("{header_text}\0");
    d.extend((h.len() as u32).to_le_bytes());
    d.extend(h.as_bytes());
    for x in &v.vars {
        let mut s = Vec::new();
        s.extend((ctg.iter().position(|c| *c == x.chrom).unwrap_or(0) as i32).to_le_bytes());
        s.extend((x.pos as i32 - 1).to_le_bytes());
        s.extend((x.reff.len() as i32).to_le_bytes());
        s.extend(x.qual.map(|q| (q as f32).to_bits()).unwrap_or(0x7F80_0001).to_le_bytes());
        let alts: Vec<&String> = x.alt.iter().filter(|a| *a != ".").collect();
        s.extend((x.info.len() as u16).to_le_bytes());
        s.extend((1 + alts.len() as u16).to_le_bytes());
        let fmt: Vec<&str> = if x.format.is_empty() || x.samples.is_empty() { vec![] } else { x.format.split(':').collect() };
        let nsamp = x.samples.len();
        s.extend((nsamp as u32 & 0xFF_FFFF | (fmt.len() as u32) << 24).to_le_bytes());
        put_str(&mut s, if x.id == "." { "" } else { &x.id });
        put_str(&mut s, &x.reff);
        for a in &alts {
            put_str(&mut s, a);
        }
        let fl: Vec<i32> = if x.filter == "." { vec![] } else { x.filter.split(';').map(sidx).collect() };
        put_typed_int(&mut s, &fl);
        for (k, val) in &x.info {
            put_typed_int(&mut s, &[sidx(k)]);
            if val.is_empty() {
                s.push(0);
            } else if let Ok(iv) = val.split(',').map(|t| t.parse::<i32>()).collect::<Result<Vec<_>, _>>() {
                put_typed_int(&mut s, &iv);
            } else if let Ok(fv) = val.split(',').map(|t| t.parse::<f32>()).collect::<Result<Vec<_>, _>>() {
                put_desc(&mut s, 5, fv.len());
                for f in fv {
                    s.extend(f.to_le_bytes());
                }
            } else {
                put_str(&mut s, val);
            }
        }
        let mut ind = Vec::new();
        for (fi, key) in fmt.iter().enumerate() {
            put_typed_int(&mut ind, &[sidx(key)]);
            let vals: Vec<String> = x.samples.iter().map(|c| c.split(':').nth(fi).unwrap_or(".").to_string()).collect();
            if *key == "GT" {
                let enc: Vec<Vec<i32>> = vals
                    .iter()
                    .map(|g| {
                        let mut out = Vec::new();
                        let mut phased = false;
                        for (k, part) in g.split(['/', '|']).enumerate() {
                            if k > 0 {
                                phased = g.as_bytes().iter().filter(|c| **c == b'/' || **c == b'|').nth(k - 1) == Some(&b'|');
                            }
                            let a: i32 = part.parse::<i32>().map(|a| a + 1).unwrap_or(0);
                            out.push(a << 1 | (k > 0 && phased) as i32);
                        }
                        out
                    })
                    .collect();
                let w = enc.iter().map(Vec::len).max().unwrap_or(1);
                put_desc(&mut ind, 3, w);
                for e in enc {
                    for k in 0..w {
                        ind.extend(e.get(k).copied().unwrap_or(i32::MIN + 1).to_le_bytes());
                    }
                }
            } else {
                let w = vals.iter().map(String::len).max().unwrap_or(0);
                put_desc(&mut ind, 7, w);
                for val in vals {
                    let mut b = val.into_bytes();
                    b.resize(w, 0);
                    ind.extend(b);
                }
            }
        }
        d.extend((s.len() as u32).to_le_bytes());
        d.extend((ind.len() as u32).to_le_bytes());
        d.extend(s);
        d.extend(ind);
    }
    let mut o = Vec::new();
    for c in d.chunks(60000) {
        o.extend(crate::bio::bgzf_block_pub(c));
    }
    o.extend(crate::bio::bgzf_block_pub(&[]));
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bio::{write_bam, write_sam};

    #[test]
    fn aux_tags_roundtrip() {
        let tags: Vec<String> = ["NM:i:1", "AS:i:-300", "XL:i:70000", "MD:Z:4^A2", "RG:Z:grp", "XA:A:x", "XF:f:0.5", "XB:B:c,1,-2", "XH:H:1AE3"].iter().map(|s| s.to_string()).collect();
        assert_eq!(decode_aux(&encode_aux(&tags)).unwrap(), tags);
        // Hand-made BAM aux bytes (SAMv1 §4.2.4 layout): NM:C:3, XS:s:-5.
        let b = [b'N', b'M', b'C', 3, b'X', b'S', b's', 0xFB, 0xFF];
        assert_eq!(decode_aux(&b).unwrap(), vec!["NM:i:3".to_string(), "XS:i:-5".into()]);
    }

    fn big_sam() -> Sam {
        let mut sam = Sam { header: vec!["@HD\tVN:1.6\tSO:coordinate".into(), "@SQ\tSN:chr1\tLN:200000".into(), "@SQ\tSN:chr2\tLN:50000".into()], refs: vec![("chr1".into(), 200000), ("chr2".into(), 50000)], recs: vec![] };
        let seq = "ACGT".repeat(25);
        for k in 0..4000u64 {
            let (rn, pos) = if k < 3000 { ("chr1", 1 + k * 60) } else { ("chr2", 1 + (k - 3000) * 40) };
            sam.recs.push(SamRec { qname: format!("r{k}"), flag: 0, rname: rn.into(), pos, mapq: 60, cigar: vec![(100, 'M')], seq: seq.clone(), qual: vec![30; 100], tags: vec![format!("NM:i:{}", k % 3)] });
        }
        sam
    }

    #[test]
    fn bai_query_matches_scan() {
        let sam = big_sam();
        let bam = write_bam(&sam);
        assert!(bgzf_blocks(&bam).unwrap().len() > 5);
        let bai = read_bai(&write_bai(&build_bai(&bam).unwrap())).unwrap();
        assert_eq!(bai.refs.len(), 2);
        for (rn, beg, end) in [("chr1", 50_000i64, 52_000i64), ("chr1", 0, 10), ("chr2", 30_000, 45_000), ("chr1", 179_900, 200_000)] {
            let want: Vec<String> = sam.recs.iter().filter(|r| r.rname == rn && (r.pos as i64 - 1) < end && (r.pos as i64 - 1 + 100) > beg).map(|r| r.qname.clone()).collect();
            let (got, blocks) = bam_fetch(&bam, &bai, rn, beg, end).unwrap();
            assert_eq!(got.iter().map(|r| r.qname.clone()).collect::<Vec<_>>(), want, "{rn}:{beg}-{end}");
            assert!(blocks < bgzf_blocks(&bam).unwrap().len(), "index must avoid inflating everything");
            assert!(got.iter().all(|r| r.tags.len() == 1));
        }
        assert_eq!(reg2bin(0, 1), 4681);
        assert_eq!(reg2bin(0, 1 << 26), 1);
        // SAM text round trip keeps the tags.
        let t = write_sam(&Sam { recs: sam.recs[..2].to_vec(), ..sam.clone() });
        assert!(t.contains("\tNM:i:1\n"));
    }

    #[test]
    fn bcf_roundtrip_matches_vcf() {
        let txt = "##fileformat=VCFv4.3\n##contig=<ID=chr1,length=1000>\n##contig=<ID=chr2,length=500>\n##FILTER=<ID=q10,Description=\"low\">\n##INFO=<ID=DP,Number=1,Type=Integer,Description=\"d\">\n##INFO=<ID=AF,Number=A,Type=Float,Description=\"f\">\n##INFO=<ID=DB,Number=0,Type=Flag,Description=\"db\">\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"g\">\n##FORMAT=<ID=GQ,Number=1,Type=Integer,Description=\"q\">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts1\ts2\nchr1\t10\trs1\tA\tG\t50\tPASS\tDP=14;AF=0.5;DB\tGT:GQ\t0/1:30\t1|1:40\nchr2\t200\t.\tAC\tA,ACC\t.\tq10\tDP=3\tGT:GQ\t1/2:7\t0/0:99\n";
        let v = crate::bio::read_vcf(txt.as_bytes()).unwrap();
        let header: String = txt.lines().take_while(|l| l.starts_with('#')).map(|l| format!("{l}\n")).collect();
        let b = read_bcf(&write_bcf(&v, &header)).unwrap();
        assert_eq!(b.samples, v.samples);
        assert_eq!(b.vars.len(), 2);
        for (x, y) in b.vars.iter().zip(&v.vars) {
            assert_eq!((&x.chrom, x.pos, &x.id, &x.reff, &x.alt, x.qual, &x.filter), (&y.chrom, y.pos, &y.id, &y.reff, &y.alt, y.qual, &y.filter));
            assert_eq!(x.info, y.info);
        }
        assert_eq!(b.vars[0].format, "GT:GQ");
        assert_eq!(b.vars[0].samples, vec!["0/1:30".to_string(), "1|1:40".into()]);
        assert_eq!(b.vars[1].samples[0], "1/2:7");
        // A hand-assembled record (VCFv4.3 §6.3 layout) decodes: chr1:5 T>C, int8 DP=7, GT 0|1.
        let mut rec = Vec::new();
        rec.extend(0i32.to_le_bytes());
        rec.extend(4i32.to_le_bytes());
        rec.extend(1i32.to_le_bytes());
        rec.extend(0x7F80_0001u32.to_le_bytes());
        rec.extend(1u16.to_le_bytes());
        rec.extend(2u16.to_le_bytes());
        rec.extend((1u32 | 1 << 24).to_le_bytes());
        rec.push(0x07); // empty ID
        rec.extend([0x17, b'T', 0x17, b'C']);
        rec.extend([0x11, 0]); // FILTER PASS (int8)
        rec.extend([0x11, 2, 0x11, 7]); // INFO key 2 (DP), int8 7
        let ind = [0x11u8, 5, 0x21, 2, 5]; // FORMAT key 5 (GT), int8 ×2: 0, |1
        let mut d = b"BCF\x02\x02".to_vec();
        let h = "##fileformat=VCFv4.3\n##contig=<ID=chr1>\n##FILTER=<ID=q10,Description=\"x\">\n##INFO=<ID=DP,Number=1,Type=Integer,Description=\"d\">\n##INFO=<ID=AF,Number=A,Type=Float,Description=\"f\">\n##INFO=<ID=DB,Number=0,Type=Flag,Description=\"d\">\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"g\">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tx\n\0";
        d.extend((h.len() as u32).to_le_bytes());
        d.extend(h.as_bytes());
        d.extend((rec.len() as u32).to_le_bytes());
        d.extend((ind.len() as u32).to_le_bytes());
        d.extend(rec);
        d.extend(ind);
        let b = read_bcf(&d).unwrap();
        let x = &b.vars[0];
        assert_eq!((x.chrom.as_str(), x.pos, x.reff.as_str(), x.alt[0].as_str(), x.filter.as_str()), ("chr1", 5, "T", "C", "PASS"));
        assert_eq!(x.info, vec![("DP".to_string(), "7".to_string())]);
        assert_eq!(x.samples[0], "0|1");
    }
}
