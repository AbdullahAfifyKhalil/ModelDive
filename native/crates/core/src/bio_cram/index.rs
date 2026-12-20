//! GA4GH CRAM `.crai` index parser and random-access `IndexedCram` reader.

use super::*;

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

pub(super) fn read_file_exact<const N: usize>(file: &mut File) -> Result<[u8; N], String> {
    let mut buf = [0u8; N];
    file.read_exact(&mut buf).map_err(|e| format!("CRAM: unexpected EOF ({e})"))?;
    Ok(buf)
}

pub(super) fn read_file_itf8(file: &mut File, crc_buf: &mut Vec<u8>) -> Result<i32, String> {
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

pub(super) fn read_file_ltf8(file: &mut File, crc_buf: &mut Vec<u8>) -> Result<i64, String> {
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

pub(super) fn read_container_header_file(file: &mut File) -> Result<ContainerHeader, String> {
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

pub(super) struct BlockHeaderRaw {
    content_type: u8,
    comp_size: usize,
    raw_bytes: Vec<u8>,
}

pub(super) fn read_block_header_file(file: &mut File) -> Result<BlockHeaderRaw, String> {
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

pub(super) fn finish_read_block_file(file: &mut File, mut hdr: BlockHeaderRaw, codecs_seen: &mut BTreeSet<String>) -> Result<Block, String> {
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

