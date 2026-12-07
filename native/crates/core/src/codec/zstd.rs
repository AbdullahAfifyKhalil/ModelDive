//! Native, zero-dependency RFC 8878 Zstandard decoder.
//!
//! Supports concatenated standard frames and skippable frames, raw / RLE / compressed blocks,
//! FSE + Huffman (1-stream and 4-stream, treeless repeat) literals, predefined / RLE / custom /
//! repeat FSE sequence tables, repeat offsets, and optional xxHash64 content checksum verification.
//! External dictionaries (`Dictionary_ID != 0`) are rejected with an explicit error.

use crate::{Error, Result};

const ZSTD_MAGIC: u32 = 0xFD2F_B528;
const SKIPPABLE_MAGIC_MASK: u32 = 0xFFFF_FFF0;
const SKIPPABLE_MAGIC_BASE: u32 = 0x184D_2A50;
const BLOCK_MAX_SIZE: usize = 1 << 17; // 128 KiB
const MAX_WINDOW_SIZE: usize = 1 << 27; // 128 MiB safety cap

fn err(msg: &str) -> Error {
    Error::new(format!("Zstd: {msg}"))
}

/// Decompress one or more concatenated Zstandard frames (and skippable frames), capping total
/// decompressed output at `max_out` bytes.
pub fn decompress(input: &[u8], max_out: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    if input.is_empty() {
        return Err(err("empty input"));
    }
    while pos < input.len() {
        if pos + 4 > input.len() {
            return Err(err("truncated frame magic"));
        }
        let magic = u32::from_le_bytes(input[pos..pos + 4].try_into().unwrap());
        pos += 4;
        if (magic & SKIPPABLE_MAGIC_MASK) == SKIPPABLE_MAGIC_BASE {
            if pos + 4 > input.len() {
                return Err(err("truncated skippable frame size"));
            }
            let skip = u32::from_le_bytes(input[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if pos.checked_add(skip).is_none_or(|end| end > input.len()) {
                return Err(err("truncated skippable frame payload"));
            }
            pos += skip;
            continue;
        }
        if magic != ZSTD_MAGIC {
            return Err(err(&format!("invalid frame magic 0x{magic:08x}")));
        }
        pos = decode_frame(input, pos, &mut out, max_out)?;
    }
    Ok(out)
}

fn decode_frame(input: &[u8], mut pos: usize, out: &mut Vec<u8>, max_out: usize) -> Result<usize> {
    let frame_start = out.len();
    let fhd = *input.get(pos).ok_or_else(|| err("truncated frame header descriptor"))?;
    pos += 1;

    let fcs_flag = (fhd >> 6) & 3;
    let single_segment = (fhd >> 5) & 1 != 0;
    if (fhd & 0x18) != 0 {
        return Err(err("reserved frame header bits set"));
    }
    let has_checksum = (fhd >> 2) & 1 != 0;
    let dict_id_flag = fhd & 3;

    let mut window_size: u64 = 0;
    if !single_segment {
        let wd = *input.get(pos).ok_or_else(|| err("truncated window descriptor"))?;
        pos += 1;
        let exp = (wd >> 3) as u32;
        let mant = (wd & 7) as u64;
        let window_log = 10 + exp;
        if window_log > 41 {
            return Err(err("window size exceeds spec limit"));
        }
        let base = 1u64 << window_log;
        window_size = base + (base >> 3) * mant;
    }

    let dict_id_len: usize = match dict_id_flag {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => 4,
    };
    if dict_id_len > 0 {
        if pos + dict_id_len > input.len() {
            return Err(err("truncated dictionary id"));
        }
        let mut dict_id = 0u32;
        for i in 0..dict_id_len {
            dict_id |= (input[pos + i] as u32) << (i * 8);
        }
        pos += dict_id_len;
        if dict_id != 0 {
            return Err(err(&format!("external dictionaries are not supported (dict_id={dict_id})")));
        }
    }

    let fcs: Option<u64> = match (fcs_flag, single_segment) {
        (0, false) => None,
        (0, true) => {
            let b = *input.get(pos).ok_or_else(|| err("truncated 1-byte content size"))?;
            pos += 1;
            Some(b as u64)
        }
        (1, _) => {
            if pos + 2 > input.len() {
                return Err(err("truncated 2-byte content size"));
            }
            let v = u16::from_le_bytes(input[pos..pos + 2].try_into().unwrap()) as u64 + 256;
            pos += 2;
            Some(v)
        }
        (2, _) => {
            if pos + 4 > input.len() {
                return Err(err("truncated 4-byte content size"));
            }
            let v = u32::from_le_bytes(input[pos..pos + 4].try_into().unwrap()) as u64;
            pos += 4;
            Some(v)
        }
        _ => {
            if pos + 8 > input.len() {
                return Err(err("truncated 8-byte content size"));
            }
            let v = u64::from_le_bytes(input[pos..pos + 8].try_into().unwrap());
            pos += 8;
            Some(v)
        }
    };

    if single_segment {
        window_size = fcs.unwrap_or(0);
    }
    if let Some(sz) = fcs {
        if (frame_start as u64).checked_add(sz).is_none_or(|t| t > max_out as u64) {
            return Err(err(&format!("frame content size {sz} exceeds output limit {max_out}")));
        }
        out.reserve((sz as usize).min(1 << 22));
    }
    let eff_window = (window_size as usize).min(MAX_WINDOW_SIZE.max(max_out));
    let block_max = if single_segment {
        BLOCK_MAX_SIZE
    } else {
        (window_size as usize).min(BLOCK_MAX_SIZE)
    };

    let mut state = FrameState::new();
    let mut literals = Vec::new();

    loop {
        if pos.checked_add(3).is_none_or(|e| e > input.len()) {
            return Err(err("truncated block header"));
        }
        let bh = (input[pos] as u32) | ((input[pos + 1] as u32) << 8) | ((input[pos + 2] as u32) << 16);
        pos += 3;
        let last_block = (bh & 1) != 0;
        let block_type = (bh >> 1) & 3;
        let block_size = (bh >> 3) as usize;

        match block_type {
            0 => {
                // Raw_Block
                if block_size > BLOCK_MAX_SIZE {
                    return Err(err("raw block exceeds 128 KiB"));
                }
                let end = pos.checked_add(block_size).filter(|&e| e <= input.len()).ok_or_else(|| err("truncated raw block"))?;
                if out.len().checked_add(block_size).is_none_or(|e| e > max_out) {
                    return Err(err("output exceeds max limit"));
                }
                out.extend_from_slice(&input[pos..end]);
                pos = end;
            }
            1 => {
                // RLE_Block
                if block_size > BLOCK_MAX_SIZE {
                    return Err(err("RLE block exceeds 128 KiB"));
                }
                let byte = *input.get(pos).ok_or_else(|| err("truncated RLE block"))?;
                pos += 1;
                let new_len = out.len().checked_add(block_size).filter(|&e| e <= max_out).ok_or_else(|| err("output exceeds max limit"))?;
                out.resize(new_len, byte);
            }
            2 => {
                // Compressed_Block
                if block_size > BLOCK_MAX_SIZE {
                    return Err(err("compressed block exceeds 128 KiB"));
                }
                let end = pos.checked_add(block_size).filter(|&e| e <= input.len()).ok_or_else(|| err("truncated compressed block"))?;
                let block = &input[pos..end];
                pos = end;
                let before = out.len();
                decode_compressed_block(block, &mut state, &mut literals, out, frame_start, eff_window, max_out)?;
                if out.len() - before > block_max.min(BLOCK_MAX_SIZE) {
                    return Err(err("decompressed block exceeds maximum block size"));
                }
            }
            _ => return Err(err("reserved block type 3")),
        }

        if last_block {
            break;
        }
    }

    let decoded_len = out.len() - frame_start;
    if let Some(expected) = fcs {
        if decoded_len as u64 != expected {
            return Err(err(&format!("frame size mismatch: decoded {decoded_len}, header says {expected}")));
        }
    }

    if has_checksum {
        if pos + 4 > input.len() {
            return Err(err("truncated content checksum"));
        }
        let expected_ck = u32::from_le_bytes(input[pos..pos + 4].try_into().unwrap());
        pos += 4;
        let actual_ck = (xxh64(&out[frame_start..], 0) & 0xFFFF_FFFF) as u32;
        if actual_ck != expected_ck {
            return Err(err(&format!("content checksum mismatch: expected 0x{expected_ck:08x}, got 0x{actual_ck:08x}")));
        }
    }

    Ok(pos)
}

struct FrameState {
    huff: Option<HuffTable>,
    ll_table: Option<FseTable>,
    of_table: Option<FseTable>,
    ml_table: Option<FseTable>,
    rep: [usize; 3],
}

impl FrameState {
    fn new() -> Self {
        Self { huff: None, ll_table: None, of_table: None, ml_table: None, rep: [1, 4, 8] }
    }
}

#[derive(Clone, Copy)]
struct FseEntry {
    symbol: u8,
    nb_bits: u8,
    baseline: u16,
}

#[derive(Clone)]
struct FseTable {
    accuracy_log: u8,
    entries: Vec<FseEntry>,
}

impl FseTable {
    fn rle(symbol: u8) -> Self {
        Self { accuracy_log: 0, entries: vec![FseEntry { symbol, nb_bits: 0, baseline: 0 }] }
    }
}

#[derive(Clone)]
struct HuffTable {
    max_bits: u8,
    /// Direct lookup indexed by `max_bits`-bit prefix -> `(symbol, num_bits)`.
    entries: Vec<(u8, u8)>,
}

/// Forward LSB-first bit reader (used for FSE distribution table headers).
struct ForwardBits<'a> {
    buf: &'a [u8],
    bit_pos: usize,
}

impl<'a> ForwardBits<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, bit_pos: 0 }
    }
    fn peek(&self, n: usize) -> u32 {
        if n == 0 {
            return 0;
        }
        let byte = self.bit_pos >> 3;
        let shift = self.bit_pos & 7;
        let raw = load_le_u64(self.buf, byte);
        ((raw >> shift) & ((1u64 << n) - 1)) as u32
    }
    fn consume(&mut self, n: usize) -> Result<()> {
        self.bit_pos += n;
        if self.bit_pos > self.buf.len() * 8 + 32 {
            return Err(err("FSE header bit overflow"));
        }
        Ok(())
    }
    fn read(&mut self, n: usize) -> Result<u32> {
        let v = self.peek(n);
        self.consume(n)?;
        Ok(v)
    }
    fn bytes_consumed(&self) -> usize {
        self.bit_pos.div_ceil(8)
    }
}

/// Backward MSB-first bit reader (used for Huffman streams, FSE-compressed Huffman weights, and
/// Zstd sequence bitstreams).
struct BackwardBits<'a> {
    buf: &'a [u8],
    bits_left: usize,
}

impl<'a> BackwardBits<'a> {
    fn new(buf: &'a [u8]) -> Result<Self> {
        let last = *buf.last().ok_or_else(|| err("empty backward bitstream"))?;
        if last == 0 {
            return Err(err("missing sentinel bit in backward bitstream"));
        }
        let sentinel = 7 - last.leading_zeros() as usize;
        let bits_left = (buf.len() - 1) * 8 + sentinel;
        Ok(Self { buf, bits_left })
    }
    #[inline]
    fn read(&mut self, n: usize) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if n > self.bits_left {
            return Err(err("backward bitstream underflow"));
        }
        let new_pos = self.bits_left - n;
        self.bits_left = new_pos;
        let byte = new_pos >> 3;
        let shift = new_pos & 7;
        let raw = load_le_u64(self.buf, byte);
        Ok(((raw >> shift) & ((1u64 << n) - 1)) as u32)
    }
    #[inline]
    fn peek_huff(&self, max_bits: usize) -> usize {
        if self.bits_left >= max_bits {
            let start = self.bits_left - max_bits;
            let raw = load_le_u64(self.buf, start >> 3);
            ((raw >> (start & 7)) & ((1u64 << max_bits) - 1)) as usize
        } else if self.bits_left == 0 {
            0
        } else {
            let raw = load_le_u64(self.buf, 0);
            let rem = raw & ((1u64 << self.bits_left) - 1);
            (rem << (max_bits - self.bits_left)) as usize
        }
    }
}

#[inline]
fn load_le_u64(buf: &[u8], offset: usize) -> u64 {
    if offset + 8 <= buf.len() {
        u64::from_le_bytes(buf[offset..offset + 8].try_into().unwrap())
    } else if offset < buf.len() {
        let mut tmp = [0u8; 8];
        let n = buf.len() - offset;
        tmp[..n].copy_from_slice(&buf[offset..]);
        u64::from_le_bytes(tmp)
    } else {
        0
    }
}

fn read_fse_table(src: &[u8], max_sym: usize, max_al: u8) -> Result<(FseTable, usize)> {
    if src.is_empty() {
        return Err(err("empty FSE table header"));
    }
    let mut br = ForwardBits::new(src);
    let al = (br.read(4)? as u8) + 5;
    if al > max_al {
        return Err(err(&format!("FSE accuracy log {al} exceeds max {max_al}")));
    }

    let mut probs = vec![0i16; max_sym + 1];
    let mut remaining: i32 = (1 << al) + 1;
    let mut threshold: i32 = 1 << al;
    let mut bit_count: usize = al as usize + 1;
    let mut sym: usize = 0;
    let mut prev_zero = false;

    while remaining > 1 && sym <= max_sym {
        if prev_zero {
            let mut skip = 0usize;
            loop {
                let r = br.read(2)? as usize;
                skip += r;
                if r < 3 {
                    break;
                }
                if sym + skip > max_sym + 1 {
                    return Err(err("FSE zero-run exceeds max symbol"));
                }
            }
            sym += skip;
            prev_zero = false;
            if sym > max_sym {
                break;
            }
        }

        let max_val = (2 * threshold - 1) - remaining;
        let low_bits = br.peek(bit_count - 1) as i32;
        let count: i32 = if low_bits < max_val {
            br.consume(bit_count - 1)?;
            low_bits
        } else {
            let v = br.read(bit_count)? as i32;
            if v >= threshold { v - max_val } else { v }
        };

        let prob = count - 1;
        if prob == -1 {
            remaining -= 1;
            probs[sym] = -1;
        } else if prob == 0 {
            probs[sym] = 0;
            prev_zero = true;
        } else {
            remaining -= prob;
            probs[sym] = prob as i16;
        }
        sym += 1;

        if remaining < 1 {
            return Err(err("FSE probabilities sum exceeds table size"));
        }
        while remaining < threshold && bit_count > 1 {
            bit_count -= 1;
            threshold >>= 1;
        }
    }

    if remaining != 1 {
        return Err(err(&format!("FSE table did not reach remaining=1 (got {remaining})")));
    }
    let consumed = br.bytes_consumed();
    if consumed > src.len() {
        return Err(err("FSE table header truncated"));
    }
    let table = build_fse_table(&probs[..sym], al)?;
    Ok((table, consumed))
}

fn build_fse_table(probs: &[i16], al: u8) -> Result<FseTable> {
    let table_size = 1usize << al;
    let mask = table_size - 1;
    let step = (table_size >> 1) + (table_size >> 3) + 3;
    let mut symbols = vec![0u8; table_size];
    let mut symbol_next = vec![0usize; probs.len()];
    let mut high_threshold = table_size;

    // Step 1: place "less than 1" (-1) symbols at the high end.
    for (sym, &p) in probs.iter().enumerate() {
        if p == -1 {
            if high_threshold == 0 {
                return Err(err("FSE too many -1 probabilities"));
            }
            high_threshold -= 1;
            symbols[high_threshold] = sym as u8;
            symbol_next[sym] = 1;
        }
    }

    // Step 2: spread positive-probability symbols across [0..high_threshold).
    let mut pos = 0usize;
    for (sym, &p) in probs.iter().enumerate() {
        if p > 0 {
            symbol_next[sym] = p as usize;
            for _ in 0..p {
                symbols[pos] = sym as u8;
                loop {
                    pos = (pos + step) & mask;
                    if pos < high_threshold {
                        break;
                    }
                }
            }
        }
    }
    if pos != 0 {
        return Err(err("FSE symbol spread did not wrap to 0"));
    }

    // Step 3: compute state transitions.
    let mut entries = Vec::with_capacity(table_size);
    for &sym in &symbols {
        let next_state = symbol_next[sym as usize];
        symbol_next[sym as usize] = next_state + 1;
        if next_state == 0 {
            return Err(err("FSE zero next_state"));
        }
        let high_bit = next_state.ilog2() as u8;
        let nb_bits = al.checked_sub(high_bit).ok_or_else(|| err("FSE nb_bits underflow"))?;
        let baseline = ((next_state << nb_bits) - table_size) as u16;
        entries.push(FseEntry { symbol: sym, nb_bits, baseline });
    }
    Ok(FseTable { accuracy_log: al, entries })
}

fn read_huff_table(src: &[u8]) -> Result<(HuffTable, usize)> {
    let header = *src.first().ok_or_else(|| err("empty Huffman header"))?;
    let mut weights: Vec<u8> = Vec::with_capacity(256);

    let consumed: usize = if header < 128 {
        let comp_size = header as usize;
        if 1 + comp_size > src.len() {
            return Err(err("truncated FSE-compressed Huffman weights"));
        }
        let wdata = &src[1..1 + comp_size];
        let (fse, hdr_len) = read_fse_table(wdata, 12, 6)?;
        if hdr_len >= wdata.len() {
            return Err(err("missing Huffman weight FSE bitstream"));
        }
        let mut br = BackwardBits::new(&wdata[hdr_len..])?;
        let mut s1 = br.read(fse.accuracy_log as usize)? as usize;
        let mut s2 = br.read(fse.accuracy_log as usize)? as usize;
        loop {
            if weights.len() >= 255 {
                return Err(err("too many Huffman weights"));
            }
            let e1 = *fse.entries.get(s1).ok_or_else(|| err("Huffman FSE state1 OOB"))?;
            weights.push(e1.symbol);
            if br.bits_left < e1.nb_bits as usize {
                let e2 = *fse.entries.get(s2).ok_or_else(|| err("Huffman FSE state2 OOB"))?;
                weights.push(e2.symbol);
                break;
            }
            s1 = e1.baseline as usize + br.read(e1.nb_bits as usize)? as usize;

            if weights.len() >= 255 {
                return Err(err("too many Huffman weights"));
            }
            let e2 = *fse.entries.get(s2).ok_or_else(|| err("Huffman FSE state2 OOB"))?;
            weights.push(e2.symbol);
            if br.bits_left < e2.nb_bits as usize {
                let e1_final = *fse.entries.get(s1).ok_or_else(|| err("Huffman FSE state1 final OOB"))?;
                weights.push(e1_final.symbol);
                break;
            }
            s2 = e2.baseline as usize + br.read(e2.nb_bits as usize)? as usize;
        }
        1 + comp_size
    } else {
        let num_weights = (header - 127) as usize;
        let bytes_needed = num_weights.div_ceil(2);
        if 1 + bytes_needed > src.len() {
            return Err(err("truncated direct Huffman weights"));
        }
        for i in 0..num_weights {
            let b = src[1 + (i >> 1)];
            weights.push(if i & 1 == 0 { b >> 4 } else { b & 0x0F });
        }
        1 + bytes_needed
    };

    if weights.len() > 255 {
        return Err(err("more than 255 explicit Huffman weights"));
    }
    let mut weight_sum: u32 = 0;
    for &w in &weights {
        if w > 11 {
            return Err(err(&format!("Huffman weight {w} exceeds 11")));
        }
        if w > 0 {
            weight_sum += 1u32 << (w - 1);
        }
    }
    if weight_sum == 0 {
        return Err(err("Huffman weight sum is zero"));
    }
    let max_bits = (32 - weight_sum.leading_zeros()) as u8; // floor(log2(sum)) + 1
    if max_bits > 11 {
        return Err(err(&format!("Huffman max_bits {max_bits} exceeds 11")));
    }
    let total = 1u32 << max_bits;
    let leftover = total - weight_sum;
    if leftover == 0 || (leftover & (leftover - 1)) != 0 {
        return Err(err("Huffman leftover weight is not a power of 2"));
    }
    let last_weight = (leftover.trailing_zeros() + 1) as u8;
    weights.push(last_weight);

    let mut rank_count = [0usize; 13];
    for &w in &weights {
        if w > 0 {
            rank_count[w as usize] += 1;
        }
    }
    let mut rank_idx = [0usize; 13];
    let mut idx = 0usize;
    for w in 1..=(max_bits as usize) {
        rank_idx[w] = idx;
        idx += rank_count[w] << (w - 1);
    }
    let table_size = 1usize << max_bits;
    if idx != table_size {
        return Err(err("Huffman table size mismatch"));
    }

    let mut entries = vec![(0u8, 0u8); table_size];
    for (sym, &w) in weights.iter().enumerate() {
        if w > 0 {
            let nb = max_bits + 1 - w;
            let span = 1usize << (w - 1);
            let start = rank_idx[w as usize];
            for slot in &mut entries[start..start + span] {
                *slot = (sym as u8, nb);
            }
            rank_idx[w as usize] += span;
        }
    }

    Ok((HuffTable { max_bits, entries }, consumed))
}

fn decode_huff_stream(huff: &HuffTable, src: &[u8], expected: usize, out: &mut Vec<u8>) -> Result<()> {
    let mut br = BackwardBits::new(src)?;
    let mb = huff.max_bits as usize;
    out.reserve(expected);
    for _ in 0..expected {
        let idx = br.peek_huff(mb);
        let (sym, nb) = huff.entries[idx];
        let nb = nb as usize;
        if nb == 0 || nb > br.bits_left {
            return Err(err("Huffman stream underflow"));
        }
        br.bits_left -= nb;
        out.push(sym);
    }
    if br.bits_left != 0 {
        return Err(err(&format!("Huffman stream has {} trailing bits", br.bits_left)));
    }
    Ok(())
}

fn decode_literals(block: &[u8], state: &mut FrameState, literals: &mut Vec<u8>) -> Result<usize> {
    literals.clear();
    let b0 = *block.first().ok_or_else(|| err("empty compressed block"))?;
    let lit_type = b0 & 3;
    let size_fmt = (b0 >> 2) & 3;

    match lit_type {
        0 | 1 => {
            // Raw_Literals_Block or RLE_Literals_Block
            let (regen_size, hdr_len) = match size_fmt {
                0 | 2 => ((b0 >> 3) as usize, 1),
                1 => {
                    let b1 = *block.get(1).ok_or_else(|| err("truncated 2-byte literal header"))?;
                    (((b0 as usize) >> 4) | ((b1 as usize) << 4), 2)
                }
                _ => {
                    if block.len() < 3 {
                        return Err(err("truncated 3-byte literal header"));
                    }
                    (((b0 as usize) >> 4) | ((block[1] as usize) << 4) | ((block[2] as usize) << 12), 3)
                }
            };
            if regen_size > BLOCK_MAX_SIZE {
                return Err(err("literals size exceeds 128 KiB"));
            }
            if lit_type == 0 {
                if hdr_len + regen_size > block.len() {
                    return Err(err("truncated raw literals"));
                }
                literals.extend_from_slice(&block[hdr_len..hdr_len + regen_size]);
                Ok(hdr_len + regen_size)
            } else {
                let byte = *block.get(hdr_len).ok_or_else(|| err("truncated RLE literal byte"))?;
                literals.resize(regen_size, byte);
                Ok(hdr_len + 1)
            }
        }
        2 | 3 => {
            // Compressed_Literals_Block (2) or Treeless_Literals_Block (3)
            let (four_streams, regen_size, comp_size, hdr_len) = match size_fmt {
                0 | 1 => {
                    if block.len() < 3 {
                        return Err(err("truncated 3-byte compressed literal header"));
                    }
                    let v = ((b0 as usize) | ((block[1] as usize) << 8) | ((block[2] as usize) << 16)) >> 4;
                    (size_fmt == 1, v & 0x3FF, (v >> 10) & 0x3FF, 3)
                }
                2 => {
                    if block.len() < 4 {
                        return Err(err("truncated 4-byte compressed literal header"));
                    }
                    let v = (u32::from_le_bytes(block[0..4].try_into().unwrap()) >> 4) as usize;
                    (true, v & 0x3FFF, (v >> 14) & 0x3FFF, 4)
                }
                _ => {
                    if block.len() < 5 {
                        return Err(err("truncated 5-byte compressed literal header"));
                    }
                    let v = ((b0 as u64)
                        | ((block[1] as u64) << 8)
                        | ((block[2] as u64) << 16)
                        | ((block[3] as u64) << 24)
                        | ((block[4] as u64) << 32))
                        >> 4;
                    (true, (v & 0x3FFFF) as usize, ((v >> 18) & 0x3FFFF) as usize, 5)
                }
            };
            if regen_size > BLOCK_MAX_SIZE {
                return Err(err("compressed literals regenerated size exceeds 128 KiB"));
            }
            if hdr_len + comp_size > block.len() {
                return Err(err("truncated compressed literals payload"));
            }
            let payload = &block[hdr_len..hdr_len + comp_size];
            let stream_data = if lit_type == 2 {
                let (huff, used) = read_huff_table(payload)?;
                state.huff = Some(huff);
                &payload[used..]
            } else {
                payload
            };
            let huff = state.huff.as_ref().ok_or_else(|| err("treeless literals with no previous Huffman table"))?;
            if !four_streams {
                decode_huff_stream(huff, stream_data, regen_size, literals)?;
            } else {
                if stream_data.len() < 6 {
                    return Err(err("truncated 4-stream Huffman jump table"));
                }
                let s1 = u16::from_le_bytes(stream_data[0..2].try_into().unwrap()) as usize;
                let s2 = u16::from_le_bytes(stream_data[2..4].try_into().unwrap()) as usize;
                let s3 = u16::from_le_bytes(stream_data[4..6].try_into().unwrap()) as usize;
                let body = &stream_data[6..];
                if s1 + s2 + s3 > body.len() {
                    return Err(err("4-stream Huffman jump table exceeds stream size"));
                }
                let chunk = regen_size.div_ceil(4);
                let last = regen_size.checked_sub(3 * chunk).ok_or_else(|| err("invalid 4-stream regenerated size"))?;
                decode_huff_stream(huff, &body[..s1], chunk, literals)?;
                decode_huff_stream(huff, &body[s1..s1 + s2], chunk, literals)?;
                decode_huff_stream(huff, &body[s1 + s2..s1 + s2 + s3], chunk, literals)?;
                decode_huff_stream(huff, &body[s1 + s2 + s3..], last, literals)?;
            }
            Ok(hdr_len + comp_size)
        }
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_compressed_block(
    block: &[u8],
    state: &mut FrameState,
    literals: &mut Vec<u8>,
    out: &mut Vec<u8>,
    frame_start: usize,
    window_size: usize,
    max_out: usize,
) -> Result<()> {
    let mut pos = decode_literals(block, state, literals)?;
    let b0 = *block.get(pos).ok_or_else(|| err("missing sequences section"))?;
    pos += 1;

    let num_seq = if b0 == 0 {
        0usize
    } else if b0 < 128 {
        b0 as usize
    } else if b0 < 255 {
        let b1 = *block.get(pos).ok_or_else(|| err("truncated 2-byte sequence count"))?;
        pos += 1;
        ((b0 as usize - 128) << 8) + b1 as usize
    } else {
        if pos + 2 > block.len() {
            return Err(err("truncated 3-byte sequence count"));
        }
        let v = (block[pos] as usize) + ((block[pos + 1] as usize) << 8) + 0x7F00;
        pos += 2;
        v
    };

    if num_seq == 0 {
        if pos != block.len() {
            return Err(err("trailing bytes after zero-sequence block"));
        }
        if out.len() + literals.len() > max_out {
            return Err(err("output exceeds max limit"));
        }
        out.extend_from_slice(literals);
        return Ok(());
    }

    let modes = *block.get(pos).ok_or_else(|| err("missing symbol compression modes"))?;
    pos += 1;
    if (modes & 3) != 0 {
        return Err(err("reserved bits set in symbol compression modes"));
    }
    let ll_mode = (modes >> 6) & 3;
    let of_mode = (modes >> 4) & 3;
    let ml_mode = (modes >> 2) & 3;

    // Decode or select the 3 FSE tables (LL, OF, ML in that order).
    pos = select_seq_table(block, pos, ll_mode, 35, 9, predefined_ll, &mut state.ll_table, "LL")?;
    pos = select_seq_table(block, pos, of_mode, 31, 8, predefined_of, &mut state.of_table, "OF")?;
    pos = select_seq_table(block, pos, ml_mode, 52, 9, predefined_ml, &mut state.ml_table, "ML")?;

    let ll_tbl = state.ll_table.as_ref().unwrap();
    let of_tbl = state.of_table.as_ref().unwrap();
    let ml_tbl = state.ml_table.as_ref().unwrap();

    if pos >= block.len() {
        return Err(err("missing sequence bitstream"));
    }
    let mut br = BackwardBits::new(&block[pos..])?;
    let mut ll_state = br.read(ll_tbl.accuracy_log as usize)? as usize;
    let mut of_state = br.read(of_tbl.accuracy_log as usize)? as usize;
    let mut ml_state = br.read(ml_tbl.accuracy_log as usize)? as usize;

    let mut lit_pos = 0usize;
    for seq_idx in 0..num_seq {
        let ll_e = *ll_tbl.entries.get(ll_state).ok_or_else(|| err("LL state OOB"))?;
        let of_e = *of_tbl.entries.get(of_state).ok_or_else(|| err("OF state OOB"))?;
        let ml_e = *ml_tbl.entries.get(ml_state).ok_or_else(|| err("ML state OOB"))?;

        let ll_code = ll_e.symbol as usize;
        let of_code = of_e.symbol as usize;
        let ml_code = ml_e.symbol as usize;
        if ll_code >= LL_TABLE.len() || of_code > 31 || ml_code >= ML_TABLE.len() {
            return Err(err("sequence symbol code out of range"));
        }

        // RFC 8878 §3.1.1.3.2.1: extra bits order is OF, ML, LL.
        let of_extra = br.read(of_code)? as usize;
        let raw_offset = (1usize << of_code) + of_extra;

        let (ml_base, ml_bits) = ML_TABLE[ml_code];
        let match_len = ml_base + br.read(ml_bits as usize)? as usize;

        let (ll_base, ll_bits) = LL_TABLE[ll_code];
        let lit_len = ll_base + br.read(ll_bits as usize)? as usize;

        // State update order for all sequences except the last: LL, ML, OF.
        if seq_idx + 1 < num_seq {
            ll_state = ll_e.baseline as usize + br.read(ll_e.nb_bits as usize)? as usize;
            ml_state = ml_e.baseline as usize + br.read(ml_e.nb_bits as usize)? as usize;
            of_state = of_e.baseline as usize + br.read(of_e.nb_bits as usize)? as usize;
        }

        // Copy literals.
        let lit_end = lit_pos.checked_add(lit_len).filter(|&e| e <= literals.len()).ok_or_else(|| err("sequence literal length exceeds literals buffer"))?;
        if out.len().checked_add(lit_len).and_then(|v| v.checked_add(match_len)).is_none_or(|e| e > max_out) {
            return Err(err("output exceeds max limit"));
        }
        out.extend_from_slice(&literals[lit_pos..lit_end]);
        lit_pos = lit_end;

        // Resolve offset (with repeat offsets per RFC 8878 §3.1.1.5).
        let offset = if of_code > 1 {
            let off = raw_offset - 3;
            state.rep[2] = state.rep[1];
            state.rep[1] = state.rep[0];
            state.rep[0] = off;
            off
        } else {
            let rep_idx = (raw_offset - 1) + usize::from(lit_len == 0);
            match rep_idx {
                0 => state.rep[0],
                1 => {
                    state.rep.swap(1, 0);
                    state.rep[0]
                }
                2 => {
                    let off = state.rep[2];
                    state.rep[2] = state.rep[1];
                    state.rep[1] = state.rep[0];
                    state.rep[0] = off;
                    off
                }
                _ => {
                    let off = state.rep[0].checked_sub(1).filter(|&v| v > 0).ok_or_else(|| err("invalid repeat offset 0"))?;
                    state.rep[2] = state.rep[1];
                    state.rep[1] = state.rep[0];
                    state.rep[0] = off;
                    off
                }
            }
        };

        let avail = out.len() - frame_start;
        if offset == 0 || offset > avail || (window_size > 0 && offset > window_size) {
            return Err(err(&format!("invalid match offset {offset} (avail={avail}, window={window_size})")));
        }

        // Copy match bytes (handles overlapping RLE-style copies when offset < match_len).
        let start = out.len() - offset;
        if offset >= match_len {
            out.extend_from_within(start..start + match_len);
        } else {
            out.reserve(match_len);
            for i in 0..match_len {
                let b = out[start + i];
                out.push(b);
            }
        }
    }

    if br.bits_left != 0 {
        return Err(err(&format!("sequence bitstream has {} trailing bits", br.bits_left)));
    }

    // Trailing literals.
    let rem_lits = &literals[lit_pos..];
    if out.len() + rem_lits.len() > max_out {
        return Err(err("output exceeds max limit"));
    }
    out.extend_from_slice(rem_lits);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn select_seq_table(
    block: &[u8],
    pos: usize,
    mode: u8,
    max_sym: usize,
    max_al: u8,
    predefined: fn() -> FseTable,
    slot: &mut Option<FseTable>,
    name: &str,
) -> Result<usize> {
    match mode {
        0 => {
            *slot = Some(predefined());
            Ok(pos)
        }
        1 => {
            let sym = *block.get(pos).ok_or_else(|| err(&format!("truncated {name} RLE symbol")))?;
            if sym as usize > max_sym {
                return Err(err(&format!("{name} RLE symbol {sym} > {max_sym}")));
            }
            *slot = Some(FseTable::rle(sym));
            Ok(pos + 1)
        }
        2 => {
            let (tbl, used) = read_fse_table(block.get(pos..).ok_or_else(|| err("truncated FSE table"))?, max_sym, max_al)?;
            *slot = Some(tbl);
            Ok(pos + used)
        }
        _ => {
            if slot.is_none() {
                return Err(err(&format!("{name} repeat mode without prior table")));
            }
            Ok(pos)
        }
    }
}

fn predefined_ll() -> FseTable {
    const PROBS: [i16; 36] = [
        4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1,
    ];
    build_fse_table(&PROBS, 6).expect("predefined LL table")
}

fn predefined_of() -> FseTable {
    const PROBS: [i16; 29] = [
        1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
    ];
    build_fse_table(&PROBS, 5).expect("predefined OF table")
}

fn predefined_ml() -> FseTable {
    const PROBS: [i16; 53] = [
        1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
    ];
    build_fse_table(&PROBS, 6).expect("predefined ML table")
}

/// (baseline, extra_bits) for Literals Length codes 0..=35 (RFC 8878 §3.1.1.3.2.2).
const LL_TABLE: [(usize, u8); 36] = [
    (0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0),
    (8, 0), (9, 0), (10, 0), (11, 0), (12, 0), (13, 0), (14, 0), (15, 0),
    (16, 1), (18, 1), (20, 1), (22, 1), (24, 2), (28, 2), (32, 3), (40, 3),
    (48, 4), (64, 6), (128, 7), (256, 8), (512, 9), (1024, 10), (2048, 11), (4096, 12),
    (8192, 13), (16384, 14), (32768, 15), (65536, 16),
];

/// (baseline, extra_bits) for Match Length codes 0..=52 (RFC 8878 §3.1.1.3.2.2).
const ML_TABLE: [(usize, u8); 53] = [
    (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0), (9, 0), (10, 0),
    (11, 0), (12, 0), (13, 0), (14, 0), (15, 0), (16, 0), (17, 0), (18, 0),
    (19, 0), (20, 0), (21, 0), (22, 0), (23, 0), (24, 0), (25, 0), (26, 0),
    (27, 0), (28, 0), (29, 0), (30, 0), (31, 0), (32, 0), (33, 0), (34, 0),
    (35, 1), (37, 1), (39, 1), (41, 1), (43, 2), (47, 2), (51, 3), (59, 3),
    (67, 4), (83, 4), (99, 5), (131, 7), (259, 8), (515, 9), (1027, 10), (2051, 11),
    (4099, 12), (8195, 13), (16387, 14), (32771, 15), (65539, 16),
];

/// Standard xxHash64 (used for Zstandard content checksum verification).
pub fn xxh64(data: &[u8], seed: u64) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P3: u64 = 0x1656_67B1_9E37_79F9;
    const P4: u64 = 0x85EB_CA77_C2B2_AE63;
    const P5: u64 = 0x27D4_EB2F_1656_67C5;

    let round = |acc: u64, lane: u64| -> u64 {
        acc.wrapping_add(lane.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1)
    };
    let merge_round = |acc: u64, val: u64| -> u64 {
        (acc ^ round(0, val)).wrapping_mul(P1).wrapping_add(P4)
    };

    let mut i = 0usize;
    let mut h: u64;
    if data.len() >= 32 {
        let mut v1 = seed.wrapping_add(P1).wrapping_add(P2);
        let mut v2 = seed.wrapping_add(P2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(P1);
        while i + 32 <= data.len() {
            v1 = round(v1, u64::from_le_bytes(data[i..i + 8].try_into().unwrap()));
            v2 = round(v2, u64::from_le_bytes(data[i + 8..i + 16].try_into().unwrap()));
            v3 = round(v3, u64::from_le_bytes(data[i + 16..i + 24].try_into().unwrap()));
            v4 = round(v4, u64::from_le_bytes(data[i + 24..i + 32].try_into().unwrap()));
            i += 32;
        }
        h = v1.rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        h = merge_round(h, v1);
        h = merge_round(h, v2);
        h = merge_round(h, v3);
        h = merge_round(h, v4);
    } else {
        h = seed.wrapping_add(P5);
    }
    h = h.wrapping_add(data.len() as u64);

    while i + 8 <= data.len() {
        let k1 = round(0, u64::from_le_bytes(data[i..i + 8].try_into().unwrap()));
        h ^= k1;
        h = h.rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
        i += 8;
    }
    while i + 4 <= data.len() {
        let k = u32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as u64;
        h ^= k.wrapping_mul(P1);
        h = h.rotate_left(23).wrapping_mul(P2).wrapping_add(P3);
        i += 4;
    }
    while i < data.len() {
        h ^= (data[i] as u64).wrapping_mul(P5);
        h = h.rotate_left(11).wrapping_mul(P1);
        i += 1;
    }

    h ^= h >> 33;
    h = h.wrapping_mul(P2);
    h ^= h >> 29;
    h = h.wrapping_mul(P3);
    h ^ (h >> 32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xxh64_vectors() {
        assert_eq!(xxh64(b"", 0), 0xEF46_DB37_51D8_E999);
        assert_eq!(xxh64(b"hello world", 0), 0x45AB_6734_B21E_6968);
    }

    #[test]
    fn raw_and_rle_and_skippable_frames() {
        // Skippable frame + standard frame with RLE block + Raw block + checksum.
        let mut frame = Vec::new();
        // Skippable frame (magic 0x184D2A55, len 3, payload "abc")
        frame.extend_from_slice(&0x184D_2A55u32.to_le_bytes());
        frame.extend_from_slice(&3u32.to_le_bytes());
        frame.extend_from_slice(b"abc");
        // Zstd frame: single_segment=1, fcs_flag=0 (1-byte FCS=9), checksum=1 -> fhd = 0x24
        frame.extend_from_slice(&ZSTD_MAGIC.to_le_bytes());
        frame.push(0x24);
        frame.push(9);
        // Block 1: RLE 'A' x 5, not last: (5 << 3) | (1 << 1) | 0
        let bh1 = (5u32 << 3) | (1 << 1);
        frame.extend_from_slice(&bh1.to_le_bytes()[..3]);
        frame.push(b'A');
        // Block 2: Raw "1234", last: (4 << 3) | (0 << 1) | 1
        let bh2 = (4u32 << 3) | 1;
        frame.extend_from_slice(&bh2.to_le_bytes()[..3]);
        frame.extend_from_slice(b"1234");
        let ck = (xxh64(b"AAAAA1234", 0) & 0xFFFF_FFFF) as u32;
        frame.extend_from_slice(&ck.to_le_bytes());
        assert_eq!(decompress(&frame, 1024).unwrap(), b"AAAAA1234");
    }
}
