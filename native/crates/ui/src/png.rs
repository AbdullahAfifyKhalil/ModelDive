//! Writing a canvas as a PNG file (for snapshots and exports). Uncompressed deflate blocks keep the
//! encoder tiny; the files are larger than they could be, which does not matter here.

const CRC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if (c & 1) != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn crc32(data: &[u8], mut crc: u32) -> u32 {
    crc = !crc;
    for &b in data {
        crc = CRC_TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let (mut a, mut b) = (1u32, 0u32);
    // Process in chunks of 5552 bytes before modulo to avoid overflow while minimising divisions.
    for chunk in data.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    (b << 16) | a
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(body);
    let crc = crc32(&out[start..], 0);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Fast pure-Rust fixed-Huffman LZ77 DEFLATE compressor (RFC 1951 block type 01).
/// Keeps PNG snapshots ~20–50× smaller than uncompressed stored blocks with zero crates.
fn deflate_fixed(src: &[u8]) -> Vec<u8> {
    struct BitWriter {
        out: Vec<u8>,
        acc: u64,
        bits: u32,
    }
    impl BitWriter {
        #[inline]
        fn put(&mut self, val: u32, n: u32) {
            self.acc |= (val as u64) << self.bits;
            self.bits += n;
            while self.bits >= 8 {
                self.out.push((self.acc & 0xFF) as u8);
                self.acc >>= 8;
                self.bits -= 8;
            }
        }
        #[inline]
        fn put_rev(&mut self, code: u32, n: u32) {
            let mut r = 0u32;
            for i in 0..n {
                r = (r << 1) | ((code >> i) & 1);
            }
            self.put(r, n);
        }
        #[inline]
        fn lit(&mut self, sym: u32) {
            if sym <= 143 {
                self.put_rev(0x30 + sym, 8);
            } else if sym <= 255 {
                self.put_rev(0x190 + (sym - 144), 9);
            } else if sym <= 279 {
                self.put_rev(sym - 256, 7);
            } else {
                self.put_rev(0xC0 + (sym - 280), 8);
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.bits > 0 {
                self.out.push((self.acc & 0xFF) as u8);
            }
            self.out
        }
    }

    const LEN_BASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
    const LEN_EX: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
    const DIST_BASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
    const DIST_EX: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

    let mut bw = BitWriter { out: Vec::with_capacity(src.len() / 8 + 64), acc: 0, bits: 0 };
    // BFINAL=1, BTYPE=01 (fixed Huffman)
    bw.put(0b011, 3);

    const HASH_BITS: usize = 15;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    let mut head = vec![u32::MAX; HASH_SIZE];
    let n = src.len();
    let mut i = 0usize;
    let hash4 = |p: usize| -> usize {
        let v = u32::from_le_bytes([src[p], src[p + 1], src[p + 2], src[p + 3]]);
        ((v.wrapping_mul(0x1E35_A7BD)) >> (32 - HASH_BITS)) as usize
    };

    while i < n {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        if i + 4 <= n {
            // Fast RLE check at dist=1 and dist=4 (RGBA pixel repeat) first.
            for &cand_dist in &[1usize, 4usize] {
                if i >= cand_dist && src[i] == src[i - cand_dist] && src[i + 1] == src[i + 1 - cand_dist] && src[i + 2] == src[i + 2 - cand_dist] {
                    let max_l = (n - i).min(258);
                    let mut l = 3usize;
                    while l < max_l && src[i + l] == src[i + l - cand_dist] {
                        l += 1;
                    }
                    if l > best_len {
                        best_len = l;
                        best_dist = cand_dist;
                    }
                }
            }
            let h = hash4(i);
            let prev = head[h];
            head[h] = i as u32;
            if best_len < 32 && prev != u32::MAX {
                let p = prev as usize;
                let dist = i - p;
                if dist <= 32768 && src[p] == src[i] && src[p + 1] == src[i + 1] && src[p + 2] == src[i + 2] && src[p + 3] == src[i + 3] {
                    let max_l = (n - i).min(258);
                    let mut l = 4usize;
                    while l < max_l && src[p + l] == src[i + l] {
                        l += 1;
                    }
                    if l > best_len {
                        best_len = l;
                        best_dist = dist;
                    }
                }
            }
        }
        if best_len >= 3 {
            let l_idx = LEN_BASE.partition_point(|&b| (b as usize) <= best_len).saturating_sub(1);
            bw.lit(257 + l_idx as u32);
            if LEN_EX[l_idx] > 0 {
                bw.put((best_len - LEN_BASE[l_idx] as usize) as u32, LEN_EX[l_idx] as u32);
            }
            let d_idx = DIST_BASE.partition_point(|&b| (b as usize) <= best_dist).saturating_sub(1);
            bw.put_rev(d_idx as u32, 5);
            if DIST_EX[d_idx] > 0 {
                bw.put((best_dist - DIST_BASE[d_idx] as usize) as u32, DIST_EX[d_idx] as u32);
            }
            // Populate hash for a few skipped positions to keep match quality high.
            let step_end = (i + best_len).min(n.saturating_sub(3));
            if i + 1 < step_end {
                head[hash4(i + 1)] = (i + 1) as u32;
            }
            i += best_len;
        } else {
            bw.lit(src[i] as u32);
            i += 1;
        }
    }
    bw.lit(256); // end-of-block
    bw.finish()
}

/// Encode premultiplied BGRA pixels as a compressed RGBA PNG (Sub filter + fixed-Huffman LZ77).
pub fn encode(px: &[u32], w: usize, h: usize) -> Vec<u8> {
    if w == 0 || h == 0 || px.len() < w.saturating_mul(h) {
        return Vec::new();
    }
    let mut raw = Vec::with_capacity((w * 4 + 1) * h);
    for y in 0..h {
        raw.push(1); // Sub filter (diff against left pixel: runs of flat color become zeros)
        let mut prev = [0u8; 4];
        for &p in &px[y * w..(y + 1) * w] {
            let a = (p >> 24) & 0xFF;
            let un = |c: u32| (c * 255 + a / 2).checked_div(a).map_or(0, |v| v.min(255) as u8);
            let cur = [un((p >> 16) & 0xFF), un((p >> 8) & 0xFF), un(p & 0xFF), a as u8];
            raw.extend_from_slice(&[
                cur[0].wrapping_sub(prev[0]),
                cur[1].wrapping_sub(prev[1]),
                cur[2].wrapping_sub(prev[2]),
                cur[3].wrapping_sub(prev[3]),
            ]);
            prev = cur;
        }
    }
    let deflated = deflate_fixed(&raw);
    let mut z = Vec::with_capacity(deflated.len() + 6);
    z.extend_from_slice(&[0x78, 0x01]);
    if deflated.len() < raw.len() {
        z.extend_from_slice(&deflated);
    } else {
        for (i, block) in raw.chunks(65535).enumerate() {
            let last = (i + 1) * 65535 >= raw.len();
            z.push(last as u8);
            z.extend_from_slice(&(block.len() as u16).to_le_bytes());
            z.extend_from_slice(&(!(block.len() as u16)).to_le_bytes());
            z.extend_from_slice(block);
        }
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &z);
    chunk(&mut out, b"IEND", &[]);
    out
}

// ---------------------------------------------------------------------------------------------
// Decoding (for window icons on Windows and Linux, which take raw pixels rather than a file)

const MAX_DECODE_PIXELS: usize = 64_000_000;

/// Decode a PNG into premultiplied BGRA pixels (our canvas layout). Handles 8-bit grey, grey +
/// alpha, RGB, RGBA, and indexed-palette (`PLTE` + optional `tRNS`, 1/2/4/8-bit) images without
/// interlacing, verifying chunk CRC32 and zlib Adler-32 checksums.
pub fn decode(bytes: &[u8]) -> Option<(usize, usize, Vec<u32>)> {
    if bytes.len() < 8 || &bytes[..8] != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    let (mut w, mut h, mut depth, mut kind, mut interlace) = (0usize, 0usize, 0u8, 0u8, 0u8);
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut z = Vec::new();
    let mut seen_ihdr = false;
    let mut seen_iend = false;
    let mut at: usize = 8;
    while at.checked_add(12).is_some_and(|e| e <= bytes.len()) {
        let len = u32::from_be_bytes(bytes[at..at + 4].try_into().ok()?) as usize;
        let name = &bytes[at + 4..at + 8];
        let body_start = at.checked_add(8)?;
        let body_end = body_start.checked_add(len)?;
        let crc_end = body_end.checked_add(4)?;
        let body = bytes.get(body_start..body_end)?;
        let stored_crc = u32::from_be_bytes(bytes.get(body_end..crc_end)?.try_into().ok()?);
        if crc32(&bytes[at + 4..body_end], 0) != stored_crc {
            return None;
        }
        match name {
            b"IHDR" if body.len() == 13 => {
                w = u32::from_be_bytes(body[0..4].try_into().ok()?) as usize;
                h = u32::from_be_bytes(body[4..8].try_into().ok()?) as usize;
                depth = body[8];
                kind = body[9];
                interlace = body[12];
                seen_ihdr = true;
            }
            b"PLTE" => {
                if !body.len().is_multiple_of(3) || body.is_empty() || body.len() > 256 * 3 {
                    return None;
                }
                palette = body.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            }
            b"tRNS" => {
                trns = body.to_vec();
            }
            b"IDAT" => {
                if z.len().saturating_add(body.len()) > MAX_DECODE_PIXELS * 4 {
                    return None;
                }
                z.extend_from_slice(body);
            }
            b"IEND" => {
                seen_iend = true;
                break;
            }
            _ => {}
        }
        at = crc_end;
    }
    if !seen_ihdr || !seen_iend || w == 0 || h == 0 || w > 16384 || h > 16384 || interlace != 0 {
        return None;
    }
    let pixel_count = w.checked_mul(h)?;
    if pixel_count > MAX_DECODE_PIXELS {
        return None;
    }
    let (channels, filter_bpp, stride) = match kind {
        0 | 2 | 4 | 6 => {
            if depth != 8 {
                return None;
            }
            let ch = match kind {
                0 => 1,
                2 => 3,
                4 => 2,
                _ => 4,
            };
            (ch, ch, w.checked_mul(ch)?)
        }
        3 => {
            if palette.is_empty() || !matches!(depth, 1 | 2 | 4 | 8) {
                return None;
            }
            let row_bits = w.checked_mul(depth as usize)?;
            (1, 1, row_bits.div_ceil(8))
        }
        _ => return None,
    };
    let expected = stride.checked_add(1)?.checked_mul(h)?;
    // zlib: two header bytes (CM=8 deflate, FCHECK divisible by 31, no preset FDICT), then deflate stream + 4-byte Adler-32.
    if z.len() < 6 {
        return None;
    }
    let (cmf, flg) = (z[0], z[1]);
    if (cmf & 0x0F) != 8 || !(((cmf as u16) << 8) | flg as u16).is_multiple_of(31) || (flg & 0x20) != 0 {
        return None;
    }
    let (raw, consumed) = inflate_limited_with_pos(&z[2..], expected)?;
    if raw.len() != expected {
        return None;
    }
    let trailer_start = 2usize.checked_add(consumed)?;
    let trailer = z.get(trailer_start..trailer_start.checked_add(4)?)?;
    let want_adler = u32::from_be_bytes(trailer.try_into().ok()?);
    if adler32(&raw) != want_adler {
        return None;
    }
    // Undo the per-row filters, each row depending on the one above.
    let mut rows = vec![0u8; stride.checked_mul(h)?];
    for y in 0..h {
        let filter = raw[y * (stride + 1)];
        let src = &raw[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        for x in 0..stride {
            let a = if x >= filter_bpp { rows[y * stride + x - filter_bpp] } else { 0 };
            let b = if y > 0 { rows[(y - 1) * stride + x] } else { 0 };
            let c = if y > 0 && x >= filter_bpp { rows[(y - 1) * stride + x - filter_bpp] } else { 0 };
            let predicted = match filter {
                0 => 0,
                1 => a,
                2 => b,
                3 => ((a as u16 + b as u16) / 2) as u8,
                4 => {
                    let p = a as i16 + b as i16 - c as i16;
                    let (pa, pb, pc) = ((p - a as i16).abs(), (p - b as i16).abs(), (p - c as i16).abs());
                    if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c }
                }
                _ => return None,
            };
            rows[y * stride + x] = src[x].wrapping_add(predicted);
        }
    }
    let mut px = Vec::with_capacity(pixel_count);
    let push_premul = |px: &mut Vec<u32>, r: u8, g: u8, b: u8, a: u8| {
        let pre = |c: u8| (c as u32 * a as u32 + 127) / 255;
        px.push(((a as u32) << 24) | (pre(r) << 16) | (pre(g) << 8) | pre(b));
    };
    if kind == 3 {
        let mask = ((1u16 << depth) - 1) as u8;
        let ppb = 8 / depth as usize;
        for y in 0..h {
            let row = &rows[y * stride..(y + 1) * stride];
            for x in 0..w {
                let byte = row[x / ppb];
                let shift = 8 - depth as usize * (x % ppb + 1);
                let idx = ((byte >> shift) & mask) as usize;
                let rgb = *palette.get(idx)?;
                let a = trns.get(idx).copied().unwrap_or(255);
                push_premul(&mut px, rgb[0], rgb[1], rgb[2], a);
            }
        }
    } else {
        for p in rows.chunks_exact(channels) {
            let (r, g, b, a) = match channels {
                1 => (p[0], p[0], p[0], 255),
                2 => (p[0], p[0], p[0], p[1]),
                3 => (p[0], p[1], p[2], 255),
                _ => (p[0], p[1], p[2], p[3]),
            };
            push_premul(&mut px, r, g, b, a);
        }
    }
    Some((w, h, px))
}

/// Bits read least-significant first, as deflate wants them.
struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    bit: u32,
}

impl Bits<'_> {
    fn take(&mut self, n: u32) -> Option<u32> {
        let mut v = 0u32;
        for i in 0..n {
            let byte = *self.data.get(self.pos)?;
            v |= (((byte >> self.bit) & 1) as u32) << i;
            self.bit += 1;
            if self.bit == 8 {
                self.bit = 0;
                self.pos += 1;
            }
        }
        Some(v)
    }
    fn align(&mut self) {
        if self.bit != 0 {
            self.bit = 0;
            self.pos += 1;
        }
    }
}

/// A canonical Huffman code: how many codes of each length, and the symbols in code order.
struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huffman {
    fn new(lengths: &[u8]) -> Option<Huffman> {
        if lengths.len() > u16::MAX as usize {
            return None;
        }
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l as usize >= 16 {
                return None;
            }
            counts[l as usize] = counts[l as usize].checked_add(1)?;
        }
        counts[0] = 0;
        let mut offsets = [0u16; 16];
        for i in 1..16 {
            offsets[i] = offsets[i - 1].checked_add(counts[i - 1])?;
        }
        let mut symbols = vec![0u16; lengths.len()];
        for (s, &l) in lengths.iter().enumerate() {
            if l != 0 {
                let slot = offsets[l as usize] as usize;
                if slot >= symbols.len() {
                    return None;
                }
                symbols[slot] = s as u16;
                offsets[l as usize] += 1;
            }
        }
        Some(Huffman { counts, symbols })
    }

    fn decode(&self, bits: &mut Bits) -> Option<u16> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= bits.take(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return self.symbols.get((index + (code - first)) as usize).copied();
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        None
    }
}

const LEN_BASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

/// Decompress a raw deflate stream (RFC 1951): stored, fixed-Huffman and dynamic-Huffman blocks.
pub fn inflate(data: &[u8]) -> Option<Vec<u8>> {
    inflate_limited(data, 64 * 1024 * 1024)
}

/// Decompress a raw deflate stream, aborting if output would exceed `max_out` bytes.
pub fn inflate_limited(data: &[u8], max_out: usize) -> Option<Vec<u8>> {
    inflate_limited_with_pos(data, max_out).map(|(out, _)| out)
}

fn inflate_limited_with_pos(data: &[u8], max_out: usize) -> Option<(Vec<u8>, usize)> {
    let mut bits = Bits { data, pos: 0, bit: 0 };
    let mut out = Vec::new();
    loop {
        let last = bits.take(1)? == 1;
        match bits.take(2)? {
            0 => {
                bits.align();
                let header = data.get(bits.pos..bits.pos.checked_add(4)?)?;
                let len = u16::from_le_bytes([header[0], header[1]]);
                let nlen = u16::from_le_bytes([header[2], header[3]]);
                if len != !nlen {
                    return None;
                }
                let len = len as usize;
                bits.pos += 4;
                if out.len().checked_add(len)? > max_out {
                    return None;
                }
                let end = bits.pos.checked_add(len)?;
                out.extend_from_slice(data.get(bits.pos..end)?);
                bits.pos = end;
            }
            1 => {
                let mut lengths = [0u8; 288];
                lengths[..144].fill(8);
                lengths[144..256].fill(9);
                lengths[256..280].fill(7);
                lengths[280..].fill(8);
                inflate_block(&mut bits, &mut out, max_out, &Huffman::new(&lengths)?, &Huffman::new(&[5u8; 30])?)?;
            }
            2 => {
                let hlit = bits.take(5)? as usize + 257;
                let hdist = bits.take(5)? as usize + 1;
                let hclen = bits.take(4)? as usize + 4;
                if hlit > 286 || hdist > 30 {
                    return None;
                }
                const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                let mut code_lengths = [0u8; 19];
                for &i in ORDER.iter().take(hclen) {
                    code_lengths[i] = bits.take(3)? as u8;
                }
                let code_huff = Huffman::new(&code_lengths)?;
                let total = hlit + hdist;
                let mut lengths = Vec::with_capacity(total);
                while lengths.len() < total {
                    let sym = code_huff.decode(&mut bits)?;
                    match sym {
                        0..=15 => lengths.push(sym as u8),
                        16 => {
                            let prev = *lengths.last()?;
                            let rep = 3 + bits.take(2)? as usize;
                            if lengths.len() + rep > total {
                                return None;
                            }
                            lengths.extend(std::iter::repeat_n(prev, rep));
                        }
                        17 => {
                            let rep = 3 + bits.take(3)? as usize;
                            if lengths.len() + rep > total {
                                return None;
                            }
                            lengths.extend(std::iter::repeat_n(0, rep));
                        }
                        18 => {
                            let rep = 11 + bits.take(7)? as usize;
                            if lengths.len() + rep > total {
                                return None;
                            }
                            lengths.extend(std::iter::repeat_n(0, rep));
                        }
                        _ => return None,
                    }
                }
                inflate_block(&mut bits, &mut out, max_out, &Huffman::new(&lengths[..hlit])?, &Huffman::new(&lengths[hlit..total])?)?;
            }
            _ => return None,
        }
        if last {
            bits.align();
            return Some((out, bits.pos));
        }
    }
}

fn inflate_block(bits: &mut Bits, out: &mut Vec<u8>, max_out: usize, lit: &Huffman, dist: &Huffman) -> Option<()> {
    loop {
        let sym = lit.decode(bits)? as usize;
        match sym {
            0..=255 => {
                if out.len() >= max_out {
                    return None;
                }
                out.push(sym as u8);
            }
            256 => return Some(()),
            _ => {
                let i = sym - 257;
                let len = LEN_BASE.get(i).copied()? as usize + bits.take(*LEN_EXTRA.get(i)? as u32)? as usize;
                let d = dist.decode(bits)? as usize;
                let back = DIST_BASE.get(d).copied()? as usize + bits.take(*DIST_EXTRA.get(d)? as u32)? as usize;
                if back == 0 || back > out.len() || out.len().checked_add(len)? > max_out {
                    return None;
                }
                let start = out.len() - back;
                for k in 0..len {
                    out.push(out[start + k]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_round_trip() {
        let px: Vec<u32> = (0..12).map(|i| 0xFF00_0000 | (i as u32 * 20) << 16 | (i as u32 * 10)).collect();
        let bytes = encode(&px, 4, 3);
        let (w, h, back) = decode(&bytes).unwrap();
        assert_eq!((w, h), (4, 3));
        assert_eq!(back, px);
    }

    #[test]
    fn fixed_huffman_block() {
        // "hello hello hello" compressed by zlib at level 6 (fixed Huffman block), raw deflate.
        let z = [0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x90, 0x00];
        assert_eq!(inflate(&z).unwrap(), b"hello hello hello");
    }

    #[test]
    fn dynamic_huffman_block() {
        // Every byte value four times, then a repeated pattern: zlib level 9, raw deflate.
        let hex = "6360646266616563e7e0e4e2e6e1e5e3171014121611151397909492969195935750545256515553d7d0d4d2d6d1d5d33730343236313533b7b0b4b2b6b1b5b37770747276717573f7f0f4f2f6f1f5f30f080c0a0e090d0b8f888c8a8e898d8b4f484c4a4e494d4bcfc8cccacec9cdcb2f282c2a2e292d2bafa8acaaaea9adab6f686c6a6e696d6befe8eceaeee9edeb9f3071d2e42953a74d9f3173d6ec3973e7cd5fb070d1e2254b972d5fb172d5ea356bd7addfb071d3e62d5bb76ddfb173d7ee3d7bf7ed3f70f0d0e123478f1d3f71f2d4e93367cf9dbf70f1d2e52b57af5dbf71f3d6ed3b77efdd7ff0f0d1e3274f9f3d7ff1f2d5eb376fdfbdfff0f1d3e72f5fbf7dfff1f3d7ef3f7ffffd6718f5ffa8ff47b0ff81ce1b510800";
        let z: Vec<u8> = (0..hex.len() / 2).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap()).collect();
        let mut want: Vec<u8> = (0..=255u8).collect::<Vec<u8>>().repeat(4);
        want.extend_from_slice(&b"abcabcabcabc".repeat(20));
        assert_eq!(inflate(&z).unwrap(), want);
    }

    #[test]
    fn inflate_limited_rejects_bomb_and_fdict() {
        // Fixed-Huffman "hello hello hello" (17 bytes) must fail when capped at 8 bytes.
        let z = [0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x90, 0x00];
        assert!(inflate_limited(&z, 8).is_none(), "output exceeding max_out must be rejected");
        assert_eq!(inflate_limited(&z, 17).unwrap(), b"hello hello hello");

        // Flip zlib FDICT bit (0x20) in a valid PNG's IDAT payload and ensure decode() rejects it.
        let px = vec![0xFF11_2233u32; 4];
        let mut bytes = encode(&px, 2, 2);
        // Find IDAT chunk header.
        let pos = bytes.windows(4).position(|w| w == b"IDAT").unwrap() + 4;
        // Replace zlib header (0x78, 0x01) with CMF=0x78, FLG=0x3f (FDICT=1, (0x783f % 31 == 0)).
        bytes[pos] = 0x78;
        bytes[pos + 1] = 0x3f;
        assert!(decode(&bytes).is_none(), "PNG with zlib FDICT must be rejected");
    }

    #[test]
    fn palette_png_crc_adler_and_64mp_cap() {
        // Build a valid 2x1 palette PNG (kind == 3) with PLTE + tRNS.
        let mut raw = vec![0u8, 0, 1]; // filter=0, indices 0 and 1
        let mut z = vec![0x78, 0x01, 1];
        z.extend_from_slice(&(raw.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(raw.len() as u16)).to_le_bytes());
        z.extend_from_slice(&raw);
        z.extend_from_slice(&adler32(&raw).to_be_bytes());
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&2u32.to_be_bytes());
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 3, 0, 0, 0]);
        chunk(&mut png, b"IHDR", &ihdr);
        chunk(&mut png, b"PLTE", &[255, 0, 0, 0, 255, 0]);
        chunk(&mut png, b"tRNS", &[255, 128]);
        chunk(&mut png, b"IDAT", &z);
        chunk(&mut png, b"IEND", &[]);
        let (w, h, px) = decode(&png).expect("palette PNG must decode");
        assert_eq!((w, h), (2, 1));
        assert_eq!(px[0], 0xFFFF_0000); // opaque red
        assert_eq!(px[1] >> 24, 128);  // half-transparent green
        assert!(((px[1] >> 8) & 0xFF) == 128);

        // Corrupt a single byte in PLTE -> CRC check must fail.
        let mut bad_crc = png.clone();
        let plte = bad_crc.windows(4).position(|w| w == b"PLTE").unwrap();
        bad_crc[plte + 4] ^= 1;
        assert!(decode(&bad_crc).is_none(), "corrupted chunk CRC must be rejected");

        // Valid chunk CRC but corrupted Adler-32 -> Adler check must fail.
        raw[1] = 0;
        let mut bad_z = z.clone();
        let last = bad_z.len() - 1;
        bad_z[last] ^= 0xFF;
        let mut bad_adler = b"\x89PNG\r\n\x1a\n".to_vec();
        chunk(&mut bad_adler, b"IHDR", &ihdr);
        chunk(&mut bad_adler, b"PLTE", &[255, 0, 0, 0, 255, 0]);
        chunk(&mut bad_adler, b"IDAT", &bad_z);
        chunk(&mut bad_adler, b"IEND", &[]);
        assert!(decode(&bad_adler).is_none(), "corrupted Adler-32 must be rejected");

        // > 64 MP header (10000 x 10000 = 100 MP) must be rejected before allocation.
        let mut big = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut big_ihdr = Vec::new();
        big_ihdr.extend_from_slice(&10000u32.to_be_bytes());
        big_ihdr.extend_from_slice(&10000u32.to_be_bytes());
        big_ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
        chunk(&mut big, b"IHDR", &big_ihdr);
        chunk(&mut big, b"IDAT", &z);
        chunk(&mut big, b"IEND", &[]);
        assert!(decode(&big).is_none(), ">64 MP PNG must be rejected");
    }
}
