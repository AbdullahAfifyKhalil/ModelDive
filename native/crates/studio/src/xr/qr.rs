//! QR codes (ISO/IEC 18004), our own: byte mode, error correction level M, versions 1–15 (up to
//! 412 bytes — a pairing link is about 60), the eight masks scored by the standard's penalty
//! rules 1, 2 and 4. The result is a square of modules, true = dark.

const ECC_M: [u8; 16] = [0, 10, 16, 26, 18, 24, 16, 18, 22, 22, 26, 30, 22, 22, 24, 24];
const BLOCKS_M: [u8; 16] = [0, 1, 1, 1, 2, 2, 4, 4, 4, 5, 5, 5, 8, 9, 9, 10];

pub struct Qr {
    pub size: usize,
    modules: Vec<bool>,
}

impl Qr {
    pub fn dark(&self, x: usize, y: usize) -> bool {
        self.modules[y * self.size + x]
    }

    /// Encode bytes (a URL). None when too long for version 15.
    pub fn encode(data: &[u8]) -> Option<Qr> {
        let version = (1..=15).find(|&v| data_capacity(v) >= 4 + count_bits(v) + data.len() * 8)?;
        let mut bits = Bits::default();
        bits.push(0b0100, 4);
        bits.push(data.len() as u32, count_bits(version));
        for b in data {
            bits.push(*b as u32, 8);
        }
        let cap = data_capacity(version);
        let term = (cap - bits.0.len()).min(4);
        bits.push(0, term);
        while bits.0.len() % 8 != 0 {
            bits.0.push(false);
        }
        let mut pad = 0xEC;
        while bits.0.len() < cap {
            bits.push(pad, 8);
            pad ^= 0xEC ^ 0x11;
        }
        let bytes: Vec<u8> = bits.0.chunks(8).map(|c| c.iter().fold(0u8, |a, b| (a << 1) | *b as u8)).collect();
        let codewords = interleave(version, &bytes);
        let mut m = Matrix::new(version);
        m.function_patterns();
        m.codewords(&codewords);
        let mut best = (u64::MAX, 0);
        for mask in 0..8 {
            m.mask(mask);
            m.format(mask);
            let p = m.penalty();
            if p < best.0 {
                best = (p, mask);
            }
            m.mask(mask);
        }
        m.mask(best.1);
        m.format(best.1);
        Some(Qr { size: m.size, modules: m.dark })
    }
}

#[derive(Default)]
struct Bits(Vec<bool>);

impl Bits {
    fn push(&mut self, v: u32, n: usize) {
        for i in (0..n).rev() {
            self.0.push((v >> i) & 1 == 1);
        }
    }
}

fn count_bits(version: usize) -> usize {
    if version <= 9 {
        8
    } else {
        16
    }
}

fn raw_modules(v: usize) -> usize {
    let mut r = (16 * v + 128) * v + 64;
    if v >= 2 {
        let n = v / 7 + 2;
        r -= (25 * n - 10) * n - 55;
        if v >= 7 {
            r -= 36;
        }
    }
    r
}

fn data_capacity(v: usize) -> usize {
    (raw_modules(v) / 8 - ECC_M[v] as usize * BLOCKS_M[v] as usize) * 8
}

fn gf_mul(x: u8, y: u8) -> u8 {
    let mut z: u32 = 0;
    for i in (0..8).rev() {
        z = (z << 1) ^ ((z >> 7) * 0x11D);
        z ^= ((y as u32 >> i) & 1) * x as u32;
    }
    z as u8
}

fn rs_divisor(degree: usize) -> Vec<u8> {
    let mut r = vec![0u8; degree];
    r[degree - 1] = 1;
    let mut root = 1u8;
    for _ in 0..degree {
        for j in 0..degree {
            r[j] = gf_mul(r[j], root);
            if j + 1 < degree {
                r[j] ^= r[j + 1];
            }
        }
        root = gf_mul(root, 0x02);
    }
    r
}

fn rs_remainder(data: &[u8], div: &[u8]) -> Vec<u8> {
    let mut r = vec![0u8; div.len()];
    for b in data {
        let f = b ^ r[0];
        r.remove(0);
        r.push(0);
        for (x, c) in r.iter_mut().zip(div) {
            *x ^= gf_mul(*c, f);
        }
    }
    r
}

fn interleave(v: usize, data: &[u8]) -> Vec<u8> {
    let blocks = BLOCKS_M[v] as usize;
    let ecc = ECC_M[v] as usize;
    let raw = raw_modules(v) / 8;
    let short = blocks - raw % blocks;
    let short_len = raw / blocks;
    let div = rs_divisor(ecc);
    let mut out_blocks = Vec::new();
    let mut k = 0;
    for i in 0..blocks {
        let n = short_len - ecc + usize::from(i >= short);
        let dat = &data[k..k + n];
        k += n;
        let e = rs_remainder(dat, &div);
        let mut b = dat.to_vec();
        if i < short {
            b.push(0);
        }
        b.extend(e);
        out_blocks.push(b);
    }
    let mut out = Vec::with_capacity(raw);
    for i in 0..out_blocks[0].len() {
        for (j, b) in out_blocks.iter().enumerate() {
            if i != short_len - ecc || j >= short {
                out.push(b[i]);
            }
        }
    }
    out
}

struct Matrix {
    size: usize,
    version: usize,
    dark: Vec<bool>,
    func: Vec<bool>,
}

impl Matrix {
    fn new(version: usize) -> Matrix {
        let size = version * 4 + 17;
        Matrix { size, version, dark: vec![false; size * size], func: vec![false; size * size] }
    }
    fn set(&mut self, x: usize, y: usize, d: bool) {
        self.dark[y * self.size + x] = d;
        self.func[y * self.size + x] = true;
    }
    fn align_positions(&self) -> Vec<usize> {
        if self.version == 1 {
            return Vec::new();
        }
        let n = self.version / 7 + 2;
        let step = (self.version * 8 + n * 3 + 5) / (n * 4 - 4) * 2;
        let mut r: Vec<usize> = (0..n - 1).map(|i| self.size - 7 - i * step).collect();
        r.push(6);
        r.reverse();
        r
    }
    fn function_patterns(&mut self) {
        let s = self.size;
        for i in 0..s {
            self.set(6, i, i % 2 == 0);
            self.set(i, 6, i % 2 == 0);
        }
        for (cx, cy) in [(3i32, 3i32), (s as i32 - 4, 3), (3, s as i32 - 4)] {
            for dy in -4i32..=4 {
                for dx in -4i32..=4 {
                    let (x, y) = (cx + dx, cy + dy);
                    if x >= 0 && y >= 0 && (x as usize) < s && (y as usize) < s {
                        let d = dx.abs().max(dy.abs());
                        self.set(x as usize, y as usize, d != 2 && d != 4);
                    }
                }
            }
        }
        let pos = self.align_positions();
        let last = pos.len().saturating_sub(1);
        for (i, &x) in pos.iter().enumerate() {
            for (j, &y) in pos.iter().enumerate() {
                if (i == 0 && j == 0) || (i == 0 && j == last) || (i == last && j == 0) {
                    continue;
                }
                for dy in -2i32..=2 {
                    for dx in -2i32..=2 {
                        self.set((x as i32 + dx) as usize, (y as i32 + dy) as usize, dx.abs().max(dy.abs()) != 1);
                    }
                }
            }
        }
        self.format(0);
        if self.version >= 7 {
            let mut rem = self.version as u32;
            for _ in 0..12 {
                rem = (rem << 1) ^ ((rem >> 11) * 0x1F25);
            }
            let bits = (self.version as u32) << 12 | rem;
            for i in 0..18 {
                let d = (bits >> i) & 1 == 1;
                let (a, b) = (s - 11 + i % 3, i / 3);
                self.set(a, b, d);
                self.set(b, a, d);
            }
        }
    }
    fn format(&mut self, mask: usize) {
        // Level M has format bits 00.
        let data = mask as u32;
        let mut rem = data;
        for _ in 0..10 {
            rem = (rem << 1) ^ ((rem >> 9) * 0x537);
        }
        let bits = ((data << 10) | rem) ^ 0x5412;
        let b = |i: usize| (bits >> i) & 1 == 1;
        let s = self.size;
        for i in 0..=5 {
            self.set(8, i, b(i));
        }
        self.set(8, 7, b(6));
        self.set(8, 8, b(7));
        self.set(7, 8, b(8));
        for i in 9..15 {
            self.set(14 - i, 8, b(i));
        }
        for i in 0..8 {
            self.set(s - 1 - i, 8, b(i));
        }
        for i in 8..15 {
            self.set(8, s - 15 + i, b(i));
        }
        self.set(8, s - 8, true);
    }
    fn codewords(&mut self, data: &[u8]) {
        let s = self.size;
        let mut i = 0usize;
        let mut right = s as i32 - 1;
        while right >= 1 {
            if right == 6 {
                right = 5;
            }
            for vert in 0..s {
                for j in 0..2 {
                    let x = (right - j) as usize;
                    let upward = (right + 1) & 2 == 0;
                    let y = if upward { s - 1 - vert } else { vert };
                    if !self.func[y * s + x] && i < data.len() * 8 {
                        self.dark[y * s + x] = (data[i >> 3] >> (7 - (i & 7))) & 1 == 1;
                        i += 1;
                    }
                }
            }
            right -= 2;
        }
    }
    fn mask(&mut self, mask: usize) {
        let s = self.size;
        for y in 0..s {
            for x in 0..s {
                let flip = match mask {
                    0 => (x + y) % 2 == 0,
                    1 => y % 2 == 0,
                    2 => x % 3 == 0,
                    3 => (x + y) % 3 == 0,
                    4 => (x / 3 + y / 2) % 2 == 0,
                    5 => x * y % 2 + x * y % 3 == 0,
                    6 => (x * y % 2 + x * y % 3) % 2 == 0,
                    _ => ((x + y) % 2 + x * y % 3) % 2 == 0,
                };
                if flip && !self.func[y * s + x] {
                    self.dark[y * s + x] ^= true;
                }
            }
        }
    }
    fn penalty(&self) -> u64 {
        let s = self.size;
        let at = |x: usize, y: usize| self.dark[y * s + x];
        let mut p = 0u64;
        for horizontal in [true, false] {
            for a in 0..s {
                let mut run = 1;
                for b in 1..s {
                    let (cur, prev) = if horizontal { (at(b, a), at(b - 1, a)) } else { (at(a, b), at(a, b - 1)) };
                    if cur == prev {
                        run += 1;
                        if run == 5 {
                            p += 3;
                        } else if run > 5 {
                            p += 1;
                        }
                    } else {
                        run = 1;
                    }
                }
            }
        }
        for y in 0..s - 1 {
            for x in 0..s - 1 {
                let c = at(x, y);
                if c == at(x + 1, y) && c == at(x, y + 1) && c == at(x + 1, y + 1) {
                    p += 3;
                }
            }
        }
        let dark = self.dark.iter().filter(|d| **d).count() as u64;
        let total = (s * s) as u64;
        let k = ((dark * 20).abs_diff(total * 10)).div_ceil(total).saturating_sub(1);
        p + k * 10
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_and_capacity() {
        // Known capacities (bytes, level M): v1 14, v4 62, v10 213.
        assert_eq!((data_capacity(1) - 12) / 8, 14);
        assert_eq!((data_capacity(4) - 12) / 8, 62);
        assert_eq!((data_capacity(10) - 20) / 8, 213);
        let q = Qr::encode(b"https://192.168.1.20:48443/#p=0123456789abcdef").unwrap();
        assert_eq!(q.size, 33); // 46 bytes: version 4
        assert!(Qr::encode(&[b'a'; 500]).is_none());
    }

    #[test]
    fn finder_and_timing_patterns() {
        let q = Qr::encode(b"HELLO").unwrap();
        assert_eq!(q.size, 21);
        assert!(q.dark(0, 0) && q.dark(6, 6) && !q.dark(1, 1) && q.dark(2, 2));
        assert!(q.dark(8, 6) && !q.dark(9, 6));
        // The dark module.
        assert!(q.dark(8, q.size - 8));
    }

    #[test]
    fn reed_solomon_known_vector() {
        // ISO 18004 annex example (1-M, "01234567"): data codewords and their 10 EC codewords.
        let data = [0x10, 0x20, 0x0C, 0x56, 0x61, 0x80, 0xEC, 0x11, 0xEC, 0x11, 0xEC, 0x11, 0xEC, 0x11, 0xEC, 0x11];
        let ec = rs_remainder(&data, &rs_divisor(10));
        assert_eq!(ec, vec![0xA5, 0x24, 0xD4, 0xC1, 0xED, 0x36, 0xC7, 0x87, 0x2C, 0x55]);
    }
}
