//! torch's CPU random generator, so a seed gives the same starting noise as diffusers.
//!
//! `torch.Generator().manual_seed(s)` is a 32-bit Mersenne Twister (mt19937) seeded with the low
//! 32 bits of `s`. `torch.randn` on the CPU then fills a float tensor in one of two ways:
//! - 16 values or more: uniform floats from 24 bits of each 32-bit draw, then Box–Muller over
//!   blocks of 16 (`u1 = 1 - a[j]`, `u2 = a[j + 8]`, cosine into `j`, sine into `j + 8`); a tail
//!   that is not a whole block redoes the last 16 values with fresh draws;
//! - fewer than 16: one double normal per value (53-bit uniforms from two draws, Box–Muller,
//!   the sine half kept for the next call).

pub struct TorchGen {
    mt: [u32; 624],
    index: usize,
    /// The second half of the last scalar Box–Muller pair.
    next_normal: Option<f64>,
}

impl TorchGen {
    pub fn new(seed: u64) -> TorchGen {
        let mut mt = [0u32; 624];
        mt[0] = seed as u32;
        for i in 1..624 {
            mt[i] = 1812433253u32.wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_add(i as u32);
        }
        TorchGen { mt, index: 624, next_normal: None }
    }

    fn twist(&mut self) {
        for i in 0..624 {
            let y = (self.mt[i] & 0x8000_0000) | (self.mt[(i + 1) % 624] & 0x7fff_ffff);
            let mut v = self.mt[(i + 397) % 624] ^ (y >> 1);
            if y & 1 != 0 {
                v ^= 0x9908_b0df;
            }
            self.mt[i] = v;
        }
        self.index = 0;
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            self.twist();
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    fn next_u64(&mut self) -> u64 {
        let hi = self.next_u32() as u64;
        let lo = self.next_u32() as u64;
        (hi << 32) | lo
    }

    fn uniform_f32(&mut self) -> f32 {
        ((self.next_u32() & ((1 << 24) - 1)) as f64 * (2f64).powi(-24)) as f32
    }

    fn uniform_f64(&mut self) -> f64 {
        (self.next_u64() & ((1u64 << 53) - 1)) as f64 * (2f64).powi(-53)
    }

    fn normal_f64(&mut self) -> f64 {
        if let Some(v) = self.next_normal.take() {
            return v;
        }
        let u1 = self.uniform_f64();
        let u2 = self.uniform_f64();
        let r = (-2.0 * (1.0 - u2).ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u1;
        self.next_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    fn fill16(data: &mut [f32]) {
        for j in 0..8 {
            let u1 = 1.0 - data[j];
            let u2 = data[j + 8];
            let radius = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f32::consts::PI * u2;
            data[j] = radius * theta.cos();
            data[j + 8] = radius * theta.sin();
        }
    }

    /// `torch.randn(n, generator=g)` (float32).
    pub fn randn(&mut self, n: usize) -> Vec<f32> {
        if n < 16 {
            return (0..n).map(|_| self.normal_f64() as f32).collect();
        }
        let mut data: Vec<f32> = (0..n).map(|_| self.uniform_f32()).collect();
        let mut i = 0;
        while i + 16 <= n {
            TorchGen::fill16(&mut data[i..i + 16]);
            i += 16;
        }
        if !n.is_multiple_of(16) {
            let start = n - 16;
            for v in &mut data[start..] {
                *v = self.uniform_f32();
            }
            TorchGen::fill16(&mut data[start..]);
        }
        data
    }
}
