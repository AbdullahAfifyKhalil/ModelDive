//! Reading sound files as mono f32 samples at a requested sample rate (default 16 kHz).
//!
//! WAV and FLAC files are decoded natively by our own zero-dependency code on every platform
//! (macOS, Windows, and Linux). On macOS every other format the system knows (AIFF, MP3, M4A/AAC,
//! CAF...) is decoded directly to the target sample rate by AudioToolbox's `ExtAudioFile`. On
//! Windows, MP3, M4A/AAC, WMA, and other formats are decoded via Windows Media Foundation
//! (`mfplat.dll` + `mfreadwrite.dll`).

use std::path::Path;
use std::sync::OnceLock;

use modeldive_core::{bail, Error, Result};

/// The sample rate Whisper (and most speech models) expect.
pub const SAMPLE_RATE: u32 = 16_000;

/// Decode a sound file to mono f32 samples at `rate`, in -1..1.
/// Reads only the first 12 header bytes to detect container format, and decodes directly to
/// `rate` without intermediate downsampling.
pub fn load_rate(path: &Path, rate: u32) -> Result<Vec<f32>> {
    if rate == 0 || rate > 768_000 {
        bail!("Invalid target sample rate ({rate})");
    }
    let mut head = [0u8; 12];
    let n = {
        use std::io::Read;
        let mut f = std::fs::File::open(path).map_err(|e| Error::new(format!("Could not open {}: {e}", path.display())))?;
        f.read(&mut head).unwrap_or(0)
    };
    if n >= 12 && &head[..4] == b"RIFF" && &head[8..12] == b"WAVE" {
        let bytes = std::fs::read(path)?;
        let (samples, from) = read_wav(&bytes)?;
        return Ok(resample(&samples, from, rate));
    }
    if n >= 4 && &head[..4] == b"fLaC" {
        let bytes = std::fs::read(path)?;
        match read_flac(&bytes) {
            Ok((samples, from)) => return Ok(resample(&samples, from, rate)),
            #[cfg(target_os = "macos")]
            Err(_) => return mac::load_rate(path, rate),
            #[cfg(windows)]
            Err(_) => return win::load_rate(path, rate),
            #[cfg(not(any(target_os = "macos", windows)))]
            Err(e) => return Err(e),
        }
    }
    #[cfg(target_os = "macos")]
    {
        mac::load_rate(path, rate)
    }
    #[cfg(windows)]
    {
        win::load_rate(path, rate)
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        bail!("{} is not a WAV or FLAC file; other sound formats require macOS AudioToolbox or Windows Media Foundation", path.display())
    }
}

/// Decode any sound file to mono f32 samples at 16 kHz, in -1..1.
pub fn load(path: &Path) -> Result<Vec<f32>> {
    load_rate(path, SAMPLE_RATE)
}

/// A WAV file's samples, mixed down to mono, and its sample rate.
/// Handles 8/16/24/32-bit integer PCM and 32/64-bit float, plain or WAVE_FORMAT_EXTENSIBLE.
pub fn read_wav(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("This is not a WAV file");
    }
    let mut pos = 12;
    let mut format: Option<(u16, u16, u32, u16)> = None; // (format tag, channels, rate, bits)
    let mut data: Option<&[u8]> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = &bytes[pos + 8..(pos + 8 + size).min(bytes.len())];
        match id {
            b"fmt " if body.len() >= 16 => {
                let mut tag = u16::from_le_bytes([body[0], body[1]]);
                let channels = u16::from_le_bytes([body[2], body[3]]);
                let rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
                let bits = u16::from_le_bytes([body[14], body[15]]);
                if tag == 0xFFFE && body.len() >= 26 {
                    // Extensible: the real format is the first two bytes of the sub-format GUID.
                    tag = u16::from_le_bytes([body[24], body[25]]);
                }
                format = Some((tag, channels, rate, bits));
            }
            b"data" => data = Some(body),
            _ => {}
        }
        pos = pos.saturating_add(8).saturating_add(size).saturating_add(size & 1);
    }
    let (Some((tag, channels, rate, bits)), Some(data)) = (format, data) else { bail!("The WAV file has no format or no sound data") };
    if channels == 0 || channels > 64 {
        bail!("The WAV file has an unsupported channel count ({channels})");
    }
    if rate == 0 || rate > 768_000 {
        bail!("The WAV file has an invalid sample rate ({rate})");
    }
    let channels = channels as usize;
    let width = (bits as usize).div_ceil(8);
    if width == 0 {
        bail!("The WAV file has 0-bit samples");
    }
    let value = |s: &[u8]| -> Option<f32> {
        Some(match (tag, bits) {
            (1, 8) => (s[0] as f32 - 128.0) / 128.0,
            (1, 16) => i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
            (1, 24) => (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 / 8_388_608.0,
            (1, 32) => i32::from_le_bytes(s[..4].try_into().unwrap()) as f32 / 2_147_483_648.0,
            (3, 32) => f32::from_le_bytes(s[..4].try_into().unwrap()),
            (3, 64) => f64::from_le_bytes(s[..8].try_into().unwrap()) as f32,
            _ => return None,
        })
    };
    let Some(frame) = width.checked_mul(channels) else {
        bail!("The WAV frame size overflows");
    };
    const MAX_SAMPLES: usize = 200_000_000;
    if data.len() / frame > MAX_SAMPLES {
        bail!("The WAV file exceeds the {MAX_SAMPLES}-sample limit");
    }
    let mut out = Vec::with_capacity(data.len() / frame);
    for f in data.chunks_exact(frame) {
        let mut sum = 0.0;
        for c in 0..channels {
            sum += value(&f[c * width..(c + 1) * width]).ok_or_else(|| Error::new(format!("WAV sample format {tag} with {bits} bits is not supported")))?;
        }
        out.push(sum / channels as f32);
    }
    Ok((out, rate))
}

/// Decode a FLAC file to mono f32 samples in -1..1 and its native sample rate.
/// Pure zero-dependency Rust supporting CONSTANT, VERBATIM, FIXED (orders 0..4), and LPC
/// (orders 1..32) subframes, Rice/Rice2 residuals, and stereo channel decorrelation.
pub fn read_flac(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    flac::decode(bytes)
}

mod flac {
    use modeldive_core::{bail, Result};

    const MAX_SAMPLES: usize = 200_000_000;

    struct BitReader<'a> {
        data: &'a [u8],
        byte: usize,
        bit: u8, // 0..8, MSB-first
    }

    impl<'a> BitReader<'a> {
        fn new(data: &'a [u8], byte: usize) -> Self {
            Self { data, byte, bit: 0 }
        }

        #[inline]
        fn align(&mut self) {
            if self.bit != 0 {
                self.byte += 1;
                self.bit = 0;
            }
        }

        #[inline]
        fn remaining_bits(&self) -> usize {
            if self.byte >= self.data.len() {
                0
            } else {
                (self.data.len() - self.byte) * 8 - self.bit as usize
            }
        }

        #[inline]
        fn read_u64(&mut self, n: u32) -> Result<u64> {
            if n == 0 {
                return Ok(0);
            }
            if n > 64 || self.remaining_bits() < n as usize {
                bail!("Unexpected end of FLAC bitstream");
            }
            let mut left = n;
            let mut out = 0u64;
            while left > 0 {
                let avail = (8 - self.bit) as u32;
                let take = left.min(avail);
                let shift = avail - take;
                let mask = ((1u16 << take) - 1) as u8;
                let bits = (self.data[self.byte] >> shift) & mask;
                out = (out << take) | bits as u64;
                self.bit += take as u8;
                if self.bit == 8 {
                    self.bit = 0;
                    self.byte += 1;
                }
                left -= take;
            }
            Ok(out)
        }

        #[inline]
        fn read_i64(&mut self, n: u32) -> Result<i64> {
            if n == 0 {
                return Ok(0);
            }
            let v = self.read_u64(n)?;
            if n == 64 {
                return Ok(v as i64);
            }
            let sign = 1u64 << (n - 1);
            if (v & sign) != 0 {
                Ok((v | (!0u64 << n)) as i64)
            } else {
                Ok(v as i64)
            }
        }

        #[inline]
        fn read_unary(&mut self) -> Result<u32> {
            let mut zeros = 0u32;
            while self.byte < self.data.len() {
                let b = self.data[self.byte] << self.bit;
                let avail = 8 - self.bit;
                let lz = b.leading_zeros() as u8;
                if lz < avail {
                    zeros += lz as u32;
                    self.bit += lz + 1;
                    if self.bit == 8 {
                        self.bit = 0;
                        self.byte += 1;
                    }
                    return Ok(zeros);
                }
                zeros += avail as u32;
                self.byte += 1;
                self.bit = 0;
                if zeros > 1_000_000 {
                    bail!("Corrupt FLAC unary code");
                }
            }
            bail!("Unexpected end of FLAC unary code")
        }

        fn read_utf8_coded(&mut self) -> Result<u64> {
            let first = self.read_u64(8)? as u8;
            if first < 0x80 {
                return Ok(first as u64);
            }
            let ones = (!first).leading_zeros() as usize;
            if !(2..=7).contains(&ones) {
                bail!("Invalid FLAC UTF-8 frame number");
            }
            let mut val = (first & ((1u8 << (7 - ones)) - 1)) as u64;
            for _ in 1..ones {
                let b = self.read_u64(8)? as u8;
                if (b & 0xC0) != 0x80 {
                    bail!("Invalid FLAC UTF-8 continuation byte");
                }
                val = (val << 6) | (b & 0x3F) as u64;
            }
            Ok(val)
        }
    }

    fn decode_residuals(br: &mut BitReader<'_>, order: usize, block_size: usize, out: &mut [i64]) -> Result<()> {
        let method = br.read_u64(2)? as u8;
        if method > 1 {
            bail!("Unsupported FLAC residual coding method {method}");
        }
        let param_bits = if method == 0 { 4 } else { 5 };
        let escape = if method == 0 { 15u64 } else { 31u64 };
        let part_order = br.read_u64(4)? as usize;
        let parts = 1usize << part_order;
        if !block_size.is_multiple_of(parts) {
            bail!("FLAC block size {block_size} not divisible by {parts} partitions");
        }
        let part_samples = block_size / parts;
        let mut idx = order;
        for p in 0..parts {
            let count = if p == 0 {
                if part_samples < order {
                    bail!("FLAC residual partition smaller than predictor order");
                }
                part_samples - order
            } else {
                part_samples
            };
            let param = br.read_u64(param_bits)?;
            if param == escape {
                let raw_bits = br.read_u64(5)? as u32;
                for _ in 0..count {
                    out[idx] = if raw_bits == 0 { 0 } else { br.read_i64(raw_bits)? };
                    idx += 1;
                }
            } else {
                let k = param as u32;
                for _ in 0..count {
                    let q = br.read_unary()? as u64;
                    let r = br.read_u64(k)?;
                    let folded = (q << k) | r;
                    let signed = ((folded >> 1) as i64) ^ -((folded & 1) as i64);
                    out[idx] = signed;
                    idx += 1;
                }
            }
        }
        Ok(())
    }

    fn decode_subframe(br: &mut BitReader<'_>, block_size: usize, bps: u32, out: &mut [i64]) -> Result<()> {
        if br.read_u64(1)? != 0 {
            bail!("Invalid FLAC subframe zero-bit padding");
        }
        let kind = br.read_u64(6)? as u8;
        let mut wasted = 0u32;
        if br.read_u64(1)? != 0 {
            wasted = br.read_unary()? + 1;
            if wasted >= bps {
                bail!("FLAC wasted bits ({wasted}) >= bps ({bps})");
            }
        }
        let eff_bps = bps - wasted;

        match kind {
            0 => {
                // CONSTANT
                let v = br.read_i64(eff_bps)?;
                out[..block_size].fill(v);
            }
            1 => {
                // VERBATIM
                for slot in out.iter_mut().take(block_size) {
                    *slot = br.read_i64(eff_bps)?;
                }
            }
            8..=12 => {
                // FIXED predictor, order 0..=4
                let order = (kind - 8) as usize;
                if order > block_size {
                    bail!("FLAC FIXED order {order} exceeds block size {block_size}");
                }
                for slot in out.iter_mut().take(order) {
                    *slot = br.read_i64(eff_bps)?;
                }
                decode_residuals(br, order, block_size, out)?;
                match order {
                    0 => {}
                    1 => {
                        for i in 1..block_size {
                            out[i] = out[i].wrapping_add(out[i - 1]);
                        }
                    }
                    2 => {
                        for i in 2..block_size {
                            out[i] = out[i].wrapping_add(2 * out[i - 1] - out[i - 2]);
                        }
                    }
                    3 => {
                        for i in 3..block_size {
                            out[i] = out[i].wrapping_add(3 * out[i - 1] - 3 * out[i - 2] + out[i - 3]);
                        }
                    }
                    4 => {
                        for i in 4..block_size {
                            out[i] = out[i].wrapping_add(4 * out[i - 1] - 6 * out[i - 2] + 4 * out[i - 3] - out[i - 4]);
                        }
                    }
                    _ => unreachable!(),
                }
            }
            32..=63 => {
                // LPC predictor, order 1..=32
                let order = (kind - 31) as usize;
                if order > block_size {
                    bail!("FLAC LPC order {order} exceeds block size {block_size}");
                }
                for slot in out.iter_mut().take(order) {
                    *slot = br.read_i64(eff_bps)?;
                }
                let prec_raw = br.read_u64(4)? as u32;
                if prec_raw == 15 {
                    bail!("Invalid FLAC LPC precision 15");
                }
                let prec = prec_raw + 1;
                let shift = br.read_i64(5)?;
                if shift < 0 {
                    bail!("Negative FLAC LPC quantization shift ({shift})");
                }
                let shift = shift as u32;
                let mut coefs = [0i64; 32];
                for c in coefs.iter_mut().take(order) {
                    *c = br.read_i64(prec)?;
                }
                decode_residuals(br, order, block_size, out)?;
                for i in order..block_size {
                    let mut sum = 0i64;
                    for j in 0..order {
                        sum = sum.wrapping_add(coefs[j].wrapping_mul(out[i - 1 - j]));
                    }
                    out[i] = out[i].wrapping_add(sum >> shift);
                }
            }
            _ => bail!("Unsupported FLAC subframe type {kind}"),
        }

        if wasted > 0 {
            for s in out.iter_mut().take(block_size) {
                *s = s.wrapping_shl(wasted);
            }
        }
        Ok(())
    }

    pub fn decode(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
        if bytes.len() < 42 || &bytes[..4] != b"fLaC" {
            bail!("Not a FLAC file");
        }
        let mut pos = 4usize;
        let mut si_rate = 0u32;
        let mut si_channels = 0u32;
        let mut si_bps = 0u32;
        let mut si_total_samples = 0u64;
        let mut saw_streaminfo = false;

        loop {
            if pos + 4 > bytes.len() {
                bail!("Truncated FLAC metadata block header");
            }
            let header = bytes[pos];
            let is_last = (header & 0x80) != 0;
            let kind = header & 0x7F;
            let len = ((bytes[pos + 1] as usize) << 16) | ((bytes[pos + 2] as usize) << 8) | (bytes[pos + 3] as usize);
            pos += 4;
            if pos + len > bytes.len() {
                bail!("Truncated FLAC metadata block");
            }
            let body = &bytes[pos..pos + len];
            if kind == 0 && body.len() >= 34 {
                let packed = u64::from_be_bytes([body[10], body[11], body[12], body[13], body[14], body[15], body[16], body[17]]);
                si_rate = ((packed >> 44) & 0xFFFFF) as u32;
                si_channels = (((packed >> 41) & 0x7) + 1) as u32;
                si_bps = (((packed >> 36) & 0x1F) + 1) as u32;
                si_total_samples = packed & ((1u64 << 36) - 1);
                saw_streaminfo = true;
            }
            pos += len;
            if is_last {
                break;
            }
        }
        if !saw_streaminfo || si_rate == 0 || si_channels == 0 || !(4..=32).contains(&si_bps) {
            bail!("Missing or invalid FLAC STREAMINFO");
        }

        let mut br = BitReader::new(bytes, pos);
        let reserve = (si_total_samples as usize).min(MAX_SAMPLES);
        let mut out = Vec::with_capacity(reserve);
        let mut ch_bufs: Vec<Vec<i64>> = (0..8).map(|_| Vec::new()).collect();

        while br.remaining_bits() >= 16 {
            let sync = br.read_u64(14)?;
            if sync != 0x3FFE {
                bail!("Invalid FLAC frame sync 0x{sync:04X}");
            }
            if br.read_u64(1)? != 0 {
                bail!("Invalid FLAC frame reserved bit");
            }
            let _blocking_strategy = br.read_u64(1)?;
            let bs_code = br.read_u64(4)? as u8;
            let sr_code = br.read_u64(4)? as u8;
            let ch_assign = br.read_u64(4)? as u8;
            let ss_code = br.read_u64(3)? as u8;
            if br.read_u64(1)? != 0 {
                bail!("Invalid FLAC frame trailing reserved bit");
            }
            let _frame_or_sample = br.read_utf8_coded()?;

            let block_size = match bs_code {
                0 => bail!("Reserved FLAC block size 0"),
                1 => 192,
                2..=5 => 576 << (bs_code - 2),
                6 => br.read_u64(8)? as usize + 1,
                7 => br.read_u64(16)? as usize + 1,
                8..=15 => 256 << (bs_code - 8),
                _ => unreachable!(),
            };
            let _frame_rate = match sr_code {
                0 => si_rate,
                1 => 88_200,
                2 => 176_400,
                3 => 192_000,
                4 => 8_000,
                5 => 16_000,
                6 => 22_050,
                7 => 24_000,
                8 => 32_000,
                9 => 44_100,
                10 => 48_000,
                11 => 96_000,
                12 => br.read_u64(8)? as u32 * 1000,
                13 => br.read_u64(16)? as u32,
                14 => br.read_u64(16)? as u32 * 10,
                _ => bail!("Invalid FLAC sample rate code 15"),
            };
            let _crc8 = br.read_u64(8)?;

            let channels = match ch_assign {
                0..=7 => ch_assign as usize + 1,
                8..=10 => 2,
                _ => bail!("Reserved FLAC channel assignment {ch_assign}"),
            };
            let bps = match ss_code {
                0 => si_bps,
                1 => 8,
                2 => 12,
                4 => 16,
                5 => 20,
                6 => 24,
                7 => 32,
                _ => bail!("Reserved FLAC sample size code {ss_code}"),
            };
            if out.len().saturating_add(block_size) > MAX_SAMPLES {
                bail!("FLAC file exceeds the {MAX_SAMPLES}-sample limit");
            }

            for (ch, buf) in ch_bufs.iter_mut().take(channels).enumerate() {
                if buf.len() < block_size {
                    buf.resize(block_size, 0);
                }
                let sub_bps = match (ch_assign, ch) {
                    (8, 1) | (9, 0) | (10, 1) => bps + 1,
                    _ => bps,
                };
                decode_subframe(&mut br, block_size, sub_bps, buf)?;
            }

            // Frame footer: zero-pad to byte boundary + 16-bit CRC.
            br.align();
            let _crc16 = br.read_u64(16)?;

            // Decorrelate stereo channels & mix down to mono in [-1, 1].
            let scale = 1.0f32 / ((1u64 << (bps - 1)) as f32);
            match ch_assign {
                8 => {
                    // Left-side: R = L - S
                    for i in 0..block_size {
                        let l = ch_bufs[0][i];
                        let r = l - ch_bufs[1][i];
                        out.push(((l + r) as f32 * 0.5) * scale);
                    }
                }
                9 => {
                    // Right-side: L = R + S
                    for i in 0..block_size {
                        let r = ch_bufs[1][i];
                        let l = r + ch_bufs[0][i];
                        out.push(((l + r) as f32 * 0.5) * scale);
                    }
                }
                10 => {
                    // Mid-side: L = ((M << 1) | (S & 1) + S) >> 1, R = L - S; mono average = (L+R)/2 ≈ M
                    for i in 0..block_size {
                        let s = ch_bufs[1][i];
                        let m = (ch_bufs[0][i] << 1) | (s & 1);
                        let l = (m + s) >> 1;
                        let r = (m - s) >> 1;
                        out.push(((l + r) as f32 * 0.5) * scale);
                    }
                }
                _ => {
                    let inv_ch = scale / channels as f32;
                    for i in 0..block_size {
                        let mut sum = 0i64;
                        for buf in ch_bufs.iter().take(channels) {
                            sum += buf[i];
                        }
                        out.push(sum as f32 * inv_ch);
                    }
                }
            }
        }

        if out.is_empty() && si_total_samples > 0 {
            bail!("No FLAC audio frames decoded");
        }
        Ok((out, si_rate))
    }
}

/// Precomputed symmetric Hann-windowed sinc table for `u in [0, 1]` with `half_taps_base = 32`:
/// `K(u) = sinc(32 * u) * (0.5 + 0.5 * cos(pi * u))`.
/// Because `half_taps = 32 / cutoff`, `x * cutoff = (x / half_taps) * 32`, so this single L2-resident
/// table serves every `(from, to)` sample-rate pair with zero per-sample trig calls.
const SINC_BASE_TAPS: f64 = 32.0;
const SINC_TABLE_LEN: usize = 32 * 512; // 16,384 steps (+1 sentinel) = ~64 KiB

fn sinc_table() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = Vec::with_capacity(SINC_TABLE_LEN + 1);
        for i in 0..=SINC_TABLE_LEN {
            let u = i as f64 / SINC_TABLE_LEN as f64;
            let px = std::f64::consts::PI * SINC_BASE_TAPS * u;
            let sinc = if px < 1e-12 { 1.0 } else { px.sin() / px };
            let hann = 0.5 + 0.5 * (std::f64::consts::PI * u).cos();
            t.push((sinc * hann) as f32);
        }
        t
    })
}

/// Change the sample rate with a windowed-sinc low-pass interpolator (Hann window, 32 taps each
/// side) backed by a precomputed polyphase lookup table (linearly interpolated between phases).
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || samples.is_empty() || from == 0 || to == 0 {
        return samples.to_vec();
    }
    let ratio = to as f64 / from as f64;
    let n_out = (samples.len() as f64 * ratio).round() as usize;
    // Below the lower of the two Nyquist frequencies.
    let cutoff = ratio.min(1.0) * 0.97;
    let half_taps = SINC_BASE_TAPS / cutoff;
    let inv_half_taps_scaled = SINC_TABLE_LEN as f64 / half_taps;
    let table = sinc_table();
    let max_idx = SINC_TABLE_LEN - 1;
    let inv_ratio = 1.0 / ratio;
    let last_sample = samples.len() - 1;

    let mut out = Vec::with_capacity(n_out);
    for i in 0..n_out {
        let centre = i as f64 * inv_ratio;
        let first = (centre - half_taps).ceil().max(0.0) as usize;
        let last = ((centre + half_taps).floor() as usize).min(last_sample);
        let (mut acc, mut weight) = (0.0f64, 0.0f64);
        for (j, &s) in samples.iter().enumerate().take(last + 1).skip(first) {
            let pos = (j as f64 - centre).abs() * inv_half_taps_scaled;
            let idx = (pos as usize).min(max_idx);
            let frac = (pos - idx as f64) as f32;
            let w = (table[idx] + frac * (table[idx + 1] - table[idx])) as f64;
            acc += s as f64 * w;
            weight += w;
        }
        out.push(if weight.abs() > 1e-12 { (acc / weight) as f32 } else { 0.0 });
    }
    out
}

#[cfg(target_os = "macos")]
mod mac {
    //! AudioToolbox's extended audio file API: opens any format the system can decode and
    //! converts it directly to the requested target sample rate in f32 (keeping the file's
    //! channels so we mix them down evenly without intermediate downsampling).

    use std::ffi::c_void;
    use std::path::Path;

    use modeldive_core::{bail, Result};

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct StreamDescription {
        sample_rate: f64,
        format_id: u32,
        format_flags: u32,
        bytes_per_packet: u32,
        frames_per_packet: u32,
        bytes_per_frame: u32,
        channels_per_frame: u32,
        bits_per_channel: u32,
        reserved: u32,
    }

    #[repr(C)]
    struct Buffer {
        channels: u32,
        bytes: u32,
        data: *mut c_void,
    }

    #[repr(C)]
    struct BufferList {
        count: u32,
        buffers: [Buffer; 1],
    }

    type ExtAudioFileRef = *mut c_void;
    type CFURLRef = *const c_void;

    #[link(name = "AudioToolbox", kind = "framework")]
    extern "C" {
        fn ExtAudioFileOpenURL(url: CFURLRef, file: *mut ExtAudioFileRef) -> i32;
        fn ExtAudioFileGetProperty(file: ExtAudioFileRef, id: u32, size: *mut u32, data: *mut c_void) -> i32;
        fn ExtAudioFileSetProperty(file: ExtAudioFileRef, id: u32, size: u32, data: *const c_void) -> i32;
        fn ExtAudioFileRead(file: ExtAudioFileRef, frames: *mut u32, list: *mut BufferList) -> i32;
        fn ExtAudioFileDispose(file: ExtAudioFileRef) -> i32;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFURLCreateFromFileSystemRepresentation(allocator: *const c_void, path: *const u8, len: isize, directory: u8) -> CFURLRef;
        fn CFRelease(object: *const c_void);
    }

    const FILE_DATA_FORMAT: u32 = u32::from_be_bytes(*b"ffmt");
    const CLIENT_DATA_FORMAT: u32 = u32::from_be_bytes(*b"cfmt");
    const LINEAR_PCM: u32 = u32::from_be_bytes(*b"lpcm");
    const FLOAT_PACKED: u32 = 1 | 8; // kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked

    pub fn load_rate(path: &Path, target_rate: u32) -> Result<Vec<f32>> {
        use std::os::unix::ffi::OsStrExt;
        let bytes = path.as_os_str().as_bytes();
        unsafe {
            let url = CFURLCreateFromFileSystemRepresentation(std::ptr::null(), bytes.as_ptr(), bytes.len() as isize, 0);
            if url.is_null() {
                bail!("Could not make a file URL for {}", path.display());
            }
            let mut file: ExtAudioFileRef = std::ptr::null_mut();
            let status = ExtAudioFileOpenURL(url, &mut file);
            CFRelease(url);
            if status != 0 || file.is_null() {
                bail!("macOS could not open {} as sound (error {status})", path.display());
            }
            let result = read_all(file, target_rate);
            ExtAudioFileDispose(file);
            result.map_err(|e| modeldive_core::Error::new(format!("{}: {e}", path.display())))
        }
    }

    unsafe fn read_all(file: ExtAudioFileRef, target_rate: u32) -> Result<Vec<f32>> {
        let mut stored = StreamDescription::default();
        let mut size = std::mem::size_of::<StreamDescription>() as u32;
        if ExtAudioFileGetProperty(file, FILE_DATA_FORMAT, &mut size, &mut stored as *mut _ as *mut c_void) != 0 {
            bail!("could not read the sound format");
        }
        let channels = stored.channels_per_frame;
        if !(1..=64).contains(&channels) {
            bail!("unsupported channel count ({channels})");
        }
        let Some(bytes_per_frame) = 4u32.checked_mul(channels) else {
            bail!("audio frame size overflow");
        };
        let client = StreamDescription {
            sample_rate: target_rate as f64,
            format_id: LINEAR_PCM,
            format_flags: FLOAT_PACKED,
            bytes_per_packet: bytes_per_frame,
            frames_per_packet: 1,
            bytes_per_frame,
            channels_per_frame: channels,
            bits_per_channel: 32,
            reserved: 0,
        };
        let status = ExtAudioFileSetProperty(file, CLIENT_DATA_FORMAT, std::mem::size_of::<StreamDescription>() as u32, &client as *const _ as *const c_void);
        if status != 0 {
            bail!("could not convert the sound to {target_rate} Hz (error {status})");
        }
        const MAX_SAMPLES: usize = 200_000_000;
        let chunk = 16_384u32;
        let Some(chunk_samples) = (chunk as usize).checked_mul(channels as usize) else {
            bail!("audio buffer size overflow");
        };
        let Some(chunk_bytes) = chunk.checked_mul(bytes_per_frame) else {
            bail!("audio buffer byte size overflow");
        };
        let mut buffer = vec![0f32; chunk_samples];
        let mut out = Vec::new();
        loop {
            let mut frames = chunk;
            let mut list = BufferList { count: 1, buffers: [Buffer { channels, bytes: chunk_bytes, data: buffer.as_mut_ptr() as *mut c_void }] };
            let status = ExtAudioFileRead(file, &mut frames, &mut list);
            if status != 0 {
                bail!("decoding failed (error {status})");
            }
            if frames == 0 {
                break;
            }
            if frames > chunk {
                bail!("audio decoder returned more frames than requested");
            }
            let Some(read_samples) = (frames as usize).checked_mul(channels as usize) else {
                bail!("decoded audio frame count overflow");
            };
            if out.len().saturating_add(frames as usize) > MAX_SAMPLES {
                bail!("sound file exceeds the {MAX_SAMPLES}-sample limit");
            }
            for f in buffer[..read_samples].chunks_exact(channels as usize) {
                out.push(f.iter().sum::<f32>() / channels as f32);
            }
        }
        Ok(out)
    }
}

#[cfg(windows)]
mod win {
    //! Zero-dependency Windows Media Foundation (`mfplat.dll` + `mfreadwrite.dll`) decoder for
    //! MP3, M4A/AAC, FLAC, WMA, and WAV audio files on Windows.

    use std::ffi::{c_char, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::sync::OnceLock;

    use modeldive_core::{bail, Result};

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        d1: u32,
        d2: u16,
        d3: u16,
        d4: [u8; 8],
    }

    const MF_MT_MAJOR_TYPE: Guid = Guid { d1: 0x48EBA18E, d2: 0xF8C9, d3: 0x4687, d4: [0xBF, 0x11, 0x0A, 0x74, 0xC9, 0xF9, 0x6A, 0x8F] };
    const MF_MEDIA_TYPE_AUDIO: Guid = Guid { d1: 0x73647561, d2: 0x0000, d3: 0x0010, d4: [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71] };
    const MF_MT_SUBTYPE: Guid = Guid { d1: 0xF7E34C9A, d2: 0x42E8, d3: 0x4714, d4: [0xB7, 0x4B, 0xCB, 0x29, 0xD7, 0x2C, 0x35, 0xE5] };
    const MF_AUDIO_FORMAT_FLOAT: Guid = Guid { d1: 0x00000003, d2: 0x0000, d3: 0x0010, d4: [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71] };
    const MF_MT_AUDIO_NUM_CHANNELS: Guid = Guid { d1: 0x37E48BF5, d2: 0x645E, d3: 0x4C5B, d4: [0x89, 0xDE, 0xAD, 0xA9, 0xE2, 0x9B, 0x69, 0x6A] };
    const MF_MT_AUDIO_SAMPLES_PER_SECOND: Guid =
        Guid { d1: 0x5FAEEAE7, d2: 0x0290, d3: 0x4C31, d4: [0x9E, 0x8A, 0xC5, 0x34, 0xF6, 0x8D, 0x9D, 0xBA] };

    const MF_VERSION: u32 = 0x0002_0070;
    const MFSTARTUP_NOSOCKET: u32 = 1;
    const MF_SOURCE_READER_FIRST_AUDIO_STREAM: u32 = 0xFFFF_FFFD;
    const MF_SOURCE_READERF_ENDOFSTREAM: u32 = 0x0000_0002;
    const COINIT_MULTITHREADED: u32 = 0;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
    }

    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(reserved: *mut c_void, coinit: u32) -> i32;
        fn CoUninitialize();
    }

    type MfStartupFn = unsafe extern "system" fn(u32, u32) -> i32;
    type MfShutdownFn = unsafe extern "system" fn() -> i32;
    type MfCreateMediaTypeFn = unsafe extern "system" fn(*mut *mut c_void) -> i32;
    type MfCreateSourceReaderFromUrlFn = unsafe extern "system" fn(*const u16, *mut c_void, *mut *mut c_void) -> i32;

    struct MfApi {
        startup: MfStartupFn,
        shutdown: MfShutdownFn,
        create_media_type: MfCreateMediaTypeFn,
        create_reader: MfCreateSourceReaderFromUrlFn,
    }

    fn mf_api() -> Option<&'static MfApi> {
        static API: OnceLock<Option<MfApi>> = OnceLock::new();
        API.get_or_init(|| unsafe {
            let plat = LoadLibraryA(c"mfplat.dll".as_ptr());
            if plat.is_null() {
                return None;
            }
            let rw = LoadLibraryA(c"mfreadwrite.dll".as_ptr());
            if rw.is_null() {
                FreeLibrary(plat);
                return None;
            }
            let p_start = GetProcAddress(plat, c"MFStartup".as_ptr());
            let p_shut = GetProcAddress(plat, c"MFShutdown".as_ptr());
            let p_mt = GetProcAddress(plat, c"MFCreateMediaType".as_ptr());
            let p_rdr = GetProcAddress(rw, c"MFCreateSourceReaderFromURL".as_ptr());
            if p_start.is_null() || p_shut.is_null() || p_mt.is_null() || p_rdr.is_null() {
                FreeLibrary(rw);
                FreeLibrary(plat);
                return None;
            }
            Some(MfApi {
                startup: std::mem::transmute::<*mut c_void, MfStartupFn>(p_start),
                shutdown: std::mem::transmute::<*mut c_void, MfShutdownFn>(p_shut),
                create_media_type: std::mem::transmute::<*mut c_void, MfCreateMediaTypeFn>(p_mt),
                create_reader: std::mem::transmute::<*mut c_void, MfCreateSourceReaderFromUrlFn>(p_rdr),
            })
        })
        .as_ref()
    }

    #[repr(C)]
    struct ComObj {
        vtbl: *const *const c_void,
    }

    unsafe fn release(ptr: *mut c_void) {
        if !ptr.is_null() {
            let vtbl = (*(ptr as *const ComObj)).vtbl;
            let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vtbl.add(2));
            f(ptr);
        }
    }

    struct ComGuard(bool);
    impl Drop for ComGuard {
        fn drop(&mut self) {
            if self.0 {
                unsafe { CoUninitialize() };
            }
        }
    }

    struct MfGuard(MfShutdownFn);
    impl Drop for MfGuard {
        fn drop(&mut self) {
            unsafe { (self.0)() };
        }
    }

    struct ObjGuard(*mut c_void);
    impl Drop for ObjGuard {
        fn drop(&mut self) {
            unsafe { release(self.0) };
        }
    }

    pub fn load_rate(path: &Path, target_rate: u32) -> Result<Vec<f32>> {
        let Some(api) = mf_api() else {
            bail!("Windows Media Foundation (mfplat.dll / mfreadwrite.dll) is unavailable to decode {}", path.display());
        };
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let (mono, native_rate) = unsafe {
            let hr_init = CoInitializeEx(std::ptr::null_mut(), COINIT_MULTITHREADED);
            let _com = ComGuard(hr_init == 0 || hr_init == 1);
            if hr_init < 0 && hr_init != -2147417850_i32 {
                bail!("Windows COM initialization failed (0x{:08X})", hr_init as u32);
            }
            let hr_mf = (api.startup)(MF_VERSION, MFSTARTUP_NOSOCKET);
            if hr_mf < 0 {
                bail!("Windows Media Foundation startup failed (0x{:08X})", hr_mf as u32);
            }
            let _mf = MfGuard(api.shutdown);

            let mut reader: *mut c_void = std::ptr::null_mut();
            let hr = (api.create_reader)(wide.as_ptr(), std::ptr::null_mut(), &mut reader);
            if hr < 0 || reader.is_null() {
                bail!("Windows Media Foundation could not open {} (0x{:08X})", path.display(), hr as u32);
            }
            let _rg = ObjGuard(reader);

            let mut req_type: *mut c_void = std::ptr::null_mut();
            let hr = (api.create_media_type)(&mut req_type);
            if hr < 0 || req_type.is_null() {
                bail!("Windows Media Foundation could not create media type (0x{:08X})", hr as u32);
            }
            let _rtg = ObjGuard(req_type);

            // IMFAttributes::SetGUID (vtable slot 24)
            let mt_vtbl = (*(req_type as *const ComObj)).vtbl;
            let set_guid: unsafe extern "system" fn(*mut c_void, *const Guid, *const Guid) -> i32 = std::mem::transmute(*mt_vtbl.add(24));
            if set_guid(req_type, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO) < 0
                || set_guid(req_type, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_FLOAT) < 0
            {
                bail!("Windows Media Foundation failed to configure float PCM output");
            }

            // IMFSourceReader::SetCurrentMediaType (vtable slot 7)
            let r_vtbl = (*(reader as *const ComObj)).vtbl;
            let set_mt: unsafe extern "system" fn(*mut c_void, u32, *mut u32, *mut c_void) -> i32 = std::mem::transmute(*r_vtbl.add(7));
            let hr = set_mt(reader, MF_SOURCE_READER_FIRST_AUDIO_STREAM, std::ptr::null_mut(), req_type);
            if hr < 0 {
                bail!("Windows Media Foundation could not decode {} to float PCM (0x{:08X})", path.display(), hr as u32);
            }

            // IMFSourceReader::GetCurrentMediaType (vtable slot 6)
            let mut cur_type: *mut c_void = std::ptr::null_mut();
            let get_mt: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 = std::mem::transmute(*r_vtbl.add(6));
            let hr = get_mt(reader, MF_SOURCE_READER_FIRST_AUDIO_STREAM, &mut cur_type);
            if hr < 0 || cur_type.is_null() {
                bail!("Windows Media Foundation could not query audio format (0x{:08X})", hr as u32);
            }
            let _ctg = ObjGuard(cur_type);

            // IMFAttributes::GetUINT32 (vtable slot 7)
            let ct_vtbl = (*(cur_type as *const ComObj)).vtbl;
            let get_u32: unsafe extern "system" fn(*mut c_void, *const Guid, *mut u32) -> i32 = std::mem::transmute(*ct_vtbl.add(7));
            let (mut channels, mut native_rate) = (0u32, 0u32);
            if get_u32(cur_type, &MF_MT_AUDIO_NUM_CHANNELS, &mut channels) < 0
                || get_u32(cur_type, &MF_MT_AUDIO_SAMPLES_PER_SECOND, &mut native_rate) < 0
            {
                bail!("Windows Media Foundation missing audio channel/rate metadata");
            }
            if !(1..=64).contains(&channels) || native_rate == 0 || native_rate > 768_000 {
                bail!("Windows Media Foundation unsupported audio format ({channels} ch @ {native_rate} Hz)");
            }

            // IMFSourceReader::ReadSample (vtable slot 9)
            let read_sample: unsafe extern "system" fn(*mut c_void, u32, u32, *mut u32, *mut u32, *mut i64, *mut *mut c_void) -> i32 =
                std::mem::transmute(*r_vtbl.add(9));
            const MAX_SAMPLES: usize = 200_000_000;
            let ch = channels as usize;
            let mut out = Vec::new();
            loop {
                let (mut actual_stream, mut flags, mut ts) = (0u32, 0u32, 0i64);
                let mut sample: *mut c_void = std::ptr::null_mut();
                let hr = read_sample(reader, MF_SOURCE_READER_FIRST_AUDIO_STREAM, 0, &mut actual_stream, &mut flags, &mut ts, &mut sample);
                if hr < 0 {
                    bail!("Windows Media Foundation decoding failed (0x{:08X})", hr as u32);
                }
                if !sample.is_null() {
                    let _sg = ObjGuard(sample);
                    // IMFSample::ConvertToContiguousBuffer (vtable slot 41)
                    let s_vtbl = (*(sample as *const ComObj)).vtbl;
                    let to_buf: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 = std::mem::transmute(*s_vtbl.add(41));
                    let mut buf: *mut c_void = std::ptr::null_mut();
                    if to_buf(sample, &mut buf) >= 0 && !buf.is_null() {
                        let _bg = ObjGuard(buf);
                        let b_vtbl = (*(buf as *const ComObj)).vtbl;
                        let lock: unsafe extern "system" fn(*mut c_void, *mut *const u8, *mut u32, *mut u32) -> i32 = std::mem::transmute(*b_vtbl.add(3));
                        let unlock: unsafe extern "system" fn(*mut c_void) -> i32 = std::mem::transmute(*b_vtbl.add(4));
                        let (mut ptr, mut max_len, mut cur_len) = (std::ptr::null(), 0u32, 0u32);
                        if lock(buf, &mut ptr, &mut max_len, &mut cur_len) >= 0 && !ptr.is_null() {
                            let bytes = std::slice::from_raw_parts(ptr, cur_len as usize);
                            let frame_bytes = ch * 4;
                            let frames = bytes.len() / frame_bytes;
                            if out.len().saturating_add(frames) > MAX_SAMPLES {
                                let _ = unlock(buf);
                                bail!("sound file exceeds the {MAX_SAMPLES}-sample limit");
                            }
                            for frame in bytes.chunks_exact(frame_bytes) {
                                let mut sum = 0.0f32;
                                for c in frame.chunks_exact(4) {
                                    sum += f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                                }
                                out.push(sum / channels as f32);
                            }
                            let _ = unlock(buf);
                        }
                    }
                }
                if (flags & MF_SOURCE_READERF_ENDOFSTREAM) != 0 {
                    break;
                }
            }
            (out, native_rate)
        };
        Ok(super::resample(&mono, native_rate, target_rate))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_stereo_16_bit_wav() {
        // Two frames of stereo 16-bit PCM at 8 kHz.
        let samples: [i16; 4] = [16384, -16384, 32767, 32767];
        let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut wav = b"RIFF".to_vec();
        wav.extend(((36 + data.len()) as u32).to_le_bytes());
        wav.extend(b"WAVEfmt ");
        wav.extend(16u32.to_le_bytes());
        wav.extend(1u16.to_le_bytes()); // PCM
        wav.extend(2u16.to_le_bytes()); // channels
        wav.extend(8000u32.to_le_bytes());
        wav.extend((8000u32 * 4).to_le_bytes());
        wav.extend(4u16.to_le_bytes());
        wav.extend(16u16.to_le_bytes());
        wav.extend(b"data");
        wav.extend((data.len() as u32).to_le_bytes());
        wav.extend(&data);
        let (mono, rate) = read_wav(&wav).unwrap();
        assert_eq!(rate, 8000);
        assert_eq!(mono.len(), 2);
        assert!(mono[0].abs() < 1e-6 && (mono[1] - 32767.0 / 32768.0).abs() < 1e-6);
    }

    #[test]
    fn resampling_keeps_a_tone() {
        // A 440 Hz tone at 48 kHz, to 16 kHz: same tone, a third of the samples.
        let tone: Vec<f32> = (0..4800).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48000.0).sin()).collect();
        let out = resample(&tone, 48000, 16000);
        assert_eq!(out.len(), 1600);
        for (i, v) in out.iter().enumerate().skip(100).take(1400) {
            let expected = (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin();
            assert!((v - expected).abs() < 0.02, "sample {i}: {v} vs {expected}");
        }
    }

    #[test]
    fn reads_native_flac_verbatim_and_constant() {
        // Minimal valid mono 16-bit 16kHz FLAC file with 1 VERBATIM frame of 4 samples.
        let mut flac = b"fLaC".to_vec();
        // STREAMINFO metadata block (last=1, type=0, len=34)
        flac.extend_from_slice(&[0x80, 0x00, 0x00, 34]);
        let mut si = [0u8; 34];
        si[0..2].copy_from_slice(&4u16.to_be_bytes()); // min block
        si[2..4].copy_from_slice(&4u16.to_be_bytes()); // max block
        // sample_rate=16000 (20b), channels-1=0 (3b), bps-1=15 (5b), total_samples=4 (36b)
        let packed: u64 = (16_000u64 << 44) | (15u64 << 36) | 4u64;
        si[10..18].copy_from_slice(&packed.to_be_bytes());
        flac.extend_from_slice(&si);
        // Frame header: sync=0x3FFE (14b), res=0, strat=0 => 0xFF 0xF8
        // bs_code=6 (8-bit explicit bs-1), sr_code=5 (16kHz) => 0x65
        // ch=0 (mono), ss=4 (16-bit), res=0 => 0x08
        // frame_num=0 => 0x00
        // explicit bs-1=3 => 0x03
        // crc8 placeholder => 0x00
        flac.extend_from_slice(&[0xFF, 0xF8, 0x65, 0x08, 0x00, 0x03, 0x00]);
        // Subframe header: 0 (pad) + 000001 (VERBATIM) + 0 (no wasted) = 0x02
        flac.push(0x02);
        // 4 x 16-bit big-endian samples: 0, 16384, -16384, 32767
        for s in [0i16, 16384, -16384, 32767] {
            flac.extend_from_slice(&s.to_be_bytes());
        }
        // CRC-16 footer placeholder
        flac.extend_from_slice(&[0x00, 0x00]);
        let (mono, rate) = read_flac(&flac).expect("read_flac");
        assert_eq!(rate, 16_000);
        assert_eq!(mono.len(), 4);
        assert!(mono[0].abs() < 1e-6);
        assert!((mono[1] - 0.5).abs() < 1e-6);
        assert!((mono[2] + 0.5).abs() < 1e-6);
        assert!((mono[3] - 32767.0 / 32768.0).abs() < 1e-6);
        assert!(read_flac(b"not a flac").is_err());
    }
}
