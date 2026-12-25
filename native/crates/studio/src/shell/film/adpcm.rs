//! The recorded narration's sound format: IMA ADPCM (4 bits a sample) in a WAV file, mono.
//! A quarter of the size of plain samples, and quick to undo. Plain 16-bit WAV files are read
//! here too, as the system voices and voice clips come as those.

use std::io::{Error, ErrorKind, Result};

const STEPS: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
];
const INDEX: [i32; 16] = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8];

/// Bytes in one block, and the samples it holds (one in the header, two in every other byte).
const BLOCK: usize = 512;
const PER_BLOCK: usize = (BLOCK - 4) * 2 + 1;

/// One channel of sound, -1 to 1.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Clip {
    pub rate: u32,
    pub samples: Vec<f32>,
}

impl Clip {
    pub fn seconds(&self) -> f32 {
        self.samples.len() as f32 / self.rate.max(1) as f32
    }
}

#[derive(Clone, Copy)]
struct State {
    value: i32,
    index: i32,
}

impl State {
    fn decode(&mut self, code: u8) -> i16 {
        let step = STEPS[self.index as usize];
        let mut diff = step >> 3;
        if code & 4 != 0 {
            diff += step;
        }
        if code & 2 != 0 {
            diff += step >> 1;
        }
        if code & 1 != 0 {
            diff += step >> 2;
        }
        self.value = (if code & 8 != 0 { self.value - diff } else { self.value + diff }).clamp(-32768, 32767);
        self.index = (self.index + INDEX[code as usize & 15]).clamp(0, 88);
        self.value as i16
    }

    fn encode(&mut self, sample: i16) -> u8 {
        let mut step = STEPS[self.index as usize];
        let mut diff = sample as i32 - self.value;
        let mut code = 0u8;
        if diff < 0 {
            code = 8;
            diff = -diff;
        }
        for bit in [4u8, 2, 1] {
            if diff >= step {
                code |= bit;
                diff -= step;
            }
            step >>= 1;
        }
        // Follow the decoder exactly, so errors never add up.
        self.decode(code);
        code
    }
}

fn chunk(out: &mut Vec<u8>, id: &[u8; 4], body: &[u8]) {
    out.extend_from_slice(id);
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
    if body.len() % 2 == 1 {
        out.push(0);
    }
}

fn riff(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let mut body = b"WAVE".to_vec();
    for (id, b) in chunks {
        chunk(&mut body, id, b);
    }
    let mut out = Vec::with_capacity(body.len() + 8);
    chunk(&mut out, b"RIFF", &body);
    out
}

fn format(tag: u16, channels: u16, rate: u32, per_second: u32, align: u16, bits: u16) -> Vec<u8> {
    let mut f = Vec::new();
    f.extend_from_slice(&tag.to_le_bytes());
    f.extend_from_slice(&channels.to_le_bytes());
    f.extend_from_slice(&rate.to_le_bytes());
    f.extend_from_slice(&per_second.to_le_bytes());
    f.extend_from_slice(&align.to_le_bytes());
    f.extend_from_slice(&bits.to_le_bytes());
    f
}

fn to_i16(v: f32) -> i16 {
    (v.clamp(-1.0, 1.0) * 32767.0).round() as i16
}

/// Pack a clip as an IMA ADPCM WAV file.
pub fn encode(clip: &Clip) -> Vec<u8> {
    let samples: Vec<i16> = clip.samples.iter().map(|&v| to_i16(v)).collect();
    let mut data = Vec::with_capacity(samples.len() / 2 + BLOCK);
    let mut index = 0;
    for block in samples.chunks(PER_BLOCK) {
        let mut st = State { value: block[0] as i32, index };
        data.extend_from_slice(&block[0].to_le_bytes());
        data.extend_from_slice(&[index as u8, 0]);
        for i in 0..BLOCK - 4 {
            // Past the end of the sound the last block is filled with its last value.
            let at = |k: usize| block.get(k).copied().unwrap_or(block[block.len() - 1]);
            let lo = st.encode(at(1 + i * 2));
            let hi = st.encode(at(2 + i * 2));
            data.push(lo | hi << 4);
        }
        index = st.index;
    }
    let mut f = format(0x11, 1, clip.rate, (clip.rate as usize * BLOCK / PER_BLOCK) as u32, BLOCK as u16, 4);
    f.extend_from_slice(&2u16.to_le_bytes());
    f.extend_from_slice(&(PER_BLOCK as u16).to_le_bytes());
    riff(&[(b"fmt ", &f), (b"fact", &(samples.len() as u32).to_le_bytes()), (b"data", &data)])
}

/// A plain 16-bit WAV file of interleaved samples.
pub fn wav(samples: &[i16], channels: u16, rate: u32) -> Vec<u8> {
    let f = format(1, channels, rate, rate * channels as u32 * 2, channels * 2, 16);
    let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    riff(&[(b"fmt ", &f), (b"data", &data)])
}

/// Read a WAV file: IMA ADPCM (mono) or plain 16-bit (any channels, mixed to one).
pub fn read(bytes: &[u8]) -> Result<Clip> {
    let bad = |m: &str| Error::new(ErrorKind::InvalidData, m.to_string());
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(bad("not a WAV file"));
    }
    let (mut fmt, mut data, mut count): (&[u8], &[u8], Option<usize>) = (&[], &[], None);
    let mut at = 12;
    while let Some(head) = bytes.get(at..at + 8) {
        let len = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
        // Writers that stream leave the length open: take what is there.
        let body = &bytes[at + 8..at.saturating_add(8).saturating_add(len).min(bytes.len())];
        match &head[..4] {
            b"fmt " => fmt = body,
            b"data" => data = body,
            b"fact" if body.len() >= 4 => count = Some(u32::from_le_bytes([body[0], body[1], body[2], body[3]]) as usize),
            _ => {}
        }
        at = at.saturating_add(8).saturating_add(len).saturating_add(len % 2);
    }
    if fmt.len() < 16 {
        return Err(bad("the WAV file has no format"));
    }
    let u16_at = |i: usize| u16::from_le_bytes([fmt[i], fmt[i + 1]]);
    let rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
    let (mut tag, channels, align, bits) = (u16_at(0), u16_at(2) as usize, u16_at(12) as usize, u16_at(14));
    if tag == 0xFFFE && fmt.len() >= 26 {
        tag = u16_at(24);
    }
    if !(4000..=384_000).contains(&rate) || channels == 0 {
        return Err(bad("the WAV file's format makes no sense"));
    }
    let samples = match (tag, bits) {
        (1, 16) => data
            .chunks_exact(channels * 2)
            .map(|f| f.chunks_exact(2).map(|s| i16::from_le_bytes([s[0], s[1]]) as f32).sum::<f32>() / (channels as f32 * 32768.0))
            .collect(),
        (0x11, 4) if channels == 1 && align > 4 => {
            let mut out = Vec::with_capacity(data.len() * 2);
            for b in data.chunks(align).filter(|b| b.len() >= 4) {
                let mut st = State { value: i16::from_le_bytes([b[0], b[1]]) as i32, index: (b[2] as i32).min(88) };
                out.push(st.value as f32 / 32768.0);
                for &x in &b[4..] {
                    out.push(st.decode(x & 15) as f32 / 32768.0);
                    out.push(st.decode(x >> 4) as f32 / 32768.0);
                }
            }
            out.truncate(count.unwrap_or(out.len()));
            out
        }
        _ => return Err(bad("only 16-bit and mono IMA ADPCM WAV files are read")),
    };
    Ok(Clip { rate, samples })
}

/// The clip at another rate (straight-line steps between samples, smoothed first when going down).
pub fn resample(clip: &Clip, rate: u32) -> Clip {
    if clip.rate == rate || clip.samples.is_empty() {
        return Clip { rate, samples: clip.samples.clone() };
    }
    let step = clip.rate as f64 / rate as f64;
    let n = (clip.samples.len() as f64 / step) as usize;
    let src = &clip.samples;
    let reach = step.max(1.0);
    let samples = (0..n)
        .map(|i| {
            let c = i as f64 * step;
            // A triangle as wide as the coarser of the two spacings.
            let (lo, hi) = (((c - reach).ceil().max(0.0)) as usize, ((c + reach).floor() as usize).min(src.len() - 1));
            let (mut sum, mut weight) = (0.0f64, 0.0f64);
            for (k, v) in src.iter().enumerate().take(hi + 1).skip(lo) {
                let w = 1.0 - (k as f64 - c).abs() / reach;
                if w > 0.0 {
                    sum += *v as f64 * w;
                    weight += w;
                }
            }
            if weight > 0.0 { (sum / weight) as f32 } else { 0.0 }
        })
        .collect();
    Clip { rate, samples }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn voice_like() -> Clip {
        let rate = 24_000;
        let samples = (0..rate * 2)
            .map(|i| {
                let t = i as f32 / rate as f32;
                (t * 180.0 * std::f32::consts::TAU).sin() * 0.4 * (t * 9.0).sin().abs() + (t * 1200.0 * std::f32::consts::TAU).sin() * 0.08
            })
            .collect();
        Clip { rate, samples }
    }

    #[test]
    fn adpcm_keeps_the_sound_at_a_quarter_of_the_size() {
        let a = voice_like();
        let packed = encode(&a);
        assert!(packed.len() < a.samples.len() * 2 * 27 / 100, "{}", packed.len());
        let b = read(&packed).unwrap();
        assert_eq!((b.rate, b.samples.len()), (a.rate, a.samples.len()));
        let signal: f32 = a.samples.iter().map(|v| v * v).sum();
        let noise: f32 = a.samples.iter().zip(&b.samples).map(|(x, y)| (x - y) * (x - y)).sum();
        let db = 10.0 * (signal / noise).log10();
        assert!(db > 25.0, "{db} dB");
    }

    #[test]
    fn plain_wav_round_trips_and_mixes_to_one_channel() {
        let c = read(&wav(&[1000, 3000, -2000, -4000], 2, 44_100)).unwrap();
        assert_eq!(c.samples, vec![2000.0 / 32768.0, -3000.0 / 32768.0]);
    }

    #[test]
    fn broken_files_are_refused_not_fatal() {
        let good = encode(&voice_like());
        for cut in [0, 5, 12, 20, 40, 60, 61, 700] {
            let _ = read(&good[..cut]);
        }
        let mut odd = good;
        for i in 0..60 {
            odd[i] ^= 0xA5;
            let _ = read(&odd);
        }
        assert!(read(b"hello").is_err());
    }

    #[test]
    fn resampling_keeps_length_and_level() {
        let a = voice_like();
        let b = resample(&a, 44_100);
        assert!((a.seconds() - b.seconds()).abs() < 0.001);
        let rms = |c: &Clip| (c.samples.iter().map(|v| v * v).sum::<f32>() / c.samples.len() as f32).sqrt();
        assert!((rms(&a) / rms(&b) - 1.0).abs() < 0.05);
    }
}
