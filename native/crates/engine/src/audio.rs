//! Reading sound files as the 16 kHz mono samples speech models listen to.
//!
//! WAV files are read by our own code everywhere. On macOS every other format the system knows
//! (AIFF, MP3, M4A/AAC, FLAC, CAF...) is decoded and resampled by AudioToolbox's `ExtAudioFile`,
//! called directly through its C interface.

use std::path::Path;

use modeldive_core::{bail, Error, Result};

/// The sample rate Whisper (and most speech models) expect.
pub const SAMPLE_RATE: u32 = 16_000;

/// Decode a sound file to mono samples at `rate` (WAV files are resampled once from their own
/// rate; other formats go through 16 kHz).
pub fn load_rate(path: &Path, rate: u32) -> Result<Vec<f32>> {
    if let Ok(bytes) = std::fs::read(path) {
        if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
            let (samples, from) = read_wav(&bytes)?;
            return Ok(resample(&samples, from, rate));
        }
    }
    Ok(resample(&load(path)?, SAMPLE_RATE, rate))
}

/// Decode any sound file to mono f32 samples at 16 kHz, in -1..1.
pub fn load(path: &Path) -> Result<Vec<f32>> {
    let bytes_head = {
        use std::io::Read;
        let mut head = [0u8; 12];
        let mut f = std::fs::File::open(path).map_err(|e| Error::new(format!("Could not open {}: {e}", path.display())))?;
        let n = f.read(&mut head).unwrap_or(0);
        head[..n].to_vec()
    };
    if bytes_head.len() >= 12 && &bytes_head[..4] == b"RIFF" && &bytes_head[8..12] == b"WAVE" {
        let bytes = std::fs::read(path)?;
        let (samples, rate) = read_wav(&bytes)?;
        return Ok(resample(&samples, rate, SAMPLE_RATE));
    }
    #[cfg(target_os = "macos")]
    {
        mac::load(path)
    }
    #[cfg(not(target_os = "macos"))]
    {
        bail!("{} is not a WAV file; other sound formats are read through macOS", path.display())
    }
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

/// Change the sample rate with a windowed-sinc low-pass interpolator (Hann window, 32 taps each
/// side), good enough that speech models cannot tell it from a studio resampler.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || samples.is_empty() || from == 0 || to == 0 {
        return samples.to_vec();
    }
    let ratio = to as f64 / from as f64;
    let n_out = (samples.len() as f64 * ratio).round() as usize;
    // Below the lower of the two Nyquist frequencies.
    let cutoff = ratio.min(1.0) * 0.97;
    let half_taps = 32.0 / cutoff;
    let mut out = Vec::with_capacity(n_out);
    for i in 0..n_out {
        let centre = i as f64 / ratio;
        let first = (centre - half_taps).ceil().max(0.0) as usize;
        let last = ((centre + half_taps).floor() as usize).min(samples.len() - 1);
        let (mut acc, mut weight) = (0.0f64, 0.0f64);
        for (j, &s) in samples.iter().enumerate().take(last + 1).skip(first) {
            let x = j as f64 - centre;
            let sinc = if x.abs() < 1e-9 { 1.0 } else { (std::f64::consts::PI * x * cutoff).sin() / (std::f64::consts::PI * x * cutoff) };
            let window = 0.5 + 0.5 * (std::f64::consts::PI * x / half_taps).cos();
            let w = sinc * window;
            acc += s as f64 * w;
            weight += w;
        }
        out.push(if weight.abs() > 1e-12 { (acc / weight) as f32 } else { 0.0 });
    }
    out
}

#[cfg(target_os = "macos")]
mod mac {
    //! AudioToolbox's extended audio file API: it opens any format the system can decode and
    //! converts it to the format asked for (here 16 kHz float, keeping the file's channels so we
    //! can mix them down evenly).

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

    pub fn load(path: &Path) -> Result<Vec<f32>> {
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
            let result = read_all(file);
            ExtAudioFileDispose(file);
            result.map_err(|e| modeldive_core::Error::new(format!("{}: {e}", path.display())))
        }
    }

    unsafe fn read_all(file: ExtAudioFileRef) -> Result<Vec<f32>> {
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
            sample_rate: super::SAMPLE_RATE as f64,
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
            bail!("could not convert the sound to 16 kHz (error {status})");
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
}
