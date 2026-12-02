//! Sound preprocessing as SciPy / librosa do it: polyphase resampling (`scipy.signal.
//! resample_poly`, Kaiser β = 5 FIR, sample-exact), mono / stereo, peak and RMS normalisation,
//! silence trimming (`librosa.effects.trim`), STFT, Slaney mel filter banks, mel spectrograms,
//! `power_to_db` and MFCC (librosa defaults), and quality checks (clipping, an SNR estimate,
//! silence ratio, DC offset).

use super::media::Sound;
use crate::{bail, obj, Json, Result};

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Modified Bessel function I0 (power series).
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, q) = (1.0, 1.0, x * x / 4.0);
    for k in 1..500 {
        term *= q / (k * k) as f64;
        sum += term;
        if term < 1e-17 * sum {
            break;
        }
    }
    sum
}

/// `scipy.signal.firwin(numtaps, cutoff, window=('kaiser', beta))`, low-pass, scaled to 1 at DC.
pub fn firwin_kaiser(numtaps: usize, cutoff: f64, beta: f64) -> Vec<f64> {
    let alpha = 0.5 * (numtaps as f64 - 1.0);
    let sinc = |x: f64| if x == 0.0 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
    let i0b = bessel_i0(beta);
    let mut h: Vec<f64> = (0..numtaps)
        .map(|n| {
            let m = n as f64 - alpha;
            let r = if numtaps > 1 { 2.0 * n as f64 / (numtaps as f64 - 1.0) - 1.0 } else { 0.0 };
            cutoff * sinc(cutoff * m) * bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0b
        })
        .collect();
    let s: f64 = h.iter().sum();
    h.iter_mut().for_each(|v| *v /= s);
    h
}

/// `scipy.signal.resample_poly(x, up, down)` with its default window.
pub fn resample_poly(x: &[f32], up: u64, down: u64) -> Vec<f32> {
    let g = gcd(up, down).max(1);
    let (up, down) = (up / g, down / g);
    if up == down {
        return x.to_vec();
    }
    let n_in = x.len() as u64;
    let n_out = (n_in * up).div_ceil(down) as usize;
    let max_rate = up.max(down);
    let half_len = 10 * max_rate;
    let mut h = firwin_kaiser((2 * half_len + 1) as usize, 1.0 / max_rate as f64, 5.0);
    h.iter_mut().for_each(|v| *v *= up as f64);
    let n_pre_pad = down - half_len % down;
    let n_pre_remove = ((half_len + n_pre_pad) / down) as usize;
    let mut hp = vec![0f64; n_pre_pad as usize];
    hp.extend(h);
    let (up, down) = (up as usize, down as usize);
    (n_pre_remove..n_pre_remove + n_out)
        .map(|i| {
            let t = i * down; // index into the upsampled stream
            // x[j] contributes h[t − j·up] for 0 ≤ t − j·up < len(h).
            let jmax = (t / up).min(x.len().saturating_sub(1));
            let jmin = (t + 1).saturating_sub(hp.len()).div_ceil(up);
            let mut acc = 0f64;
            for j in jmin..=jmax {
                if j < x.len() {
                    let k = t - j * up;
                    if k < hp.len() {
                        acc += x[j] as f64 * hp[k];
                    }
                }
            }
            acc as f32
        })
        .collect()
}

/// Resample to `rate` (polyphase, exact rational ratio).
pub fn resample(s: &Sound, rate: u32) -> Sound {
    if s.rate == rate {
        return s.clone();
    }
    Sound { rate, channels: s.channels.iter().map(|c| resample_poly(c, rate as u64, s.rate as u64)).collect() }
}

pub fn to_mono(s: &Sound) -> Sound {
    let n = s.len();
    let k = s.channels.len().max(1) as f32;
    Sound { rate: s.rate, channels: vec![(0..n).map(|i| s.channels.iter().map(|c| c[i]).sum::<f32>() / k).collect()] }
}

pub fn to_stereo(s: &Sound) -> Sound {
    match s.channels.len() {
        2 => s.clone(),
        1 => Sound { rate: s.rate, channels: vec![s.channels[0].clone(), s.channels[0].clone()] },
        _ => {
            let m = to_mono(s);
            Sound { rate: s.rate, channels: vec![m.channels[0].clone(), m.channels[0].clone()] }
        }
    }
}

/// Scale so the peak is `peak_db` dBFS, or (`rms`) so the RMS is `rms_db` dBFS.
pub fn normalise(s: &Sound, mode: &str, db: f64) -> Sound {
    let target = 10f64.powf(db / 20.0);
    let all = s.channels.iter().flatten();
    let level = if mode == "rms" {
        let (sum, n) = all.fold((0f64, 0usize), |(a, n), &v| (a + (v as f64).powi(2), n + 1));
        (sum / n.max(1) as f64).sqrt()
    } else {
        all.fold(0f64, |a, &v| a.max((v as f64).abs()))
    };
    if level <= 0.0 {
        return s.clone();
    }
    let g = (target / level) as f32;
    Sound { rate: s.rate, channels: s.channels.iter().map(|c| c.iter().map(|v| v * g).collect()).collect() }
}

/// Frame RMS as `librosa.feature.rms` (centred, zero padding).
pub fn frame_rms(y: &[f32], frame: usize, hop: usize) -> Vec<f64> {
    let pad = frame / 2;
    let n = y.len() + 2 * pad;
    if n < frame {
        return Vec::new();
    }
    let frames = 1 + (n - frame) / hop;
    let at = |i: usize| -> f64 {
        if i < pad || i - pad >= y.len() { 0.0 } else { y[i - pad] as f64 }
    };
    (0..frames).map(|f| ((0..frame).map(|k| at(f * hop + k).powi(2)).sum::<f64>() / frame as f64).sqrt()).collect()
}

/// `librosa.effects.trim(y, top_db, frame_length=2048, hop_length=512)` → (start, end) samples.
pub fn trim_bounds(y: &[f32], top_db: f64, frame: usize, hop: usize) -> (usize, usize) {
    let rms = frame_rms(y, frame, hop);
    let max = rms.iter().copied().fold(0f64, f64::max);
    let db = |v: f64| 10.0 * (v * v).max(1e-10).log10() - 10.0 * (max * max).max(1e-10).log10();
    let loud: Vec<usize> = rms.iter().enumerate().filter(|(_, &v)| db(v) > -top_db).map(|(i, _)| i).collect();
    match (loud.first(), loud.last()) {
        (Some(&a), Some(&b)) => (a * hop, ((b + 1) * hop).min(y.len())),
        _ => (0, 0),
    }
}

pub fn trim(s: &Sound, top_db: f64) -> Sound {
    let m = to_mono(s);
    let (a, b) = trim_bounds(&m.channels[0], top_db, 2048, 512);
    Sound { rate: s.rate, channels: s.channels.iter().map(|c| c[a..b].to_vec()).collect() }
}

// ---------------------------------------------------------------- spectra

/// In-place complex FFT (radix 2; other sizes by a plain DFT).
pub fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    if n <= 1 {
        return;
    }
    if !n.is_power_of_two() {
        let (r0, i0) = (re.to_vec(), im.to_vec());
        for k in 0..n {
            let (mut a, mut b) = (0.0, 0.0);
            for t in 0..n {
                let ang = -2.0 * std::f64::consts::PI * ((k * t) % n) as f64 / n as f64;
                a += r0[t] * ang.cos() - i0[t] * ang.sin();
                b += r0[t] * ang.sin() + i0[t] * ang.cos();
            }
            re[k] = a;
            im[k] = b;
        }
        return;
    }
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = ((ang * k as f64).cos(), (ang * k as f64).sin());
                let (a, b) = (start + k, start + k + len / 2);
                let (xr, xi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
        len <<= 1;
    }
}

/// Power spectrogram |STFT|² as `librosa.stft(center=True, pad_mode="constant", window="hann")`:
/// frames × (n_fft/2 + 1).
pub fn power_stft(y: &[f32], n_fft: usize, hop: usize) -> Vec<Vec<f64>> {
    let pad = n_fft / 2;
    let n = y.len() + 2 * pad;
    if n < n_fft || hop == 0 {
        return Vec::new();
    }
    let frames = 1 + (n - n_fft) / hop;
    let win: Vec<f64> = (0..n_fft).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n_fft as f64).cos()).collect();
    let at = |i: usize| -> f64 {
        if i < pad || i - pad >= y.len() { 0.0 } else { y[i - pad] as f64 }
    };
    (0..frames)
        .map(|f| {
            let mut re: Vec<f64> = (0..n_fft).map(|k| at(f * hop + k) * win[k]).collect();
            let mut im = vec![0f64; n_fft];
            fft(&mut re, &mut im);
            (0..=n_fft / 2).map(|k| re[k] * re[k] + im[k] * im[k]).collect()
        })
        .collect()
}

pub fn hz_to_mel(f: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    if f >= 1000.0 { 15.0 + (f / 1000.0).ln() / (6.4f64.ln() / 27.0) } else { f / f_sp }
}

pub fn mel_to_hz(m: f64) -> f64 {
    if m >= 15.0 { 1000.0 * ((6.4f64.ln() / 27.0) * (m - 15.0)).exp() } else { m * 200.0 / 3.0 }
}

/// `librosa.filters.mel(sr, n_fft, n_mels, fmin, fmax)` (Slaney scale and norm): n_mels × bins.
pub fn mel_filters(sr: f64, n_fft: usize, n_mels: usize, fmin: f64, fmax: f64) -> Vec<Vec<f64>> {
    let bins = n_fft / 2 + 1;
    let fft_f: Vec<f64> = (0..bins).map(|i| i as f64 * sr / n_fft as f64).collect();
    let (lo, hi) = (hz_to_mel(fmin), hz_to_mel(fmax));
    let mel_f: Vec<f64> = (0..n_mels + 2).map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (n_mels + 1) as f64)).collect();
    (0..n_mels)
        .map(|i| {
            let (d0, d1) = (mel_f[i + 1] - mel_f[i], mel_f[i + 2] - mel_f[i + 1]);
            let enorm = 2.0 / (mel_f[i + 2] - mel_f[i]);
            fft_f
                .iter()
                .map(|&f| {
                    let lower = -(mel_f[i] - f) / d0;
                    let upper = (mel_f[i + 2] - f) / d1;
                    0f64.max(lower.min(upper)) * enorm
                })
                .collect()
        })
        .collect()
}

/// Mel power spectrogram (`librosa.feature.melspectrogram` defaults: power 2): frames × n_mels.
pub fn melspectrogram(y: &[f32], sr: u32, n_fft: usize, hop: usize, n_mels: usize) -> Vec<Vec<f64>> {
    let p = power_stft(y, n_fft, hop);
    let fb = mel_filters(sr as f64, n_fft, n_mels, 0.0, sr as f64 / 2.0);
    p.iter().map(|fr| fb.iter().map(|w| w.iter().zip(fr).map(|(a, b)| a * b).sum()).collect()).collect()
}

/// `librosa.power_to_db(S, ref=1.0, amin=1e-10, top_db=80)`.
pub fn power_to_db(s: &mut [Vec<f64>], top_db: Option<f64>) {
    let mut max = f64::NEG_INFINITY;
    for v in s.iter_mut().flatten() {
        *v = 10.0 * v.max(1e-10).log10();
        max = max.max(*v);
    }
    if let Some(t) = top_db {
        for v in s.iter_mut().flatten() {
            *v = v.max(max - t);
        }
    }
}

/// `librosa.feature.mfcc(y, sr, n_mfcc)`: DCT-II (orthonormal) of the dB mel spectrogram;
/// frames × n_mfcc.
pub fn mfcc(y: &[f32], sr: u32, n_mfcc: usize, n_mels: usize) -> Vec<Vec<f64>> {
    let mut s = melspectrogram(y, sr, 2048, 512, n_mels);
    power_to_db(&mut s, Some(80.0));
    let n = n_mels as f64;
    s.iter()
        .map(|fr| {
            (0..n_mfcc)
                .map(|k| {
                    let sum: f64 = fr.iter().enumerate().map(|(i, &v)| v * (std::f64::consts::PI * k as f64 * (2 * i + 1) as f64 / (2.0 * n)).cos()).sum();
                    2.0 * sum * if k == 0 { (1.0 / (4.0 * n)).sqrt() } else { (1.0 / (2.0 * n)).sqrt() }
                })
                .collect()
        })
        .collect()
}

// ---------------------------------------------------------------- quality

/// Clipping share, an SNR estimate (loudest vs quietest 10 % of 2048-sample frames), share of
/// frames below −40 dBFS, peak / RMS dBFS, DC offset, duration.
pub fn quality(s: &Sound) -> Json {
    let m = to_mono(s);
    let y = &m.channels[0];
    let n = y.len().max(1) as f64;
    let clipped = s.channels.iter().flatten().filter(|v| v.abs() >= 0.999).count() as f64 / (s.channels.len().max(1) as f64 * n);
    let peak = y.iter().fold(0f64, |a, &v| a.max((v as f64).abs()));
    let rms = (y.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / n).sqrt();
    let dc = y.iter().map(|&v| v as f64).sum::<f64>() / n;
    let mut fr = frame_rms(y, 2048, 512);
    let silent = fr.iter().filter(|&&v| 20.0 * v.max(1e-10).log10() < -40.0).count() as f64 / fr.len().max(1) as f64;
    fr.sort_by(f64::total_cmp);
    let k = (fr.len() / 10).max(1);
    let pw = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>() / v.len().max(1) as f64;
    let (noise, loud) = if fr.is_empty() { (0.0, 0.0) } else { (pw(&fr[..k.min(fr.len())]), pw(&fr[fr.len() - k.min(fr.len())..])) };
    let snr = if noise > 1e-20 { 10.0 * ((loud - noise).max(1e-20) / noise).log10() } else if loud > 0.0 { 120.0 } else { 0.0 };
    let db = |v: f64| 20.0 * v.max(1e-10).log10();
    obj! {
        "seconds" => s.seconds(), "rate" => s.rate as i64, "channels" => s.channels.len(),
        "clipped" => clipped, "snr_db" => snr, "silence" => silent,
        "peak_db" => db(peak), "rms_db" => db(rms), "dc_offset" => dc,
    }
}

/// Run a sound pipeline: `{op: resample (rate)|mono|stereo|normalise (mode peak|rms, db)|trim
/// (top_db)|gain (db)|segment (seconds, index)}`.
pub fn pipeline(s: &Sound, steps: &[Json]) -> Result<Sound> {
    let mut cur = s.clone();
    for st in steps {
        let g = |k: &str, d: f64| st.get(k).and_then(Json::as_f64).unwrap_or(d);
        cur = match st.get("op").and_then(Json::as_str).unwrap_or("") {
            "resample" => resample(&cur, g("rate", 16000.0) as u32),
            "mono" => to_mono(&cur),
            "stereo" => to_stereo(&cur),
            "normalise" | "normalize" => {
                let mode = st.get("mode").and_then(Json::as_str).unwrap_or("peak");
                normalise(&cur, mode, g("db", if mode == "rms" { -20.0 } else { -1.0 }))
            }
            "trim" => trim(&cur, g("top_db", 60.0)),
            "gain" => {
                let k = 10f64.powf(g("db", 0.0) / 20.0) as f32;
                Sound { rate: cur.rate, channels: cur.channels.iter().map(|c| c.iter().map(|v| v * k).collect()).collect() }
            }
            "segment" => {
                let len = (g("seconds", 10.0) * cur.rate as f64) as usize;
                let a = (g("index", 0.0) as usize * len).min(cur.len());
                let b = (a + len).min(cur.len());
                Sound { rate: cur.rate, channels: cur.channels.iter().map(|c| c[a..b].to_vec()).collect() }
            }
            o => bail!("Unknown sound step {o:?}"),
        };
    }
    Ok(cur)
}
