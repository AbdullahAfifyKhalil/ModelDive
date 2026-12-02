//! The sound of a model (ROADMAP F33): every tensor, in file order, becomes one note.
//!
//! - pitch: the tensor's spread (std of its 256-value fingerprint sample) ranked among all
//!   tensors, on a three-octave A-minor pentatonic scale from A3 (220 Hz): wide tensors sound high;
//! - brightness: heavy tails (excess kurtosis of the sample, 0–10 → 0–1) add the 2nd and 3rd
//!   harmonics, so outlier-rich tensors sound brassy;
//! - loudness: the tensor's size ranked among all tensors (0.35–1.0 of full scale);
//! - each note: 5 ms attack, exponential decay; the whole piece lasts about 0.12 s a tensor,
//!   at most 40 s (notes shorten, never below 30 ms).
//!
//! Everything is deterministic: the same weights always make the same sound.

use modeldive_core::{obj, Json, Result, Source};

use crate::fingerprint::sample_tensor;
use crate::Progress;

pub const RATE: u32 = 22_050;
const SCALE: [f64; 5] = [0.0, 3.0, 5.0, 7.0, 10.0];

#[derive(Debug, Clone)]
pub struct Note {
    pub tensor: String,
    pub layer: Option<usize>,
    pub start: f64,
    pub seconds: f64,
    pub hz: f64,
    pub loud: f64,
    pub bright: f64,
}

#[derive(Debug, Clone)]
pub struct Piece {
    pub notes: Vec<Note>,
    pub samples: Vec<f32>,
}

impl Piece {
    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / RATE as f64
    }
    pub fn to_json(&self, notes: usize) -> Json {
        let list: Vec<Json> = self.notes.iter().take(notes).map(|n| obj! { "tensor" => n.tensor.clone(), "layer" => n.layer.map(|l| l as i64), "start" => n.start, "seconds" => n.seconds, "hz" => n.hz, "loudness" => n.loud, "brightness" => n.bright }).collect();
        obj! { "notes" => self.notes.len(), "seconds" => self.seconds(), "sample_rate" => RATE as i64, "first_notes" => list }
    }
}

/// Pentatonic step `k` (0..15) in Hz.
pub fn pitch(k: usize) -> f64 {
    let semi = SCALE[k % 5] + 12.0 * (k / 5) as f64;
    220.0 * 2f64.powf(semi / 12.0)
}

/// Rank of each value among all (0 = smallest; ties by position), scaled to 0..=1.
fn ranks(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]).then(a.cmp(&b)));
    let mut out = vec![0.0; v.len()];
    let d = (v.len().max(2) - 1) as f64;
    for (r, &i) in idx.iter().enumerate() {
        out[i] = r as f64 / d;
    }
    out
}

/// (std, excess kurtosis) of a sample, in f64.
fn moments(s: &[f32]) -> (f64, f64) {
    let n = s.len().max(1) as f64;
    let m = s.iter().map(|&x| x as f64).sum::<f64>() / n;
    let v = s.iter().map(|&x| (x as f64 - m).powi(2)).sum::<f64>() / n;
    if v <= 0.0 {
        return (0.0, 0.0);
    }
    let k = s.iter().map(|&x| (x as f64 - m).powi(4)).sum::<f64>() / n / (v * v) - 3.0;
    (v.sqrt(), k)
}

/// The score: one note per tensor (tensors under 64 values are left out).
pub fn score(src: &dyn Source, progress: &Progress, each: &mut dyn FnMut(usize, usize)) -> Result<Vec<Note>> {
    let list: Vec<_> = src.tensors().iter().filter(|t| t.readable && t.numel() >= 64).collect();
    let mut stats = Vec::with_capacity(list.len());
    for (i, t) in list.iter().enumerate() {
        if i % 8 == 0 {
            progress.update(i as f64 / list.len().max(1) as f64, t.name.clone())?;
        }
        let s = sample_tensor(src, &t.name, t.numel())?;
        let (sd, k) = moments(&s);
        stats.push(((sd + 1e-12).ln(), k, (t.numel() as f64).ln()));
        each(i + 1, list.len());
    }
    let pr = ranks(&stats.iter().map(|s| s.0).collect::<Vec<_>>());
    let lr = ranks(&stats.iter().map(|s| s.2).collect::<Vec<_>>());
    let n = list.len();
    let seconds = if n == 0 { 0.0 } else { (40.0 / n as f64).clamp(0.03, 0.12) };
    Ok(list
        .iter()
        .enumerate()
        .map(|(i, t)| Note {
            tensor: t.name.clone(),
            layer: crate::timeline::layer_of(&t.name),
            start: i as f64 * seconds,
            seconds,
            hz: pitch((pr[i] * 14.0).round() as usize),
            loud: 0.35 + 0.65 * lr[i],
            bright: (stats[i].1 / 10.0).clamp(0.0, 1.0),
        })
        .collect())
}

/// Render notes to mono samples at `RATE` (peak ≤ 0.8).
pub fn render(notes: &[Note]) -> Vec<f32> {
    let end = notes.iter().map(|n| n.start + n.seconds).fold(0.0, f64::max);
    let total = (end * RATE as f64).ceil() as usize;
    let mut out = vec![0.0f64; total];
    for n in notes {
        let s0 = (n.start * RATE as f64).round() as usize;
        let len = (n.seconds * RATE as f64).round() as usize;
        let (h2, h3) = (0.15 + 0.6 * n.bright, 0.5 * n.bright);
        let norm = 1.0 + h2 + h3;
        for j in 0..len {
            let Some(o) = out.get_mut(s0 + j) else { break };
            let t = j as f64 / RATE as f64;
            let env = (t / 0.005).min(1.0) * (-3.0 * t / n.seconds).exp();
            let w = std::f64::consts::TAU * n.hz * t;
            *o += 0.8 * n.loud * env * (w.sin() + h2 * (2.0 * w).sin() + h3 * (3.0 * w).sin()) / norm;
        }
    }
    out.into_iter().map(|x| x as f32).collect()
}

/// Score and render a model.
pub fn piece(src: &dyn Source, progress: &Progress, each: &mut dyn FnMut(usize, usize)) -> Result<Piece> {
    let notes = score(src, progress, each)?;
    let samples = render(&notes);
    Ok(Piece { notes, samples })
}

/// 16-bit PCM mono WAV.
pub fn wav(samples: &[f32]) -> Vec<u8> {
    let data = samples.len() as u32 * 2;
    let mut b = Vec::with_capacity(44 + data as usize);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&RATE.to_le_bytes());
    b.extend_from_slice(&(RATE * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data.to_le_bytes());
    for s in samples {
        b.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_and_render() {
        assert!((pitch(0) - 220.0).abs() < 1e-9);
        assert!((pitch(5) - 440.0).abs() < 1e-9);
        let n = Note { tensor: "a".into(), layer: None, start: 0.0, seconds: 0.1, hz: 440.0, loud: 1.0, bright: 0.0 };
        let s = render(&[n]);
        assert_eq!(s.len(), 2205);
        assert!(s.iter().all(|x| x.abs() <= 0.8));
        assert_eq!(&wav(&s)[..4], b"RIFF");
        assert_eq!(ranks(&[3.0, 1.0, 2.0]), vec![1.0, 0.0, 0.5]);
    }
}
