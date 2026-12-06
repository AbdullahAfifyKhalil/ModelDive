//! Tutorial scenes for text-to-sound models, measured on the loaded model.
//!
//! MusicGen: sound as codec tokens (a chord through its EnCodec: the token grid and how the
//! error falls with each codebook kept), the delay pattern (the staircase of a real greedy
//! run), classifier-free guidance (one step's two predictions and the guided mix).
//! SpeechT5: how a voice is conditioned (the same sentence with the shipped speaker vector and
//! with a second one; what changes in the mel and what does not).

use std::sync::Arc;

use modeldive_engine::audio_model::AudioModel;
use modeldive_ui::canvas::{pixel, Rect};
use modeldive_ui::{Font, Ui};

use crate::glossary::{c, BLUE, GOLD, INK, MUTED, ORANGE, PANEL, PINK, TEAL};
use crate::lang::{tr, trf};

#[derive(Debug, Default)]
pub struct Music {
    pub rate: u32,
    pub frame_rate: f32,
    pub codebook_size: usize,
    pub codebooks: usize,
    /// The chord's codes and SNR (dB) keeping 1..=K codebooks.
    pub codes: Vec<Vec<usize>>,
    pub snr: Vec<f64>,
    /// A greedy run's delayed grid (pad = `pad`).
    pub grid: Vec<Vec<usize>>,
    pub pad: usize,
    pub prompt: String,
    /// One step's codebook-0 top tokens: with the prompt, without, guided.
    pub cond: Vec<(usize, f32)>,
    pub uncond: Vec<(usize, f32)>,
    pub guided: Vec<(usize, f32)>,
    pub guidance: f32,
    pub step: usize,
    /// How much of the guided top probability the prompt moved (guided top p − unconditional p of that token).
    pub seconds: f64,
}

#[derive(Debug, Default)]
pub struct Voice {
    pub text: String,
    pub bins: usize,
    /// (label, frames, mel picture, mean mel per band, waveform seconds).
    pub runs: Vec<(String, usize, Vec<u32>, Vec<f32>, f32)>,
    /// Cosine between the two speaker vectors, and the mean absolute mel difference over the
    /// shared frames, in the mel's log units.
    pub speaker_cosine: f32,
    pub mel_change: f32,
    pub seconds: f64,
}

#[derive(Debug, Default)]
pub struct SoundData {
    pub music: Option<Music>,
    pub voice: Option<Voice>,
}

fn top(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let p = modeldive_engine::model::softmax_vec(logits);
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|a, b| p[*b].total_cmp(&p[*a]));
    idx.into_iter().take(k).map(|i| (i, p[i])).collect()
}

pub fn measure(model: &Arc<AudioModel>) -> Result<super::tutorial_data::Measured, String> {
    let t0 = std::time::Instant::now();
    let data = match model.as_ref() {
        AudioModel::MusicGen(m) => {
            let rate = m.codec.sampling_rate;
            let n = rate as usize;
            let chord: Vec<f32> = (0..n).map(|i| {
                let t = i as f32 / rate as f32;
                [261.6f32, 329.6, 392.0].iter().map(|f| 0.2 * (2.0 * std::f32::consts::PI * f * t).sin()).sum::<f32>()
            }).collect();
            let enc = m.codec.encode(&chord, Some(m.codebooks));
            let mut snr = Vec::new();
            for k in 1..=enc.codes.len() {
                modeldive_engine::stop::check().map_err(|e| e.to_string())?;
                snr.push(super::listen_codec::snr_db(&chord, &m.codec.decode(&enc.codes[..k], enc.scale)));
            }
            let prompt = "a calm piano melody".to_string();
            let ids = m.tokenize(&prompt);
            let steps = (m.codebooks * 4).max(16).min(m.max_positions.saturating_sub(1));
            let o = modeldive_engine::musicgen::Options { steps, guidance: m.default_guidance.max(1.5), sample: false, top_k: 1, temperature: 1.0, seed: 0 };
            let at = steps / 2;
            let v = m.vocab;
            let mut picked = (Vec::new(), Vec::new(), Vec::new());
            let g = m.generate(&ids, &o, |s| {
                if s.step == at {
                    picked = (top(&s.cond[..v], 5), s.uncond.map(|u| top(&u[..v], 5)).unwrap_or_default(), top(&s.logits[..v], 5));
                }
                true
            }).map_err(|e| e.to_string())?;
            SoundData {
                music: Some(Music { rate, frame_rate: m.frame_rate(), codebook_size: m.codec.codebook_size, codebooks: m.codebooks, codes: enc.codes, snr, grid: g.grid, pad: m.pad, prompt, cond: picked.0, uncond: picked.1, guided: picked.2, guidance: o.guidance, step: at, seconds: 0.0 }),
                voice: None,
            }
        }
        AudioModel::SpeechT5(m) => {
            let text = "The weather is lovely today.".to_string();
            let a = m.default_speaker.clone().unwrap_or_else(|| vec![0.0; m.speaker_dim]);
            // A second voice: the same values in reverse order (same size, a different direction).
            let b: Vec<f32> = a.iter().rev().copied().collect();
            let o = modeldive_engine::speecht5::Options { prenet_dropout: 0.0, ..Default::default() };
            let mut runs = Vec::new();
            let mut mels = Vec::new();
            for (label, spk) in [(tr("the shipped speaker vector"), &a), (tr("the same vector reversed"), &b)] {
                let s = m.synthesize(Ok(&text), spk, &o, |_, _| true).map_err(|e| e.to_string())?;
                let bins = m.mel_bins;
                let mean: Vec<f32> = (0..bins).map(|k| (0..s.frames).map(|f| s.mel[f * bins + k]).sum::<f32>() / s.frames.max(1) as f32).collect();
                let img = super::speak_t5::mel_image(&s.mel, bins, s.frames.max(1));
                runs.push((label, s.frames, img, mean, s.waveform.len() as f32 / s.sample_rate.max(1) as f32));
                mels.push(s.mel);
            }
            let bins = m.mel_bins.max(1);
            let shared = (mels[0].len().min(mels[1].len())) / bins;
            let change = if shared > 0 { mels[0][..shared * bins].iter().zip(&mels[1][..shared * bins]).map(|(x, y)| (x - y).abs()).sum::<f32>() / (shared * bins) as f32 } else { 0.0 };
            let cos = modeldive_engine::clip::dot(&modeldive_engine::clip::normalized(&a), &modeldive_engine::clip::normalized(&b));
            SoundData { music: None, voice: Some(Voice { text, bins, runs, speaker_cosine: cos, mel_change: change, seconds: 0.0 }) }
        }
        _ => return Err(tr("This tutorial measures MusicGen and SpeechT5")),
    };
    Ok(super::tutorial_data::Measured { sound: Some(Arc::new(data)), seconds: t0.elapsed().as_secs_f64(), ..Default::default() })
}

fn frame(ui: &mut Ui, r: Rect) -> Rect {
    let w = r.w.min(900.0);
    let h = r.h.min(400.0);
    let g = Rect::new(r.x + (r.w - w) / 2.0, r.y + (r.h - h) / 2.0, w, h);
    ui.canvas.fill_round_rect(g, 10.0, c(PANEL));
    g.inset(14.0)
}

fn token_px(tok: usize, pad: usize) -> u32 {
    if tok >= pad {
        return pixel(c(0x1a1d27));
    }
    let h = (tok as f32 * 0.618_034).fract();
    pixel(c(BLUE).mix(c(GOLD), h).mix(c(PINK), (h * 3.0).fract() * 0.35))
}

/// Sound as codec tokens: the chord's grid and the error per codebook kept.
pub fn codec(ui: &mut Ui, r: Rect, t: f32, d: &Music) {
    let g = frame(ui, r);
    let (head, body) = g.take_top(20.0);
    let frames = d.codes.first().map_or(0, Vec::len);
    let bits = (d.codebook_size.max(2) as f32).log2();
    ui.label(head, &trf("1 s of a C-major chord → {} codebooks × {} frames ({} frames/s, {} kbps)", &[&d.codes.len(), &frames, &format!("{:.0}", d.frame_rate), &format!("{:.1}", d.frame_rate * bits * d.codes.len() as f32 / 1000.0)]), 11.0, Font::Bold, c(INK));
    let (grid_r, bars_r) = body.take_top(body.h * 0.5);
    let k = d.codes.len().max(1);
    let shown = ((t / 2.0).clamp(0.0, 1.0) * k as f32).ceil() as usize;
    let mut img = vec![pixel(c(0x0d0f16)); k * frames.max(1)];
    for (cb, row) in d.codes.iter().enumerate().take(shown) {
        for (f, &tok) in row.iter().enumerate() {
            img[cb * frames.max(1) + f] = token_px(tok, usize::MAX);
        }
    }
    ui.canvas.draw_image(&img, frames.max(1), k, Rect::new(grid_r.x + 30.0, grid_r.y + 4.0, grid_r.w - 30.0, grid_r.h - 8.0), false);
    let rh = (grid_r.h - 8.0) / k as f32;
    for cb in 0..k {
        ui.label(Rect::new(grid_r.x, grid_r.y + 4.0 + cb as f32 * rh, 28.0, rh), &format!("k{cb}"), 9.5, Font::Mono, c(MUTED));
    }
    ui.label(Rect::new(bars_r.x, bars_r.y + 4.0, bars_r.w, 14.0), &tr("reconstruction quality (signal-to-noise, dB) keeping the first k codebooks — each one codes what the earlier ones missed:"), 9.5, Font::Mono, c(MUTED));
    let b = Rect::new(bars_r.x, bars_r.y + 22.0, bars_r.w, bars_r.h - 24.0);
    let topv = d.snr.iter().copied().fold(1.0f64, f64::max);
    let bw = b.w / d.snr.len().max(1) as f32;
    for (i, s) in d.snr.iter().enumerate().take(shown) {
        let h = ((s.max(0.0) / topv) as f32 * (b.h - 28.0)).max(1.0);
        ui.canvas.fill_rect(Rect::new(b.x + i as f32 * bw + 6.0, b.bottom() - 14.0 - h, bw - 12.0, h), c(TEAL).with_alpha(0.8));
        ui.label_center(Rect::new(b.x + i as f32 * bw, b.bottom() - 28.0 - h, bw, 14.0), &format!("{s:.1} dB"), 9.5, Font::Mono, c(INK));
        ui.label_center(Rect::new(b.x + i as f32 * bw, b.bottom() - 13.0, bw, 13.0), &trf("k = {}", &[&(i + 1)]), 9.0, Font::Mono, c(MUTED));
    }
    if shown < k {
        ui.state.animating = true;
    }
}

/// The delay pattern: a real run's grid, the staircase drawn.
pub fn delay(ui: &mut Ui, r: Rect, t: f32, d: &Music) {
    let g = frame(ui, r);
    let (head, body) = g.take_top(20.0);
    let k = d.grid.len().max(1);
    let cols = d.grid.first().map_or(0, Vec::len).max(1);
    ui.label(head, &trf("a greedy run of \"{}\": {} steps write {} frames — codebook k starts k steps late", &[&d.prompt, &(cols - 1), &cols.saturating_sub(k)]), 11.0, Font::Bold, c(INK));
    let upto = ((t / 3.0).clamp(0.0, 1.0) * cols as f32).ceil() as usize;
    let cw = (body.w - 30.0) / cols as f32;
    let rh = ((body.h - 40.0) / k as f32).min(46.0);
    for cb in 0..k {
        ui.label(Rect::new(body.x, body.y + cb as f32 * rh, 28.0, rh), &format!("k{cb}"), 9.5, Font::Mono, c(if cb == 0 { GOLD } else { MUTED }));
        for col in 0..upto.min(d.grid[cb].len()) {
            let tok = d.grid[cb][col];
            let cell = Rect::new(body.x + 30.0 + col as f32 * cw, body.y + cb as f32 * rh, (cw - 1.0).max(1.0), rh - 2.0);
            let col_c = if tok >= d.pad { c(0x1a1d27) } else { let h = (tok as f32 * 0.618_034).fract(); c(BLUE).mix(c(GOLD), h) };
            ui.canvas.fill_rect(cell, col_c);
        }
    }
    // One frame across the staircase: frame f is (k0 at f+1, k1 at f+2, …).
    let f = (cols.saturating_sub(k)) / 2;
    for cb in 0..k {
        let x = body.x + 30.0 + (f + 1 + cb) as f32 * cw;
        ui.canvas.stroke_round_rect(Rect::new(x, body.y + cb as f32 * rh, cw.max(2.0), rh - 2.0), 1.0, 2.0, c(ORANGE));
    }
    ui.paragraph(Rect::new(body.x, body.y + rh * k as f32 + 6.0, body.w, 34.0), &trf("Orange: one frame of sound. Its {} tokens are written on {} different steps, so each codebook already sees the coarser ones of the same frame. Dark cells are pads.", &[&k, &k]), 10.0, Font::Regular, c(MUTED));
    if upto < cols {
        ui.state.animating = true;
    }
}

/// Guidance: one step's two predictions and the mix.
pub fn guidance(ui: &mut Ui, r: Rect, t: f32, d: &Music) {
    let g = frame(ui, r);
    let (head, body) = g.take_top(20.0);
    ui.label(head, &trf("step {}, codebook 0: the decoder runs twice — with \"{}\" and with no text", &[&d.step, &d.prompt]), 11.0, Font::Bold, c(INK));
    let cols = body.pad(0.0, 8.0, 0.0, 30.0).columns(3, 14.0);
    let grow = (t / 1.5).clamp(0.0, 1.0);
    for (i, (title, list, col)) in [(tr("with the prompt"), &d.cond, TEAL), (tr("without it"), &d.uncond, MUTED), (trf("guided: u + {} × (c − u)", &[&format!("{:.1}", d.guidance)]), &d.guided, ORANGE)].into_iter().enumerate() {
        let p = cols[i];
        ui.label(Rect::new(p.x, p.y, p.w, 16.0), &title, 10.0, Font::Bold, c(col));
        let rh = ((p.h - 22.0) / 5.0).min(36.0);
        for (j, (tok, prob)) in list.iter().enumerate() {
            let y = p.y + 22.0 + j as f32 * rh;
            ui.label(Rect::new(p.x, y, 60.0, rh), &format!("#{tok}"), 10.0, Font::Mono, c(INK));
            let bar = Rect::new(p.x + 60.0, y + rh * 0.3, p.w - 110.0, rh * 0.4);
            ui.canvas.fill_rect(bar, c(INK).with_alpha(0.06));
            ui.canvas.fill_rect(Rect::new(bar.x, bar.y, bar.w * prob.clamp(0.0, 1.0) * grow, bar.h), c(col).with_alpha(0.85));
            ui.label_right(Rect::new(p.x, y, p.w, rh), &format!("{:.0}%", prob * 100.0), 9.5, Font::Mono, c(MUTED));
        }
    }
    let note = match (d.guided.first(), d.uncond.iter().find(|u| Some(u.0) == d.guided.first().map(|g| g.0))) {
        (Some(gt), Some(u)) => trf("Guidance moves token #{} from {}% without the text to {}%: it pushes away from what any music would do, towards this prompt.", &[&gt.0, &format!("{:.0}", u.1 * 100.0), &format!("{:.0}", gt.1 * 100.0)]),
        (Some(gt), None) => trf("Token #{} is not in the no-text top five; guidance makes it {}%.", &[&gt.0, &format!("{:.0}", gt.1 * 100.0)]),
        _ => String::new(),
    };
    ui.paragraph(Rect::new(body.x, body.bottom() - 28.0, body.w, 28.0), &note, 10.0, Font::Regular, c(MUTED));
    if grow < 1.0 {
        ui.state.animating = true;
    }
}

/// How a voice is conditioned: the same sentence with two speaker vectors.
pub fn voice(ui: &mut Ui, r: Rect, _t: f32, d: &Voice) {
    let g = frame(ui, r);
    let (head, body) = g.take_top(20.0);
    ui.label(head, &trf("\"{}\" with two speaker vectors (cosine {} between them)", &[&d.text, &format!("{:.2}", d.speaker_cosine)]), 11.0, Font::Bold, c(INK));
    let (pics, foot) = body.take_top(body.h - 56.0);
    let rows = pics.rows(d.runs.len().max(1), 8.0);
    for (i, (label, frames, img, _, secs)) in d.runs.iter().enumerate() {
        let (l, p) = rows[i].take_top(16.0);
        ui.label(l, &trf("{} · {} frames · {} s", &[label, frames, &format!("{secs:.2}")]), 9.5, Font::Mono, c(if i == 0 { TEAL } else { PINK }));
        ui.canvas.draw_image(img, (*frames).max(1), d.bins.max(1), p, true);
    }
    ui.paragraph(foot, &trf("The text and the decoder are the same; only the 512-number x-vector added to every decoder step changed. The mel moves by {} on average (log units) and the length by {} frames: the voice's colour and pace live in that vector.", &[&format!("{:.2}", d.mel_change), &(d.runs.first().map_or(0, |r| r.1) as i64 - d.runs.get(1).map_or(0, |r| r.1) as i64).abs()]), 10.0, Font::Regular, c(MUTED));
}
