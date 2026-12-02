//! Real numbers for the Tutorial's translation, speech and vision scenes.
//!
//! Each runs the open model once on a fixed sample: the translator on the sample sentence, the
//! speech model on a short bundled clip, the vision encoder on the generated test picture. What
//! the generic scenes can show (tokens, one encoder head's attention, the residual stream, the
//! first output's probabilities) goes into the shared `Measured` fields; what only these models
//! have (spectrogram, convolution stem, cross-attention, written tokens, patch embeddings,
//! attention over patches, pooled output) goes into `SeqData`.

use modeldive_engine::inspect::{Flow, Sampling};
use modeldive_engine::{seq2seq::Seq2Seq, vision::Vision, whisper::Whisper};

use super::tutorial_data::{pca2, test_picture, Map2, Measured, SAMPLE};
use crate::jobs::Progress;
use crate::lang::tr;
use crate::util;

/// The bundled speech clip (16 kHz mono, about 2.3 s) and what it says.
pub const CLIP: &[u8] = include_bytes!("../../assets/sample_speech.wav");
pub const CLIP_TEXT: &str = "The model listens to this short sentence.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SeqKind {
    #[default]
    Translation,
    Speech,
    Vision,
}

/// One written token: its text, probability, the best alternatives, and whether it is special.
#[derive(Debug, Clone, Default)]
pub struct OutTok {
    pub text: String,
    pub p: f32,
    pub alts: Vec<(String, f32)>,
    pub special: bool,
}

#[derive(Debug, Clone, Default)]
pub struct SeqData {
    /// A real beam search (4 beams) on the sample: per step, the running beams (text, sum of
    /// log-probabilities) and the finished ones (text, length-normalised score).
    pub beams: Vec<(Vec<(String, f32)>, Vec<(String, f32)>)>,
    /// The beam search's answer.
    pub beam_answer: String,
    pub kind: SeqKind,
    /// What the model read: the sentence, the clip's words, or the test picture's name.
    pub sample: String,
    /// The model's answer as text (translation, transcript).
    pub answer: String,
    /// Every token written, special ones included.
    pub output: Vec<OutTok>,
    /// Cross-attention: one row per written token over `cross_cols` columns (heads averaged).
    pub cross: Vec<f32>,
    pub cross_cols: Vec<String>,
    pub cross_layer: usize,
    /// Speech: the log-mel spectrogram of the sound (bands × frames) and the convolution stem's
    /// output (channels × frames).
    pub spectro: Option<Map2>,
    pub conv: Option<Map2>,
    pub seconds_of_audio: f32,
    pub language: Option<(String, f32)>,
    /// Vision: the patch grid, one patch's embedding (first dimensions) for a few patches,
    /// the size of every patch embedding, one query patch's attention over the grid, the pooled
    /// output (blocks × first dimensions) and the size of every pooled vector.
    pub grid: (usize, usize),
    pub patch_px: usize,
    pub patch_vecs: Option<Map2>,
    pub patch_norms: Option<Map2>,
    pub patch_attn: Option<Map2>,
    pub focus: (usize, usize),
    pub attn_layer: usize,
    pub pooled: Option<Map2>,
    pub pooled_norms: Option<Map2>,
    pub out_hidden: usize,
    /// The encoder's width.
    pub hidden: usize,
}

/// Heat colours for values that are all of one sign (spectrograms, attention, sizes).
pub fn heat(w: usize, h: usize, v: Vec<f32>) -> Map2 {
    let (lo, hi) = v.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |a, &x| (a.0.min(x), a.1.max(x)));
    let span = (hi - lo).max(1e-9);
    let px = v
        .iter()
        .map(|&x| {
            let k = if x.is_finite() { ((x - lo) / span).clamp(0.0, 1.0) } else { 0.0 };
            // Dark blue → teal → gold.
            let (r, g, b) = if k < 0.5 { (10.0 + 30.0 * k * 2.0, 20.0 + 150.0 * k * 2.0, 50.0 + 120.0 * k * 2.0) } else { (40.0 + 215.0 * (k - 0.5) * 2.0, 170.0 + 30.0 * (k - 0.5) * 2.0, 170.0 - 110.0 * (k - 0.5) * 2.0) };
            0xFF00_0000 | (r as u32).min(255) << 16 | (g as u32).min(255) << 8 | (b as u32).min(255)
        })
        .collect();
    Map2 { w, h, v, px }
}

/// Average `row` (length `n`) into `bins` equal parts.
pub fn bin(row: &[f32], bins: usize) -> Vec<f32> {
    let n = row.len();
    if n == 0 || bins == 0 {
        return vec![0.0; bins];
    }
    (0..bins)
        .map(|b| {
            let (s, e) = (b * n / bins, ((b + 1) * n / bins).max(b * n / bins + 1).min(n));
            row[s..e].iter().sum::<f32>()
        })
        .collect()
}

fn piece(t: &str) -> String {
    util::visible(t)
}

/// The head (of `heads`, each `rows × keys`) whose rows spread most away from their peak.
fn spread_head(probs: &[f32], heads: usize, rows: usize, keys: usize) -> usize {
    let mut best = (0, f32::NEG_INFINITY);
    for h in 0..heads {
        let s: f32 = (0..rows).map(|q| 1.0 - probs[(h * rows + q) * keys..(h * rows + q + 1) * keys].iter().copied().fold(0f32, f32::max)).sum();
        if s > best.1 {
            best = (h, s);
        }
    }
    best.0
}

fn mean_rms(norms: &[f32], d: usize) -> f32 {
    norms.iter().sum::<f32>() / norms.len().max(1) as f32 / (d as f32).sqrt()
}

/// Translate the sample sentence once, keeping the inside.
pub fn measure_translation(s: &Seq2Seq, p: &Progress) -> Result<Measured, String> {
    measure_translation_of(s, SAMPLE, p)
}

/// Translate (or answer) `sample` once, keeping the inside: the Tutorial's scenes and the Live
/// view's text-to-text style draw from it.
pub fn measure_translation_of(s: &Seq2Seq, sample: &str, p: &Progress) -> Result<Measured, String> {
    let started = std::time::Instant::now();
    p.set(0.1, tr("Reading the sample sentence"));
    let (pieces, ids) = s.tokenize(sample);
    let mut m = Measured { tokens: pieces.iter().zip(&ids).map(|(t, &i)| (piece(t), i)).collect(), ..Default::default() };
    let n = ids.len();
    let mut seq = SeqData { kind: SeqKind::Translation, sample: sample.into(), hidden: s.hidden, ..Default::default() };
    seq.cross_cols = m.tokens.iter().map(|t| t.0.clone()).collect();
    let mut cross_rows: Vec<Vec<Vec<f32>>> = Vec::new();
    let heads = s.heads.max(1);
    let out = s
        .translate_live(sample, &Sampling::greedy(), 96, |step, live| {
            if step.token == u32::MAX {
                let layers = live.encoder_attention.len();
                m.layer = layers / 2;
                if let Some(a) = live.encoder_attention.get(m.layer).filter(|a| a.len() == heads * n * n) {
                    m.head = spread_head(a, heads, n, n);
                    m.attention = a[m.head * n * n..(m.head + 1) * n * n].to_vec();
                }
                m.stream = live.encoder_norms.iter().map(|r| mean_rms(r, s.hidden)).collect();
                p.set(0.3, tr("Writing the translation"));
                return Flow::Continue;
            }
            let alts: Vec<(String, f32)> = step.alternatives.iter().take(5).map(|&(i, q)| (piece(s.token(i)), q)).collect();
            if seq.output.is_empty() {
                m.top = step.alternatives.iter().map(|&(i, q)| (piece(s.token(i)), q.max(1e-12).ln(), q)).collect();
            }
            seq.output.push(OutTok { text: piece(s.token(step.token)), p: step.probability, alts, special: step.token == s.eos });
            // Per layer, heads averaged.
            cross_rows.push(live.cross_attention.iter().map(|a| (0..n).map(|j| (0..heads).map(|h| a.get(h * n + j).copied().unwrap_or(0.0)).sum::<f32>() / heads as f32).collect()).collect());
            Flow::Continue
        })
        .map_err(|e| e.to_string())?;
    seq.answer = out.text;
    // The same sentence with a real beam search, every step kept for the beam scene.
    p.set(0.6, tr("Searching with four beams"));
    let mut g = s.gen.clone().greedy(96);
    g.num_beams = 4;
    let mut steps = Vec::new();
    let text = |ids: &[u32]| s.detokenize(ids);
    if let Ok((_, out)) = s.generate_live(sample, None, &g, |e| {
        if let modeldive_engine::seq2seq::Event::Step(info) = e {
            steps.push((info.running.iter().map(|b| (text(&b.ids), b.score)).collect(), info.finished.iter().map(|b| (text(&b.ids), b.score)).collect()));
        }
        if p.cancelled() {
            Flow::Stop
        } else {
            Flow::Continue
        }
    }) {
        seq.beam_answer = s.detokenize(&out.ids);
    }
    seq.beams = steps;
    // The decoder layer that lines up best with the words: its rows' peaks (ignoring the final
    // `</s>`, where unused attention collects) move over the most source tokens.
    let layers = cross_rows.first().map_or(0, Vec::len);
    let score = |l: usize| {
        let mut seen = std::collections::HashSet::new();
        let mut peak = 0f32;
        for r in &cross_rows {
            let words = &r[l][..n.saturating_sub(1)];
            if let Some((j, v)) = words.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal)) {
                seen.insert(j);
                peak += v;
            }
        }
        seen.len() as f32 + peak / cross_rows.len().max(1) as f32
    };
    seq.cross_layer = (0..layers).max_by(|&a, &b| score(a).partial_cmp(&score(b)).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or(0);
    seq.cross = cross_rows.iter().flat_map(|r| r.get(seq.cross_layer).cloned().unwrap_or_else(|| vec![0.0; n])).collect();
    // The embedding map: ordinary words spread through the vocabulary.
    p.set(0.8, tr("Projecting the embeddings"));
    let mut chosen: Vec<(u32, String)> = Vec::new();
    let step = (s.vocab / 600).max(1);
    for i in (0..s.vocab).step_by(step) {
        let w = s.token(i as u32);
        let t = w.trim_start_matches('▁');
        if t.chars().count() >= 3 && t.chars().all(|c| c.is_alphabetic()) {
            chosen.push((i as u32, piece(w)));
        }
        if chosen.len() >= 90 {
            break;
        }
    }
    let d = s.hidden;
    let x: Vec<f32> = chosen.iter().flat_map(|(i, _)| s.embedding(*i)).collect();
    if x.len() == chosen.len() * d && chosen.len() > 4 {
        m.points = chosen.iter().zip(pca2(&x, chosen.len(), d)).map(|((_, w), (a, b))| (w.clone(), a, b)).collect();
    }
    m.seq = Some(seq);
    m.seconds = started.elapsed().as_secs_f64();
    Ok(m)
}

/// Time labels for `bins` equal parts of `seconds`.
fn time_labels(bins: usize, seconds: f32) -> Vec<String> {
    (0..bins).map(|i| format!("{:.1}s", (i as f32 + 0.5) * seconds / bins as f32)).collect()
}

const TIME_BINS: usize = 12;

/// Transcribe the bundled clip once, keeping the spectrogram, the stem, one encoder layer's
/// attention, the language and every token.
pub fn measure_speech(w: &Whisper, clip: &[u8], p: &Progress) -> Result<Measured, String> {
    use modeldive_engine::whisper::{Event, Options};
    let started = std::time::Instant::now();
    let (samples, rate) = modeldive_engine::audio::read_wav(clip).map_err(|e| e.to_string())?;
    let samples = if rate == 16000 { samples } else { modeldive_engine::audio::resample(&samples, rate, 16000) };
    let seconds = samples.len() as f32 / 16000.0;
    let mut m = Measured::default();
    let mut seq = SeqData { kind: SeqKind::Speech, sample: CLIP_TEXT.into(), seconds_of_audio: seconds, hidden: w.hidden, ..Default::default() };
    // The prompt the decoder starts from: special tokens, filled in when the language is known.
    let special = |id: u32| piece(&w.tokenizer.decode(&[id], false));
    seq.output.push(OutTok { text: special(w.sot), p: 1.0, special: true, ..Default::default() });
    let mut sound = 1usize;
    let layers = w.encoder_layers();
    let options = Options { probe: Some(layers / 2), max_tokens: 40, ..Default::default() };
    let mut align: Vec<Vec<f32>> = Vec::new();
    let mut first = true;
    let out = w
        .transcribe_live(&samples, &options, |ev| {
            match ev {
                Event::Mel { window, mel, bins, frames, audio_frames } => {
                    if *window > 0 {
                        return Flow::Stop;
                    }
                    let af = (*audio_frames).clamp(1, *frames);
                    // Every second frame keeps the picture small; the stem halves time anyway.
                    let cols = af.div_ceil(2);
                    let v: Vec<f32> = (0..*bins).rev().flat_map(|b| (0..cols).map(move |f| mel[b * frames + (f * 2).min(af - 1)])).collect();
                    seq.spectro = Some(heat(cols, *bins, v));
                    sound = af.div_ceil(2);
                    p.set(0.15, tr("Listening: spectrogram"));
                }
                Event::EncoderLayer { layer, layers, norms, .. } => {
                    m.stream.push(mean_rms(&norms[..sound.min(norms.len())], w.hidden));
                    p.set(0.15 + 0.45 * (*layer + 1) as f32 / *layers as f32, crate::lang::trf("Encoder layer {} of {}", &[&(layer + 1), &layers]));
                }
                Event::Probe { layer, conv, hidden, rows, attention, heads, frames, .. } => {
                    let d = *hidden;
                    let fr = sound.min(conv.len() / d.max(1));
                    // The stem's output: the 48 most active channels over the sound frames.
                    let mut energy: Vec<(usize, f32)> = (0..d).map(|c| (c, (0..fr).map(|f| conv[f * d + c].abs()).sum())).collect();
                    energy.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    let ch: Vec<usize> = energy.iter().take(48).map(|e| e.0).collect();
                    let v: Vec<f32> = ch.iter().flat_map(|&c| (0..fr).map(move |f| conv[f * d + c])).collect();
                    seq.conv = Some(Map2::new(fr, ch.len(), v));
                    // The entry of the stream: the stem's output.
                    let stem = (0..fr).map(|f| conv[f * d..(f + 1) * d].iter().map(|x| x * x).sum::<f32>().sqrt()).collect::<Vec<_>>();
                    m.stream.insert(0, mean_rms(&stem, d));
                    // One head's attention over the sound, in time bins.
                    let nr = rows.len();
                    if nr > 0 && attention.len() == heads * nr * frames {
                        let cropped: Vec<f32> = (0..heads * nr).flat_map(|r| attention[r * frames..r * frames + sound.min(*frames)].to_vec()).collect();
                        let keys = sound.min(*frames);
                        // The most focused head: the spread-out ones look uniform once binned.
                        m.head = (0..*heads).min_by(|&a, &b| {
                            let spread = |h: usize| (0..nr).map(|q| 1.0 - cropped[(h * nr + q) * keys..(h * nr + q + 1) * keys].iter().copied().fold(0f32, f32::max)).sum::<f32>();
                            spread(a).partial_cmp(&spread(b)).unwrap_or(std::cmp::Ordering::Equal)
                        }).unwrap_or(0);
                        m.layer = *layer;
                        let bins = TIME_BINS.min(nr);
                        for b in 0..bins {
                            let (s0, e0) = (b * nr / bins, ((b + 1) * nr / bins).max(b * nr / bins + 1));
                            let mut acc = vec![0f32; bins];
                            for q in s0..e0 {
                                let row = &cropped[(m.head * nr + q) * keys..(m.head * nr + q + 1) * keys];
                                for (a, v) in acc.iter_mut().zip(bin(row, bins)) {
                                    *a += v / (e0 - s0) as f32;
                                }
                            }
                            // Rows sum to 1 over the sound only.
                            let sum = acc.iter().sum::<f32>().max(1e-9);
                            m.attention.extend(acc.iter().map(|v| v / sum));
                        }
                        m.tokens = time_labels(bins, seconds).into_iter().map(|t| (t, 0)).collect();
                    }
                }
                Event::Language { code, probability, .. } => {
                    seq.language = Some((code.to_string(), *probability));
                    if let Some((id, _)) = w.languages.iter().find(|(_, c)| c == code) {
                        seq.output.push(OutTok { text: special(*id), p: *probability, special: true, ..Default::default() });
                    }
                    for id in [w.transcribe, w.no_timestamps] {
                        seq.output.push(OutTok { text: special(id), p: 1.0, special: true, ..Default::default() });
                    }
                    p.set(0.65, tr("Writing the transcript"));
                }
                Event::Token { step, live } => {
                    let alts: Vec<(String, f32)> = step.alternatives.iter().take(5).map(|&(i, q)| (special(i), q)).collect();
                    if first {
                        m.top = step.alternatives.iter().map(|&(i, q)| (special(i), q.max(1e-12).ln(), q)).collect();
                        first = false;
                    }
                    let eot = step.token == w.eot;
                    seq.output.push(OutTok { text: if eot { special(w.eot) } else { piece(&live.piece) }, p: step.probability, alts, special: eot });
                    align.push(live.alignment.get(..sound.min(live.alignment.len())).map(|a| bin(a, TIME_BINS)).unwrap_or_default());
                }
            }
            Flow::Continue
        })
        .map_err(|e| e.to_string())?;
    seq.answer = out.text;
    // Cross-attention rows sum to one over the sound.
    seq.cross_cols = time_labels(TIME_BINS, seconds);
    // The alignment heads, averaged: not one layer.
    seq.cross_layer = usize::MAX;
    seq.cross = align
        .iter()
        .flat_map(|r| {
            let s = r.iter().sum::<f32>().max(1e-9);
            r.iter().map(move |v| v / s).collect::<Vec<_>>()
        })
        .collect();
    // The prompt's rows: no cross-attention recorded before the first written token.
    let prompt = seq.output.len() - align.len();
    seq.cross = std::iter::repeat_n(0.0, prompt * TIME_BINS).chain(seq.cross).collect();
    m.seq = Some(seq);
    m.seconds = started.elapsed().as_secs_f64();
    Ok(m)
}

/// Encode the generated test picture once.
pub fn measure_vision(v: &Vision, p: &Progress) -> Result<Measured, String> {
    use modeldive_engine::vision::{Focus, Preprocess};
    let started = std::time::Instant::now();
    let side = 224;
    let image = modeldive_engine::image::Image { width: side, height: side, rgb: test_picture(side, side) };
    p.set(0.1, tr("Cutting the picture into patches"));
    let prepared = v.prepare(&image, &Preprocess::default()).map_err(|e| e.to_string())?;
    let (gh, gw) = (prepared.grid_h, prepared.grid_w);
    let n = gh * gw;
    let d = v.hidden;
    let mm = v.merge.max(1);
    // Prepared order (merge blocks) → raster index on the grid.
    let raster: Vec<usize> = (0..n)
        .map(|i| {
            let (u, k) = (i / (mm * mm), i % (mm * mm));
            let (bh, bw) = (u / (gw / mm).max(1), u % (gw / mm).max(1));
            (bh * mm + k / mm) * gw + bw * mm + k % mm
        })
        .collect();
    let mut m = Measured::default();
    let rgb = test_picture(prepared.width, prepared.height);
    m.picture = Some((prepared.width, prepared.height, (0..prepared.width * prepared.height).map(|i| 0xFF00_0000 | (rgb[i * 3] as u32).min(255) << 16 | (rgb[i * 3 + 1] as u32).min(255) << 8 | (rgb[i * 3 + 2] as u32).min(255)).collect()));
    let mut seq = SeqData { kind: SeqKind::Vision, sample: tr("generated test picture"), grid: (gh, gw), patch_px: v.patch, out_hidden: v.out_hidden, hidden: v.hidden, ..Default::default() };
    let embedded = v.embed_patches(&prepared);
    if embedded.len() == n * d {
        let mut norms = vec![0f32; n];
        for (i, &r) in raster.iter().enumerate() {
            norms[r] = embedded[i * d..(i + 1) * d].iter().map(|x| x * x).sum::<f32>().sqrt();
        }
        // The entry of the residual stream: the patch embeddings' size.
        m.stream.push((norms.iter().map(|x| x * x).sum::<f32>() / n as f32).sqrt() / (d as f32).sqrt());
        seq.patch_norms = Some(heat(gw, gh, norms));
        // Eight patches along the middle row, first 48 dimensions each.
        let row = gh * 38 / 100;
        let dims = 48.min(d);
        let picks: Vec<usize> = (0..8).map(|k| row * gw + k * gw / 8).collect();
        let vals: Vec<f32> = picks.iter().flat_map(|&r| raster.iter().position(|&x| x == r).map(|i| embedded[i * d..i * d + dims].to_vec()).unwrap_or_else(|| vec![0.0; dims])).collect();
        seq.patch_vecs = Some(Map2::new(dims, picks.len(), vals));
    }
    // The query patch: on the red ring of the test picture.
    seq.focus = ((gh * 38 / 100).min(gh - 1), (gw * 15 / 100).min(gw - 1));
    let layers = v.layers();
    let pick = v.full_attention.iter().copied().filter(|&l| l < layers).nth(1).unwrap_or(layers / 2);
    seq.attn_layer = pick;
    let enc = v
        .encode_prepared(&prepared, Focus::Patch(seq.focus.0, seq.focus.1), |layer| {
            m.stream.push((layer.norms.iter().map(|x| x * x).sum::<f32>() / layer.norms.len().max(1) as f32).sqrt() / (d as f32).sqrt());
            if layer.layer == pick {
                seq.patch_attn = Some(heat(gw, gh, layer.attention.iter().map(|x| x.sqrt()).collect()));
            }
            p.set(0.15 + 0.75 * (layer.layer + 1) as f32 / layer.layers as f32, crate::lang::trf("Encoder layer {} of {}", &[&(layer.layer + 1), &layer.layers]));
        })
        .map_err(|e| e.to_string())?;
    let o = enc.out_hidden;
    let blocks = enc.merged.len() / o.max(1);
    let dims = 48.min(o);
    let bw = (gw / mm).max(1);
    let shown = blocks.min(16);
    let vals: Vec<f32> = (0..shown).flat_map(|b| enc.merged[b * o..b * o + dims].to_vec()).collect();
    seq.pooled = Some(Map2::new(dims, shown, vals));
    let norms: Vec<f32> = (0..blocks).map(|b| enc.merged[b * o..(b + 1) * o].iter().map(|x| x * x).sum::<f32>().sqrt()).collect();
    seq.pooled_norms = Some(heat(bw, blocks / bw, norms));
    m.seq = Some(seq);
    m.seconds = started.elapsed().as_secs_f64();
    Ok(m)
}

/// Image transformers (ViT family, and the image tower of CLIP / SigLIP): the generated test
/// picture through the tower, measured as for the vision encoder — patch embeddings, one patch's
/// attention, the pooled output — plus the class token's share of attention and the answer
/// (top labels, or zero-shot over a few labels for a two-tower model).
pub fn measure_vit(v: &modeldive_engine::vit::Vit, clip: Option<&modeldive_engine::clip::Clip>, p: &Progress) -> Result<Measured, String> {
    use modeldive_engine::vit::Focus;
    let started = std::time::Instant::now();
    let side = 224;
    let image = modeldive_engine::image::Image { width: side, height: side, rgb: test_picture(side, side) };
    p.set(0.1, tr("Cutting the picture into patches"));
    let px = v.prepare(&image);
    let (gh, gw, embedded) = v.embed_patches(&px.values, px.height, px.width).map_err(|e| e.to_string())?;
    let n = gh * gw;
    let d = v.hidden;
    let mut m = Measured { picture: Some((px.width, px.height, px.shown.rgb.chunks(3).map(|c| 0xFF00_0000 | (c[0].clamp(0.0, 255.0) as u32) << 16 | (c[1].clamp(0.0, 255.0) as u32) << 8 | c[2].clamp(0.0, 255.0) as u32).collect())), ..Default::default() };
    let mut seq = SeqData { kind: SeqKind::Vision, sample: tr("generated test picture"), grid: (gh, gw), patch_px: v.patch, out_hidden: d, hidden: d, ..Default::default() };
    let norms: Vec<f32> = (0..n).map(|i| embedded[i * d..(i + 1) * d].iter().map(|x| x * x).sum::<f32>().sqrt()).collect();
    m.stream.push((norms.iter().map(|x| x * x).sum::<f32>() / n.max(1) as f32).sqrt() / (d as f32).sqrt());
    seq.patch_norms = Some(heat(gw, gh, norms));
    let row = gh * 38 / 100;
    let dims = 48.min(d);
    let picks: Vec<usize> = (0..8).map(|k| row * gw + k * gw / 8).collect();
    let vals: Vec<f32> = picks.iter().flat_map(|&r| embedded[r * d..r * d + dims].to_vec()).collect();
    seq.patch_vecs = Some(Map2::new(dims, picks.len(), vals));
    seq.focus = ((gh * 38 / 100).min(gh.saturating_sub(1)), (gw * 15 / 100).min(gw.saturating_sub(1)));
    let layers = v.layers();
    seq.attn_layer = layers / 2;
    let mut to_class = Vec::new();
    let mut last_norms = Vec::new();
    let out = v
        .forward(&px.values, px.height, px.width, Focus::Patch(seq.focus.0, seq.focus.1), |l| {
            m.stream.push((l.norms.iter().map(|x| x * x).sum::<f32>() / l.norms.len().max(1) as f32).sqrt() / (d as f32).sqrt());
            last_norms = l.norms.clone();
            let heads = l.to_prefix.len().max(1);
            to_class.push(l.to_prefix.iter().sum::<f32>() / heads as f32);
            if l.layer == layers / 2 {
                let np = l.norms.len();
                let avg: Vec<f32> = (0..np).map(|i| (0..heads).map(|h| l.heads[h * np + i]).sum::<f32>() / heads as f32).collect();
                seq.patch_attn = Some(heat(gw, gh, avg.iter().map(|x| x.sqrt()).collect()));
            }
            p.set(0.15 + 0.75 * (l.layer + 1) as f32 / l.layers as f32, crate::lang::trf("Encoder layer {} of {}", &[&(l.layer + 1), &l.layers]));
        })
        .map_err(|e| e.to_string())?;
    let pooled = if out.embeds.is_empty() { &out.pooled } else { &out.embeds };
    let dims = 48.min(pooled.len());
    seq.pooled = Some(Map2::new(dims, 1, pooled[..dims].to_vec()));
    // A backbone's last map is smaller than the patch grid: use the last block's sizes (drawn on
    // the first stage's grid) instead.
    let pn: Vec<f32> = if v.backbone.is_some() {
        last_norms.clone()
    } else {
        (0..n).map(|i| out.hidden.get((v.prefix + i) * d..(v.prefix + i + 1) * d).map_or(0.0, |r| r.iter().map(|x| x * x).sum::<f32>().sqrt())).collect()
    };
    seq.pooled_norms = Some(heat(gw, gh, pn));
    seq.answer = match clip {
        Some(c) => {
            let labels = ["a red ring", "a blue square", "a gradient", "a cat", "a city street"];
            let e = modeldive_engine::clip::normalized(&out.embeds);
            let mut scores = Vec::new();
            let mut vecs = vec![e.clone()];
            let mut cosines = Vec::new();
            for l in labels {
                let t = c.label_embedding(l, &["a picture of {}."]).map_err(|e| e.to_string())?;
                let cos = modeldive_engine::clip::dot(&e, &t);
                cosines.push(cos);
                scores.push(cos * c.logit_scale.exp() + c.logit_bias.unwrap_or(0.0));
                vecs.push(t);
            }
            let probs = c.probabilities(&scores);
            // The zero-shot bars and the shared-space map, measured on this model.
            m.top = labels.iter().enumerate().map(|(i, l)| (l.to_string(), scores[i], probs[i])).collect();
            let width = vecs[0].len();
            if vecs.iter().all(|v| v.len() == width) && width > 1 {
                let names: Vec<String> = std::iter::once(crate::lang::tr("the picture")).chain(labels.iter().map(|l| l.to_string())).collect();
                m.sentences = names.into_iter().zip(super::tutorial_data::pca2(&vecs.concat(), vecs.len(), width)).map(|(s, (a, b))| (s, a, b)).collect();
            }
            let best = (0..labels.len()).max_by(|a, b| cosines[*a].total_cmp(&cosines[*b])).unwrap_or(0);
            let worst = (0..labels.len()).min_by(|a, b| cosines[*a].total_cmp(&cosines[*b])).unwrap_or(0);
            m.pool_name = crate::lang::trf("cosine with the picture: {} {}, {} {}", &[&labels[best], &format!("{:.3}", cosines[best]), &labels[worst], &format!("{:.3}", cosines[worst])]);
            let mut order: Vec<usize> = (0..labels.len()).collect();
            order.sort_by(|a, b| probs[*b].total_cmp(&probs[*a]));
            order.iter().take(3).map(|&i| format!("{} {:.0}%", labels[i], probs[i] * 100.0)).collect::<Vec<_>>().join(" · ")
        }
        None if !out.logits.is_empty() => out.top(&v.labels, 3).into_iter().map(|(_, l, pr)| format!("{l} {:.0}%", pr * 100.0)).collect::<Vec<_>>().join(" · "),
        None => crate::lang::trf("class token gave the extra tokens {}% of its attention on average", &[&format!("{:.0}", to_class.iter().sum::<f32>() / to_class.len().max(1) as f32 * 100.0)]),
    };
    m.seq = Some(seq);
    m.seconds = started.elapsed().as_secs_f64();
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bins_keep_the_total() {
        let row = [0.1f32, 0.2, 0.3, 0.4, 0.0, 0.0, 0.5];
        let b = bin(&row, 3);
        assert_eq!(b.len(), 3);
        assert!((b.iter().sum::<f32>() - row.iter().sum::<f32>()).abs() < 1e-6);
        assert_eq!(bin(&[], 4), vec![0.0; 4]);
    }

    #[test]
    fn heat_spans_the_range() {
        let m = heat(2, 1, vec![0.0, 1.0]);
        assert_eq!(m.px.len(), 2);
        assert_ne!(m.px[0], m.px[1]);
    }

    #[test]
    fn the_clip_is_a_short_wav() {
        let (s, rate) = modeldive_engine::audio::read_wav(CLIP).expect("bundled clip");
        assert_eq!(rate, 16000);
        assert!(s.len() > 16000 && s.len() < 16000 * 5);
    }

    fn local(path: &str) -> Option<std::path::PathBuf> {
        let p = std::path::PathBuf::from(path.replace('~', &std::env::var("HOME").unwrap_or_default()));
        p.exists().then_some(p)
    }

    /// Runs on the local Marian model when it is present.
    #[test]
    fn measures_a_translation() {
        let Some(path) = local("/Volumes/MAC/Development/Personal/Elgeyzawy translation taste/4. System & deployment/model") else { return };
        let s = modeldive_engine::seq2seq::open(&path).expect("open");
        let m = measure_translation(&s, &Progress::default()).expect("measure");
        let seq = m.seq.as_ref().expect("seq");
        eprintln!("translation: {:?} {:?}", seq.answer, seq.output.iter().map(|o| (&o.text, o.p, o.special)).collect::<Vec<_>>());
        assert!(m.has_attention());
        assert!(seq.output.len() > 2 && seq.output.last().is_some_and(|t| t.special));
        assert_eq!(seq.cross.len(), seq.output.len() * m.tokens.len());
        assert!(!m.top.is_empty() && m.points.len() > 4 && m.stream.len() > 1);
    }

    /// Runs on the local speech model when it is present (a few seconds of audio).
    #[test]
    fn measures_speech() {
        let Some(root) = local("~/.cache/huggingface/hub/models--Systran--faster-whisper-medium/snapshots") else { return };
        let Some(dir) = std::fs::read_dir(&root).ok().and_then(|mut d| d.next()).and_then(|e| e.ok()).map(|e| e.path()) else { return };
        let w = modeldive_engine::whisper::open(&dir).expect("open");
        let m = measure_speech(&w, CLIP, &Progress::default()).expect("measure");
        let seq = m.seq.as_ref().expect("seq");
        eprintln!("speech: {:?} in {:.1}s", seq.answer, m.seconds);
        assert!(seq.answer.to_lowercase().contains("model"));
        assert!(seq.spectro.is_some() && seq.conv.is_some() && m.has_attention());
        assert!(seq.output.iter().filter(|t| t.special).count() >= 4);
        assert_eq!(seq.cross.len(), seq.output.len() * TIME_BINS);
    }

    /// A tiny Qwen2.5-VL vision tower with made-up weights, written as safetensors.
    fn tiny_vit(dir: &std::path::Path) {
        let (d, ff, o) = (16usize, 32usize, 8usize);
        let mut tensors: Vec<(String, Vec<usize>)> = vec![("patch_embed.proj.weight".into(), vec![d, 3, 2, 14, 14])];
        for l in 0..2 {
            let b = format!("blocks.{l}");
            for (name, shape) in [("norm1.weight", vec![d]), ("norm2.weight", vec![d]), ("attn.qkv.weight", vec![3 * d, d]), ("attn.qkv.bias", vec![3 * d]), ("attn.proj.weight", vec![d, d]), ("attn.proj.bias", vec![d]), ("mlp.gate_proj.weight", vec![ff, d]), ("mlp.gate_proj.bias", vec![ff]), ("mlp.up_proj.weight", vec![ff, d]), ("mlp.up_proj.bias", vec![ff]), ("mlp.down_proj.weight", vec![d, ff]), ("mlp.down_proj.bias", vec![d])] {
                tensors.push((format!("{b}.{name}"), shape));
            }
        }
        for (name, shape) in [("merger.ln_q.weight", vec![d]), ("merger.mlp.0.weight", vec![4 * d, 4 * d]), ("merger.mlp.0.bias", vec![4 * d]), ("merger.mlp.2.weight", vec![o, 4 * d]), ("merger.mlp.2.bias", vec![o])] {
            tensors.push((name.into(), shape));
        }
        let mut header = String::from("{");
        let mut body: Vec<u8> = Vec::new();
        let mut seed = 1u32;
        for (k, (name, shape)) in tensors.iter().enumerate() {
            let count: usize = shape.iter().product();
            let start = body.len();
            for _ in 0..count {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let v = if name.contains("norm") || name.contains("ln_q") { 1.0 } else { ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.2 };
                body.extend_from_slice(&v.to_le_bytes());
            }
            let dims: Vec<String> = shape.iter().map(|x| x.to_string()).collect();
            header += &format!("{}\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{}]}}", if k > 0 { "," } else { "" }, dims.join(","), body.len());
        }
        header += "}";
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&body);
        std::fs::create_dir_all(dir).expect("dir");
        std::fs::write(dir.join("model.safetensors"), file).expect("weights");
        let config = format!("{{\"model_type\":\"qwen2_5_vl\",\"hidden_size\":{d},\"num_heads\":2,\"depth\":2,\"intermediate_size\":{ff},\"patch_size\":14,\"temporal_patch_size\":2,\"spatial_merge_size\":2,\"window_size\":112,\"out_hidden_size\":{o},\"fullatt_block_indexes\":[1],\"hidden_act\":\"silu\"}}");
        std::fs::write(dir.join("config.json"), config).expect("config");
    }

    fn check_vision(v: &Vision) {
        let m = measure_vision(v, &Progress::default()).expect("measure");
        let seq = m.seq.as_ref().expect("seq");
        assert_eq!(seq.grid, (16, 16));
        let attn = seq.patch_attn.as_ref().expect("attention");
        assert_eq!((attn.w, attn.h), (16, 16));
        assert!(seq.patch_vecs.is_some() && seq.patch_norms.is_some());
        let pooled = seq.pooled_norms.as_ref().expect("pooled");
        assert_eq!(pooled.w * pooled.h, 64);
        assert_eq!(m.stream.len(), v.layers() + 1);
        assert!(m.picture.is_some());
    }

    #[test]
    fn measures_a_vision_encoder() {
        let dir = std::env::temp_dir().join(format!("modeldive-tiny-vit-{}", std::process::id()));
        tiny_vit(&dir);
        let v = modeldive_engine::vision::open(&dir).expect("open tiny vit");
        check_vision(&v);
        let _ = std::fs::remove_dir_all(&dir);
        // The real encoder, when its card is mounted.
        if let Some(path) = local("/Volumes/SD/video llms/Lance/Qwen2.5-VL-ViT") {
            check_vision(&modeldive_engine::vision::open(&path).expect("open"));
        }
    }
}
