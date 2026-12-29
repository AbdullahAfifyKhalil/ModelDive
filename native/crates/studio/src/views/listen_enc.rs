//! The Listen view for audio encoders run by `engine::audio_model`: wav2vec 2.0 / HuBERT / WavLM
//! (CTC speech recognition with the character each 20 ms frame emits, classification, embeddings)
//! and the Audio Spectrogram Transformer (sound classes from a filter-bank picture).
//!
//! Look inside: each layer's frame sizes over time, the chosen layer's attention from one query
//! frame (CTC models) or from the class token over the patch grid (AST).

use std::sync::Arc;

use crate::lang::{mark, tr, trf};
use modeldive_core::{obj, Json};
use modeldive_engine::audio_model::{self, AudioModel};
use modeldive_ui::canvas::{pixel, Rect};
use modeldive_ui::{Font, Ui};

use super::media::{c, heat, panel, stage, BLUE, GOLD, INK, MUTED, ORANGE, PINK, TEAL};
use crate::jobs::Stream;
use crate::Ctx;

/// What one run found.
#[derive(Default, Clone)]
pub struct Heard {
    pub task: &'static str,
    pub frames: usize,
    pub frame_seconds: f32,
    pub text: String,
    pub words: Vec<modeldive_engine::speech::Word>,
    /// Per frame: the top three (token text, probability), the first being what it emits.
    pub frame_top: Vec<Vec<(String, f32)>>,
    /// Per frame: whether its choice starts a new character (not blank, not a repeat).
    pub emits: Vec<bool>,
    pub labels: Vec<(String, f32)>,
    /// The last layer's scores (CTC: frames × letters, else one row) and what they stand for;
    /// whether each label has its own yes or no.
    pub logits: Vec<f32>,
    pub classes: Vec<String>,
    pub multi: bool,
    pub pooled: Vec<f32>,
    /// Per layer: each frame's size (CTC models) or each patch's (AST).
    pub layer_norms: Vec<Vec<f32>>,
    /// Query frames whose attention was kept, and per layer `rows × frames` (heads averaged).
    pub rows: Vec<usize>,
    pub attention: Vec<Vec<f32>>,
    /// AST: the input picture (frames × bins, normalised), its frames with sound, the patch grid and the class token's attention per layer.
    pub picture: Option<(usize, usize, Vec<u32>)>,
    pub grid: (usize, usize),
    pub seconds: f64,
}

enum Ev {
    Loaded(Arc<Vec<f32>>),
    Layer(usize, usize),
    Done(Box<Heard>),
    Failed(String),
}

#[derive(Default)]
pub struct ListenEnc {
    stream: Option<Stream<Ev>>,
    pub samples: Option<Arc<Vec<f32>>>,
    pub heard: Option<Box<Heard>>,
    progress: (usize, usize),
    /// The chosen query row (index into `rows`).
    query: usize,
    hover_frame: Option<usize>,
    /// Cached pictures: (layer, query) → the layer map and the attention strip.
    maps: Option<((usize, usize), Vec<u32>, Vec<u32>)>,
}

fn mean_heads(probs: &[f32], heads: usize, rows: usize, frames: usize) -> Vec<f32> {
    let mut m = vec![0f32; rows * frames];
    if probs.len() < heads * rows * frames {
        return m;
    }
    for h in 0..heads {
        for (a, b) in m.iter_mut().zip(&probs[h * rows * frames..(h + 1) * rows * frames]) {
            *a += b / heads as f32;
        }
    }
    m
}

/// Run an audio encoder over a file (also used by the Live audio style and the Benchmark).
pub fn hear(model: &AudioModel, samples: &[f32], on_layer: &mut dyn FnMut(usize, usize)) -> Result<Heard, String> {
    let t0 = std::time::Instant::now();
    let mut h = Heard { task: model.task(), ..Default::default() };
    match model {
        AudioModel::Speech(s) => {
            let est = samples.len() / s.hop().max(1);
            let want = est.clamp(1, 48);
            let rows: Vec<usize> = (0..want).map(|i| i * est.max(1) / want).collect();
            let layers = s.layer_count();
            let out = s.forward(samples, &rows, |l, _| on_layer(l, layers)).map_err(|e| e.to_string())?;
            let n = out.frames;
            h.frames = n;
            h.frame_seconds = s.frame_seconds();
            h.rows = rows.into_iter().filter(|&r| r < n).collect();
            h.attention = out.attention.iter().map(|p| mean_heads(p, s.heads, h.rows.len(), n)).collect();
            h.layer_norms = out.hidden_states.iter().skip(1).map(|x| modeldive_engine::nn::row_norms(x, s.hidden)).collect();
            h.pooled = out.pooled.clone();
            h.logits = out.logits.clone();
            h.classes = if s.task() == "ctc" { (0..out.classes).map(|i| s.token_text(i as u32)).collect() } else { s.labels().to_vec() };
            match s.task() {
                "ctc" => {
                    let ctc = s.ctc_decode(&out);
                    let v = out.classes;
                    for t in 0..n {
                        let top = audio_model::top_k(&out.logits[t * v..(t + 1) * v], 3, false);
                        h.frame_top.push(top.iter().map(|(i, p)| (s.token_text(*i as u32), *p)).collect());
                        let id = ctc.frame_ids[t];
                        h.emits.push(s.token_text(id) != "·" && (t == 0 || ctc.frame_ids[t - 1] != id));
                    }
                    h.text = ctc.text;
                    h.words = ctc.words;
                }
                "classify" => h.labels = audio_model::top_k(&out.logits, 8, false).into_iter().map(|(i, p)| (s.labels()[i].clone(), p)).collect(),
                _ => {}
            }
        }
        AudioModel::Ast(a) => {
            let layers = a.layer_count();
            let out = a.forward(samples, |l| on_layer(l, layers)).map_err(|e| e.to_string())?;
            h.frames = out.audio_frames;
            h.frame_seconds = 0.01;
            h.grid = (a.f_dim, a.t_dim);
            h.attention = out.cls_attention.clone();
            h.labels = audio_model::top_k(&out.logits, 8, true).into_iter().map(|(i, p)| (a.labels.get(i).cloned().unwrap_or_default(), p)).collect();
            h.pooled = out.pooled.clone();
            h.logits = out.logits.clone();
            h.classes = a.labels.clone();
            h.multi = true;
            // The picture: bins up, time across, only the frames with sound.
            let (bins, shown) = (a.mel_bins, out.audio_frames.clamp(1, a.max_length));
            let lo = out.input.iter().cloned().fold(f32::MAX, f32::min);
            let hi = out.input.iter().cloned().fold(f32::MIN, f32::max);
            let mut img = vec![0u32; bins * shown];
            for f in 0..shown {
                for b in 0..bins {
                    let v = ((out.input[f * bins + b] - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0);
                    img[(bins - 1 - b) * shown + f] = pixel(c(0x0a0c12).mix(c(BLUE), v * 0.8).mix(c(GOLD), v.powi(3)));
                }
            }
            h.picture = Some((shown, bins, img));
        }
        _ => return Err(tr("This view listens with speech and sound models; text to speech is in Speak.")),
    }
    h.seconds = t0.elapsed().as_secs_f64();
    Ok(h)
}

impl ListenEnc {
    /// Follow the frame nearest `seconds` in the attention panel.
    pub fn follow(&mut self, seconds: f32) {
        if let Some(h) = &self.heard {
            let f = (seconds / h.frame_seconds.max(1e-6)) as usize;
            self.query = h.rows.iter().enumerate().min_by_key(|(_, &r)| r.abs_diff(f)).map(|(i, _)| i).unwrap_or(0);
        }
    }

    pub fn busy(&self) -> bool {
        self.stream.is_some()
    }

    pub fn stop(&self) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
    }

    pub fn start(&mut self, model: Arc<AudioModel>, path: &str) {
        self.stop();
        self.heard = None;
        self.maps = None;
        self.progress = (0, model.layers());
        let path = std::path::PathBuf::from(path);
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    p.set(0.05, tr("Decoding the audio"));
                    let samples = match modeldive_engine::audio::load(&path) {
                        Ok(s) => Arc::new(s),
                        Err(e) => {
                            send(Ev::Failed(e.to_string()));
                            return;
                        }
                    };
                    send(Ev::Loaded(samples.clone()));
                    let r = hear(&model, &samples, &mut |l, n| {
                        p.set(0.1 + 0.85 * (l + 1) as f32 / n.max(1) as f32, trf("Encoder layer {} of {}", &[&(l + 1), &n]));
                        send(Ev::Layer(l, n));
                    });
                    send(match r {
                        Ok(h) => Ev::Done(Box::new(h)),
                        Err(e) => Ev::Failed(e),
                    });
                },
                Ev::Failed,
            )
            .named(&tr("Listen")),
        );
    }

    fn pump(&mut self, ctx: &mut Ctx) {
        let Some(s) = self.stream.as_mut() else { return };
        s.pump();
        let open = s.open;
        for ev in std::mem::take(&mut s.items) {
            match ev {
                Ev::Loaded(s) => self.samples = Some(s),
                Ev::Layer(l, n) => self.progress = (l + 1, n),
                Ev::Done(h) => {
                    self.query = h.rows.len() / 2;
                    self.heard = Some(h);
                }
                Ev::Failed(e) => ctx.notice = Some((e, 0.0)),
            }
        }
        if !open {
            self.stream = None;
        }
    }

    pub fn data(&self) -> Json {
        let Some(h) = &self.heard else { return obj! { "running" => self.stream.is_some() } };
        let words: Vec<Json> = h.words.iter().map(|w| obj! { "text" => w.text.clone(), "start" => w.start as f64, "end" => w.end as f64, "confidence" => w.confidence as f64 }).collect();
        let labels: Vec<Json> = h.labels.iter().map(|(l, p)| obj! { "label" => l.clone(), "probability" => *p as f64 }).collect();
        let frames: Vec<Json> = h.frame_top.iter().take(1500).map(|t| Json::from(t.first().map(|x| x.0.clone()).unwrap_or_default())).collect();
        obj! {
            "running" => self.stream.is_some(), "task" => h.task, "frames" => h.frames, "frame_seconds" => h.frame_seconds as f64,
            "text" => h.text.clone(), "words" => Json::Array(words), "labels" => Json::Array(labels), "frame_tokens" => Json::Array(frames),
            "embedding_size" => h.pooled.len(), "seconds" => h.seconds,
        }
    }

    pub fn context(&self) -> String {
        let Some(h) = &self.heard else { return String::new() };
        let mut s = String::new();
        if !h.text.is_empty() {
            let words: Vec<String> = h.words.iter().take(40).map(|w| format!("{}@{:.2}s {:.0}%", w.text, w.start, w.confidence * 100.0)).collect();
            s.push_str(&format!("CTC transcript: \"{}\". Words: {}. ", h.text, words.join(" ")));
        }
        if !h.labels.is_empty() {
            let l: Vec<String> = h.labels.iter().take(5).map(|(l, p)| format!("{l} {:.0}%", p * 100.0)).collect();
            s.push_str(&format!("Top sound labels: {}. ", l.join(", ")));
        }
        s
    }

    /// The stage under the bar of the Listen view.
    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, model: &AudioModel) {
        self.pump(ctx);
        let secs = self.samples.as_ref().map(|s| s.len() as f32 / 16000.0).unwrap_or(0.0);
        let h = self.heard.as_deref();
        let items = [
            (mark("Model"), model.arch()),
            (mark("Layers"), model.layers().to_string()),
            (mark("Audio"), if secs > 0.0 { format!("{secs:.1} s") } else { "—".into() }),
            (mark("Frames"), h.map(|h| h.frames.to_string()).unwrap_or("—".into())),
            (mark("Task"), tr(match model.task() {
                "asr" => mark("speech to text (CTC)"),
                "classify" => mark("SOUND CLASSES"),
                _ => mark("EMBEDDING"),
            })),
            (mark("Took"), h.map(|h| format!("{:.0} ms", h.seconds * 1000.0)).unwrap_or("—".into())),
        ];
        let status = if self.stream.is_some() { mark("● listening") } else if h.is_none() { mark("ready") } else { mark("done") };
        let inner = stage(ui, r, &items, &tr(status), self.stream.is_some());
        if self.stream.is_some() {
            ui.state.animating = true;
            let (l, n) = self.progress;
            let bar = Rect::new(inner.x, inner.y, inner.w * l as f32 / n.max(1) as f32, 3.0);
            ui.canvas.fill_rect(bar, c(ORANGE));
        }
        let (top, rest) = inner.take_top((inner.h * 0.36).max(130.0));
        self.draw_top(ui, top);
        let (mid, bottom) = rest.pad(0.0, 8.0, 0.0, 0.0).take_top((rest.h * 0.3).max(70.0));
        self.draw_result(ui, mid);
        let cols = bottom.pad(0.0, 6.0, 0.0, 0.0).columns(3, 6.0);
        self.draw_inside(ui, ctx, cols[0], cols[1]);
        self.draw_side(ui, cols[2]);
    }

    /// Waveform (or AST's filter-bank picture) with the CTC frame strip under it.
    fn draw_top(&mut self, ui: &mut Ui, r: Rect) {
        let h = self.heard.as_deref();
        if let Some((w, bins, img)) = h.and_then(|h| h.picture.as_ref()) {
            ui.label(Rect::new(r.x, r.y, r.w, 16.0), &tr("WHAT IT HEARS · 128 filter-bank bands every 10 ms, as AST reads them"), 9.5, Font::Bold, c(MUTED));
            let img_r = Rect::new(r.x, r.y + 20.0, r.w, r.h - 24.0);
            ui.canvas.draw_image(img, *w, *bins, img_r, true);
            return;
        }
        let ctc = h.is_some_and(|h| !h.frame_top.is_empty());
        ui.label(Rect::new(r.x, r.y, r.w, 16.0), &tr("WHAT IT HEARS · the waveform and, for CTC, the character each 20 ms frame emits"), 9.5, Font::Bold, c(MUTED));
        let strip_h = if ctc { 46.0 } else { 0.0 };
        let wave_r = Rect::new(r.x, r.y + 20.0, r.w, r.h - 24.0 - strip_h);
        let Some(s) = &self.samples else {
            ui.label_center(wave_r, &tr("choose a recording and press Listen"), 12.0, Font::Mono, c(MUTED));
            return;
        };
        let n = s.len().max(1);
        let cols = (wave_r.w as usize).max(1);
        // Words behind the waveform.
        if let Some(h) = h {
            let secs = n as f32 / 16000.0;
            for w in &h.words {
                let x0 = wave_r.x + w.start / secs * wave_r.w;
                let x1 = wave_r.x + w.end / secs * wave_r.w;
                ui.canvas.fill_rect(Rect::new(x0, wave_r.y, (x1 - x0).max(1.0), wave_r.h), c(GOLD).with_alpha(0.08 + 0.12 * w.confidence));
            }
        }
        for x in 0..cols {
            let (a, b) = (x * n / cols, ((x + 1) * n / cols).min(n));
            let amp = s[a..b.max(a + 1).min(n)].iter().fold(0f32, |m, v| m.max(v.abs()));
            let hh = (amp * wave_r.h).min(wave_r.h);
            ui.canvas.fill_rect(Rect::new(wave_r.x + x as f32, wave_r.y + (wave_r.h - hh) / 2.0, 1.0, hh.max(1.0)), c(BLUE).with_alpha(0.7));
        }
        let Some(h) = h.filter(|_| ctc) else { return };
        let strip = Rect::new(r.x, wave_r.bottom() + 4.0, r.w, strip_h - 4.0);
        let fw = strip.w / h.frames.max(1) as f32;
        let (mut hover, mut free) = (None, f32::MIN);
        for (t, top) in h.frame_top.iter().enumerate() {
            let (tok, p) = top.first().cloned().unwrap_or_default();
            let cell = Rect::new(strip.x + t as f32 * fw, strip.y, fw.max(1.0), 14.0);
            let blank = tok == "·";
            let col = if blank { c(INK).with_alpha(0.06 + 0.1 * p) } else { c(ORANGE).with_alpha(0.3 + 0.7 * p) };
            ui.canvas.fill_rect(cell, col);
            // A letter that would lie on the one before is left to the tooltip.
            if h.emits.get(t).copied().unwrap_or(false) && cell.x >= free {
                free = cell.x + 8.0;
                let shown = if tok == "|" { "␣".to_string() } else { tok.clone() };
                ui.label(Rect::new(cell.x - 3.0, strip.y + 16.0, 14.0, 14.0), &shown, 10.0, Font::Mono, c(if p < 0.5 { PINK } else { INK }));
            }
            if ui.hover(Rect::new(cell.x, strip.y, fw.max(1.0), strip.h)) {
                hover = Some(t);
                let alts: Vec<String> = top.iter().map(|(t, p)| format!("{} {:.0}%", if t == "|" { "␣" } else { t }, p * 100.0)).collect();
                ui.tip_here(trf("frame {} · {} s · {}", &[&t, &format!("{:.2}", t as f32 * h.frame_seconds), &alts.join(" · ")]));
            }
        }
        if let Some(t) = hover.or(self.hover_frame) {
            ui.canvas.fill_rect(Rect::new(strip.x + t as f32 * fw, wave_r.y, fw.max(1.0), strip.bottom() - wave_r.y), c(PINK).with_alpha(0.5));
        }
        self.hover_frame = hover;
    }

    /// Transcript words (CTC) or the top labels.
    fn draw_result(&self, ui: &mut Ui, r: Rect) {
        let Some(h) = self.heard.as_deref() else { return };
        ui.canvas.fill_rect(Rect::new(r.x, r.y, 3.0, 40.0), c(ORANGE));
        if !h.labels.is_empty() {
            ui.label(Rect::new(r.x + 12.0, r.y, r.w, 20.0), &tr("SOUND CLASSES"), 14.0, Font::Mono, c(INK));
            let rows = h.labels.len().min(((r.h - 26.0) / 18.0).max(1.0) as usize);
            let cols = r.pad(12.0, 26.0, 0.0, 0.0).columns(2, 12.0);
            for (k, (label, p)) in h.labels.iter().take(rows * 2).enumerate() {
                let a = cols[k / rows];
                let y = a.y + (k % rows) as f32 * 18.0;
                ui.label(Rect::new(a.x, y, a.w * 0.5, 16.0), label, 11.5, Font::Regular, c(INK));
                let bar = Rect::new(a.x + a.w * 0.5, y + 4.0, a.w * 0.4, 8.0);
                ui.canvas.fill_rect(bar, c(INK).with_alpha(0.08));
                ui.canvas.fill_rect(Rect::new(bar.x, bar.y, bar.w * p.clamp(0.0, 1.0), bar.h), c(if k == 0 { ORANGE } else { BLUE }));
                ui.label_right(Rect::new(a.x, y, a.w, 16.0), &format!("{:.1}%", p * 100.0), 10.0, Font::Mono, c(MUTED));
            }
            return;
        }
        if h.text.is_empty() && h.task != "asr" {
            ui.label(Rect::new(r.x + 12.0, r.y, r.w, 20.0), &tr("EMBEDDING"), 14.0, Font::Mono, c(INK));
            let size = h.pooled.iter().map(|v| v * v).sum::<f32>().sqrt();
            ui.label(Rect::new(r.x + 12.0, r.y + 24.0, r.w, 16.0), &trf("{} values · size {} · the mean of the last layer over time", &[&h.pooled.len(), &format!("{size:.2}")]), 11.0, Font::Mono, c(MUTED));
            let strip: Vec<f32> = h.pooled.iter().map(|v| v.abs()).collect();
            let img = heat(&strip, c(TEAL), 1.0);
            ui.canvas.draw_image(&img, strip.len().max(1), 1, Rect::new(r.x + 12.0, r.y + 44.0, r.w - 12.0, (r.h - 48.0).max(8.0)), false);
            return;
        }
        ui.label(Rect::new(r.x + 12.0, r.y, r.w, 20.0), &tr("TRANSCRIPT"), 14.0, Font::Mono, c(INK));
        let (mut x, mut y) = (r.x + 12.0, r.y + 26.0);
        for w in &h.words {
            let text = format!("{} ", w.text);
            let tw = ui.text_width(&text, 14.0, Font::Regular).min(r.w - 12.0);
            if y + 20.0 > r.bottom() {
                break;
            }
            if x + tw > r.right() {
                x = r.x + 12.0;
                y += 22.0;
            }
            let b = Rect::new(x, y, tw, 20.0);
            let col = if w.confidence < 0.5 { c(PINK) } else { c(INK).mix(c(TEAL), (1.0 - w.confidence) * 0.8) };
            ui.label(b, &text, 14.0, Font::Regular, col);
            if ui.hover(b) {
                ui.tip_here(trf("“{}” · {}% sure · {}–{} s", &[&w.text, &format!("{:.0}", w.confidence * 100.0), &format!("{:.2}", w.start), &format!("{:.2}", w.end)]));
            }
            x += tw;
        }
    }

    /// Look inside: the layers over time, and attention from a query frame (or AST's class token).
    fn draw_inside(&mut self, ui: &mut Ui, ctx: &mut Ctx, a: Rect, b: Rect) {
        let Some(h) = self.heard.as_deref() else {
            panel(ui, a, &tr("LAYERS"));
            panel(ui, b, &tr("ATTENTION"));
            return;
        };
        let layers = h.attention.len();
        let layer = ctx.ws.layer_in(layers).unwrap_or(layers.saturating_sub(1)).min(layers.saturating_sub(1));
        if h.grid.0 > 0 {
            // AST: the class token's attention over the patch grid, every layer.
            let p = panel(ui, a, &tr("CLASS TOKEN · where each layer looks (frequency up, time across)"));
            let (fd, td) = h.grid;
            let rows = layers.max(1);
            let rh = (p.h / rows as f32).min(28.0);
            for (l, att) in h.attention.iter().enumerate() {
                let mut img = vec![0f32; fd * td];
                for f in 0..fd {
                    for t in 0..td {
                        img[(fd - 1 - f) * td + t] = att.get(f * td + t).copied().unwrap_or(0.0);
                    }
                }
                let px = heat(&img, c(ORANGE), 0.6);
                let cell = Rect::new(p.x + 26.0, p.y + l as f32 * rh, p.w - 26.0, rh - 2.0);
                ui.canvas.draw_image(&px, td, fd, cell, false);
                ui.label(Rect::new(p.x, cell.y, 24.0, rh), &format!("L{l}"), 9.0, Font::Mono, c(if l == layer { ORANGE } else { MUTED }));
                if ui.hover(cell) && ui.input.pressed {
                    ctx.ws.layer = Some(l);
                }
            }
            let p = panel(ui, b, &trf("LAYER {} · class token attention, larger", &[&layer]));
            if let Some(att) = h.attention.get(layer) {
                let mut img = vec![0f32; fd * td];
                for f in 0..fd {
                    for t in 0..td {
                        img[(fd - 1 - f) * td + t] = att.get(f * td + t).copied().unwrap_or(0.0);
                    }
                }
                ui.canvas.draw_image(&heat(&img, c(ORANGE), 0.6), td, fd, p, false);
            }
            return;
        }
        let n = h.frames.max(1);
        let key = (layer, self.query);
        if self.maps.as_ref().map(|m| m.0) != Some(key) {
            // Layers × frames, each row scaled to itself so every layer's shape shows.
            let mut grid = Vec::with_capacity(h.layer_norms.len() * n);
            for row in h.layer_norms.iter().rev() {
                let lo = row.iter().cloned().fold(f32::MAX, f32::min);
                let hi = row.iter().cloned().fold(f32::MIN, f32::max);
                grid.extend(row.iter().map(|v| (v - lo) / (hi - lo).max(1e-6)));
            }
            let layer_map = heat(&grid, c(TEAL), 1.0);
            let att: Vec<f32> = h.attention.get(layer).map(|m| m[self.query.min(h.rows.len().saturating_sub(1)) * n..(self.query.min(h.rows.len().saturating_sub(1)) + 1) * n].to_vec()).unwrap_or_default();
            let strip = heat(&att, c(ORANGE), 0.6);
            self.maps = Some((key, layer_map, strip));
        }
        let p = panel(ui, a, &tr("LAYERS · each frame's size, last layer on top; click a frame to follow it"));
        if let Some((_, map, _)) = &self.maps {
            ui.canvas.draw_image(map, n, h.layer_norms.len().max(1), p, false);
            if let Some(&q) = h.rows.get(self.query) {
                let x = p.x + q as f32 / n as f32 * p.w;
                ui.canvas.fill_rect(Rect::new(x, p.y, 1.5, p.h), c(PINK));
            }
            if ui.hover(p) && ui.input.pressed {
                let f = ((ui.input.mouse.0 - p.x) / p.w * n as f32) as usize;
                self.query = h.rows.iter().enumerate().min_by_key(|(_, &r)| r.abs_diff(f)).map(|(i, _)| i).unwrap_or(0);
            }
        }
        let q = h.rows.get(self.query).copied().unwrap_or(0);
        let p = panel(ui, b, &trf("ATTENTION · layer {} · from frame {} ({} s)", &[&layer, &q, &format!("{:.2}", q as f32 * h.frame_seconds)]));
        let (ctl, p) = p.take_top(22.0);
        let mut lv = layer as f32;
        if ui.slider(modeldive_ui::id("listen-enc-layer"), ctl, &mut lv, 0.0, layers.saturating_sub(1) as f32) {
            ctx.ws.layer = Some(lv.round() as usize);
        }
        if let Some((_, _, strip)) = &self.maps {
            ui.canvas.draw_image(strip, n, 1, Rect::new(p.x, p.y + 4.0, p.w, (p.h - 8.0).max(6.0)), false);
            let x = p.x + q as f32 / n as f32 * p.w;
            ui.canvas.fill_rect(Rect::new(x, p.y, 1.5, p.h), c(PINK));
        }
    }

    fn draw_side(&self, ui: &mut Ui, r: Rect) {
        let Some(h) = self.heard.as_deref() else {
            panel(ui, r, &tr("CONFIDENCE"));
            return;
        };
        if !h.frame_top.is_empty() {
            let a = panel(ui, r, &tr("CONFIDENCE · per frame (orange) and per word"));
            let n = h.frame_top.len().max(2);
            let pts: Vec<(f32, f32)> = h.frame_top.iter().enumerate().map(|(t, top)| (a.x + t as f32 / (n - 1) as f32 * a.w, a.y + (1.0 - top.first().map_or(0.0, |x| x.1)) * (a.h - 16.0))).collect();
            ui.canvas.polyline(&pts, 1.0, c(ORANGE).with_alpha(0.7));
            let mean = h.words.iter().map(|w| w.confidence).sum::<f32>() / h.words.len().max(1) as f32;
            ui.label(Rect::new(a.x, a.bottom() - 14.0, a.w, 14.0), &trf("mean {}% · unsure {}", &[&format!("{:.0}", mean * 100.0), &h.words.iter().filter(|w| w.confidence < 0.5).count()]), 9.0, Font::Mono, c(MUTED));
        } else {
            let a = panel(ui, r, &tr("EMBEDDING"));
            let n = h.pooled.len();
            let side = (n as f32).sqrt().ceil().max(1.0) as usize;
            let mut cells: Vec<f32> = h.pooled.iter().map(|v| v.abs()).collect();
            cells.resize(side * side, 0.0);
            let s = a.w.min(a.h);
            ui.canvas.draw_image(&heat(&cells, c(TEAL), 1.0), side, side, Rect::new(a.x, a.y, s, s), false);
        }
    }
}
