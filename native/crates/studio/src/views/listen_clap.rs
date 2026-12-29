//! The Listen view for CLAP: zero-shot sound classification (labels typed one per line, each
//! read through a template like "This is a sound of {}.") and audio ↔ text similarity.
//!
//! Shows the 64-band mel the audio tower reads (10 s, repeated to fill), the HTSAT stages'
//! cell sizes (frequency up, time across, as the 256 × 256 folded picture is laid out), the
//! labels ranked by probability with their cosines, and a free text's cosine to the clip.

use std::sync::Arc;

use crate::jobs::Stream;
use crate::lang::{mark, tr, trf};
use crate::Ctx;
use modeldive_core::{obj, Json};
use modeldive_engine::clap::Clap;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::media::{c, heat, panel, stage, BLUE, INK, MUTED, ORANGE, TEAL};

pub const DEFAULT_LABELS: &str = "a dog barking\na person speaking\nmusic\na pure sine tone\npiano chords\nwhite noise\nan alarm beeping\nbirds singing";
pub const DEFAULT_TEMPLATE: &str = "This is a sound of {}.";

/// One clip through CLAP.
pub struct Heard {
    pub path: String,
    pub embedding: Vec<f32>,
    pub frames: usize,
    pub mels: usize,
    pub cut: bool,
    /// The mel picture (bands up, frames across).
    pub picture: Vec<u32>,
    pub stages: Vec<(usize, usize, Vec<u32>)>,
    pub audio_seconds: f64,
    pub seconds: f64,
}

/// The labels scored against a clip, in the labels' order: (label, cosine, probability).
#[derive(Clone, Default)]
pub struct Scored {
    pub labels: Vec<(String, f32, f32)>,
    pub query: Option<(String, f32)>,
    pub seconds: f64,
}

enum Ev {
    Block(usize, usize),
    Heard(Box<Heard>),
    Scored(Scored),
    Failed(String),
}

pub struct ListenClap {
    pub labels: String,
    pub template: String,
    pub query: String,
    stream: Option<Stream<Ev>>,
    pub heard: Option<Box<Heard>>,
    pub scored: Option<Scored>,
    progress: (usize, usize),
}

impl Default for ListenClap {
    fn default() -> Self {
        ListenClap {
            labels: std::env::var("MODELDIVE_CLAP_LABELS").map(|v| v.replace('|', "\n")).unwrap_or_else(|_| DEFAULT_LABELS.into()),
            template: std::env::var("MODELDIVE_CLAP_TEMPLATE").unwrap_or_else(|_| DEFAULT_TEMPLATE.into()),
            query: std::env::var("MODELDIVE_CLAP_TEXT").unwrap_or_default(),
            stream: None,
            heard: None,
            scored: None,
            progress: (0, 0),
        }
    }
}

pub fn label_list(text: &str) -> Vec<String> {
    text.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_string).collect()
}

/// A mel (`frames × mels` dB) as a picture, low bands at the bottom, 1st..99.5th percentile.
fn mel_picture(mel: &[f32], frames: usize, mels: usize) -> Vec<u32> {
    let mut img = vec![0f32; frames * mels];
    for f in 0..frames {
        for b in 0..mels {
            img[(mels - 1 - b) * frames + f] = mel[f * mels + b];
        }
    }
    let mut s: Vec<f32> = img.clone();
    s.sort_by(|a, b| a.total_cmp(b));
    let (lo, hi) = (s[(s.len().max(1) - 1) / 100], s[((s.len().max(1) - 1) as f32 * 0.995) as usize]);
    let v: Vec<f32> = img.iter().map(|v| ((v - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0)).collect();
    heat(&v, c(BLUE), 0.9)
}

/// Score labels (and a free text) against an audio embedding.
pub fn score(model: &Clap, embedding: &[f32], labels: &[String], template: &str, query: &str) -> Result<Scored, String> {
    let t0 = std::time::Instant::now();
    let ranked = model.zero_shot(embedding, labels, template).map_err(|e| e.to_string())?;
    let scale = model.logit_scale_a.exp();
    let labels = ranked.into_iter().map(|(l, g, p)| (l, g / scale, p)).collect();
    let query = if query.trim().is_empty() {
        None
    } else {
        let (t, _) = model.text_embed(query.trim()).map_err(|e| e.to_string())?;
        Some((query.trim().to_string(), modeldive_engine::clip::dot(embedding, &t)))
    };
    Ok(Scored { labels, query, seconds: t0.elapsed().as_secs_f64() })
}

/// Hear one clip (48 kHz) through the audio tower.
pub fn hear(model: &Clap, path: &str, samples: &[f32], on_block: &mut dyn FnMut(usize, usize)) -> Result<Heard, String> {
    let out = model.audio(samples, on_block).map_err(|e| e.to_string())?;
    let f = &out.features;
    let picture = mel_picture(&f.data[..f.frames * f.mels], f.frames, f.mels);
    let stages = out
        .stages
        .iter()
        .map(|(h, w, norms)| {
            let lo = norms.iter().cloned().fold(f32::MAX, f32::min);
            let hi = norms.iter().cloned().fold(f32::MIN, f32::max);
            let v: Vec<f32> = norms.iter().map(|x| (x - lo) / (hi - lo).max(1e-6)).collect();
            (*w, *h, heat(&v, c(TEAL), 1.0))
        })
        .collect();
    Ok(Heard { path: path.to_string(), embedding: out.embedding, frames: f.frames, mels: f.mels, cut: f.cut, picture, stages, audio_seconds: samples.len() as f64 / model.sample_rate as f64, seconds: out.seconds })
}

impl ListenClap {
    pub fn busy(&self) -> bool {
        self.stream.is_some()
    }

    pub fn stop(&self) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
    }

    /// Hear `path` (unless already heard) and score the labels.
    pub fn start(&mut self, model: Arc<Clap>, path: &str) {
        self.stop();
        let cached = self.heard.as_ref().filter(|h| h.path == path).map(|h| h.embedding.clone());
        if cached.is_none() {
            self.heard = None;
        }
        let path = path.to_string();
        let (labels, template, query) = (label_list(&self.labels), self.template.clone(), self.query.clone());
        self.progress = (0, model.depths().iter().sum());
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    let emb = match cached {
                        Some(e) => e,
                        None => {
                            p.set(0.05, tr("Decoding the audio"));
                            let samples = match modeldive_engine::audio::load_rate(std::path::Path::new(&path), model.sample_rate) {
                                Ok(s) => s,
                                Err(e) => {
                                    send(Ev::Failed(e.to_string()));
                                    return;
                                }
                            };
                            match hear(&model, &path, &samples, &mut |d, n| {
                                p.set(0.1 + 0.7 * d as f32 / n.max(1) as f32, trf("Audio block {} of {}", &[&d, &n]));
                                send(Ev::Block(d, n));
                            }) {
                                Ok(h) => {
                                    let e = h.embedding.clone();
                                    send(Ev::Heard(Box::new(h)));
                                    e
                                }
                                Err(e) => {
                                    send(Ev::Failed(e));
                                    return;
                                }
                            }
                        }
                    };
                    p.set(0.85, tr("Reading the labels"));
                    send(match score(&model, &emb, &labels, &template, &query) {
                        Ok(s) => Ev::Scored(s),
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
                Ev::Block(d, n) => self.progress = (d, n),
                Ev::Heard(h) => self.heard = Some(h),
                Ev::Scored(s) => self.scored = Some(s),
                Ev::Failed(e) => ctx.notice = Some((e, 0.0)),
            }
        }
        if !open {
            self.stream = None;
        }
    }

    pub fn set(&mut self, args: &Json) {
        if let Some(l) = args.get("labels") {
            if let Some(s) = l.as_str() {
                self.labels = s.replace('|', "\n");
            } else if let Some(a) = l.as_array() {
                self.labels = a.iter().filter_map(Json::as_str).collect::<Vec<_>>().join("\n");
            }
        }
        if let Some(t) = args.get("template").and_then(Json::as_str) {
            self.template = t.to_string();
        }
        if let Some(t) = args.get("text").and_then(Json::as_str) {
            self.query = t.to_string();
        }
    }

    pub fn data(&self) -> Json {
        let mut j = obj! { "running" => self.stream.is_some(), "template" => self.template.clone(), "labels_given" => Json::from(label_list(&self.labels)), "text" => self.query.clone() };
        if let Some(h) = &self.heard {
            j.insert("frames", h.frames);
            j.insert("cut_to_10s", h.cut);
            j.insert("embedding_size", h.embedding.len());
            j.insert("seconds_audio", h.audio_seconds);
            j.insert("seconds_audio_tower", h.seconds);
        }
        if let Some(s) = &self.scored {
            let mut order: Vec<usize> = (0..s.labels.len()).collect();
            order.sort_by(|a, b| s.labels[*b].2.total_cmp(&s.labels[*a].2));
            j.insert("ranked", Json::Array(order.iter().map(|&i| obj! { "label" => s.labels[i].0.clone(), "cosine" => s.labels[i].1 as f64, "probability" => s.labels[i].2 as f64 }).collect()));
            if let Some((t, v)) = &s.query {
                j.insert("similarity", obj! { "text" => t.clone(), "cosine" => *v as f64 });
            }
        }
        j
    }

    pub fn context(&self) -> String {
        let Some(s) = &self.scored else { return String::new() };
        let mut order: Vec<usize> = (0..s.labels.len()).collect();
        order.sort_by(|a, b| s.labels[*b].2.total_cmp(&s.labels[*a].2));
        let l: Vec<String> = order.iter().take(5).map(|&i| format!("{} {:.0}% (cos {:.2})", s.labels[i].0, s.labels[i].2 * 100.0, s.labels[i].1)).collect();
        let mut out = format!("CLAP zero-shot labels (template \"{}\"): {}. ", self.template, l.join(", "));
        if let Some((t, v)) = &s.query {
            out.push_str(&format!("Cosine to \"{t}\": {v:.3}. "));
        }
        out
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, model: &Arc<Clap>, path: &str) {
        self.pump(ctx);
        let h = self.heard.as_deref();
        let items = [
            (mark("Model"), model.describe()),
            (mark("Audio"), h.map(|h| format!("{:.1} s{}", h.audio_seconds, if h.cut { " → 10 s" } else { "" })).unwrap_or("—".into())),
            ("MEL", h.map(|h| format!("{} × {}", h.frames, h.mels)).unwrap_or("—".into())),
            (mark("Task"), tr(mark("ZERO-SHOT LABELS"))),
            (mark("Took"), h.map(|h| format!("{:.0} ms", h.seconds * 1000.0)).unwrap_or("—".into())),
        ];
        let status = if self.stream.is_some() { mark("● listening") } else if self.scored.is_none() { mark("ready") } else { mark("done") };
        let inner = stage(ui, r, &items, &tr(status), self.stream.is_some());
        if self.stream.is_some() {
            ui.state.animating = true;
            let (d, n) = self.progress;
            ui.canvas.fill_rect(Rect::new(inner.x, inner.y, inner.w * d as f32 / n.max(1) as f32, 3.0), c(ORANGE));
        }
        let (left, right) = inner.take_left((inner.w * 0.3).clamp(220.0, 340.0));
        // Labels, template, free text.
        let p = panel(ui, left.pad(0.0, 0.0, 8.0, 0.0), &tr("LABELS · one per line"));
        let (area, rest) = p.take_top((p.h - 120.0).max(80.0));
        ui.text_area(id("clap-labels"), area, &mut self.labels, &tr("a dog barking"));
        let (lt, rest) = rest.pad(0.0, 6.0, 0.0, 0.0).take_top(16.0);
        ui.label(lt, &tr("TEMPLATE · {} is the label"), 9.5, Font::Bold, c(MUTED));
        let (tf, rest) = rest.take_top(28.0);
        ui.text_field(id("clap-template"), tf, &mut self.template, DEFAULT_TEMPLATE);
        let (qt, rest) = rest.pad(0.0, 6.0, 0.0, 0.0).take_top(16.0);
        ui.label(qt, &tr("SIMILARITY · any text against the clip"), 9.5, Font::Bold, c(MUTED));
        let (qf, rest) = rest.take_top(28.0);
        let enter = ui.text_field(id("clap-query"), qf, &mut self.query, &tr("e.g. rain on a window"));
        let (btn, _) = rest.pad(0.0, 6.0, 0.0, 0.0).take_top(28.0);
        let can = !path.is_empty() && !label_list(&self.labels).is_empty() && self.stream.is_none();
        if (ui.button_enabled(btn, &tr("Score labels"), ButtonKind::Normal, can) || (enter && can)) && can {
            self.start(model.clone(), path);
        }
        // The mel, the stages, the ranking.
        let right = right.pad(0.0, 0.0, 0.0, 0.0);
        let (top, rest) = right.take_top((right.h * 0.3).max(110.0));
        let a = panel(ui, top, &tr("WHAT IT HEARS · 64 mel bands in dB every 10 ms, the clip repeated to fill 10 s"));
        let h = self.heard.as_deref();
        match h {
            Some(h) => ui.canvas.draw_image(&h.picture, h.frames.max(1), h.mels.max(1), a, true),
            None => ui.label_center(a, &tr("choose a recording and press Listen"), 12.0, Font::Mono, c(MUTED)),
        }
        let (mid, bottom) = rest.pad(0.0, 6.0, 0.0, 0.0).take_top(rest.h * 0.62);
        self.draw_ranking(ui, mid);
        let a = panel(ui, bottom.pad(0.0, 6.0, 0.0, 0.0), &tr("HTSAT STAGES · each cell's size after the stage (the folded 256 × 256 picture: four 2.5 s strips stacked)"));
        if let Some(h) = h {
            let cols = a.columns(h.stages.len().max(1), 8.0);
            for (k, (w, hh, img)) in h.stages.iter().enumerate() {
                let s = cols[k].w.min(cols[k].h - 14.0).max(4.0);
                ui.canvas.draw_image(img, *w, *hh, Rect::new(cols[k].x, cols[k].y, s, s), false);
                ui.label(Rect::new(cols[k].x, cols[k].y + s + 1.0, cols[k].w, 12.0), &format!("{w} × {hh}"), 9.0, Font::Mono, c(MUTED));
            }
        }
    }

    fn draw_ranking(&self, ui: &mut Ui, r: Rect) {
        let a = panel(ui, r, &tr("ZERO-SHOT · softmax over the labels of cosine × the learned scale"));
        let Some(s) = &self.scored else {
            ui.label_center(a, &tr("type labels, choose a recording and press Listen"), 12.0, Font::Mono, c(MUTED));
            return;
        };
        let mut order: Vec<usize> = (0..s.labels.len()).collect();
        order.sort_by(|x, y| s.labels[*y].2.total_cmp(&s.labels[*x].2));
        let (rows_r, foot) = a.take_top(a.h - 20.0);
        let rh = (rows_r.h / order.len().max(1) as f32).clamp(12.0, 24.0);
        for (k, &i) in order.iter().enumerate() {
            let y = rows_r.y + k as f32 * rh;
            if y + rh > rows_r.bottom() + 1.0 {
                break;
            }
            let (label, cos, p) = &s.labels[i];
            let lw = (rows_r.w * 0.36).min(240.0);
            ui.label(Rect::new(rows_r.x, y, lw, rh), label, 11.5, Font::Regular, c(INK));
            let bar = Rect::new(rows_r.x + lw, y + rh * 0.25, rows_r.w - lw - 120.0, rh * 0.5);
            ui.canvas.fill_rect(bar, c(INK).with_alpha(0.08));
            ui.canvas.fill_rect(Rect::new(bar.x, bar.y, bar.w * p.clamp(0.0, 1.0), bar.h), c(if k == 0 { ORANGE } else { BLUE }));
            ui.label_right(Rect::new(rows_r.x, y, rows_r.w, rh), &format!("{:.1}% · cos {:.3}", p * 100.0, cos), 10.0, Font::Mono, c(MUTED));
        }
        let note = match &s.query {
            Some((t, v)) => trf("“{}” · cosine {} to the clip", &[t, &format!("{v:.3}")]),
            None => trf("{} labels scored in {} ms", &[&s.labels.len(), &format!("{:.0}", s.seconds * 1000.0)]),
        };
        ui.label(foot, &note, 10.5, Font::Mono, c(TEAL));
    }
}
