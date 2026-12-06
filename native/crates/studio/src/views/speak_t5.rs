//! Speak with SpeechT5: text plus a speaker x-vector in, a mel spectrogram (written frame by frame
//! by the speech decoder) and HiFi-GAN audio out. Shows the mel growing while it runs, then the
//! waveform, the mel after the post-net, the decoder's cross-attention over the characters (the
//! alignment it learned), and the stop probability per step.

use std::sync::Arc;

use crate::jobs::Stream;
use crate::lang::{mark, tr, trf};
use crate::Ctx;
use modeldive_core::{obj, Json};
use modeldive_engine::speecht5::{Options, SpeechT5, Synthesis};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::media::{c, heat, panel, stage, BLUE, GOLD, MUTED, PINK, TEAL};

pub(crate) enum Ev {
    Mel(Vec<f32>, usize),
    Done(Box<Synthesis>, f64),
    Failed(String),
}

pub struct SpeakT5 {
    pub text: String,
    /// Keep SpeechT5's pre-net dropout at inference (as released); off = fully deterministic.
    pub dropout: bool,
    pub seed: u64,
    /// A speaker x-vector file chosen by the user (else the one shipped next to the model).
    pub speaker_file: Option<String>,
    stream: Option<Stream<Ev>>,
    pub live_mel: Vec<f32>,
    /// The finished mel's picture (keyed by its length), drawn every frame.
    mel_img: Option<(usize, Vec<u32>)>,
    pub steps: usize,
    pub result: Option<Box<Synthesis>>,
    pub took: f64,
    player: Option<std::process::Child>,
    pub saved: Option<String>,
    pub run_next: bool,
}

impl Default for SpeakT5 {
    fn default() -> Self {
        SpeakT5 {
            text: std::env::var("MODELDIVE_SPEAK_TEXT").unwrap_or_else(|_| "Hello! This voice was conditioned on a speaker vector.".into()),
            dropout: std::env::var_os("MODELDIVE_SPEECHT5_DETERMINISTIC").is_none(),
            seed: 0,
            speaker_file: None,
            stream: None,
            live_mel: Vec::new(),
            mel_img: None,
            steps: 0,
            result: None,
            took: 0.0,
            player: None,
            saved: None,
            run_next: false,
        }
    }
}

/// Mel frames (`frames × bins`) as a picture with low bins at the bottom, on a perceptual
/// ramp (night → blue → teal → gold → cream). The range is the 1st..99.5th percentile of the
/// values in decibel-like log units, so a few loud cells do not wash the rest out and silence
/// stays dark rather than clipping (the old min/max + percentile ceiling saturated).
pub(crate) fn mel_image(mel: &[f32], bins: usize, cols: usize) -> Vec<u32> {
    let frames = mel.len() / bins.max(1);
    let cols = cols.max(1);
    let mut img = vec![modeldive_ui::canvas::pixel(c(0x0a0c12)); bins * cols];
    if frames == 0 {
        return img;
    }
    let mut sorted: Vec<f32> = mel[..frames * bins].iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return img;
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let at = |q: f32| sorted[((sorted.len() - 1) as f32 * q) as usize];
    let (lo, hi) = (at(0.01), at(0.995));
    let span = (hi - lo).max(1e-6);
    const RAMP: [u32; 5] = [0x0a0c12, 0x1f3a7a, 0x2aa198, 0xe0b040, 0xfff3d6];
    for f in 0..frames.min(cols) {
        for b in 0..bins {
            let v = ((mel[f * bins + b] - lo) / span).clamp(0.0, 1.0) * (RAMP.len() - 1) as f32;
            let i = (v as usize).min(RAMP.len() - 2);
            img[(bins - 1 - b) * cols + f] = modeldive_ui::canvas::pixel(c(RAMP[i]).mix(c(RAMP[i + 1]), v - i as f32));
        }
    }
    img
}

impl SpeakT5 {
    pub fn busy(&self) -> bool {
        self.stream.is_some()
    }

    fn speaker(&self, m: &SpeechT5) -> Vec<f32> {
        self.speaker_file.as_ref().and_then(|p| modeldive_engine::speecht5::load_speaker(std::path::Path::new(p)).ok()).or_else(|| m.default_speaker.clone()).unwrap_or_default()
    }

    pub fn start(&mut self, model: Arc<SpeechT5>) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
        let text = self.text.clone();
        let spk = self.speaker(&model);
        let o = Options { prenet_dropout: if self.dropout { 0.5 } else { 0.0 }, seed: self.seed, ..Default::default() };
        self.live_mel.clear();
        self.steps = 0;
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    let t0 = std::time::Instant::now();
                    let r = model.synthesize(Ok(&text), &spk, &o, |step, mel| {
                        p.set((step as f32 / 300.0).min(0.9), tr("Speak"));
                        if step % 4 == 0 {
                            send(Ev::Mel(mel.to_vec(), step))
                        } else {
                            true
                        }
                    });
                    send(match r {
                        Ok(s) => Ev::Done(Box::new(s), t0.elapsed().as_secs_f64()),
                        Err(e) => Ev::Failed(e.to_string()),
                    });
                },
                Ev::Failed,
            )
            .named(&tr("Speak")),
        );
    }

    pub fn pump(&mut self, ctx: &mut Ctx) {
        if let Some(p) = &mut self.player {
            if p.try_wait().ok().flatten().is_some() {
                self.player = None;
            }
        }
        let Some(s) = self.stream.as_mut() else { return };
        s.pump();
        let open = s.open;
        for ev in std::mem::take(&mut s.items) {
            match ev {
                Ev::Mel(m, st) => {
                    self.live_mel = m;
                    self.steps = st;
                }
                Ev::Done(r, secs) => {
                    self.steps = r.stop.len();
                    self.result = Some(r);
                    self.took = secs;
                }
                Ev::Failed(e) => ctx.notice = Some((e, 0.0)),
            }
        }
        if !open {
            self.stream = None;
        }
    }

    pub fn play(&mut self) -> bool {
        if let Some(mut p) = self.player.take() {
            let _ = p.kill();
            return false;
        }
        let Some(r) = &self.result else { return false };
        let path = crate::settings::dir().join("speak-last.wav");
        let _ = std::fs::create_dir_all(crate::settings::dir());
        if std::fs::write(&path, modeldive_engine::vits::wav_bytes(&r.waveform, r.sample_rate)).is_err() {
            return false;
        }
        self.player = crate::voice::player(&path).and_then(|mut c| c.spawn().ok());
        self.player.is_some()
    }

    pub fn save(&mut self, path: &str) {
        if let Some(r) = &self.result {
            if std::fs::write(path, modeldive_engine::vits::wav_bytes(&r.waveform, r.sample_rate)).is_ok() {
                self.saved = Some(path.to_string());
            }
        }
    }

    pub fn stop_player(&mut self) {
        if let Some(mut p) = self.player.take() {
            let _ = p.kill();
        }
    }

    pub fn data(&self) -> Json {
        let mut j = obj! { "text" => self.text.clone(), "running" => self.stream.is_some(), "prenet_dropout" => self.dropout, "seed" => self.seed as i64, "speaker_file" => self.speaker_file.clone(), "saved" => self.saved.clone() };
        if let Some(r) = &self.result {
            j.insert("ids", r.ids.clone());
            j.insert("mel_frames", r.frames);
            j.insert("decoder_steps", r.stop.len());
            j.insert("seconds", r.waveform.len() as f64 / r.sample_rate as f64);
            j.insert("sample_rate", r.sample_rate as i64);
            j.insert("synthesis_seconds", self.took);
            j.insert("vocoder", !r.waveform.is_empty());
        }
        j
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, model: Arc<SpeechT5>) {
        self.pump(ctx);
        let (bar, rest) = r.take_top(40.0);
        let bar = crate::components::header::ask_chip(ui, bar);
        let go_w = ui.button_width(&tr("Speak")).max(110.0);
        let (go, field) = bar.take_right(go_w);
        let play_label = if self.player.is_some() { tr("Stop") } else { tr("Play") };
        let pw = ui.button_width(&play_label).max(80.0) + 8.0;
        let (play_r, field) = field.take_right(pw);
        let sw = ui.button_width(&tr("Save WAV…")).max(96.0) + 8.0;
        let (save_r, field) = field.take_right(sw);
        let nat = tr("pre-net dropout");
        let nw = ui.text_width(&nat, 13.0, Font::Regular) + 40.0;
        let (nat_r, field) = field.take_right(nw);
        ui.text_field(id("speak-t5-text"), field.pad(0.0, 3.0, 8.0, 3.0), &mut self.text, &tr("Text to say"));
        ui.checkbox(Rect::new(nat_r.x, nat_r.y + 8.0, nw - 10.0, 24.0), &nat, &mut self.dropout);
        let have = self.result.as_ref().is_some_and(|r| !r.waveform.is_empty());
        if ui.button_enabled(save_r.pad(0.0, 3.0, 8.0, 3.0), &tr("Save WAV…"), ButtonKind::Normal, have) {
            modeldive_ui::request_save("speech.wav");
        }
        if ui.button_enabled(play_r.pad(0.0, 3.0, 8.0, 3.0), &play_label, ButtonKind::Normal, have) {
            self.play();
        }
        let run_next = std::mem::take(&mut self.run_next);
        if self.stream.is_none() && (ui.button_enabled(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Speak"), ButtonKind::Primary, !self.text.trim().is_empty()) || run_next || (self.result.is_none() && std::env::var_os("MODELDIVE_AUTOSTART").is_some())) {
            self.start(model.clone());
        }
        ui.state.rtl = false;
        let res = self.result.as_deref();
        let speaker = if self.speaker_file.is_some() { tr("chosen file") } else if model.default_speaker.is_some() { tr("bundled x-vector") } else { tr("none (zeros)") };
        let items = [
            ("MODEL", format!("SpeechT5 · {}+{} layers", model.layer_count() / 2, model.layer_count() - model.layer_count() / 2)),
            ("SPEAKER", speaker),
            ("VOCODER", if model.vocoder.is_some() { "HiFi-GAN".into() } else { tr("missing") }),
            ("STEPS", if self.steps > 0 { format!("{} × {}", self.steps, model.reduction) } else { "—".into() }),
            ("AUDIO", res.map(|r| format!("{:.2} s", r.waveform.len() as f32 / r.sample_rate as f32)).unwrap_or("—".into())),
            ("MADE IN", res.map(|_| format!("{:.0} ms", self.took * 1000.0)).unwrap_or("—".into())),
        ];
        let status = if self.stream.is_some() { mark("● speaking") } else if res.is_none() { mark("ready") } else if self.player.is_some() { mark("● playing") } else { mark("done") };
        let inner = stage(ui, rest.pad(0.0, 8.0, 0.0, 0.0), &items, &tr(status), self.stream.is_some());
        let bins = model.mel_bins;
        let Some(res) = res.filter(|_| self.stream.is_none()) else {
            ui.state.animating |= self.stream.is_some();
            let a = panel(ui, inner, &tr("MEL SPECTROGRAM · written by the speech decoder, two frames per step"));
            if self.live_mel.is_empty() {
                ui.label_center(a, &tr("type something and press Speak"), 12.0, Font::Mono, c(MUTED));
            } else {
                let cols = (self.live_mel.len() / bins).max(1).max(200);
                ui.canvas.draw_image(&mel_image(&self.live_mel, bins, cols), cols, bins, a, true);
            }
            return;
        };
        let (wave_r, rest) = inner.take_top(inner.h * 0.22);
        let (mel_r, rest) = rest.pad(0.0, 6.0, 0.0, 0.0).take_top(rest.h * 0.42);
        let cols = rest.pad(0.0, 6.0, 0.0, 0.0).columns(2, 6.0);
        let a = panel(ui, wave_r, &tr("WAVEFORM · HiFi-GAN from the mel"));
        let n = res.waveform.len().max(1);
        let w = (a.w as usize).max(1);
        let mid = a.y + a.h / 2.0;
        for x in 0..w {
            let (s0, s1) = (x * n / w, ((x + 1) * n / w).clamp(x * n / w + 1, n));
            if s0 >= res.waveform.len() {
                break;
            }
            let (lo, hi) = res.waveform[s0..s1.min(res.waveform.len())].iter().fold((0f32, 0f32), |(l, h), &v| (l.min(v), h.max(v)));
            ui.canvas.fill_rect(Rect::new(a.x + x as f32, mid - hi * a.h / 2.0, 1.0, ((hi - lo) * a.h / 2.0).max(1.0)), c(BLUE).with_alpha(0.75));
        }
        let a = panel(ui, mel_r, &trf("MEL SPECTROGRAM · {} bands × {} frames, after the post-net", &[&bins, &res.frames]));
        if self.mel_img.as_ref().map(|m| m.0) != Some(res.mel.len()) {
            self.mel_img = Some((res.mel.len(), mel_image(&res.mel, bins, res.frames)));
        }
        if let Some((_, img)) = &self.mel_img {
            ui.canvas.draw_image(img, res.frames.max(1), bins, a, true);
        }
        let a = panel(ui, cols[0], &tr("ALIGNMENT · cross-attention of each decoder step over the characters"));
        let steps = res.stop.len();
        let chars = res.ids.len();
        if steps > 0 && chars > 0 {
            // Characters up, steps across.
            let mut img = vec![0f32; chars * steps];
            for s in 0..steps {
                for ch in 0..chars {
                    img[(chars - 1 - ch) * steps + s] = res.alignment[s * chars + ch];
                }
            }
            ui.canvas.draw_image(&heat(&img, c(PINK), 0.6), steps, chars, a, false);
        }
        let a = panel(ui, cols[1], &tr("STOP · probability the speech is over, per step (stops at 0.5)"));
        let n = steps.max(1) as f32;
        for (i, p) in res.stop.iter().enumerate() {
            let h = p.clamp(0.0, 1.0) * a.h;
            ui.canvas.fill_rect(Rect::new(a.x + i as f32 / n * a.w, a.bottom() - h, (a.w / n).max(1.0), h.max(1.0)), c(if *p >= 0.5 { GOLD } else { TEAL }));
        }
        ui.canvas.fill_rect(Rect::new(a.x, a.bottom() - a.h * 0.5, a.w, 1.0), c(MUTED).with_alpha(0.5));
        if let Some(f) = &self.saved {
            ui.label(Rect::new(a.x, a.y, a.w, 16.0), &trf("saved {}", &[f]), 9.5, Font::Mono, c(MUTED));
        }
    }
}
