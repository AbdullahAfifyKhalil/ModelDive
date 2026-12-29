//! Speak: text to speech (VITS / MMS-TTS), and Compose for MusicGen (see `compose.rs`). Type text, synthesise it, play it with the system
//! player or save a WAV, and see how it was made: the waveform, its spectrogram, each character's
//! duration laid over time (the alignment), the decoder's input, and the text encoder's attention.

use std::sync::Arc;

use crate::lang::{mark, tr, trf};
use super::View;
use crate::{Ctx, ModelKind};
use modeldive_core::{obj, Json};
use modeldive_engine::audio_model::AudioModel;
use modeldive_engine::vits::{Options, Speech, Vits};
use modeldive_ui::canvas::{pixel, Rect};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::media::{c, heat, loading, panel, stage, BLUE, GOLD, INK, MUTED, ORANGE, PINK, TEAL};
use crate::jobs::Stream;

enum Ev {
    Stage(String),
    Done(Box<Speech>, f64),
    Failed(String),
}

pub struct Speak {
    text: String,
    stream: Option<Stream<Ev>>,
    speech: Option<Box<Speech>>,
    seconds: f64,
    stages: Vec<String>,
    /// Use the model's own noise (varied voice) instead of zero noise (always the same).
    natural: bool,
    rate: f32,
    seed: u64,
    /// Spectrogram picture (frames, bins, pixels), built once per synthesis.
    spectrogram: Option<(usize, usize, Vec<u32>)>,
    latents: Option<(usize, usize, Vec<u32>)>,
    player: Option<std::process::Child>,
    saved: Option<String>,
    run_next: bool,
    layer: usize,
    /// MusicGen's mode.
    pub compose: super::compose::Compose,
    /// SpeechT5's mode.
    pub t5: super::speak_t5::SpeakT5,
}

impl Default for Speak {
    fn default() -> Self {
        Speak {
            text: std::env::var("MODELDIVE_SPEAK_TEXT").unwrap_or_else(|_| "Hello! This voice was made one layer at a time.".into()),
            stream: None,
            speech: None,
            seconds: 0.0,
            stages: Vec::new(),
            natural: false,
            rate: 1.0,
            seed: 0,
            spectrogram: None,
            latents: None,
            player: None,
            saved: None,
            run_next: false,
            layer: 0,
            compose: Default::default(),
            t5: Default::default(),
        }
    }
}

/// A display spectrogram (128 log filter-bank bands, 10 ms frames) of 16 kHz samples.
pub(crate) fn spectrogram(samples: &[f32]) -> (usize, usize, Vec<u32>) {
    let bins = 128;
    let fb = modeldive_engine::ast::fbank(samples, bins);
    let frames = fb.len() / bins;
    let lo = fb.iter().cloned().fold(f32::MAX, f32::min).max(fb.iter().cloned().fold(f32::MIN, f32::max) - 12.0);
    let hi = fb.iter().cloned().fold(f32::MIN, f32::max);
    let mut img = vec![0u32; bins * frames.max(1)];
    for f in 0..frames {
        for b in 0..bins {
            let v = ((fb[f * bins + b] - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0);
            img[(bins - 1 - b) * frames + f] = pixel(c(0x0a0c12).mix(c(BLUE), v * 0.8).mix(c(GOLD), v.powi(3)));
        }
    }
    (frames.max(1), bins, img)
}

impl Speak {
    fn options(&self, model: &Vits) -> Options {
        let base = if self.natural { model.defaults() } else { model.deterministic() };
        Options { speaking_rate: self.rate, seed: self.seed, ..base }
    }

    fn start(&mut self, model: Arc<Vits>) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
        self.stages.clear();
        let text = self.text.clone();
        let options = self.options(&model);
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    p.set(0.1, tr("Reading the text"));
                    let t0 = std::time::Instant::now();
                    let r = model.synthesize(&text, &options, |stage| {
                        p.set(
                            match stage {
                                "text" => 0.3,
                                "durations" => 0.45,
                                "flow" => 0.6,
                                _ => 1.0,
                            },
                            tr("Speak"),
                        );
                        send(Ev::Stage(stage.to_string()));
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

    fn pump(&mut self, ctx: &mut Ctx) {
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
                Ev::Stage(st) => self.stages.push(st),
                Ev::Done(sp, secs) => {
                    self.spectrogram = Some(spectrogram(&sp.waveform));
                    let fs = sp.latents.len() / sp.frames.max(1);
                    // Decoder input: channels up, frames across.
                    let mut grid = vec![0f32; fs * sp.frames];
                    for t in 0..sp.frames {
                        for ch in 0..fs {
                            grid[ch * sp.frames + t] = sp.latents[t * fs + ch].abs();
                        }
                    }
                    self.latents = Some((sp.frames, fs, heat(&grid, c(TEAL), 0.7)));
                    self.speech = Some(sp);
                    self.seconds = secs;
                }
                Ev::Failed(e) => ctx.notice = Some((e, 0.0)),
            }
        }
        if !open {
            self.stream = None;
        }
    }

    /// The last synthesis as a WAV file in the settings folder (for the player).
    fn temp_wav(&self) -> Option<std::path::PathBuf> {
        let sp = self.speech.as_ref()?;
        let path = crate::settings::dir().join("speak-last.wav");
        let _ = std::fs::create_dir_all(crate::settings::dir());
        std::fs::write(&path, modeldive_engine::vits::wav_bytes(&sp.waveform, sp.sample_rate)).ok()?;
        Some(path)
    }

    fn play(&mut self) -> bool {
        if let Some(mut p) = self.player.take() {
            let _ = p.kill();
            return false;
        }
        let Some(path) = self.temp_wav() else { return false };
        self.player = crate::voice::player(&path).and_then(|mut c| c.spawn().ok());
        self.player.is_some()
    }

    fn save(&mut self, path: &str) {
        if let Some(sp) = &self.speech {
            if std::fs::write(path, modeldive_engine::vits::wav_bytes(&sp.waveform, sp.sample_rate)).is_ok() {
                self.saved = Some(path.to_string());
            }
        }
    }
}

impl View for Speak {
    fn name(&self) -> &'static str {
        mark("Speak")
    }
    fn group(&self) -> &'static str {
        mark("Run")
    }
    fn hint(&self) -> &'static str {
        mark("Turn text into speech and see how the voice is made: durations, the decoder's input, the waveform and its spectrogram")
    }
    fn applies(&self, kind: ModelKind) -> bool {
        kind == ModelKind::TextToSpeech
    }
    fn busy(&self) -> bool {
        self.stream.is_some() || self.compose.busy() || self.t5.busy()
    }
    fn reset(&mut self) {
        if let Some(mut p) = self.player.take() {
            let _ = p.kill();
        }
        self.compose.stop_player();
        self.t5.stop_player();
        *self = Speak::default();
    }
    fn save_to(&mut self, _ctx: &mut Ctx, path: &str) {
        self.save(path);
        self.compose.save(path);
        self.t5.save(path);
    }
    fn accepts_drop(&self, path: &str) -> bool {
        let lower = path.to_ascii_lowercase();
        matches!(std::path::Path::new(&lower).extension().and_then(|s| s.to_str()), Some("wav" | "mp3" | "m4a" | "aiff" | "flac" | "ogg" | "aac"))
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        self.compose.continue_from = path.to_string();
    }
    fn apply(&mut self, _ctx: &mut Ctx, target: &crate::workspace::Target) {
        if let Some(p) = &target.prompt {
            self.text = p.clone();
            self.compose.prompt = p.clone();
            self.t5.text = p.clone();
        }
        self.run_next |= target.run;
        self.compose.run_next |= target.run;
        self.t5.run_next |= target.run;
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "text, running, seconds (audio length), sample_rate, ids, characters [{text, start, end (s), frames}], natural, rate, seed, saved.");
        vec![
            A::new("speak", mark("Speak the text"), "Synthesise speech from text with the open text-to-speech model (VITS / MMS-TTS, or SpeechT5 with a speaker x-vector). Zero noise by default, so the same text always gives the same sound.").str("text", "What to say (default: the text in the view).").bool("natural", "Use the model's own noise scales (a more natural, varied voice).").num("rate", "Speaking rate (1 = the model's own).").range(0.25, 4.0).int("seed", "Noise seed when natural (VITS) or the pre-net dropout seed (SpeechT5).").bool("prenet_dropout", "SpeechT5: keep the pre-net dropout at inference (as released; off = fully deterministic).").path("speaker_file", "SpeechT5: a speaker x-vector (JSON array, .npy or raw f32); default the one next to the model.").long().returns("data", data.clone()),
            A::new("play", mark("Play the speech"), "Play (or stop) the last synthesis with the system player.").returns("data", data.clone()),
            A::new("save", mark("Save as WAV"), "Write the last synthesis to a 16-bit WAV file.").path("file", "Where to write it (.wav).").req().returns("data", data.clone()),
            A::new("read", mark("Read the speech"), "The last synthesis: ids, each character's time span and the audio length.").read_only().returns("data", data),
            A::new("compose", mark("Compose music"), "MusicGen: generate music from a text prompt (T5 text encoder, a decoder over EnCodec codebooks with the delay pattern, classifier-free guidance, top-k sampling). The token grid fills while it runs; then play or save it.")
                .str("prompt", "Describe the music (default: the prompt in the view).")
                .num("seconds", "Length of the clip in seconds.").range(0.5, 30.0)
                .num("guidance", "Classifier-free guidance scale (1 = off; MusicGen's default 3).").range(1.0, 10.0)
                .num("temperature", "Sampling temperature.").range(0.1, 2.0)
                .int("top_k", "Sample among the k most likely tokens (250 by default).")
                .int("seed", "Sampling seed (ModelDive's own generator).")
                .bool("greedy", "Always take the most likely token (no sampling).")
                .long()
                .returns("data", crate::catalog::spec::t("object", "prompt, running, step, steps, seconds, sample_rate, frames, codes (codebooks × frames), generation_seconds, real_time_factor, guidance, temperature, top_k, seed, greedy, saved.")),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "speak" => {
                if let Some(t) = args.get("text").and_then(Json::as_str) {
                    self.text = t.to_string();
                }
                if let Some(n) = args.get("natural").and_then(Json::as_bool) {
                    self.natural = n;
                }
                if let Some(r) = args.get("rate").and_then(Json::as_f64) {
                    self.rate = (r as f32).clamp(0.25, 4.0);
                }
                if let Some(s) = args.get("seed").and_then(Json::as_i64) {
                    self.seed = s as u64;
                }
                if let Some(b) = args.get("prenet_dropout").and_then(Json::as_bool) {
                    self.t5.dropout = b;
                }
                if let Some(f) = args.get("speaker_file").and_then(Json::as_str) {
                    self.t5.speaker_file = Some(f.to_string());
                }
                self.t5.text = self.text.clone();
                self.t5.seed = self.seed;
                self.t5.run_next = true;
                self.run_next = true;
                Some(format!("speaking {:?}", self.text))
            }
            "play" if self.t5.result.is_some() => Some(if self.t5.play() { "playing".into() } else { "stopped".into() }),
            "play" if self.compose.result.is_some() => Some(if self.compose.play() { "playing".into() } else { "stopped".into() }),
            "play" => Some(if self.play() { "playing".into() } else { "stopped".into() }),
            "save" => {
                let f = args.get("file").and_then(Json::as_str)?.to_string();
                self.save(&f);
                Some(format!("saved {f}"))
            }
            "read" => Some("read".into()),
            "compose" => {
                self.compose.set(args);
                self.compose.run_next = true;
                Some(format!("composing {:?}", self.compose.prompt))
            }
            _ => None,
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        if self.compose.result.is_some() || self.compose.busy() {
            return self.compose.data();
        }
        if self.t5.result.is_some() || self.t5.busy() {
            return self.t5.data();
        }
        let mut j = obj! { "text" => self.text.clone(), "running" => self.stream.is_some(), "natural" => self.natural, "rate" => self.rate as f64, "seed" => self.seed as i64, "saved" => self.saved.clone() };
        if let Some(sp) = &self.speech {
            let fs = sp.hop as f64 / sp.sample_rate as f64;
            let mut t = 0usize;
            let chars: Vec<Json> = sp
                .pieces
                .iter()
                .zip(&sp.durations)
                .filter_map(|(p, &d)| {
                    let start = t;
                    t += d;
                    (!p.is_empty()).then(|| obj! { "text" => p.clone(), "start" => start as f64 * fs, "end" => t as f64 * fs, "frames" => d })
                })
                .collect();
            j.insert("seconds", sp.waveform.len() as f64 / sp.sample_rate as f64);
            j.insert("sample_rate", sp.sample_rate as i64);
            j.insert("ids", sp.ids.clone());
            j.insert("characters", Json::Array(chars));
            j.insert("synthesis_seconds", self.seconds);
        }
        j
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let mut s = format!("Speak view (text to speech). Text: \"{}\". ", self.text);
        if let Some(sp) = &self.speech {
            s.push_str(&format!("Last synthesis: {:.2} s of audio at {} Hz from {} ids in {:.2} s. ", sp.waveform.len() as f32 / sp.sample_rate as f32, sp.sample_rate, sp.ids.len(), self.seconds));
        }
        s
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump(ctx);
        if crate::components::remote::run_choice(ui, ctx, r) {
            return;
        }
        let Some(m) = ctx.model.as_mut() else { return };
        let runner = m.audio();
        let Some(model) = loading(ui, r, runner, &tr("Loading the audio model")) else { return };
        if let AudioModel::SpeechT5(t) = model.as_ref() {
            let t = t.clone();
            self.t5.draw(ui, ctx, r, t);
            return;
        }
        if let AudioModel::MusicGen(g) = model.as_ref() {
            let g = g.clone();
            self.compose.draw(ui, ctx, r, g);
            return;
        }
        let AudioModel::Vits(model) = model.as_ref() else {
            ui.label_center(r, &tr("This view speaks with text-to-speech models (VITS, MMS-TTS) and composes with MusicGen."), 13.0, Font::Regular, c(MUTED));
            return;
        };
        let model = model.clone();
        let (bar, rest) = r.take_top(40.0);
        let bar = crate::components::header::ask_chip(ui, bar);
        let go_w = ui.button_width(&tr("Speak")).max(110.0);
        let (go, field) = bar.take_right(go_w);
        let play_label = if self.player.is_some() { tr("Stop") } else { tr("Play") };
        let pw = ui.button_width(&play_label).max(80.0) + 8.0;
        let (play_r, field) = field.take_right(pw);
        let sw = ui.button_width(&tr("Save WAV…")).max(96.0) + 8.0;
        let (save_r, field) = field.take_right(sw);
        let nat = tr("natural voice");
        let nw = ui.text_width(&nat, 13.0, Font::Regular) + 40.0;
        let (nat_r, field) = field.take_right(nw);
        ui.text_field(id("speak-text"), field.pad(0.0, 3.0, 8.0, 3.0), &mut self.text, &tr("Text to say"));
        ui.checkbox(Rect::new(nat_r.x, nat_r.y + 8.0, nw - 10.0, 24.0), &nat, &mut self.natural);
        let have = self.speech.is_some();
        if ui.button_enabled(save_r.pad(0.0, 3.0, 8.0, 3.0), &tr("Save WAV…"), ButtonKind::Normal, have) {
            modeldive_ui::request_save("speech.wav");
        }
        if ui.button_enabled(play_r.pad(0.0, 3.0, 8.0, 3.0), &play_label, ButtonKind::Normal, have) {
            self.play();
        }
        let run_next = std::mem::take(&mut self.run_next);
        if self.stream.is_none() && (ui.button_enabled(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Speak"), ButtonKind::Primary, !self.text.trim().is_empty()) || run_next || (self.speech.is_none() && std::env::var_os("MODELDIVE_AUTOSTART").is_some())) {
            self.start(model.clone());
        }
        ui.state.rtl = false;
        let sp = self.speech.as_deref();
        let items = [
            ("MODEL", "VITS".to_string()),
            (mark("Encoder"), trf("{} layers", &[&model.layer_count()])),
            (mark("Sample rate"), format!("{} Hz", model.sample_rate)),
            (mark("Audio"), sp.map(|s| format!("{:.2} s", s.waveform.len() as f32 / s.sample_rate as f32)).unwrap_or("—".into())),
            ("IDS", sp.map(|s| s.ids.len().to_string()).unwrap_or("—".into())),
            (mark("Took"), sp.map(|_| format!("{:.0} ms", self.seconds * 1000.0)).unwrap_or("—".into())),
        ];
        let status = if self.stream.is_some() { mark("● speaking") } else if sp.is_none() { mark("ready") } else if self.player.is_some() { mark("● playing") } else { mark("done") };
        let inner = stage(ui, rest.pad(0.0, 8.0, 0.0, 0.0), &items, &tr(status), self.stream.is_some());
        if self.stream.is_some() {
            ui.state.animating = true;
            let order = ["text", "durations", "flow", "decoder"];
            let done = self.stages.len();
            for (i, s) in order.iter().enumerate() {
                let r = Rect::new(inner.x + i as f32 * 120.0, inner.y, 112.0, 22.0);
                ui.label(r, &tr(match *s {
                    "text" => mark("1 · read the text"),
                    "durations" => mark("2 · how long each sound"),
                    "flow" => mark("3 · flow backwards"),
                    _ => mark("4 · decode to sound"),
                }), 10.0, Font::Mono, c(if i < done { GOLD } else { MUTED }));
            }
            return;
        }
        let Some(sp) = self.speech.as_deref() else {
            ui.label_center(inner, &tr("type something and press Speak"), 12.0, Font::Mono, c(MUTED));
            return;
        };
        let (wave_r, rest) = inner.take_top(inner.h * 0.24);
        let (spec_r, rest) = rest.pad(0.0, 6.0, 0.0, 0.0).take_top(rest.h * 0.32);
        let (align_r, bottom) = rest.pad(0.0, 6.0, 0.0, 0.0).take_top(54.0);
        // Waveform.
        let a = panel(ui, wave_r, &tr("WAVEFORM · what the decoder wrote"));
        if !sp.waveform.is_empty() {
            let n = sp.waveform.len();
            let cols = (a.w as usize).max(1);
            let mid = a.y + a.h / 2.0;
            for x in 0..cols {
                let s0 = (x * n / cols).min(n - 1);
                let s1 = ((x + 1) * n / cols).clamp(s0 + 1, n);
                let (lo, hi) = sp.waveform[s0..s1].iter().fold((0f32, 0f32), |(l, h), &v| (l.min(v), h.max(v)));
                ui.canvas.fill_rect(Rect::new(a.x + x as f32, mid - hi * a.h / 2.0, 1.0, ((hi - lo) * a.h / 2.0).max(1.0)), c(BLUE).with_alpha(0.75));
            }
        }
        // Spectrogram.
        let a = panel(ui, spec_r, &tr("SPECTROGRAM · 128 bands, 10 ms frames"));
        if let Some((w, h, img)) = &self.spectrogram {
            ui.canvas.draw_image(img, *w, *h, a, true);
        }
        // Alignment: each character over its frames.
        let a = panel(ui, align_r, &tr("ALIGNMENT · how long each character lasts (from the duration predictor)"));
        let total = sp.durations.iter().sum::<usize>().max(1) as f32;
        let mut t = 0usize;
        for (i, (p, &d)) in sp.pieces.iter().zip(&sp.durations).enumerate() {
            let x0 = a.x + t as f32 / total * a.w;
            let w = d as f32 / total * a.w;
            t += d;
            if p.is_empty() {
                continue;
            }
            let cell = Rect::new(x0, a.y, w.max(1.0), a.h - 2.0);
            ui.canvas.fill_rect(cell, (if i % 4 == 1 { c(ORANGE) } else { c(GOLD) }).with_alpha(0.35));
            if w > 7.0 {
                ui.label_center(cell, if p == " " { "␣" } else { p }, 11.0, Font::Mono, c(INK));
            }
            if ui.hover(cell) {
                let fs = sp.hop as f32 / sp.sample_rate as f32;
                ui.tip_here(trf("“{}” · {} frames · {}–{} s", &[p, &d, &format!("{:.2}", (t - d) as f32 * fs), &format!("{:.2}", t as f32 * fs)]));
            }
        }
        // Inside: the decoder's input and the text encoder's attention.
        let cols = bottom.pad(0.0, 6.0, 0.0, 0.0).columns(2, 6.0);
        let a = panel(ui, cols[0], &tr("DECODER INPUT · latent channels per frame, after the flow"));
        if let Some((w, h, img)) = &self.latents {
            ui.canvas.draw_image(img, *w, *h, a, false);
        }
        let layers = sp.attention.len();
        self.layer = self.layer.min(layers.saturating_sub(1));
        let a = panel(ui, cols[1], &trf("TEXT ENCODER · attention, layer {}", &[&self.layer]));
        let (ctl, a) = a.take_top(22.0);
        let mut lv = self.layer as f32;
        if layers > 1 && ui.slider(id("speak-layer"), ctl, &mut lv, 0.0, (layers - 1) as f32) {
            self.layer = lv.round() as usize;
        }
        if let Some(m) = sp.attention.get(self.layer) {
            let k = sp.ids.len();
            let s = a.w.min(a.h);
            ui.canvas.draw_image(&heat(m, c(PINK), 0.6), k, k, Rect::new(a.x, a.y, s, s), false);
            ui.paragraph(Rect::new(a.x + s + 8.0, a.y, a.w - s - 8.0, 60.0), &tr("rows: each character; columns: the characters it reads"), 9.5, Font::Mono, c(MUTED));
        }
        if let Some(f) = &self.saved {
            ui.label(Rect::new(a.x + a.w.min(a.h) + 8.0, a.bottom() - 16.0, a.w, 16.0), &trf("saved {}", &[f]), 9.5, Font::Mono, c(MUTED));
        }
    }
}
