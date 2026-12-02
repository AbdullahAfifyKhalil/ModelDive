//! Compose: the Speak view's mode for MusicGen. A text prompt becomes music: the T5 encoder reads
//! the prompt, the decoder writes one EnCodec token per codebook per step (codebook k runs k steps
//! behind codebook 0, so the grid fills as a staircase), classifier-free guidance pushes each step
//! towards the prompt, and EnCodec decodes the tokens to sound. Shows the token grid filling while
//! it generates, then the waveform and the spectrogram; plays (system player) or saves a WAV.

use std::sync::Arc;

use crate::jobs::Stream;
use crate::lang::{mark, tr, trf};
use crate::Ctx;
use modeldive_core::{obj, Json};
use modeldive_engine::musicgen::{Generated, MusicGen, Options};
use modeldive_ui::canvas::{pixel, Color, Rect};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::media::{c, panel, stage, BLUE, GOLD, MUTED, TEAL};

pub(crate) enum Ev {
    Step(Vec<Vec<usize>>, usize, usize),
    /// Frames of the audio prompt being continued.
    Prompt(usize),
    Done(Box<Generated>, f64),
    Failed(String),
}

pub struct Compose {
    pub prompt: String,
    pub seconds: f32,
    pub guidance: f32,
    pub temperature: f32,
    pub top_k: usize,
    pub seed: u64,
    pub greedy: bool,
    stream: Option<Stream<Ev>>,
    /// The delayed token grid as it fills (codebooks × columns).
    pub grid: Vec<Vec<usize>>,
    pub step: (usize, usize),
    pub result: Option<Box<Generated>>,
    pub took: f64,
    spectrogram: Option<(usize, usize, Vec<u32>)>,
    player: Option<std::process::Child>,
    pub saved: Option<String>,
    pub run_next: bool,
    started: Option<std::time::Instant>,
    /// The last run ended before its last step (stopped by the user or `MODELDIVE_COMPOSE_STOP_AT`).
    pub stopped: bool,
    /// An audio clip to continue (its EnCodec codes go in before the new steps), and how many
    /// frames it gave the last run.
    pub continue_from: String,
    pub prompt_frames: usize,
}

impl Default for Compose {
    fn default() -> Self {
        Compose {
            prompt: std::env::var("MODELDIVE_SPEAK_TEXT").unwrap_or_else(|_| "lo-fi beat with a warm piano and soft drums".into()),
            seconds: std::env::var("MODELDIVE_COMPOSE_SECONDS").ok().and_then(|v| v.parse().ok()).unwrap_or(4.0),
            guidance: 3.0,
            temperature: 1.0,
            top_k: 250,
            seed: 0,
            greedy: false,
            stream: None,
            grid: Vec::new(),
            step: (0, 0),
            result: None,
            took: 0.0,
            spectrogram: None,
            player: None,
            saved: None,
            run_next: false,
            started: None,
            stopped: false,
            continue_from: std::env::var("MODELDIVE_COMPOSE_CONTINUE").unwrap_or_default(),
            prompt_frames: 0,
        }
    }
}

/// A token's colour: hue from its index, pads dark.
fn token_color(t: usize, pad: usize) -> Color {
    if t >= pad {
        return c(0x1a1d27);
    }
    let h = (t as f32 * 0.618_034).fract();
    let (r, g, b) = hsv(h, 0.55, 0.9);
    Color { r, g, b, a: 1.0 }
}

fn hsv(h: f32, s: f32, v: f32) -> (f32, f32, f32) {
    let i = (h * 6.0).floor();
    let f = h * 6.0 - i;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - f * s), v * (1.0 - (1.0 - f) * s));
    match i as i32 % 6 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    }
}

impl Compose {
    pub fn busy(&self) -> bool {
        self.stream.is_some()
    }

    pub fn options(&self, m: &MusicGen) -> Options {
        Options { steps: m.steps_for(self.seconds).min(m.max_positions.saturating_sub(1)), guidance: self.guidance, sample: !self.greedy, top_k: self.top_k, temperature: self.temperature, seed: self.seed }
    }

    pub fn start(&mut self, model: Arc<MusicGen>) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
        let ids = model.tokenize(&self.prompt);
        let o = self.options(&model);
        let clip = self.continue_from.trim().to_string();
        self.prompt_frames = 0;
        self.grid.clear();
        self.stopped = false;
        self.step = (0, o.steps);
        self.started = Some(std::time::Instant::now());
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    let t0 = std::time::Instant::now();
                    // Snapshots of a run in progress: stop after this many steps, keeping the grid.
                    let stop_at = std::env::var("MODELDIVE_COMPOSE_STOP_AT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(usize::MAX);
                    let prompt = if clip.is_empty() {
                        None
                    } else {
                        match modeldive_engine::audio::load_rate(std::path::Path::new(&clip), model.codec.sampling_rate) {
                            Ok(w) => {
                                // At most 10 s of the clip; the new steps must still fit the positions.
                                let w = &w[..w.len().min(model.codec.sampling_rate as usize * 10)];
                                let codes = model.prompt_codes(w);
                                send(Ev::Prompt(codes.first().map_or(0, Vec::len)));
                                Some(codes)
                            }
                            Err(e) => {
                                send(Ev::Failed(e.to_string()));
                                return;
                            }
                        }
                    };
                    let mut o = o;
                    if let Some(p) = &prompt {
                        o.steps = o.steps.min(model.max_positions.saturating_sub(p[0].len() + 2));
                    }
                    let r = model.continue_audio(&ids, prompt.as_deref(), &o, |s| {
                        if s.step + 1 >= stop_at {
                            send(Ev::Step(s.grid.to_vec(), s.step + 1, s.steps));
                            return false;
                        }
                        p.set((s.step + 1) as f32 / s.steps as f32 * 0.95, tr("Compose"));
                        // The grid only every few steps: copying it is cheap, drawing it is not.
                        if s.step % 2 == 0 || s.step + 1 == s.steps {
                            send(Ev::Step(s.grid.to_vec(), s.step + 1, s.steps))
                        } else {
                            true
                        }
                    });
                    send(match r {
                        Ok(g) => Ev::Done(Box::new(g), t0.elapsed().as_secs_f64()),
                        Err(e) => Ev::Failed(e.to_string()),
                    });
                },
                Ev::Failed,
            )
            .named(&tr("Compose")),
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
                Ev::Step(g, i, n) => {
                    self.grid = g;
                    self.step = (i, n);
                }
                Ev::Prompt(f) => self.prompt_frames = f,
                Ev::Done(g, _) if g.audio.is_empty() => {
                    self.grid = g.grid.clone();
                    self.stopped = true;
                }
                Ev::Done(g, secs) => {
                    self.stopped = g.grid.first().map_or(0, Vec::len) < self.step.1 + 1 + self.prompt_frames;
                    let wave16 = modeldive_engine::audio::resample(&g.audio, g.sampling_rate, 16000);
                    self.spectrogram = (!wave16.is_empty()).then(|| super::speak::spectrogram(&wave16));
                    self.grid = g.grid.clone();
                    self.result = Some(g);
                    self.took = secs;
                }
                Ev::Failed(e) => {
                    self.stopped = !self.grid.is_empty();
                    ctx.notice = Some((e, 0.0))
                }
            }
        }
        if !open {
            self.stream = None;
        }
    }

    fn wav(&self) -> Option<Vec<u8>> {
        let g = self.result.as_ref()?;
        Some(modeldive_engine::vits::wav_bytes(&g.audio, g.sampling_rate))
    }

    pub fn play(&mut self) -> bool {
        if let Some(mut p) = self.player.take() {
            let _ = p.kill();
            return false;
        }
        let Some(bytes) = self.wav() else { return false };
        let path = crate::settings::dir().join("compose-last.wav");
        let _ = std::fs::create_dir_all(crate::settings::dir());
        if std::fs::write(&path, bytes).is_err() {
            return false;
        }
        self.player = crate::voice::player(&path).and_then(|mut c| c.spawn().ok());
        self.player.is_some()
    }

    pub fn save(&mut self, path: &str) {
        if let Some(b) = self.wav() {
            if std::fs::write(path, b).is_ok() {
                self.saved = Some(path.to_string());
            }
        }
    }

    pub fn stop_player(&mut self) {
        if let Some(mut p) = self.player.take() {
            let _ = p.kill();
        }
    }

    pub fn set(&mut self, args: &Json) {
        if let Some(t) = args.get("prompt").and_then(Json::as_str) {
            self.prompt = t.to_string();
        }
        if let Some(v) = args.get("seconds").and_then(Json::as_f64) {
            self.seconds = (v as f32).clamp(0.5, 30.0);
        }
        if let Some(v) = args.get("guidance").and_then(Json::as_f64) {
            self.guidance = (v as f32).clamp(1.0, 10.0);
        }
        if let Some(v) = args.get("temperature").and_then(Json::as_f64) {
            self.temperature = (v as f32).clamp(0.1, 2.0);
        }
        if let Some(v) = args.get("top_k").and_then(Json::as_i64) {
            self.top_k = v.clamp(1, 2048) as usize;
        }
        if let Some(v) = args.get("seed").and_then(Json::as_i64) {
            self.seed = v.max(0) as u64;
        }
        if let Some(v) = args.get("greedy").and_then(Json::as_bool) {
            self.greedy = v;
        }
        if let Some(v) = args.get("continue").and_then(Json::as_str) {
            self.continue_from = v.to_string();
        }
    }

    pub fn data(&self) -> Json {
        let mut j = obj! { "prompt" => self.prompt.clone(), "running" => self.stream.is_some(), "seconds_requested" => self.seconds as f64, "guidance" => self.guidance as f64, "temperature" => self.temperature as f64, "top_k" => self.top_k, "seed" => self.seed as i64, "greedy" => self.greedy, "step" => self.step.0, "steps" => self.step.1, "saved" => self.saved.clone(), "stopped" => self.stopped, "continue_from" => self.continue_from.clone(), "prompt_frames" => self.prompt_frames };
        if let Some(g) = &self.result {
            let secs = g.audio.len() as f64 / g.sampling_rate as f64;
            j.insert("seconds", secs);
            j.insert("sample_rate", g.sampling_rate as i64);
            j.insert("frames", g.codes.first().map_or(0, Vec::len));
            j.insert("codes", Json::Array(g.codes.iter().map(|r| Json::Array(r.iter().map(|&v| Json::from(v as f64)).collect())).collect()));
            if !self.stopped {
                j.insert("generation_seconds", self.took);
                j.insert("real_time_factor", self.took / secs.max(1e-9));
            }
        }
        j
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, model: Arc<MusicGen>) {
        self.pump(ctx);
        let (bar, rest) = r.take_top(40.0);
        let bar = crate::components::header::ask_chip(ui, bar);
        let go_w = ui.button_width(&tr("Compose")).max(110.0);
        let (go, field) = bar.take_right(go_w);
        let play_label = if self.player.is_some() { tr("Stop") } else { tr("Play") };
        let pw = ui.button_width(&play_label).max(80.0) + 8.0;
        let (play_r, field) = field.take_right(pw);
        let sw = ui.button_width(&tr("Save WAV…")).max(96.0) + 8.0;
        let (save_r, field) = field.take_right(sw);
        ui.text_field(id("compose-prompt"), field.pad(0.0, 3.0, 8.0, 3.0), &mut self.prompt, &tr("Describe the music"));
        let have = self.result.is_some();
        if ui.button_enabled(save_r.pad(0.0, 3.0, 8.0, 3.0), &tr("Save WAV…"), ButtonKind::Normal, have) {
            modeldive_ui::request_save("music.wav");
        }
        if ui.button_enabled(play_r.pad(0.0, 3.0, 8.0, 3.0), &play_label, ButtonKind::Normal, have) {
            self.play();
        }
        // Settings row.
        let (row, rest) = rest.take_top(30.0);
        let (row, clip_r) = row.take_left(row.w * 0.74);
        ui.text_field(id("compose-continue"), clip_r.pad(10.0, 2.0, 0.0, 2.0), &mut self.continue_from, &tr("continue a clip (drop a sound file)"));
        for d in ui.input.dropped.iter() {
            if !d.starts_with("save:") {
                self.continue_from = d.clone();
            }
        }
        let cols = row.columns(4, 10.0);
        let slider = |ui: &mut Ui, r: Rect, key: &str, label: String, v: &mut f32, lo: f32, hi: f32| {
            let (l, s) = r.take_left(ui.text_width(&label, 11.0, Font::Mono) + 8.0);
            ui.label(Rect::new(l.x, l.y + 6.0, l.w, 18.0), &label, 11.0, Font::Mono, c(MUTED));
            ui.slider(id(key), s.pad(0.0, 4.0, 0.0, 4.0), v, lo, hi)
        };
        let mut secs = self.seconds;
        if slider(ui, cols[0], "compose-secs", trf("duration {} s", &[&format!("{:.1}", self.seconds)]), &mut secs, 0.5, 30.0) {
            self.seconds = (secs * 2.0).round() / 2.0;
        }
        slider(ui, cols[1], "compose-cfg", trf("guidance {}", &[&format!("{:.1}", self.guidance)]), &mut self.guidance, 1.0, 10.0);
        slider(ui, cols[2], "compose-temp", trf("temperature {}", &[&format!("{:.2}", self.temperature)]), &mut self.temperature, 0.1, 2.0);
        let mut seed = self.seed as f32;
        if slider(ui, cols[3], "compose-seed", trf("seed {}", &[&self.seed]), &mut seed, 0.0, 99.0) {
            self.seed = seed.round() as u64;
        }
        let run_next = std::mem::take(&mut self.run_next);
        if self.stream.is_none() && (ui.button_enabled(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Compose"), ButtonKind::Primary, !self.prompt.trim().is_empty()) || run_next || (self.result.is_none() && self.grid.is_empty() && std::env::var_os("MODELDIVE_AUTOSTART").is_some())) {
            self.start(model.clone());
        }
        ui.state.rtl = false;
        let g = self.result.as_deref();
        let items = [
            ("MODEL", format!("MusicGen · {} layers", model.layer_count())),
            ("CODEC", format!("EnCodec {} Hz · {}×{}", model.codec.sampling_rate, model.codebooks, model.vocab)),
            ("FRAMES/S", format!("{:.0}", model.frame_rate())),
            ("STEP", if self.step.1 > 0 { format!("{}/{}", self.step.0, self.step.1) } else { "—".into() }),
            ("AUDIO", g.map(|g| format!("{:.2} s", g.audio.len() as f32 / g.sampling_rate as f32)).unwrap_or("—".into())),
            ("RTF", g.filter(|_| !self.stopped).map(|g| format!("{:.2}×", self.took / (g.audio.len() as f64 / g.sampling_rate as f64).max(1e-9))).unwrap_or("—".into())),
        ];
        let status = if self.stream.is_some() { mark("● composing") } else if self.stopped { mark("stopped") } else if g.is_none() { mark("ready") } else if self.player.is_some() { mark("● playing") } else { mark("done") };
        let inner = stage(ui, rest.pad(0.0, 8.0, 0.0, 0.0), &items, &tr(status), self.stream.is_some());
        if self.stream.is_some() {
            ui.state.animating = true;
        }
        let (grid_r, rest) = if g.is_some() { inner.take_top(inner.h * 0.38) } else { (inner, Rect::new(inner.x, inner.bottom(), inner.w, 0.0)) };
        self.draw_grid(ui, grid_r, &model);
        let Some(g) = g else { return };
        let (wave_r, spec_r) = rest.pad(0.0, 6.0, 0.0, 0.0).take_top(rest.h * 0.4);
        let a = panel(ui, wave_r, &tr("WAVEFORM · what EnCodec decoded from the tokens"));
        let n = g.audio.len().max(1);
        let cols = (a.w as usize).max(1);
        let mid = a.y + a.h / 2.0;
        let peak = g.audio.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
        for x in 0..cols {
            let (s0, s1) = (x * n / cols, ((x + 1) * n / cols).clamp(x * n / cols + 1, n));
            let (lo, hi) = g.audio[s0.min(n - 1)..s1.min(n)].iter().fold((0f32, 0f32), |(l, h), &v| (l.min(v), h.max(v)));
            ui.canvas.fill_rect(Rect::new(a.x + x as f32, mid - hi / peak * a.h / 2.0, 1.0, ((hi - lo) / peak * a.h / 2.0).max(1.0)), c(BLUE).with_alpha(0.75));
        }
        let a = panel(ui, spec_r.pad(0.0, 6.0, 0.0, 0.0), &tr("SPECTROGRAM · 128 bands, 10 ms frames"));
        if let Some((w, h, img)) = &self.spectrogram {
            ui.canvas.draw_image(img, *w, *h, a, true);
        }
        if let Some(f) = &self.saved {
            ui.label(Rect::new(a.x, a.bottom() - 16.0, a.w, 16.0), &trf("saved {}", &[f]), 9.5, Font::Mono, c(MUTED));
        }
    }

    /// The codebook token grid: one row per codebook, one column per step; the delay pattern
    /// shows as the staircase of dark pads at both ends.
    fn draw_grid(&self, ui: &mut Ui, r: Rect, model: &MusicGen) {
        let a = panel(ui, r, &tr("TOKENS · one row per EnCodec codebook, one column per step (codebook k waits k steps: the delay pattern)"));
        let k = model.codebooks.max(1);
        let total = (self.step.1.max(1) + 1 + if self.prompt_frames > 0 { self.prompt_frames } else { 0 }).max(self.grid.first().map_or(0, Vec::len));
        if self.grid.is_empty() {
            ui.label_center(a, &tr("describe some music and press Compose"), 12.0, Font::Mono, c(MUTED));
            return;
        }
        let (labels, a) = a.take_left(34.0);
        let rh = (a.h / k as f32).min(40.0);
        let cw = a.w / total as f32;
        // One pixel per cell, scaled: cheap for thousands of steps.
        let mut img = vec![pixel(c(0x0d0f16)); k * total];
        for (cb, row) in self.grid.iter().enumerate().take(k) {
            for (t, &tok) in row.iter().enumerate().take(total) {
                img[cb * total + t] = pixel(token_color(tok, model.pad));
            }
        }
        ui.canvas.draw_image(&img, total, k, Rect::new(a.x, a.y, a.w, rh * k as f32), false);
        for cb in 0..k {
            ui.label(Rect::new(labels.x, a.y + cb as f32 * rh, 32.0, rh), &format!("k{cb}"), 10.0, Font::Mono, c(if cb == 0 { GOLD } else { MUTED }));
        }
        // The current step.
        let x = a.x + self.grid[0].len().saturating_sub(1) as f32 * cw;
        if self.stream.is_some() {
            ui.canvas.fill_rect(Rect::new(x, a.y, cw.max(1.5), rh * k as f32), c(TEAL).with_alpha(0.6));
        }
        let note = if self.prompt_frames > 0 {
            trf("{} prompt frames from the clip (left of the line) + {} new steps · pads (dark) are the delay", &[&self.prompt_frames, &self.step.1])
        } else {
            trf("{} steps → {} frames · {} frames/s · pads (dark) are the delay", &[&(total - 1), &(total.saturating_sub(k)), &format!("{:.0}", model.frame_rate())])
        };
        if self.prompt_frames > 0 {
            let x = a.x + (self.prompt_frames + 1) as f32 * cw;
            ui.canvas.fill_rect(Rect::new(x, a.y, 1.5, rh * k as f32), c(GOLD));
        }
        ui.label(Rect::new(a.x, a.y + rh * k as f32 + 4.0, a.w, 16.0), &note, 9.5, Font::Mono, c(MUTED));
        if ui.hover(Rect::new(a.x, a.y, a.w, rh * k as f32)) {
            let (mx, my) = ui.input.mouse;
            let t = ((mx - a.x) / cw).max(0.0) as usize;
            let cb = ((my - a.y) / rh).max(0.0) as usize;
            if let Some(tok) = self.grid.get(cb).and_then(|r| r.get(t)) {
                let what = if *tok >= model.pad { tr("delay pad") } else { tok.to_string() };
                ui.tip_here(trf("codebook {} · step {} · token {}", &[&cb, &t, &what]));
            }
        }
    }
}
