//! Live style for models that make sound from text.
//!
//! MusicGen: the codebook grid filling step by step with the delay staircase (codebook k waits k
//! steps), the two predictions classifier-free guidance mixes at every step (with the prompt and
//! without it, codebook 0's top tokens) and the guided result, and the decoded audio growing as
//! whole frames come out of the staircase (EnCodec decodes them every few steps).
//!
//! SpeechT5: the mel spectrogram written two frames per decoder step with the write head
//! moving, then the waveform HiFi-GAN makes from it.

use std::sync::Arc;

use crate::jobs::Stream;
use crate::lang::{mark, tr, trf};
use crate::Ctx;
use modeldive_engine::audio_model::AudioModel;
use modeldive_engine::musicgen::{MusicGen, Options};
use modeldive_engine::speecht5::SpeechT5;
use modeldive_ui::canvas::{pixel, Rect};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::media::{c, panel, stage, BLUE, GOLD, INK, MUTED, ORANGE, PINK, TEAL};

/// Codebook 0's top tokens under one prediction: (token, probability).
type Top = Vec<(usize, f32)>;

enum Ev {
    Step { grid: Vec<Vec<usize>>, step: usize, steps: usize, cond: Top, uncond: Top, guided: Top, raw: Raw },
    Audio(Vec<f32>, u32),
    Mel(Vec<f32>, usize),
    /// SpeechT5: everything the finished run kept.
    Spoken(Arc<modeldive_engine::speecht5::Synthesis>),
    Done(f64),
    Failed(String),
}

/// Codebook 1's scores of one step: with the prompt, without it, after guidance.
type Raw = Arc<(Vec<f32>, Option<Vec<f32>>, Vec<f32>)>;

#[derive(Default)]
pub struct LiveSpeak {
    raw: Vec<(usize, Raw)>,
    spoken: Option<Arc<modeldive_engine::speecht5::Synthesis>>,
    pub active: bool,
    pub prompt: String,
    pub run_next: bool,
    stream: Option<Stream<Ev>>,
    grid: Vec<Vec<usize>>,
    step: (usize, usize),
    tops: Option<(Top, Top, Top)>,
    /// Guidance strength of the run shown.
    guidance: f32,
    audio: Vec<f32>,
    rate: u32,
    mel: Vec<f32>,
    mel_steps: usize,
    took: Option<f64>,
    stopped: bool,
}

fn top(logits: &[f32], k: usize) -> Top {
    let p = modeldive_engine::model::softmax_vec(logits);
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|a, b| p[*b].total_cmp(&p[*a]));
    idx.into_iter().take(k).map(|i| (i, p[i])).collect()
}

/// Frames whose every codebook is out of the staircase, decoded so far.
fn partial_codes(grid: &[Vec<usize>], k: usize) -> Vec<Vec<usize>> {
    let cols = grid.first().map_or(0, Vec::len);
    let frames = cols.saturating_sub(k);
    (0..k).map(|cb| grid[cb][cb + 1..cb + 1 + frames].to_vec()).collect()
}

impl LiveSpeak {
    pub fn new() -> LiveSpeak {
        LiveSpeak { prompt: std::env::var("MODELDIVE_SPEAK_TEXT").unwrap_or_default(), guidance: 3.0, ..Default::default() }
    }

    /// Whether a run has started (or finished) since the view opened.
    pub fn started(&self) -> bool {
        self.stream.is_some() || self.took.is_some() || self.stopped
    }

    pub fn busy(&self) -> bool {
        self.stream.is_some()
    }

    pub fn stop(&self) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
    }

    pub fn context(&self) -> String {
        if !self.grid.is_empty() {
            return format!("Live MusicGen: prompt \"{}\", step {}/{} of the codebook grid (delay pattern), guidance {:.1}, {:.2} s decoded so far.", self.prompt, self.step.0, self.step.1, self.guidance, self.audio.len() as f32 / self.rate.max(1) as f32);
        }
        if !self.mel.is_empty() {
            return format!("Live SpeechT5: \"{}\", {} decoder steps of mel written.", self.prompt, self.mel_steps);
        }
        "Live (text to sound): nothing has run yet.".into()
    }

    fn reset(&mut self) {
        self.stop();
        self.grid.clear();
        self.tops = None;
        self.raw.clear();
        self.spoken = None;
        self.audio.clear();
        self.mel.clear();
        self.mel_steps = 0;
        self.took = None;
        self.stopped = false;
    }

    fn start_music(&mut self, model: Arc<MusicGen>) {
        self.reset();
        let seconds: f32 = std::env::var("MODELDIVE_COMPOSE_SECONDS").ok().and_then(|v| v.parse().ok()).unwrap_or(3.0);
        let o = Options { steps: model.steps_for(seconds).min(model.max_positions.saturating_sub(1)), guidance: model.default_guidance, sample: true, top_k: model.default_top_k, temperature: model.default_temperature, seed: 0 };
        self.guidance = o.guidance;
        self.step = (0, o.steps);
        let ids = model.tokenize(&self.prompt);
        let stop_at = std::env::var("MODELDIVE_COMPOSE_STOP_AT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(usize::MAX);
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    let t0 = std::time::Instant::now();
                    let k = model.codebooks;
                    let v = model.vocab;
                    let every = (model.frame_rate() / 2.0).max(4.0) as usize;
                    let r = model.generate(&ids, &o, |s| {
                        p.set((s.step + 1) as f32 / s.steps as f32 * 0.95, tr("Compose"));
                        let at_stop = s.step + 1 >= stop_at;
                        if s.step % 2 == 0 || s.step + 1 == s.steps || at_stop {
                            let cond = top(&s.cond[..v], 6);
                            let uncond = s.uncond.map(|u| top(&u[..v], 6)).unwrap_or_default();
                            let guided = top(&s.logits[..v], 6);
                            let raw = Arc::new((s.cond[..v].to_vec(), s.uncond.map(|u| u[..v].to_vec()), s.logits[..v].to_vec()));
                            send(Ev::Step { grid: s.grid.to_vec(), step: s.step + 1, steps: s.steps, cond, uncond, guided, raw });
                        }
                        if (s.step + 1) % every == 0 || at_stop {
                            let codes = partial_codes(s.grid, k);
                            if codes.first().is_some_and(|r| !r.is_empty()) {
                                send(Ev::Audio(model.codec.decode(&codes, None), model.codec.sampling_rate));
                            }
                        }
                        !at_stop
                    });
                    match r {
                        Ok(g) => {
                            send(Ev::Audio(g.audio, g.sampling_rate));
                            send(Ev::Done(t0.elapsed().as_secs_f64()));
                        }
                        Err(e) => {
                            send(Ev::Failed(e.to_string()));
                        }
                    }
                },
                Ev::Failed,
            )
            .named(&tr("Live")),
        );
    }

    fn start_t5(&mut self, model: Arc<SpeechT5>) {
        self.reset();
        let text = self.prompt.clone();
        let spk = model.default_speaker.clone().unwrap_or_else(|| vec![0.0; model.speaker_dim]);
        let o = modeldive_engine::speecht5::Options { prenet_dropout: if std::env::var_os("MODELDIVE_SPEECHT5_DETERMINISTIC").is_some() { 0.0 } else { 0.5 }, ..Default::default() };
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    let t0 = std::time::Instant::now();
                    let r = model.synthesize(Ok(&text), &spk, &o, |step, mel| {
                        p.set(0.1 + 0.8 * (step as f32 / 200.0).min(1.0), tr("Speak"));
                        if step % 2 == 0 {
                            send(Ev::Mel(mel.to_vec(), step + 1))
                        } else {
                            true
                        }
                    });
                    match r {
                        Ok(s) => {
                            send(Ev::Mel(s.mel.clone(), s.stop.len()));
                            send(Ev::Audio(s.waveform.clone(), s.sample_rate));
                            send(Ev::Spoken(Arc::new(s)));
                            send(Ev::Done(t0.elapsed().as_secs_f64()));
                        }
                        Err(e) => {
                            send(Ev::Failed(e.to_string()));
                        }
                    }
                },
                Ev::Failed,
            )
            .named(&tr("Live")),
        );
    }

    fn pump(&mut self, ctx: &mut Ctx) {
        let Some(s) = self.stream.as_mut() else { return };
        s.pump();
        let open = s.open;
        for ev in std::mem::take(&mut s.items) {
            match ev {
                Ev::Step { grid, step, steps, cond, uncond, guided, raw } => {
                    // The newest 200 kept steps: a few tens of MB at most.
                    if self.raw.len() >= 200 {
                        self.raw.remove(0);
                    }
                    self.raw.push((step - 1, raw));
                    self.grid = grid;
                    self.step = (step, steps);
                    self.tops = Some((cond, uncond, guided));
                }
                Ev::Audio(a, r) => {
                    self.audio = a;
                    self.rate = r;
                }
                Ev::Mel(m, n) => {
                    self.mel = m;
                    self.mel_steps = n;
                }
                Ev::Spoken(s) => self.spoken = Some(s),
                Ev::Done(t) => {
                    self.took = Some(t);
                    self.stopped = self.step.1 > 0 && self.step.0 < self.step.1;
                }
                Ev::Failed(e) => {
                    self.stopped = true;
                    ctx.notice = Some((e, 0.0));
                }
            }
        }
        if !open {
            self.stream = None;
        }
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, model: Arc<AudioModel>) {
        self.pump(ctx);
        ui.state.rtl = false;
        if self.prompt.is_empty() {
            self.prompt = match model.as_ref() {
                AudioModel::MusicGen(_) => "lo-fi beat with a warm piano and soft drums".into(),
                _ => "Hello, this is a test of speech synthesis.".into(),
            };
        }
        let (bar, rest) = r.take_top(40.0);
        let go_w = ui.button_width(&tr("Run")).max(ui.button_width(&tr("Stop"))).max(96.0);
        let (go, field) = bar.take_right(go_w);
        ui.text_field(id("live-speak-prompt"), field.pad(0.0, 3.0, 8.0, 3.0), &mut self.prompt, &tr("Describe the music"));
        let run_next = std::mem::take(&mut self.run_next);
        if self.stream.is_some() {
            if ui.button(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Stop"), ButtonKind::Normal) {
                self.stop();
            }
        } else if ui.button(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Run"), ButtonKind::Primary) || run_next || (self.took.is_none() && self.grid.is_empty() && self.mel.is_empty() && !self.stopped && std::env::var_os("MODELDIVE_AUTOSTART").is_some()) {
            match model.as_ref() {
                AudioModel::MusicGen(m) => self.start_music(m.clone()),
                AudioModel::SpeechT5(m) => self.start_t5(m.clone()),
                _ => {}
            }
        }
        ui.state.animating |= self.stream.is_some();
        let body = rest.pad(0.0, 8.0, 0.0, 0.0);
        if ctx.settings.equations {
            return self.equations(ui, ctx, body, &model);
        }
        match model.as_ref() {
            AudioModel::MusicGen(m) => self.draw_music(ui, body, m),
            AudioModel::SpeechT5(m) => self.draw_t5(ui, body, m),
            _ => super::empty(ui, body, &tr("Live is for MusicGen and SpeechT5 among text-to-sound models"), &tr("For this model, the Speak view shows each stage.")),
        }
    }

    /// The Equations style: one step of the composer or of the speaker.
    fn equations(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, model: &AudioModel) {
        use super::eqflow::{families4, Event, Knob, Opts};
        let live = self.stream.is_some();
        let knob = |n: usize, name: &dyn Fn(usize) -> usize, k: usize| Knob { name: tr("step"), options: (0..n).map(|i| (name(i) + 1).to_string()).collect(), value: k };
        let mut o = Opts { view: "Live", knobs: Vec::new(), status: String::new(), live, action: "equations" };
        let wait = if live { tr("The equations appear when the run is done.") } else { tr("Press Run. Then the numbers of every step are shown here.") };
        match model {
            AudioModel::MusicGen(m) if !self.raw.is_empty() => {
                let n = self.raw.len();
                // While it composes, the newest step; afterwards the one chosen.
                let k = if live { n - 1 } else { ctx.eq.picks[1].min(n - 1) };
                let (step, raw) = self.raw[k].clone();
                if !live {
                    o.knobs = vec![knob(n, &|i| self.raw[i].0, k)];
                }
                o.status = trf("Step {} of {}", &[&(step + 1), &self.step.1]);
                let (g, top_k) = (self.guidance, m.default_top_k);
                let ev = ctx.eq.show(ui, r, "music", format!("{:p}", Arc::as_ptr(&raw)), &o, || Box::new(move || Ok(families4::music(&raw.0, raw.1.as_deref(), &raw.2, g, top_k, step))));
                for Event::Knob(_, v) in ev {
                    ctx.eq.picks[1] = v;
                }
            }
            AudioModel::SpeechT5(m) if self.spoken.is_some() => {
                let Some(s) = self.spoken.clone() else { return };
                let n = s.stop.len().max(1);
                let k = ctx.eq.picks[1].min(n - 1);
                o.knobs = vec![knob(n, &|i| i, k)];
                let red = m.reduction;
                let ev = ctx.eq.show(ui, r, "speaker", format!("{:p}:{k}", Arc::as_ptr(&s)), &o, || Box::new(move || Ok(families4::speaking(&s, k, red))));
                for Event::Knob(_, v) in ev {
                    ctx.eq.picks[1] = v;
                }
            }
            _ => ui.label_center(r, &wait, 12.0, Font::Regular, c(MUTED)),
        }
    }

    fn status(&self) -> &'static str {
        if self.stream.is_some() {
            mark("● running")
        } else if self.stopped {
            mark("stopped")
        } else if self.took.is_some() {
            mark("done")
        } else {
            mark("ready")
        }
    }

    fn draw_music(&mut self, ui: &mut Ui, r: Rect, m: &MusicGen) {
        let secs = self.audio.len() as f32 / self.rate.max(1) as f32;
        let items = [
            (mark("Model"), format!("MusicGen · {}", trf("{} layers", &[&m.layer_count()]))),
            (mark("Codebooks"), format!("{} × {}", m.codebooks, m.vocab)),
            (mark("Step"), if self.step.1 > 0 { format!("{}/{}", self.step.0, self.step.1) } else { "—".into() }),
            (mark("Guidance"), format!("{:.1}", self.guidance)),
            (mark("Decoded"), if secs > 0.0 { format!("{secs:.2} s") } else { "—".into() }),
            (mark("Speed"), match (self.took, self.stopped) {
                (Some(t), false) if secs > 0.0 => format!("{:.2}× real time", secs as f64 / t),
                _ => "—".into(),
            }),
        ];
        let inner = stage(ui, r, &items, &tr(self.status()), self.stream.is_some());
        let (grid_r, rest) = inner.take_top(inner.h * 0.42);
        self.draw_grid(ui, grid_r, m);
        let (guide_r, wave_r) = rest.pad(0.0, 6.0, 0.0, 0.0).take_top(rest.h * 0.55);
        self.draw_guidance(ui, guide_r);
        let a = panel(ui, wave_r.pad(0.0, 6.0, 0.0, 0.0), &tr("DECODED AUDIO · EnCodec turns each finished frame (all codebooks in) into sound"));
        let total_secs = self.step.1.saturating_sub(m.codebooks - 1) as f32 / m.frame_rate().max(1.0);
        self.draw_wave(ui, a, total_secs.max(secs).max(0.1));
    }

    fn draw_wave(&self, ui: &mut Ui, a: Rect, total_secs: f32) {
        if self.audio.is_empty() {
            ui.label_center(a, &tr("the sound appears here as frames finish"), 11.0, Font::Mono, c(MUTED));
            return;
        }
        let n = self.audio.len();
        let secs = n as f32 / self.rate.max(1) as f32;
        let w = (a.w * (secs / total_secs).min(1.0)).max(1.0);
        let cols = (w as usize).max(1);
        let mid = a.y + a.h / 2.0;
        let peak = self.audio.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
        for x in 0..cols {
            let (s0, s1) = (x * n / cols, ((x + 1) * n / cols).clamp(x * n / cols + 1, n));
            let (lo, hi) = self.audio[s0.min(n - 1)..s1].iter().fold((0f32, 0f32), |(l, h), &v| (l.min(v), h.max(v)));
            ui.canvas.fill_rect(Rect::new(a.x + x as f32, mid - hi / peak * a.h / 2.0, 1.0, ((hi - lo) / peak * a.h / 2.0).max(1.0)), c(BLUE).with_alpha(0.75));
        }
        ui.canvas.fill_rect(Rect::new(a.x + w, a.y, 1.5, a.h), c(ORANGE).with_alpha(0.8));
    }

    fn draw_grid(&self, ui: &mut Ui, r: Rect, m: &MusicGen) {
        let a = panel(ui, r, &tr("TOKENS · the grid fills one column per step; codebook k runs k steps behind (the staircase)"));
        let k = m.codebooks.max(1);
        let total = self.step.1.max(1) + 1;
        if self.grid.is_empty() {
            ui.label_center(a, &tr("press Run to watch MusicGen write music as tokens"), 12.0, Font::Mono, c(MUTED));
            return;
        }
        let (labels, a) = a.take_left(30.0);
        let rh = (a.h / k as f32).min(44.0);
        let mut img = vec![pixel(c(0x0d0f16)); k * total];
        let cols = self.grid[0].len().min(total);
        for (cb, row) in self.grid.iter().enumerate().take(k) {
            for (t, &tok) in row.iter().enumerate().take(total) {
                img[cb * total + t] = if tok >= m.pad {
                    pixel(c(0x1a1d27))
                } else {
                    let h = (tok as f32 * 0.618_034).fract();
                    pixel(c(BLUE).mix(c(GOLD), h).mix(c(PINK), (h * 3.0).fract() * 0.35))
                };
            }
        }
        ui.canvas.draw_image(&img, total, k, Rect::new(a.x, a.y, a.w, rh * k as f32), false);
        let cw = a.w / total as f32;
        // The staircase edge: the column each codebook is writing now.
        for cb in 0..k {
            ui.label(Rect::new(labels.x, a.y + cb as f32 * rh, 28.0, rh), &format!("k{cb}"), 10.0, Font::Mono, c(if cb == 0 { GOLD } else { MUTED }));
            if self.stream.is_some() || self.stopped {
                let x = a.x + (cols.saturating_sub(1)) as f32 * cw;
                ui.canvas.fill_rect(Rect::new(x, a.y + cb as f32 * rh, cw.max(2.0), rh - 1.0), c(TEAL).with_alpha(0.75));
            }
        }
        // Finished frames: every codebook has its token (behind the staircase).
        let done = cols.saturating_sub(k);
        let note = trf("step {} → {} whole frames so far ({} s); dark cells are the delay pads", &[&cols.saturating_sub(1), &done, &format!("{:.2}", done as f32 / m.frame_rate().max(1.0))]);
        ui.label(Rect::new(a.x, a.y + rh * k as f32 + 4.0, a.w, 14.0), &note, 9.5, Font::Mono, c(MUTED));
    }

    fn draw_guidance(&self, ui: &mut Ui, r: Rect) {
        let a = panel(ui, r, &trf("GUIDANCE · each step runs twice: with the prompt and without; guided = without + {} × (with − without)", &[&format!("{:.1}", self.guidance)]));
        let Some((cond, uncond, guided)) = &self.tops else {
            ui.label_center(a, &tr("codebook 0's likeliest next tokens show here while it runs"), 11.0, Font::Mono, c(MUTED));
            return;
        };
        let cols = a.columns(3, 12.0);
        for (i, (title, list, col)) in [(tr("WITH THE PROMPT"), cond, TEAL), (tr("WITHOUT IT"), uncond, MUTED), (tr("GUIDED (what is sampled)"), guided, ORANGE)].into_iter().enumerate() {
            let p = cols[i];
            ui.label(Rect::new(p.x, p.y, p.w, 16.0), &title, 9.5, Font::Bold, c(col));
            let rh = ((p.h - 20.0) / 6.0).clamp(10.0, 22.0);
            for (j, (tok, prob)) in list.iter().enumerate() {
                let y = p.y + 20.0 + j as f32 * rh;
                ui.label(Rect::new(p.x, y, 50.0, rh), &format!("#{tok}"), 10.0, Font::Mono, c(INK));
                let bar = Rect::new(p.x + 52.0, y + rh * 0.25, p.w - 100.0, rh * 0.5);
                ui.canvas.fill_rect(bar, c(INK).with_alpha(0.06));
                ui.canvas.fill_rect(Rect::new(bar.x, bar.y, bar.w * prob.clamp(0.0, 1.0), bar.h), c(col).with_alpha(0.8));
                ui.label_right(Rect::new(p.x, y, p.w, rh), &format!("{:.0}%", prob * 100.0), 9.5, Font::Mono, c(MUTED));
            }
        }
    }

    fn draw_t5(&mut self, ui: &mut Ui, r: Rect, m: &SpeechT5) {
        let secs = self.audio.len() as f32 / self.rate.max(1) as f32;
        let items = [
            (mark("Model"), format!("SpeechT5 · {}", trf("{} layers", &[&m.layer_count()]))),
            ("MEL", trf("{} bands", &[&m.mel_bins])),
            (mark("Steps"), if self.mel_steps > 0 { format!("{} × {}", self.mel_steps, m.reduction) } else { "—".into() }),
            (mark("Audio"), if secs > 0.0 { format!("{secs:.2} s") } else { "—".into() }),
            (mark("Took"), match (self.took, self.stopped) {
                (Some(t), false) => format!("{:.0} ms", t * 1000.0),
                _ => "—".into(),
            }),
        ];
        let inner = stage(ui, r, &items, &tr(self.status()), self.stream.is_some());
        let (mel_r, wave_r) = inner.take_top(inner.h * 0.66);
        let a = panel(ui, mel_r, &trf("MEL · written {} frames per decoder step, each step reading the text through cross-attention", &[&m.reduction]));
        let bins = m.mel_bins.max(1);
        let frames = self.mel.len() / bins;
        if frames == 0 {
            ui.label_center(a, &tr("press Run to watch SpeechT5 write the mel spectrogram"), 12.0, Font::Mono, c(MUTED));
        } else {
            let cols = frames.max(240);
            let img = super::speak_t5::mel_image(&self.mel, bins, cols);
            ui.canvas.draw_image(&img, cols, bins, a, true);
            let x = a.x + frames as f32 / cols as f32 * a.w;
            ui.canvas.fill_rect(Rect::new(x, a.y, 2.0, a.h), c(ORANGE).with_alpha(if self.stream.is_some() { 0.9 } else { 0.4 }));
        }
        let a = panel(ui, wave_r.pad(0.0, 6.0, 0.0, 0.0), &tr("WAVEFORM · HiFi-GAN from the mel"));
        self.draw_wave(ui, a, secs.max(0.1));
    }
}
