//! Live style for speech and sound models: the waveform becomes frames, the frames go up
//! through the layers, and text (characters for CTC, tokens for Whisper) or sound classes come
//! out, laid on the same time axis. A playhead replays the recording after the run so each
//! character appears when it was said.

use std::sync::Arc;

use crate::lang::{mark, tr, trf};
use modeldive_engine::audio_model::AudioModel;
use modeldive_engine::inspect::Flow;
use modeldive_engine::whisper::{self, Whisper};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::media::{c, stage, BLUE, GOLD, INK, MUTED, ORANGE, PINK, TEAL};
use crate::jobs::Stream;
use crate::Ctx;

pub enum Audio {
    Whisper(Arc<Whisper>),
    Encoder(Arc<AudioModel>),
}

enum Ev {
    Samples(Arc<Vec<f32>>, usize),
    Layer(usize, usize, f32),
    /// Text out: piece, time (s), probability.
    Piece(String, f32, f32),
    /// Whisper: what the run heard in its first 30 seconds: language, tokens.
    Wrote(String, Vec<u32>),
    Labels(Vec<(String, f32)>),
    /// Everything the encoder run measured (frame sizes per layer, attention, words).
    Heard(Box<super::listen_enc::Heard>),
    Done,
    Failed(String),
}

#[derive(Default)]
pub struct LiveAudio {
    /// Set while the open model is a speech model (the Live view's other styles stay idle).
    pub active: bool,
    pub path: String,
    stream: Option<Stream<Ev>>,
    samples: Option<Arc<Vec<f32>>>,
    frames: usize,
    layers: Vec<f32>,
    layer_count: usize,
    pieces: Vec<(String, f32, f32)>,
    labels: Vec<(String, f32)>,
    wrote: (String, Vec<u32>),
    heard: Option<Box<super::listen_enc::Heard>>,
    done_at: Option<std::time::Instant>,
    /// Start on the next frame (Live's `run` action, the headset's Run).
    pub run_next: bool,
    files: crate::workspace::FileSync,
    /// The app-wide clock revision last seen (`Workspace::clock`): another view's token moves the playhead.
    clock_rev: u64,
    /// Playhead pinned by the shared clock (fraction of the recording), until the next run.
    pinned: Option<f32>,
}

impl LiveAudio {
    pub fn new() -> LiveAudio {
        LiveAudio { path: std::env::var("MODELDIVE_FILE").unwrap_or_default(), ..Default::default() }
    }

    /// Whether this style has run (or is running): the LLM style's autostart wait does not apply.
    pub fn started(&self) -> bool {
        self.samples.is_some() || self.stream.is_some() || self.done_at.is_some()
    }

    pub fn busy(&self) -> bool {
        self.stream.is_some()
    }

    pub fn context(&self) -> String {
        let text: String = self.pieces.iter().map(|p| p.0.as_str()).collect();
        format!("Live audio style: waveform → frames → {} layers → text. File {}. Output so far: \"{}\".", self.layer_count, self.path, text.trim())
    }

    fn start(&mut self, model: &Audio) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
        self.layers.clear();
        self.pieces.clear();
        self.labels.clear();
        self.wrote = Default::default();
        self.heard = None;
        self.done_at = None;
        self.pinned = None;
        let path = std::path::PathBuf::from(&self.path);
        let model = match model {
            Audio::Whisper(w) => Audio::Whisper(w.clone()),
            Audio::Encoder(m) => Audio::Encoder(m.clone()),
        };
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    let samples = match modeldive_engine::audio::load(&path) {
                        Ok(s) => Arc::new(s),
                        Err(e) => {
                            send(Ev::Failed(e.to_string()));
                            return;
                        }
                    };
                    match &model {
                        Audio::Whisper(w) => {
                            send(Ev::Samples(samples.clone(), (samples.len() / 320).min(1500)));
                            let mut first: Vec<u32> = Vec::new();
                            let r = w.transcribe_live(&samples, &whisper::Options::default(), |e| {
                                if let whisper::Event::Token { step, live } = e {
                                    if live.window == 0 && step.token != w.eot {
                                        first.push(step.token);
                                    }
                                }
                                let ok = match e {
                                    whisper::Event::EncoderLayer { layer, layers, norms, .. } => {
                                        p.set((layer + 1) as f32 / *layers as f32 * 0.5, tr("Live"));
                                        send(Ev::Layer(*layer, *layers, norms.iter().sum::<f32>() / norms.len().max(1) as f32))
                                    }
                                    whisper::Event::Token { step, live } if !live.piece.is_empty() => {
                                        let at = live.alignment.iter().enumerate().fold((0, f32::MIN), |a, (i, &v)| if v > a.1 { (i, v) } else { a }).0 as f32 * 0.02 + live.window as f32 * 30.0;
                                        send(Ev::Piece(live.piece.clone(), at, step.probability))
                                    }
                                    _ => true,
                                };
                                if ok {
                                    Flow::Continue
                                } else {
                                    Flow::Stop
                                }
                            });
                            match r {
                                Ok(t) => {
                                    send(Ev::Wrote(t.language, first));
                                }
                                Err(e) => {
                                    send(Ev::Failed(e.to_string()));
                                    return;
                                }
                            }
                        }
                        Audio::Encoder(m) => {
                            let hop = match m.as_ref() {
                                AudioModel::Speech(s) => s.hop(),
                                _ => 160,
                            };
                            send(Ev::Samples(samples.clone(), samples.len() / hop.max(1)));
                            let r = super::listen_enc::hear(m, &samples, &mut |l, n| {
                                p.set((l + 1) as f32 / n.max(1) as f32, tr("Live"));
                                send(Ev::Layer(l, n, 1.0));
                            });
                            match r {
                                Ok(h) => {
                                    let mut t = 0;
                                    for (f, top) in h.frame_top.iter().enumerate() {
                                        if h.emits.get(f).copied().unwrap_or(false) {
                                            let (tok, p) = top[0].clone();
                                            send(Ev::Piece(if tok == "|" { " ".into() } else { tok }, f as f32 * h.frame_seconds, p));
                                            t += 1;
                                        }
                                    }
                                    let _ = t;
                                    if !h.labels.is_empty() {
                                        send(Ev::Labels(h.labels.clone()));
                                    }
                                    send(Ev::Heard(Box::new(h)));
                                }
                                Err(e) => {
                                    send(Ev::Failed(e));
                                    return;
                                }
                            }
                        }
                    }
                    send(Ev::Done);
                },
                Ev::Failed,
            )
            .named(&tr("Live")),
        );
    }

    /// The Equations style: one written token (Whisper), one moment (CTC) or the label.
    fn equations(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, model: Audio) {
        use super::eqflow::{families4, Event, Knob, Opts};
        let mut o = Opts { view: "Live", knobs: Vec::new(), status: String::new(), live: false, action: "equations" };
        let Some(samples) = self.samples.clone().filter(|_| self.done_at.is_some()) else {
            let text = if self.stream.is_some() { tr("The equations appear when the run is done.") } else { tr("Choose a sound file and press Run. Then the numbers of every step are shown here.") };
            ui.label_center(r, &text, 12.0, Font::Regular, c(MUTED));
            return;
        };
        let run = Arc::as_ptr(&samples) as usize;
        let count = |n: usize| (1..=n).map(|k| k.to_string()).collect::<Vec<_>>();
        match model {
            Audio::Whisper(w) => {
                let (lang, ids) = self.wrote.clone();
                if ids.is_empty() {
                    ui.label_center(r, &tr("The model wrote no answer"), 12.0, Font::Regular, c(MUTED));
                    return;
                }
                let tok = ctx.eq.picks[1].min(ids.len() - 1);
                let layer = ctx.eq.picks[0].min(w.decoder_layers().max(1) - 1);
                let head = ctx.eq.picks[2].min(w.heads.max(1) - 1);
                let text = |id: u32| crate::util::visible(&w.tokenizer.decode(&[id], true));
                o.knobs = vec![Knob { name: tr("token"), options: ids.iter().map(|t| text(*t)).collect(), value: tok }, Knob { name: tr("layer"), options: count(w.decoder_layers()), value: layer }, Knob { name: tr("head"), options: count(w.heads), value: head }];
                o.status = tr("the first 30 seconds");
                let ev = ctx.eq.show(ui, r, "whisper", format!("{run}:{tok}:{layer}:{head}:{}", ids.len()), &o, || {
                    let w = w.clone();
                    Box::new(move || {
                        let mut read = w.prompt(&lang);
                        read.extend(&ids[..tok]);
                        let g = w.glance(&samples, &read, layer, head).map_err(|e| e.to_string())?;
                        // The app never writes the special tokens after the end mark, so they do not compete.
                        let words = g.logits[..(w.eot as usize + 1).min(g.logits.len())].to_vec();
                        let (keep, rest) = families4::best(&words, 8, Some(ids[tok] as usize));
                        let words = keep.into_iter().map(|id| families4::Word { id, text: crate::util::visible(&w.tokenizer.decode(&[id as u32], true)), row: w.word(id as u32), bias: 0.0 }).collect();
                        let places = (0..g.probs.len()).map(|i| format!("{:.2} s", i as f32 * 0.02)).collect();
                        Ok(families4::decoder(&g, places, true, layer, head, words, rest, Some(ids[tok] as usize)))
                    })
                });
                for Event::Knob(i, v) in ev {
                    ctx.eq.picks[[1, 0, 2][i.min(2)]] = v;
                }
            }
            Audio::Encoder(_) => {
                let Some(h) = self.heard.as_ref() else { return };
                if h.task != "ctc" {
                    let (l, n, multi) = (h.logits.clone(), h.classes.clone(), h.multi);
                    ctx.eq.show(ui, r, "sound label", format!("{run}"), &o, || Box::new(move || if l.is_empty() { Err(tr("This model gives no labels, so there is no last step to work out.")) } else { Ok(families4::labels(&l, &n, multi)) }));
                    return;
                }
                let v = h.classes.len().max(1);
                let said: Vec<usize> = (0..h.frames).filter(|&f| h.emits.get(f).copied().unwrap_or(false)).collect();
                let k = ctx.eq.picks[1].min(said.len().saturating_sub(1));
                let f = said.get(k).copied().unwrap_or(0);
                let letter = |f: usize| h.frame_top.get(f).and_then(|t| t.first()).map_or(String::new(), |t| t.0.clone());
                o.knobs = vec![Knob { name: tr("letter"), options: said.iter().map(|&f| format!("{} · {:.2} s", letter(f), f as f32 * h.frame_seconds)).collect(), value: k }];
                let row = h.logits.get(f * v..(f + 1) * v).unwrap_or(&[]).to_vec();
                let (names, wrote) = (h.classes.clone(), trf("written down: \"{}\"", &[&letter(f)]));
                let g = trf("The moment at {} seconds", &[&format!("{:.2}", f as f32 * h.frame_seconds)]);
                let ev = ctx.eq.show(ui, r, "letters", format!("{run}:{f}"), &o, || Box::new(move || if row.is_empty() { Err(tr("Nothing was heard in this recording.")) } else { Ok(families4::frame(&row, &names, g, wrote)) }));
                for Event::Knob(_, v) in ev {
                    ctx.eq.picks[1] = v;
                }
            }
        }
    }

    fn pump(&mut self, ctx: &mut Ctx) {
        let Some(s) = self.stream.as_mut() else { return };
        s.pump();
        let open = s.open;
        for ev in std::mem::take(&mut s.items) {
            match ev {
                Ev::Samples(s, f) => {
                    self.samples = Some(s);
                    self.frames = f.max(1);
                }
                Ev::Layer(l, n, v) => {
                    self.layer_count = n;
                    if self.layers.len() <= l {
                        self.layers.resize(l + 1, 0.0);
                    }
                    self.layers[l] = v;
                }
                Ev::Piece(t, at, p) => self.pieces.push((t, at, p)),
                Ev::Labels(l) => self.labels = l,
                Ev::Wrote(l, t) => self.wrote = (l, t),
                Ev::Heard(h) => {
                    for (l, v) in h.layer_norms.iter().enumerate().filter(|(_, v)| !v.is_empty()) {
                        if self.layers.len() <= l {
                            self.layers.resize(l + 1, 0.0);
                        }
                        self.layers[l] = v.iter().sum::<f32>() / v.len() as f32;
                    }
                    self.heard = Some(h);
                }
                Ev::Done => self.done_at = Some(std::time::Instant::now()),
                Ev::Failed(e) => ctx.notice = Some((e, 0.0)),
            }
        }
        if !open {
            self.stream = None;
        }
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, model: Audio) {
        self.pump(ctx);
        let (bar, rest) = r.take_top(40.0);
        let bar = crate::components::header::ask_chip(ui, bar);
        let go_w = ui.button_width(&tr("Run")).max(110.0);
        let (go, field) = bar.take_right(go_w);
        ui.text_field(id("live-audio-path"), field.pad(0.0, 3.0, 8.0, 3.0), &mut self.path, &tr("An audio file (wav, mp3, m4a, aiff…) — or drop one here"));
        self.files.pull(&ctx.ws, &mut self.path, crate::workspace::AUDIO);
        self.files.push(&mut ctx.ws, &self.path);
        let auto = self.samples.is_none() && self.stream.is_none() && !self.path.is_empty() && std::env::var_os("MODELDIVE_AUTOSTART").is_some();
        let run_next = std::mem::take(&mut self.run_next) && !self.path.is_empty();
        if self.stream.is_none() && (ui.button_enabled(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Run"), ButtonKind::Primary, !self.path.is_empty()) || auto || run_next) {
            self.start(&model);
        }
        ui.state.rtl = false;
        let secs = self.samples.as_ref().map(|s| s.len() as f32 / 16000.0).unwrap_or(0.0);
        // The playhead: following the run, then replaying the recording once.
        let replay = std::env::var("MODELDIVE_LIVE_T").ok().and_then(|v| v.parse::<f32>().ok());
        // One clock with Math, Live and the headset: another view's token pins the playhead on
        // that piece; ours publishes the piece under the playhead (token) and the layer (step).
        let clk = &ctx.ws.clock;
        if clk.rev != self.clock_rev && clk.source != "live_audio" {
            if let Some((_, at, _)) = clk.token.and_then(|t| self.pieces.get(t)) {
                self.pinned = Some((at / secs.max(0.1)).min(1.0));
            }
        }
        let head = match (self.pinned, self.done_at, replay) {
            (Some(p), _, _) => p,
            (None, Some(_), Some(t)) => (t / secs.max(0.1)).min(1.0),
            (None, Some(at), None) => (at.elapsed().as_secs_f32() / secs.clamp(1.0, 8.0)).min(1.0),
            (None, None, _) => 0.0,
        };
        if self.samples.is_some() {
            let piece = if self.done_at.is_some() { self.pieces.iter().rposition(|p| p.1 / secs.max(0.1) <= head) } else { self.pieces.len().checked_sub(1) };
            ctx.ws.tick("live_audio", piece, self.layers.len().checked_sub(1), self.stream.is_some());
        }
        self.clock_rev = ctx.ws.clock.rev;
        if self.stream.is_some() || (self.done_at.is_some() && head < 1.0 && self.pinned.is_none()) {
            ui.state.animating = true;
        }
        let items = [
            (mark("Method"), tr("sound → frames → layers → text")),
            (mark("Audio"), if secs > 0.0 { format!("{secs:.1} s") } else { "—".into() }),
            (mark("Frames"), if self.frames > 0 { self.frames.to_string() } else { "—".into() }),
            (mark("Layers"), format!("{}/{}", self.layers.len(), self.layer_count)),
            (mark("Output"), self.pieces.len().to_string()),
        ];
        let status = if self.stream.is_some() { mark("● running") } else if self.done_at.is_some() { mark("done") } else { mark("ready") };
        let inner = stage(ui, rest.pad(0.0, 8.0, 0.0, 0.0), &items, &tr(status), self.stream.is_some());
        if ctx.settings.equations {
            return self.equations(ui, ctx, inner, model);
        }
        let lanes = inner.rows(4, 10.0);
        let label = |ui: &mut Ui, r: Rect, t: &'static str| ui.label(Rect::new(r.x, r.y, r.w, 14.0), &tr(t), 9.5, Font::Bold, c(MUTED));
        // 1. Waveform.
        let a = lanes[0];
        label(ui, a, mark("1 · SOUND · 16 000 samples a second"));
        let w = Rect::new(a.x, a.y + 18.0, a.w, a.h - 18.0);
        if let Some(s) = &self.samples {
            if !s.is_empty() {
                let n = s.len();
                let cols = (w.w as usize).max(1);
                for x in 0..cols {
                    let s0 = (x * n / cols).min(n - 1);
                    let s1 = ((x + 1) * n / cols).clamp(s0 + 1, n);
                    let amp = s[s0..s1].iter().fold(0f32, |m, v| m.max(v.abs()));
                    let lit = (x as f32 / cols as f32) <= head || self.done_at.is_none();
                    let hh = (amp * w.h).min(w.h).max(1.0);
                    ui.canvas.fill_rect(Rect::new(w.x + x as f32, w.y + (w.h - hh) / 2.0, 1.0, hh), c(BLUE).with_alpha(if lit { 0.85 } else { 0.25 }));
                }
            }
        }
        // 2. Frames.
        let a = lanes[1];
        label(ui, a, mark("2 · FRAMES · one vector every 20 ms from the convolution stem"));
        let f = Rect::new(a.x, a.y + 18.0, a.w, a.h - 18.0);
        if self.frames > 0 {
            let shown = self.frames.min(400);
            let fw = f.w / shown as f32;
            let grown = if self.layers.is_empty() { 0.3 } else { 1.0 };
            for i in 0..shown {
                let t = i as f32 / shown as f32;
                let lit = t <= head || self.done_at.is_none();
                ui.canvas.fill_rect(Rect::new(f.x + i as f32 * fw, f.y + f.h * (1.0 - grown) / 2.0, (fw - 1.0).max(0.5), f.h * grown), c(TEAL).with_alpha(if lit { 0.55 } else { 0.15 }));
            }
        }
        // 3. Layers.
        let a = lanes[2];
        label(ui, a, mark("3 · LAYERS · every frame through the encoder"));
        let l = Rect::new(a.x, a.y + 18.0, a.w, a.h - 18.0);
        let n = self.layer_count.max(1);
        let lw = l.w / n as f32;
        for i in 0..n {
            let done = i < self.layers.len();
            let cell = Rect::new(l.x + i as f32 * lw, l.y, (lw - 3.0).max(1.0), l.h);
            ui.canvas.fill_round_rect(cell, 3.0, if done { c(GOLD).with_alpha(0.25 + 0.5 * (i as f32 + 1.0) / n as f32) } else { c(INK).with_alpha(0.06) });
            ui.label_center(cell, &format!("L{i}"), 9.0, Font::Mono, c(if done { INK } else { MUTED }));
        }
        // 4. Text (or sound classes).
        let a = lanes[3];
        label(ui, a, if self.labels.is_empty() { mark("4 · TEXT · placed where it was heard") } else { mark("SOUND CLASSES") });
        let t = Rect::new(a.x, a.y + 18.0, a.w, a.h - 18.0);
        if !self.labels.is_empty() {
            for (k, (lab, p)) in self.labels.iter().take(4).enumerate() {
                let y = t.y + k as f32 * 18.0;
                ui.label(Rect::new(t.x, y, t.w * 0.4, 16.0), lab, 11.5, Font::Regular, c(INK));
                ui.canvas.fill_rect(Rect::new(t.x + t.w * 0.4, y + 4.0, t.w * 0.5 * p * head.max(0.05), 8.0), c(ORANGE));
            }
        } else {
            let mut last_x = f32::MIN;
            let mut row = 0;
            for (piece, at, p) in &self.pieces {
                let x = t.x + (at / secs.max(0.1)).min(1.0) * t.w;
                if self.done_at.is_some() && at / secs.max(0.1) > head {
                    continue;
                }
                row = if x < last_x + 12.0 { (row + 1) % 3 } else { 0 };
                last_x = x;
                let col = if *p < 0.5 { c(PINK) } else { c(INK) };
                ui.label(Rect::new(x, t.y + row as f32 * 18.0, 120.0, 16.0), piece.trim(), 13.0, Font::Mono, col);
            }
            if self.done_at.is_some() {
                ui.canvas.fill_rect(Rect::new(t.x + head * t.w, inner.y + 20.0, 1.5, t.bottom() - inner.y - 20.0), c(ORANGE));
            }
        }
        if self.samples.is_none() && self.stream.is_none() {
            ui.label_center(inner, &trf("choose a recording and press {}", &[&tr("Run")]), 12.0, Font::Mono, c(MUTED));
        }
    }
}

// The headset scene (6k round two): the waveform as a band of frame energies, each layer's real
// mean size as it fires, and the text pieces at the time they were heard.
impl LiveAudio {
    pub fn xr_scene(&self, model: &str, chosen: Option<usize>) -> Option<crate::xr::scene::Scene> {
        use crate::xr::halls::{audio, AudioHall};
        let samples = self.samples.as_ref()?;
        let bins = 512usize.min(samples.len().max(1));
        let per = (samples.len() / bins).max(1);
        let energy: Vec<f32> = (0..bins).map(|b| { let s = &samples[(b * per).min(samples.len())..((b + 1) * per).min(samples.len())]; (s.iter().map(|x| x * x).sum::<f32>() / s.len().max(1) as f32).sqrt() }).collect();
        let seconds = samples.len() as f32 / 16000.0;
        let h = self.heard.as_deref();
        Some(audio(&AudioHall {
            model: model.into(),
            seconds,
            energy,
            frames: h.map_or(self.frames, |h| h.frames),
            frame_seconds: h.map_or(0.02, |h| h.frame_seconds),
            layer_count: self.layer_count,
            layer_mean: self.layers.clone(),
            layer_norms: h.map(|h| h.layer_norms.clone()).unwrap_or_default(),
            rows: h.map(|h| h.rows.clone()).unwrap_or_default(),
            attention: h.map(|h| h.attention.clone()).unwrap_or_default(),
            pieces: self.pieces.clone(),
            words: h.map(|h| h.words.iter().map(|w| (w.text.clone(), w.start, w.end)).collect()).unwrap_or_default(),
            confidence: h.map(|h| h.frame_top.iter().map(|t| t.first().map_or(0.0, |x| x.1)).collect()).unwrap_or_default(),
            labels: self.labels.clone(),
            chosen: chosen.filter(|l| *l < self.layer_count),
            playhead: self.pinned,
        }))
    }
}
